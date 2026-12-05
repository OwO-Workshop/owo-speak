//! Automated Apple Silicon Metal numerical parity, single-encoder forward graph,
//! bit-exact Prompt Lookup Decoding, post-turn GPU KV-zeroing, 16 KB `mmap` / `Drop` drain,
//! and security validation suite for `owo-qwen3-metal`.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2_metal::MTLComputeCommandEncoder;
use owo_core::{PRIVATE_FILE_MODE, ensure_private_dir};
use owo_llm::{
    APPLE_SILICON_PAGE_SIZE, CleanupBackend, CleanupRequest, ModelManifestPin, PldConfig, RamState,
    TokenStepBackend, decode_vanilla_greedy, decode_with_pld,
};
use owo_qwen3_metal::metal_runtime::{
    bind_buffer, bind_bytes, div_ceil_usize, end_encoding, mtl_size,
};
use owo_qwen3_metal::{
    ArgmaxPair, ArgmaxStage1Params, ArgmaxStage2Params, ByteFallbackTokenizer, DeterministicRng,
    EmbedParams, KvZeroParams, LoadedQwen3Weights, LoraParams, LoraProjection, MappedWeightBuffer,
    MetalEngineError, MetalRuntime, QkNormRopeKvParams, QuantBits, QuantMatParams, Qwen3Config,
    Qwen3MetalConfig, Qwen3MetalEngine, RefQuantMatrix, RmsNormParams, SdpaDecodeParams,
    SdpaPrefillParams, SwiGluParams, SyntheticModelFixture, align_up_to_apple_page,
    f16_bits_slice_to_f32, f32_slice_to_f16_bits, ref_add_rms_norm, ref_argmax_rows,
    ref_embed_gather, ref_lora_ab_add, ref_qk_norm_rope_kv_write, ref_quant_matmul, ref_rms_norm,
    ref_sdpa_causal_gqa, ref_silu_mul, reject_banned_weight_extension,
    serialize_aligned_safetensors,
};
use sha2::{Digest, Sha256};

/// Per-process sequence number that keeps test dir names unique across parallel tests.
static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Creates an owned `0700` temp directory under Cargo's target tmp dir (never predictable `/tmp`
/// and never inside the crate source tree).
///
/// Removes any stale dir of the same name first. Panics when that removal or the private dir
/// creation fails.
fn create_private_test_dir(tag: &str) -> PathBuf {
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("CARGO_TARGET_TMPDIR").map(PathBuf::from))
        .or_else(|| std::env::var_os("CARGO_TARGET_DIR").map(|d| PathBuf::from(d).join("tmp")))
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp"));
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = base.join(format!(
        "owo-qwen3-metal-{tag}-{}-{seq}",
        std::process::id()
    ));
    if let Err(err) = fs::remove_dir_all(&dir) {
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::NotFound,
            "clear stale test dir: {err}"
        );
    }
    assert!(ensure_private_dir(&dir).is_ok());
    dir
}

/// Largest element-wise absolute difference; panics when the lengths differ.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// The Metal runtime, or `None` (the caller returns early, skipping) on a machine without
/// Metal. Panics when Metal is reported available but the runtime fails to build.
fn get_runtime_or_skip() -> Option<Arc<MetalRuntime>> {
    if !MetalRuntime::is_metal_available() {
        return None;
    }
    let rt_res = MetalRuntime::new();
    assert!(
        rt_res.is_ok(),
        "Metal device reported available, but MetalRuntime::new failed: {:?}",
        rt_res.as_ref().err()
    );
    rt_res.ok().map(Arc::new)
}

/// The 0.6B (`q_out = 2 * H`) and 1.7B (`q_out = H`) production configs validate with their
/// projection widths, and a wrong layer count, attention bias, activation, untied embeddings
/// or hidden size is rejected.
#[test]
fn test_config_validation_qwen3_0_6b_and_1_7b_and_rejections() {
    let cfg_06 = Qwen3Config::qwen3_0_6b(64, QuantBits::Q4);
    assert!(cfg_06.validate_production_qwen3().is_ok());
    assert_eq!(cfg_06.q_proj_out_dim(), 2048);
    assert_eq!(cfg_06.q_proj_out_dim(), 2 * cfg_06.hidden_size);
    assert_eq!(cfg_06.kv_proj_out_dim(), 1024);

    let cfg_17 = Qwen3Config::qwen3_1_7b(32, QuantBits::Q8);
    assert!(cfg_17.validate_production_qwen3().is_ok());
    assert_eq!(cfg_17.q_proj_out_dim(), 2048);
    assert_eq!(cfg_17.q_proj_out_dim(), cfg_17.hidden_size);

    let mut bad_layers = cfg_06.clone();
    bad_layers.num_hidden_layers = 24;
    assert!(matches!(
        bad_layers.validate_production_qwen3(),
        Err(MetalEngineError::InvalidConfig {
            field: "num_hidden_layers",
            ..
        })
    ));

    let mut bad_bias = cfg_06.clone();
    bad_bias.attention_bias = true;
    assert!(bad_bias.validate_production_qwen3().is_err());

    let mut bad_act = cfg_06.clone();
    bad_act.hidden_act = "gelu".to_owned();
    assert!(bad_act.validate_production_qwen3().is_err());

    let mut bad_tied = cfg_06.clone();
    bad_tied.tie_word_embeddings = false;
    assert!(bad_tied.validate_production_qwen3().is_err());

    let mut bad_dim = cfg_06;
    bad_dim.hidden_size = 1536;
    assert!(bad_dim.validate_production_qwen3().is_err());
}

/// mlx-lm writes both `quantization` and `quantization_config`; when they disagree the loader
/// takes `quantization`.
#[test]
fn test_real_mlx_config_with_both_quantization_keys_prefers_quantization() {
    let dir = create_private_test_dir("mlx-both-quant-keys");
    let json = r#"{
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "attention_bias": false, "head_dim": 128, "hidden_act": "silu", "hidden_size": 1024,
        "intermediate_size": 3072, "num_attention_heads": 16, "num_hidden_layers": 28,
        "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
        "tie_word_embeddings": true, "vocab_size": 151936,
        "quantization": {"group_size": 64, "bits": 4},
        "quantization_config": {"group_size": 32, "bits": 8}
    }"#;
    assert!(fs::write(dir.join("config.json"), json).is_ok());

    let loaded = Qwen3Config::load_production_from_json(&dir, Path::new("config.json"));
    let quant = loaded.as_ref().ok().and_then(|cfg| cfg.quantization);
    assert_eq!(
        quant.map(|q| (q.group_size, q.bits)),
        Some((64, 4)),
        "load result: {loaded:?}"
    );
    let removed = fs::remove_dir_all(&dir);
    assert!(removed.is_ok(), "remove test dir: {removed:?}");
}

/// Pickle extensions are banned in any case; and on Metal, weight loading fails closed on a
/// symlink escaping the root, a header-length bomb (as `InvalidWeights`) and a wrong SHA-256
/// pin, while the right pin loads.
#[test]
fn test_security_pickle_ban_symlink_escape_sha256_and_corrupt_safetensors() {
    for ext in ["pt", "pth", "bin", "ckpt", "pkl", "pickle", "PT", "PKL"] {
        let p = PathBuf::from(format!("model.{ext}"));
        assert!(
            reject_banned_weight_extension(&p).is_err(),
            "extension .{ext} must be banned"
        );
    }
    assert!(reject_banned_weight_extension(Path::new("model.safetensors")).is_ok());

    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let root = create_private_test_dir("sec");
    let outside_dir = create_private_test_dir("sec-outside");
    let outside_file = outside_dir.join("secret.safetensors");
    let wrote = fs::write(&outside_file, b"not-allowed");
    assert!(wrote.is_ok(), "write outside fixture: {wrote:?}");
    let escaped_link = root.join("escape.safetensors");
    let linked = symlink(&outside_file, &escaped_link);
    assert!(linked.is_ok(), "create escape symlink: {linked:?}");

    let synth_cfg = Qwen3Config::synthetic_for_tests(1, 64, 128, 4, 2, 32, 32, 32, QuantBits::Q4);
    assert!(synth_cfg.is_ok());
    let Ok(synth_cfg) = synth_cfg else { return };

    let escape_res = LoadedQwen3Weights::load(
        rt.device(),
        rt.in_flight_tracker(),
        &root,
        Path::new("escape.safetensors"),
        synth_cfg.clone(),
        None,
    );
    assert!(escape_res.is_err());

    let bomb_path = root.join("bomb.safetensors");
    let mut bomb_bytes = Vec::new();
    bomb_bytes.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
    bomb_bytes.extend_from_slice(&[0_u8; 32]);
    let wrote = fs::write(&bomb_path, &bomb_bytes);
    assert!(wrote.is_ok(), "write header bomb fixture: {wrote:?}");
    let bomb_res = LoadedQwen3Weights::load(
        rt.device(),
        rt.in_flight_tracker(),
        &root,
        Path::new("bomb.safetensors"),
        synth_cfg.clone(),
        None,
    );
    assert!(matches!(
        bomb_res,
        Err(MetalEngineError::InvalidWeights { .. })
    ));

    let fixture_res = SyntheticModelFixture::generate(
        &root.join("pin_model"),
        synth_cfg.clone(),
        QuantBits::Q4,
        QuantBits::Q4,
        64,
        None,
        77,
    );
    assert!(fixture_res.is_ok());
    let Ok(fixture) = fixture_res else { return };

    let full_weights_path = fixture.model_root.join(&fixture.weights_rel);
    let raw = fs::read(&full_weights_path);
    assert!(raw.is_ok());
    let Ok(raw) = raw else { return };
    let good_hex: String = Sha256::digest(&raw)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let bad_hex = "0".repeat(64);

    let bad_pin = ModelManifestPin {
        expected_bytes: raw.len() as u64,
        expected_sha256_hex: bad_hex,
    };
    let bad_pin_res = LoadedQwen3Weights::load(
        rt.device(),
        rt.in_flight_tracker(),
        &fixture.model_root,
        &fixture.weights_rel,
        synth_cfg.clone(),
        Some(&bad_pin),
    );
    assert!(bad_pin_res.is_err());

    let good_pin = ModelManifestPin {
        expected_bytes: raw.len() as u64,
        expected_sha256_hex: good_hex,
    };
    let good_pin_res = LoadedQwen3Weights::load(
        rt.device(),
        rt.in_flight_tracker(),
        &fixture.model_root,
        &fixture.weights_rel,
        synth_cfg,
        Some(&good_pin),
    );
    assert!(good_pin_res.is_ok());

    let removed = fs::remove_dir_all(&root);
    assert!(removed.is_ok(), "remove test dir: {removed:?}");
    let removed = fs::remove_dir_all(&outside_dir);
    assert!(removed.is_ok(), "remove test dir: {removed:?}");
}

/// Sizes round up to whole 16 KB pages (0 is an error). Files of odd sizes map with their exact
/// bytes and a page-aligned length, survive standby and wake, and dropping the mapping while a
/// GPU command still reads it drains that command first.
#[test]
fn test_16kb_mmap_odd_file_sizes_and_drop_drain_guard() {
    assert_eq!(
        align_up_to_apple_page(1).ok(),
        Some(APPLE_SILICON_PAGE_SIZE)
    );
    assert_eq!(
        align_up_to_apple_page(333).ok(),
        Some(APPLE_SILICON_PAGE_SIZE)
    );
    assert_eq!(
        align_up_to_apple_page(APPLE_SILICON_PAGE_SIZE).ok(),
        Some(APPLE_SILICON_PAGE_SIZE)
    );
    assert_eq!(
        align_up_to_apple_page(APPLE_SILICON_PAGE_SIZE + 137).ok(),
        Some(APPLE_SILICON_PAGE_SIZE * 2)
    );
    assert!(align_up_to_apple_page(0).is_err());

    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let dir = create_private_test_dir("mmap");
    for (idx, file_size) in [333_usize, APPLE_SILICON_PAGE_SIZE + 137]
        .into_iter()
        .enumerate()
    {
        let path = dir.join(format!("odd_{idx}.bin"));
        let payload: Vec<u8> = (0..file_size).map(|i| (i % 251) as u8).collect();
        let file_res = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .mode(PRIVATE_FILE_MODE)
            .open(&path);
        assert!(file_res.is_ok());
        let Ok(mut f) = file_res else { return };
        assert!(f.write_all(&payload).is_ok());

        let mapped_res = MappedWeightBuffer::map_file(rt.device(), rt.in_flight_tracker(), path);
        assert!(mapped_res.is_ok(), "map_file failed for {file_size} B");
        let Ok(mapped) = mapped_res else { return };

        assert_eq!(mapped.file_len(), file_size);
        assert_eq!(mapped.aligned_len() % APPLE_SILICON_PAGE_SIZE, 0);
        assert!(mapped.aligned_len() >= file_size);
        assert_eq!(mapped.as_file_bytes(), payload.as_slice());

        // The command is still in flight at the drop, so `Drop` must drain it before `munmap`.
        let out_res = rt.alloc_shared::<u16>(64, "drain_test_out");
        assert!(out_res.is_ok());
        let Ok(out_buf) = out_res else { return };

        let cb_res = rt.new_command_buffer("drain_test");
        assert!(cb_res.is_ok());
        let Ok(cb) = cb_res else { return };
        let enc_res = MetalRuntime::new_compute_encoder(&cb, "drain_test");
        assert!(enc_res.is_ok());
        let Ok(enc) = enc_res else { return };

        let mtl_res = mapped.mtl_buffer();
        assert!(mtl_res.is_ok());
        let Ok(mtl_buf) = mtl_res else { return };

        let swiglu_params = SwiGluParams { total_elems: 64 };
        enc.setComputePipelineState(&rt.pipelines().silu_mul);
        bind_buffer(&enc, mtl_buf, 0, 0);
        bind_buffer(&enc, mtl_buf, 0, 1);
        bind_buffer(&enc, out_buf.mtl_buffer(), 0, 2);
        bind_bytes(&enc, &swiglu_params, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(1, 1, 1), mtl_size(64, 1, 1));
        end_encoding(&enc);

        assert!(rt.commit_async(cb).is_ok());
        assert!(mapped.enter_standby().is_ok());
        assert!(mapped.mark_active().is_ok());
        drop(mapped);
        assert_eq!(rt.in_flight_tracker().tracked_count(), 0);
    }

    let removed = fs::remove_dir_all(&dir);
    assert!(removed.is_ok(), "remove test dir: {removed:?}");
}

/// `embed_gather` matches the FP32 reference within `1e-2` for Q4 and Q8, group sizes 32 and
/// 64, and 1, 5 and 17 rows.
#[test]
fn test_kernel_01_embed_gather_q4_and_q8() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };
    let mut rng = DeterministicRng::new(101);

    for bits in [QuantBits::Q4, QuantBits::Q8] {
        for group_size in [32_usize, 64] {
            let vocab = 64_usize;
            let h = 128_usize;
            let raw = rng.gen_f16_rounded_vec(vocab * h, 0.5);
            let qm_res = RefQuantMatrix::quantize_from_f32(&raw, vocab, h, group_size, bits);
            assert!(qm_res.is_ok());
            let Ok(qm) = qm_res else { return };

            for m in [1_usize, 5, 17] {
                let toks: Vec<u32> = (0..m).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
                let expected = ref_embed_gather(&toks, &qm);

                let tok_buf = rt.alloc_shared_from_slice(&toks, "tok").ok();
                let w_buf = rt.alloc_shared_from_slice(&qm.weight, "w").ok();
                let s_buf = rt.alloc_shared_from_slice(&qm.scales, "s").ok();
                let b_buf = rt.alloc_shared_from_slice(&qm.biases, "b").ok();
                let out_buf = rt.alloc_shared::<u16>(m * h, "out").ok();
                let (Some(tok_buf), Some(w_buf), Some(s_buf), Some(b_buf), Some(out_buf)) =
                    (tok_buf, w_buf, s_buf, b_buf, out_buf)
                else {
                    return;
                };

                let params = EmbedParams {
                    m: m as u32,
                    hidden_size: h as u32,
                    group_size: group_size as u32,
                    bits: bits.as_u32(),
                    vocab_size: vocab as u32,
                };
                let Ok(cb) = rt.new_command_buffer("embed") else {
                    return;
                };
                let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "embed") else {
                    return;
                };
                enc.setComputePipelineState(&rt.pipelines().embed_gather);
                bind_buffer(&enc, tok_buf.mtl_buffer(), 0, 0);
                bind_buffer(&enc, w_buf.mtl_buffer(), 0, 1);
                bind_buffer(&enc, s_buf.mtl_buffer(), 0, 2);
                bind_buffer(&enc, b_buf.mtl_buffer(), 0, 3);
                bind_buffer(&enc, out_buf.mtl_buffer(), 0, 4);
                bind_bytes(&enc, &params, 5);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(div_ceil_usize(h, 64), m, 1),
                    mtl_size(64, 1, 1),
                );
                end_encoding(&enc);
                assert!(rt.commit_and_wait(cb, "embed").is_ok());

                let got = f16_bits_slice_to_f32(out_buf.as_slice());
                let diff = max_abs_diff(&got, &expected);
                assert!(
                    diff < 1e-2,
                    "embed_gather ({bits:?}, g={group_size}, M={m}) diff={diff}"
                );
            }
        }
    }
}

/// `rms_norm` and `add_rms_norm` (output and updated residual) match the reference within
/// `1e-2` from 1x128 up to 32x2048.
#[test]
fn test_kernel_02_rms_norm_and_add_rms_norm() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };
    let mut rng = DeterministicRng::new(202);

    for (m, h) in [(1_usize, 128_usize), (9, 1024), (32, 2048)] {
        let x = rng.gen_f16_rounded_vec(m * h, 1.5);
        let res_in = rng.gen_f16_rounded_vec(m * h, 1.5);
        let w = rng.gen_f16_rounded_vec(h, 1.2);
        let eps = 1e-6_f32;

        let exp_rms = ref_rms_norm(&x, &w, m, h, eps);
        let Ok(x_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&x), "x") else {
            return;
        };
        let Ok(w_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&w), "w") else {
            return;
        };
        let Ok(out_buf) = rt.alloc_shared::<u16>(m * h, "out") else {
            return;
        };

        let params = RmsNormParams {
            m: m as u32,
            hidden_size: h as u32,
            eps,
        };
        let Ok(cb) = rt.new_command_buffer("rms") else {
            return;
        };
        let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "rms") else {
            return;
        };
        enc.setComputePipelineState(&rt.pipelines().rms_norm);
        bind_buffer(&enc, x_buf.mtl_buffer(), 0, 0);
        bind_buffer(&enc, w_buf.mtl_buffer(), 0, 1);
        bind_buffer(&enc, out_buf.mtl_buffer(), 0, 2);
        bind_bytes(&enc, &params, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(m, 1, 1), mtl_size(256, 1, 1));
        end_encoding(&enc);
        assert!(rt.commit_and_wait(cb, "rms").is_ok());

        let got_rms = f16_bits_slice_to_f32(out_buf.as_slice());
        let diff_rms = max_abs_diff(&got_rms, &exp_rms);
        assert!(diff_rms < 1e-2, "rms_norm (M={m}, H={h}) diff={diff_rms}");

        let mut exp_res = res_in.clone();
        let exp_add_rms = ref_add_rms_norm(&mut exp_res, &x, &w, m, h, eps);
        let Ok(res_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&res_in), "res") else {
            return;
        };

        let Ok(cb2) = rt.new_command_buffer("add_rms") else {
            return;
        };
        let Ok(enc2) = MetalRuntime::new_compute_encoder(&cb2, "add_rms") else {
            return;
        };
        enc2.setComputePipelineState(&rt.pipelines().add_rms_norm);
        bind_buffer(&enc2, res_buf.mtl_buffer(), 0, 0);
        bind_buffer(&enc2, x_buf.mtl_buffer(), 0, 1);
        bind_buffer(&enc2, w_buf.mtl_buffer(), 0, 2);
        bind_buffer(&enc2, out_buf.mtl_buffer(), 0, 3);
        bind_bytes(&enc2, &params, 4);
        enc2.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(m, 1, 1), mtl_size(256, 1, 1));
        end_encoding(&enc2);
        assert!(rt.commit_and_wait(cb2, "add_rms").is_ok());

        let got_res = f16_bits_slice_to_f32(res_buf.as_slice());
        let got_add_rms = f16_bits_slice_to_f32(out_buf.as_slice());
        assert!(
            max_abs_diff(&got_res, &exp_res) < 1e-2,
            "add_rms_norm residual mismatch"
        );
        assert!(
            max_abs_diff(&got_add_rms, &exp_add_rms) < 1e-2,
            "add_rms_norm norm mismatch"
        );
    }
}

/// Quantized matmul matches the reference within `1e-2` for Q4 and Q8, group sizes 32 and 64,
/// a ragged and a square shape, at `M = 1` (`qmv`), PLD widths 2 to 17 and prefill 32 and 64
/// (`qmm`).
#[test]
fn test_kernels_03_04_05_qmv_and_qmm_q4_q8_pld_and_prefill() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };
    let mut rng = DeterministicRng::new(303);

    for bits in [QuantBits::Q4, QuantBits::Q8] {
        for group_size in [32_usize, 64] {
            for (n, k) in [(131_usize, 128_usize), (256, 256)] {
                let w_f32 = rng.gen_f16_rounded_vec(n * k, 0.12);
                let Ok(qm) = RefQuantMatrix::quantize_from_f32(&w_f32, n, k, group_size, bits)
                else {
                    return;
                };
                let Ok(w_buf) = rt.alloc_shared_from_slice(&qm.weight, "w") else {
                    return;
                };
                let Ok(s_buf) = rt.alloc_shared_from_slice(&qm.scales, "s") else {
                    return;
                };
                let Ok(b_buf) = rt.alloc_shared_from_slice(&qm.biases, "b") else {
                    return;
                };

                for m in [1_usize, 2, 5, 9, 12, 13, 17, 32, 64] {
                    let x = rng.gen_f16_rounded_vec(m * k, 0.4);
                    let expected = ref_quant_matmul(&x, &qm, m);

                    let Ok(x_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&x), "x")
                    else {
                        return;
                    };
                    let Ok(y_buf) = rt.alloc_shared::<u16>(m * n, "y") else {
                        return;
                    };
                    let params = QuantMatParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: group_size as u32,
                    };

                    let Ok(cb) = rt.new_command_buffer("qmat") else {
                        return;
                    };
                    let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "qmat") else {
                        return;
                    };
                    if m == 1 {
                        let pipe = match bits {
                            QuantBits::Q4 => &rt.pipelines().qmv_q4,
                            QuantBits::Q8 => &rt.pipelines().qmv_q8,
                        };
                        enc.setComputePipelineState(pipe);
                        bind_buffer(&enc, x_buf.mtl_buffer(), 0, 0);
                        bind_buffer(&enc, w_buf.mtl_buffer(), 0, 1);
                        bind_buffer(&enc, s_buf.mtl_buffer(), 0, 2);
                        bind_buffer(&enc, b_buf.mtl_buffer(), 0, 3);
                        bind_buffer(&enc, y_buf.mtl_buffer(), 0, 4);
                        bind_bytes(&enc, &params, 5);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(div_ceil_usize(n, 8), 1, 1),
                            mtl_size(32, 2, 1),
                        );
                    } else {
                        let pipe = match bits {
                            QuantBits::Q4 => &rt.pipelines().qmm_q4,
                            QuantBits::Q8 => &rt.pipelines().qmm_q8,
                        };
                        enc.setComputePipelineState(pipe);
                        bind_buffer(&enc, x_buf.mtl_buffer(), 0, 0);
                        bind_buffer(&enc, w_buf.mtl_buffer(), 0, 1);
                        bind_buffer(&enc, s_buf.mtl_buffer(), 0, 2);
                        bind_buffer(&enc, b_buf.mtl_buffer(), 0, 3);
                        bind_buffer(&enc, y_buf.mtl_buffer(), 0, 4);
                        bind_bytes(&enc, &params, 5);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(
                                div_ceil_usize(n, owo_qwen3_metal::metal_runtime::QMM_TILE_N),
                                div_ceil_usize(m, owo_qwen3_metal::metal_runtime::QMM_TILE_M),
                                1,
                            ),
                            mtl_size(owo_qwen3_metal::metal_runtime::QMM_THREADS, 1, 1),
                        );
                    }
                    end_encoding(&enc);
                    assert!(rt.commit_and_wait(cb, "qmat").is_ok());

                    let got = f16_bits_slice_to_f32(y_buf.as_slice());
                    let diff = max_abs_diff(&got, &expected);
                    assert!(
                        diff < 1e-2,
                        "quant matmul ({bits:?}, g={group_size}, M={m}, N={n}, K={k}) diff={diff}"
                    );
                }
            }
        }
    }
}

/// The fused QK-norm + RoPE + KV write matches the reference within `1e-2` for Q, K and both
/// caches, for a first decode token and a 13-row chunk at offset 19.
#[test]
fn test_kernel_06_qk_norm_rope_kv_write() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };
    let mut rng = DeterministicRng::new(404);
    let n_q = 16_usize;
    let n_kv = 8_usize;
    let d = 128_usize;
    let max_ctx = 64_usize;
    let eps = 1e-6_f32;
    let theta = 1_000_000.0_f32;

    for (m, start_pos) in [(1_usize, 0_usize), (13, 19)] {
        let mut q_ref = rng.gen_f16_rounded_vec(m * n_q * d, 1.0);
        let mut k_ref = rng.gen_f16_rounded_vec(m * n_kv * d, 1.0);
        let v_ref = rng.gen_f16_rounded_vec(m * n_kv * d, 1.0);
        let q_w = rng.gen_f16_rounded_vec(d, 1.1);
        let k_w = rng.gen_f16_rounded_vec(d, 1.1);

        let Ok(q_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&q_ref), "q") else {
            return;
        };
        let Ok(k_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&k_ref), "k") else {
            return;
        };
        let Ok(v_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&v_ref), "v") else {
            return;
        };
        let Ok(qw_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&q_w), "qw") else {
            return;
        };
        let Ok(kw_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&k_w), "kw") else {
            return;
        };
        let Ok(kc_buf) = rt.alloc_shared::<u16>(max_ctx * n_kv * d, "kc") else {
            return;
        };
        let Ok(vc_buf) = rt.alloc_shared::<u16>(max_ctx * n_kv * d, "vc") else {
            return;
        };

        let mut kc_ref = vec![0.0_f32; max_ctx * n_kv * d];
        let mut vc_ref = vec![0.0_f32; max_ctx * n_kv * d];
        ref_qk_norm_rope_kv_write(
            &mut q_ref,
            &mut k_ref,
            &v_ref,
            &q_w,
            &k_w,
            &mut kc_ref,
            &mut vc_ref,
            m,
            n_q,
            n_kv,
            d,
            start_pos,
            eps,
            theta,
        );

        let params = QkNormRopeKvParams {
            m: m as u32,
            n_q_heads: n_q as u32,
            n_kv_heads: n_kv as u32,
            head_dim: d as u32,
            start_pos: start_pos as u32,
            max_ctx: max_ctx as u32,
            eps,
            rope_theta: theta,
        };
        let Ok(cb) = rt.new_command_buffer("qk_rope") else {
            return;
        };
        let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "qk_rope") else {
            return;
        };
        enc.setComputePipelineState(&rt.pipelines().qk_norm_rope_kv_write);
        bind_buffer(&enc, q_buf.mtl_buffer(), 0, 0);
        bind_buffer(&enc, k_buf.mtl_buffer(), 0, 1);
        bind_buffer(&enc, v_buf.mtl_buffer(), 0, 2);
        bind_buffer(&enc, qw_buf.mtl_buffer(), 0, 3);
        bind_buffer(&enc, kw_buf.mtl_buffer(), 0, 4);
        bind_buffer(&enc, kc_buf.mtl_buffer(), 0, 5);
        bind_buffer(&enc, vc_buf.mtl_buffer(), 0, 6);
        bind_bytes(&enc, &params, 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(n_q + n_kv, m, 1),
            mtl_size(32, 1, 1),
        );
        end_encoding(&enc);
        assert!(rt.commit_and_wait(cb, "qk_rope").is_ok());

        assert!(max_abs_diff(&f16_bits_slice_to_f32(q_buf.as_slice()), &q_ref) < 1e-2);
        assert!(max_abs_diff(&f16_bits_slice_to_f32(k_buf.as_slice()), &k_ref) < 1e-2);
        assert!(max_abs_diff(&f16_bits_slice_to_f32(kc_buf.as_slice()), &kc_ref) < 1e-2);
        assert!(max_abs_diff(&f16_bits_slice_to_f32(vc_buf.as_slice()), &vc_ref) < 1e-2);
    }
}

/// Decode attention matches the reference within `1e-2` single-pass up to 128 positions and
/// split-K at 320; causal prefill attention matches it for PLD and prefill widths at nonzero
/// offsets, with poisoned slots past the window proving the mask holds.
#[test]
fn test_kernels_07_08_sdpa_decode_splitk_and_prefill_causal_mask() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };
    let mut rng = DeterministicRng::new(505);
    let n_q = 16_usize;
    let n_kv = 8_usize;
    let d = 128_usize;
    let scale = 1.0 / (d as f32).sqrt();

    for (seq_len, use_splitk) in [(1_usize, false), (17, false), (128, false), (320, true)] {
        let q = rng.gen_f16_rounded_vec(n_q * d, 0.8);
        let k_cache = rng.gen_f16_rounded_vec(seq_len * n_kv * d, 0.8);
        let v_cache = rng.gen_f16_rounded_vec(seq_len * n_kv * d, 0.8);
        let expected = ref_sdpa_causal_gqa(&q, &k_cache, &v_cache, 1, n_q, n_kv, d, seq_len - 1);

        let Ok(q_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&q), "q") else {
            return;
        };
        let Ok(k_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&k_cache), "k") else {
            return;
        };
        let Ok(v_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&v_cache), "v") else {
            return;
        };
        let Ok(out_buf) = rt.alloc_shared::<u16>(n_q * d, "out") else {
            return;
        };

        let Ok(cb) = rt.new_command_buffer("sdpa_dec") else {
            return;
        };
        let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "sdpa_dec") else {
            return;
        };
        if !use_splitk {
            let params = SdpaDecodeParams {
                n_q_heads: n_q as u32,
                n_kv_heads: n_kv as u32,
                head_dim: d as u32,
                seq_len: seq_len as u32,
                num_splits: 1,
                scale,
            };
            enc.setComputePipelineState(&rt.pipelines().sdpa_decode_gqa);
            bind_buffer(&enc, q_buf.mtl_buffer(), 0, 0);
            bind_buffer(&enc, k_buf.mtl_buffer(), 0, 1);
            bind_buffer(&enc, v_buf.mtl_buffer(), 0, 2);
            bind_buffer(&enc, out_buf.mtl_buffer(), 0, 3);
            bind_bytes(&enc, &params, 4);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(n_q, 1, 1),
                mtl_size(128, 1, 1),
            );
        } else {
            let num_splits = 8_usize;
            let Ok(parts) = rt.alloc_shared::<f32>(n_q * num_splits * (d + 2), "parts") else {
                return;
            };
            let params = SdpaDecodeParams {
                n_q_heads: n_q as u32,
                n_kv_heads: n_kv as u32,
                head_dim: d as u32,
                seq_len: seq_len as u32,
                num_splits: num_splits as u32,
                scale,
            };
            enc.setComputePipelineState(&rt.pipelines().sdpa_decode_gqa_splitk);
            bind_buffer(&enc, q_buf.mtl_buffer(), 0, 0);
            bind_buffer(&enc, k_buf.mtl_buffer(), 0, 1);
            bind_buffer(&enc, v_buf.mtl_buffer(), 0, 2);
            bind_buffer(&enc, parts.mtl_buffer(), 0, 3);
            bind_bytes(&enc, &params, 4);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(n_q, num_splits, 1),
                mtl_size(32, 1, 1),
            );

            enc.setComputePipelineState(&rt.pipelines().sdpa_decode_gqa_reduce);
            bind_buffer(&enc, parts.mtl_buffer(), 0, 0);
            bind_buffer(&enc, out_buf.mtl_buffer(), 0, 1);
            bind_bytes(&enc, &params, 2);
            enc.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(n_q, 1, 1), mtl_size(32, 1, 1));
        }
        end_encoding(&enc);
        assert!(rt.commit_and_wait(cb, "sdpa_dec").is_ok());

        let diff = max_abs_diff(&f16_bits_slice_to_f32(out_buf.as_slice()), &expected);
        assert!(
            diff < 1e-2,
            "sdpa_decode_gqa (seq={seq_len}, splitk={use_splitk}) diff={diff}"
        );
    }

    for (m, start_pos) in [
        (2_usize, 0_usize),
        (5, 7),
        (13, 23),
        (17, 11),
        (32, 0),
        (64, 15),
    ] {
        let total_kv = start_pos + m + 8;
        let q = rng.gen_f16_rounded_vec(m * n_q * d, 0.7);
        let mut k_cache = rng.gen_f16_rounded_vec(total_kv * n_kv * d, 0.7);
        let mut v_cache = rng.gen_f16_rounded_vec(total_kv * n_kv * d, 0.7);

        // The 8 slots past the causal window are poisoned, so a mask leak shows in the output.
        let poison_start = (start_pos + m) * n_kv * d;
        for val in &mut k_cache[poison_start..] {
            *val = 100.0;
        }
        for val in &mut v_cache[poison_start..] {
            *val = 100.0;
        }

        let expected = ref_sdpa_causal_gqa(&q, &k_cache, &v_cache, m, n_q, n_kv, d, start_pos);

        let Ok(q_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&q), "q") else {
            return;
        };
        let Ok(k_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&k_cache), "k") else {
            return;
        };
        let Ok(v_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&v_cache), "v") else {
            return;
        };
        let Ok(out_buf) = rt.alloc_shared::<u16>(m * n_q * d, "out") else {
            return;
        };

        let params = SdpaPrefillParams {
            m: m as u32,
            n_q_heads: n_q as u32,
            n_kv_heads: n_kv as u32,
            head_dim: d as u32,
            start_pos: start_pos as u32,
            scale,
        };
        let Ok(cb) = rt.new_command_buffer("sdpa_pre") else {
            return;
        };
        let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "sdpa_pre") else {
            return;
        };
        enc.setComputePipelineState(&rt.pipelines().sdpa_prefill_gqa);
        bind_buffer(&enc, q_buf.mtl_buffer(), 0, 0);
        bind_buffer(&enc, k_buf.mtl_buffer(), 0, 1);
        bind_buffer(&enc, v_buf.mtl_buffer(), 0, 2);
        bind_buffer(&enc, out_buf.mtl_buffer(), 0, 3);
        bind_bytes(&enc, &params, 4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(n_q, div_ceil_usize(m, 4), 1),
            mtl_size(128, 1, 1),
        );
        end_encoding(&enc);
        assert!(rt.commit_and_wait(cb, "sdpa_pre").is_ok());

        let diff = max_abs_diff(&f16_bits_slice_to_f32(out_buf.as_slice()), &expected);
        assert!(
            diff < 1e-2,
            "sdpa_prefill_gqa (M={m}, start_pos={start_pos}) diff={diff}"
        );
    }
}

/// `silu_mul` and LoRA (fused, and two-stage A then B, ranks 8 to 32) match the reference
/// within `1e-2`; 2-stage argmax over the full 151,936 vocab matches it and breaks ties to
/// the lowest id; and `kv_zero_range` zeroes exactly its range in every layer.
#[test]
fn test_kernels_09_10_11_silu_mul_lora_argmax_and_kv_zero() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };
    let mut rng = DeterministicRng::new(606);

    let n_elems = 1027_usize;
    let gate = rng.gen_f16_rounded_vec(n_elems, 3.0);
    let up = rng.gen_f16_rounded_vec(n_elems, 2.0);
    let exp_swiglu = ref_silu_mul(&gate, &up);
    let Ok(g_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&gate), "gate") else {
        return;
    };
    let Ok(u_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&up), "up") else {
        return;
    };
    let Ok(out_buf) = rt.alloc_shared::<u16>(n_elems, "swiglu_out") else {
        return;
    };
    let Ok(cb) = rt.new_command_buffer("silu") else {
        return;
    };
    let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "silu") else {
        return;
    };
    let sw_params = SwiGluParams {
        total_elems: n_elems as u32,
    };
    enc.setComputePipelineState(&rt.pipelines().silu_mul);
    bind_buffer(&enc, g_buf.mtl_buffer(), 0, 0);
    bind_buffer(&enc, u_buf.mtl_buffer(), 0, 1);
    bind_buffer(&enc, out_buf.mtl_buffer(), 0, 2);
    bind_bytes(&enc, &sw_params, 3);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        mtl_size(div_ceil_usize(n_elems, 256), 1, 1),
        mtl_size(256, 1, 1),
    );
    end_encoding(&enc);
    assert!(rt.commit_and_wait(cb, "silu").is_ok());
    assert!(max_abs_diff(&f16_bits_slice_to_f32(out_buf.as_slice()), &exp_swiglu) < 1e-2);

    for rank in [8_usize, 16, 32] {
        for m in [1_usize, 12] {
            let k = 128_usize;
            let n = 192_usize;
            let alpha = (rank * 2) as f32;
            let scale = alpha / (rank as f32);
            let x = rng.gen_f16_rounded_vec(m * k, 0.5);
            let a = rng.gen_f16_rounded_vec(rank * k, 0.1);
            let b = rng.gen_f16_rounded_vec(n * rank, 0.1);
            let y_init = rng.gen_f16_rounded_vec(m * n, 0.5);
            let mut y_ref = y_init.clone();
            ref_lora_ab_add(&x, &a, &b, &mut y_ref, m, n, k, rank, scale);

            let Ok(x_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&x), "lx") else {
                return;
            };
            let Ok(a_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&a), "la") else {
                return;
            };
            let Ok(b_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&b), "lb") else {
                return;
            };
            let Ok(y1_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&y_init), "ly1")
            else {
                return;
            };
            let Ok(y2_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&y_init), "ly2")
            else {
                return;
            };
            let Ok(tmp_buf) = rt.alloc_shared::<f32>(m * rank, "ltmp") else {
                return;
            };

            let lp = LoraParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                rank: rank as u32,
                scale,
            };
            let Ok(cb_l) = rt.new_command_buffer("lora") else {
                return;
            };
            let Ok(enc_l) = MetalRuntime::new_compute_encoder(&cb_l, "lora") else {
                return;
            };
            enc_l.setComputePipelineState(&rt.pipelines().lora_ab_add);
            bind_buffer(&enc_l, x_buf.mtl_buffer(), 0, 0);
            bind_buffer(&enc_l, a_buf.mtl_buffer(), 0, 1);
            bind_buffer(&enc_l, b_buf.mtl_buffer(), 0, 2);
            bind_buffer(&enc_l, y1_buf.mtl_buffer(), 0, 3);
            bind_bytes(&enc_l, &lp, 4);
            enc_l.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(div_ceil_usize(n, 64), m, 1),
                mtl_size(64, 1, 1),
            );
            enc_l.setComputePipelineState(&rt.pipelines().lora_a_proj);
            bind_buffer(&enc_l, x_buf.mtl_buffer(), 0, 0);
            bind_buffer(&enc_l, a_buf.mtl_buffer(), 0, 1);
            bind_buffer(&enc_l, tmp_buf.mtl_buffer(), 0, 2);
            bind_bytes(&enc_l, &lp, 3);
            enc_l.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(rank, m, 1),
                mtl_size(64, 1, 1),
            );
            enc_l.setComputePipelineState(&rt.pipelines().lora_b_add);
            bind_buffer(&enc_l, tmp_buf.mtl_buffer(), 0, 0);
            bind_buffer(&enc_l, b_buf.mtl_buffer(), 0, 1);
            bind_buffer(&enc_l, y2_buf.mtl_buffer(), 0, 2);
            bind_bytes(&enc_l, &lp, 3);
            enc_l.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(div_ceil_usize(n, 64), m, 1),
                mtl_size(64, 1, 1),
            );
            end_encoding(&enc_l);
            assert!(rt.commit_and_wait(cb_l, "lora").is_ok());

            assert!(max_abs_diff(&f16_bits_slice_to_f32(y1_buf.as_slice()), &y_ref) < 1e-2);
            assert!(max_abs_diff(&f16_bits_slice_to_f32(y2_buf.as_slice()), &y_ref) < 1e-2);
        }
    }

    let m_arg = 3_usize;
    let vocab = 151_936_usize;
    let mut logits = vec![-1.0_f32; m_arg * vocab];
    logits[42] = 7.5;
    logits[vocab + 151_935] = 9.25;
    // Row 2 ties at ids 1000 and 120_000; the lowest id must win.
    logits[2 * vocab + 1000] = 5.5;
    logits[2 * vocab + 120_000] = 5.5;

    let exp_arg = ref_argmax_rows(&logits, m_arg, vocab);
    let num_chunks = 256_usize;
    let Ok(log_buf) = rt.alloc_shared_from_slice(&f32_slice_to_f16_bits(&logits), "logits") else {
        return;
    };
    let Ok(part_buf) = rt.alloc_shared::<ArgmaxPair>(m_arg * num_chunks, "parts") else {
        return;
    };
    let Ok(arg_out) = rt.alloc_shared::<ArgmaxPair>(m_arg, "arg_out") else {
        return;
    };
    let Ok(cb_a) = rt.new_command_buffer("argmax") else {
        return;
    };
    let Ok(enc_a) = MetalRuntime::new_compute_encoder(&cb_a, "argmax") else {
        return;
    };
    let s1 = ArgmaxStage1Params {
        m: m_arg as u32,
        vocab_size: vocab as u32,
        num_chunks: num_chunks as u32,
    };
    enc_a.setComputePipelineState(&rt.pipelines().argmax_stage1);
    bind_buffer(&enc_a, log_buf.mtl_buffer(), 0, 0);
    bind_buffer(&enc_a, part_buf.mtl_buffer(), 0, 1);
    bind_bytes(&enc_a, &s1, 2);
    enc_a.dispatchThreadgroups_threadsPerThreadgroup(
        mtl_size(num_chunks, m_arg, 1),
        mtl_size(256, 1, 1),
    );
    let s2 = ArgmaxStage2Params {
        m: m_arg as u32,
        num_chunks: num_chunks as u32,
    };
    enc_a.setComputePipelineState(&rt.pipelines().argmax_stage2);
    bind_buffer(&enc_a, part_buf.mtl_buffer(), 0, 0);
    bind_buffer(&enc_a, arg_out.mtl_buffer(), 0, 1);
    bind_bytes(&enc_a, &s2, 2);
    enc_a.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(m_arg, 1, 1), mtl_size(256, 1, 1));
    end_encoding(&enc_a);
    assert!(rt.commit_and_wait(cb_a, "argmax").is_ok());

    for (row, &(exp_tok, exp_val)) in exp_arg.iter().enumerate().take(m_arg) {
        assert_eq!(arg_out.as_slice()[row].token_id, exp_tok);
        assert!((arg_out.as_slice()[row].value - exp_val).abs() < 1e-2);
    }

    let (layers, max_ctx, n_kv, d) = (2_usize, 16_usize, 4_usize, 32_usize);
    let total = layers * max_ctx * n_kv * d;
    let Ok(mut k_buf) = rt.alloc_shared::<u16>(total, "zk") else {
        return;
    };
    let Ok(mut v_buf) = rt.alloc_shared::<u16>(total, "zv") else {
        return;
    };
    k_buf.as_mut_slice().fill(0x3C00); // 1.0 in FP16
    v_buf.as_mut_slice().fill(0xBC00); // -1.0 in FP16

    let zp = KvZeroParams {
        num_layers: layers as u32,
        max_ctx: max_ctx as u32,
        n_kv_heads: n_kv as u32,
        head_dim: d as u32,
        start_pos: 4,
        end_pos: 12,
    };
    let wipe_elems = layers * (12 - 4) * n_kv * d;
    let Ok(cb_z) = rt.new_command_buffer("kv_zero") else {
        return;
    };
    let Ok(enc_z) = MetalRuntime::new_compute_encoder(&cb_z, "kv_zero") else {
        return;
    };
    enc_z.setComputePipelineState(&rt.pipelines().kv_zero_range);
    bind_buffer(&enc_z, k_buf.mtl_buffer(), 0, 0);
    bind_buffer(&enc_z, v_buf.mtl_buffer(), 0, 1);
    bind_bytes(&enc_z, &zp, 2);
    enc_z.dispatchThreadgroups_threadsPerThreadgroup(
        mtl_size(div_ceil_usize(wipe_elems, 256), 1, 1),
        mtl_size(256, 1, 1),
    );
    end_encoding(&enc_z);
    assert!(rt.commit_and_wait(cb_z, "kv_zero").is_ok());

    for l in 0..layers {
        for pos in 0..max_ctx {
            let base = (l * max_ctx + pos) * n_kv * d;
            let slice_k = &k_buf.as_slice()[base..base + n_kv * d];
            let slice_v = &v_buf.as_slice()[base..base + n_kv * d];
            if (4..12).contains(&pos) {
                assert!(slice_k.iter().all(|&b| b == 0));
                assert!(slice_v.iter().all(|&b| b == 0));
            } else {
                assert!(slice_k.iter().all(|&b| b == 0x3C00));
                assert!(slice_v.iter().all(|&b| b == 0xBC00));
            }
        }
    }
}

/// For a 2-layer 0.6B-shaped model (`q_out = 2 * H`, Q8 embed, Q4 layers, LoRA on Q, V and
/// down) and a 1.7B-shaped one (`q_out = H`, all Q4, no LoRA): a 13-token prefill and three
/// decode steps each run in one command buffer and one encoder, with logits within `1e-2` of
/// the reference and identical argmax.
#[test]
fn test_synthetic_multilayer_qwen3_0_6b_and_1_7b_geometries_single_encoder_and_lora() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let cases = [
        (
            "geom_0_6b_lora",
            Qwen3Config::synthetic_for_tests(2, 128, 256, 4, 2, 64, 128, 64, QuantBits::Q4),
            QuantBits::Q8,
            QuantBits::Q4,
            Some((
                8_usize,
                16.0_f32,
                &[LoraProjection::Q, LoraProjection::V, LoraProjection::Down][..],
            )),
            1001_u64,
        ),
        (
            "geom_1_7b_nolora",
            Qwen3Config::synthetic_for_tests(2, 256, 512, 4, 2, 64, 128, 32, QuantBits::Q4),
            QuantBits::Q4,
            QuantBits::Q4,
            None,
            2002_u64,
        ),
    ];

    for (tag, cfg_res, embed_bits, layer_bits, lora_spec, seed) in cases {
        assert!(cfg_res.is_ok());
        let Ok(cfg) = cfg_res else { return };
        let dir = create_private_test_dir(tag);
        let max_ctx = 128_usize;

        let fixture_res = SyntheticModelFixture::generate(
            &dir,
            cfg.clone(),
            embed_bits,
            layer_bits,
            max_ctx,
            lora_spec,
            seed,
        );
        assert!(fixture_res.is_ok());
        let Ok(mut fixture) = fixture_res else {
            return;
        };

        let engine_cfg = Qwen3MetalConfig::synthetic(
            fixture.model_root.clone(),
            fixture.weights_rel.clone(),
            cfg.clone(),
            max_ctx,
        );
        let Ok(tok) = ByteFallbackTokenizer::new(cfg.vocab_size, vec![127]) else {
            return;
        };
        let eng_res = Qwen3MetalEngine::load(Arc::clone(&rt), engine_cfg, Box::new(tok));
        assert!(eng_res.is_ok(), "engine load failed: {eng_res:?}");
        let Ok(mut engine) = eng_res else { return };

        if let (Some(lora_rel), Some((rank, alpha))) = (&fixture.lora_rel, fixture.lora_spec) {
            assert!(
                engine
                    .attach_lora(lora_rel.clone(), rank, alpha, None)
                    .is_ok()
            );
        }

        let prompt: Vec<u32> = (0..13).map(|i| (i * 5 + 3) % 120).collect();
        let ref_prefill_logits = fixture.reference.forward_logits(&prompt, 0);
        let ref_prefill_argmax: Vec<u32> =
            ref_argmax_rows(&ref_prefill_logits, prompt.len(), cfg.vocab_size)
                .into_iter()
                .map(|(id, _)| id)
                .collect();

        let gpu_prefill = engine.forward_batch_logits(&prompt, 0);
        assert!(gpu_prefill.is_ok());
        let Ok((gpu_logits, gpu_argmax)) = gpu_prefill else {
            return;
        };
        assert_eq!(engine.last_step_stats().command_buffers, 1);
        assert_eq!(engine.last_step_stats().encoders, 1);
        let diff_prefill = max_abs_diff(&gpu_logits, &ref_prefill_logits);
        assert!(
            diff_prefill < 1e-2,
            "{tag} prefill logits max diff {diff_prefill} >= 1e-2"
        );
        assert_eq!(
            gpu_argmax, ref_prefill_argmax,
            "{tag} prefill argmax mismatch"
        );

        let mut next_tok = gpu_argmax[gpu_argmax.len() - 1];
        for step in 0..3 {
            let pos = prompt.len() + step;
            let ref_step_logits = fixture.reference.forward_logits(&[next_tok], pos);
            let ref_step_id = ref_argmax_rows(&ref_step_logits, 1, cfg.vocab_size)[0].0;

            let gpu_step = engine.forward_batch_logits(&[next_tok], pos);
            assert!(gpu_step.is_ok());
            let Ok((g_logits, g_ids)) = gpu_step else {
                return;
            };
            assert_eq!(engine.last_step_stats().command_buffers, 1);
            assert_eq!(engine.last_step_stats().encoders, 1);
            let step_diff = max_abs_diff(&g_logits, &ref_step_logits);
            assert!(
                step_diff < 1e-2,
                "{tag} decode step {step} diff={step_diff}"
            );
            assert_eq!(
                g_ids[0], ref_step_id,
                "{tag} decode step {step} argmax mismatch"
            );
            next_tok = g_ids[0];
        }

        fixture.cleanup();
    }
}

/// On the GPU: PLD decoding with a draft that diverges midway emits exactly the vanilla greedy
/// tokens in fewer forward steps; after a cleanup turn every KV byte past the static prefix is
/// zero in every layer while the prefix stays populated; and cleanup fails in `Standby` and
/// `DeepSleep` and works again after each wake.
#[test]
fn test_pld_bit_exact_equivalence_gpu_kv_zeroing_and_ram_lifecycle() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let dir = create_private_test_dir("pld_lifecycle");
    let cfg_res = Qwen3Config::synthetic_for_tests(2, 128, 256, 4, 2, 64, 257, 64, QuantBits::Q4);
    assert!(cfg_res.is_ok());
    let Ok(cfg) = cfg_res else { return };
    let max_ctx = 192_usize;

    let fixture_res = SyntheticModelFixture::generate(
        &dir,
        cfg.clone(),
        QuantBits::Q4,
        QuantBits::Q4,
        max_ctx,
        None,
        9009,
    );
    assert!(fixture_res.is_ok());
    let Ok(fixture) = fixture_res else { return };

    let engine_cfg = Qwen3MetalConfig::synthetic(
        fixture.model_root.clone(),
        fixture.weights_rel.clone(),
        cfg.clone(),
        max_ctx,
    );
    let Ok(tok) = ByteFallbackTokenizer::new(cfg.vocab_size, vec![256]) else {
        return;
    };
    let eng_res = Qwen3MetalEngine::load(Arc::clone(&rt), engine_cfg, Box::new(tok));
    assert!(eng_res.is_ok(), "engine load failed: {eng_res:?}");
    let Ok(mut engine) = eng_res else { return };

    let prompt: Vec<u32> = (10..26).collect();
    let prefill_preds = engine.eval_batch_argmax(&prompt, 0);
    assert!(prefill_preds.is_ok());
    let Ok(prefill_preds) = prefill_preds else {
        return;
    };
    let first_tok = prefill_preds[prefill_preds.len() - 1];

    let vanilla_res = decode_vanilla_greedy(&mut engine, prompt.len(), first_tok, 24, &[]);
    assert!(vanilla_res.is_ok());
    let Ok(vanilla) = vanilla_res else { return };
    assert!(!vanilla.tokens.is_empty());

    let mut haystack = vanilla.tokens.clone();
    // One wrong token midway forces a rejected draft and a real KV rollback on the GPU.
    if haystack.len() > 8 {
        haystack[8] = (haystack[8] + 1) % 256;
    }

    assert!(engine.zero_kv_cache().is_ok());
    let prefill_preds_2 = engine.eval_batch_argmax(&prompt, 0);
    assert!(prefill_preds_2.is_ok());
    let Ok(prefill_preds_2) = prefill_preds_2 else {
        return;
    };
    let first_tok_2 = prefill_preds_2[prefill_preds_2.len() - 1];
    assert_eq!(first_tok_2, first_tok);

    let pld_cfg = PldConfig {
        draft_k: 12,
        max_ngram: 3,
        min_ngram: 2,
        stop_sequences: Vec::new(),
    };
    let pld_res = decode_with_pld(
        &mut engine,
        prompt.len(),
        first_tok_2,
        &haystack,
        24,
        &pld_cfg,
    );
    assert!(pld_res.is_ok());
    let Ok(pld) = pld_res else { return };

    assert_eq!(
        pld.tokens, vanilla.tokens,
        "PLD batch verification MUST be bit-exact with vanilla M=1 greedy decode"
    );
    assert!(
        pld.draft_tokens_proposed > 0,
        "expected PLD to propose multi-token drafts"
    );
    assert!(
        pld.forward_steps < vanilla.forward_steps,
        "expected PLD to reduce forward steps ({} vs {})",
        pld.forward_steps,
        vanilla.forward_steps
    );

    let prefix_res = engine.warm_static_prefix("Clean transcript.");
    assert!(prefix_res.is_ok());
    let Ok(prefix) = prefix_res else { return };
    assert!(prefix.token_len > 0);

    let req = CleanupRequest::new("um hello world", "um hello world").with_max_tokens(10);
    let resp_res = engine.rewrite_with_pld(&req);
    assert!(resp_res.is_ok());
    let Ok(resp) = resp_res else { return };
    assert!(resp.telemetry.prefill_tokens > 0);

    for layer in 0..cfg.num_hidden_layers {
        let kv_res = engine.read_kv_slot_bytes(layer, prefix.token_len, max_ctx);
        assert!(kv_res.is_ok());
        let Ok((k_bytes, v_bytes)) = kv_res else {
            return;
        };
        assert!(!k_bytes.is_empty());
        assert!(
            k_bytes.iter().all(|&b| b == 0x00),
            "layer {layer} K cache had non-zero byte after post-turn zero_kv_cache()"
        );
        assert!(
            v_bytes.iter().all(|&b| b == 0x00),
            "layer {layer} V cache had non-zero byte after post-turn zero_kv_cache()"
        );

        let prefix_kv = engine.read_kv_slot_bytes(layer, 0, prefix.token_len);
        assert!(prefix_kv.is_ok());
        let Ok((pk, _pv)) = prefix_kv else { return };
        assert!(
            pk.iter().any(|&b| b != 0x00),
            "static prefix KV slots should remain populated"
        );
    }

    assert_eq!(engine.ram_state(), RamState::Active);
    assert!(engine.enter_standby().is_ok());
    assert_eq!(engine.ram_state(), RamState::Standby);
    assert!(engine.rewrite_with_pld(&req).is_err());

    assert!(engine.ensure_active().is_ok());
    assert_eq!(engine.ram_state(), RamState::Active);
    assert!(engine.rewrite_with_pld(&req).is_ok());

    assert!(engine.enter_deep_sleep().is_ok());
    assert_eq!(engine.ram_state(), RamState::DeepSleep);
    assert!(engine.rewrite_with_pld(&req).is_err());

    assert!(engine.ensure_active().is_ok());
    assert_eq!(engine.ram_state(), RamState::Active);
    assert!(engine.rewrite_with_pld(&req).is_ok());

    fixture.cleanup();
}

/// `serialize_aligned_safetensors` starts the payload 16-byte aligned, and a weights file whose
/// payload starts with a 2-byte `pad` tensor, leaving every `U32` weight 2 bytes off 4-byte
/// alignment, fails to load with `MisalignedTensor` instead of handing Metal a
/// misaligned buffer offset.
#[test]
fn test_misaligned_safetensors_rejected_cleanly() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let dir = create_private_test_dir("misaligned_reject");
    let cfg_res = Qwen3Config::synthetic_for_tests(1, 128, 256, 4, 2, 64, 128, 64, QuantBits::Q4);
    assert!(cfg_res.is_ok());
    let Ok(cfg) = cfg_res else { return };
    let max_ctx = 64_usize;
    let fixture_res = SyntheticModelFixture::generate(
        &dir,
        cfg.clone(),
        QuantBits::Q4,
        QuantBits::Q4,
        max_ctx,
        None,
        4242,
    );
    assert!(fixture_res.is_ok());
    let Ok(fixture) = fixture_res else { return };

    let orig_res = std::fs::read(fixture.model_root.join(&fixture.weights_rel));
    assert!(orig_res.is_ok());
    let Ok(orig_bytes) = orig_res else { return };
    assert!(
        matches!(safetensors::SafeTensors::read_metadata(&orig_bytes), Ok((n, _)) if (8 + n).is_multiple_of(16)),
        "fixture payload not 16-aligned"
    );
    let padded_res = prepend_pad_tensor(&orig_bytes);
    assert!(padded_res.is_ok(), "prepend pad tensor: {padded_res:?}");
    let Ok(padded_bytes) = padded_res else { return };
    let misaligned_rel = PathBuf::from("model_misaligned.safetensors");
    assert!(std::fs::write(fixture.model_root.join(&misaligned_rel), &padded_bytes).is_ok());

    let engine_cfg = Qwen3MetalConfig::synthetic(
        fixture.model_root.clone(),
        misaligned_rel,
        cfg.clone(),
        max_ctx,
    );
    let Ok(tok) = ByteFallbackTokenizer::new(cfg.vocab_size, vec![127]) else {
        return;
    };
    let eng_res = Qwen3MetalEngine::load(Arc::clone(&rt), engine_cfg, Box::new(tok));
    assert!(
        matches!(
            eng_res,
            Err(MetalEngineError::MisalignedTensor {
                required_align: 4,
                ..
            })
        ),
        "expected MisalignedTensor, got {eng_res:?}"
    );

    fixture.cleanup();
}

/// Rewrites `st_bytes` with a 2-byte `U8` tensor `pad` at payload offset 0, shifting every other
/// tensor by 2 while keeping the payload start 16-byte aligned. Fails on a malformed header.
fn prepend_pad_tensor(st_bytes: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut len_arr = [0_u8; 8];
    len_arr.copy_from_slice(st_bytes.get(..8).ok_or("short file")?);
    let data_base = 8 + usize::try_from(u64::from_le_bytes(len_arr))?;
    let header_bytes = st_bytes.get(8..data_base).ok_or("short header")?;
    let mut header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(header_bytes)?;
    for info in header.values_mut() {
        if let Some(offsets) = info.get_mut("data_offsets").and_then(|o| o.as_array_mut()) {
            for off in offsets.iter_mut() {
                *off = (off.as_u64().ok_or("bad offset")? + 2).into();
            }
        }
    }
    header.insert(
        "pad".to_owned(),
        serde_json::json!({"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}),
    );
    let mut new_header = serde_json::to_vec(&header)?;
    while !(8 + new_header.len()).is_multiple_of(16) {
        new_header.push(b' ');
    }
    let mut out = (new_header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&new_header);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&st_bytes[data_base..]);
    Ok(out)
}

/// BF16 weights with a `quantization_config` alias load (converted in memory), give logits
/// within `0.25` of the F16 engine, and leave the file on disk untouched; the same file with
/// every tensor 2 bytes off alignment loads and gives identical logits.
#[test]
fn test_bf16_weights_cow_conversion_and_quantization_config_alias() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let dir = create_private_test_dir("bf16_cow_alias");
    let cfg_res = Qwen3Config::synthetic_for_tests(1, 128, 256, 4, 2, 64, 128, 64, QuantBits::Q4);
    assert!(cfg_res.is_ok());
    let Ok(cfg) = cfg_res else { return };
    let max_ctx = 64_usize;

    let fixture_res = SyntheticModelFixture::generate(
        &dir,
        cfg.clone(),
        QuantBits::Q4,
        QuantBits::Q4,
        max_ctx,
        None,
        5150,
    );
    assert!(fixture_res.is_ok());
    let Ok(fixture) = fixture_res else { return };

    // BF16 mirrors upstream `mlx-community/Qwen3-*-4bit` checkpoints.
    let orig_path = fixture.model_root.join(&fixture.weights_rel);
    let orig_bytes_res = std::fs::read(&orig_path);
    assert!(orig_bytes_res.is_ok());
    let Ok(orig_bytes) = orig_bytes_res else {
        return;
    };
    let st_res = safetensors::SafeTensors::deserialize(&orig_bytes);
    assert!(st_res.is_ok());
    let Ok(st) = st_res else { return };

    let mut owned_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, view) in st.tensors() {
        let shape = view.shape().to_vec();
        match view.dtype() {
            safetensors::Dtype::U32 => {
                owned_tensors.push((name, "U32", shape, view.data().to_vec()));
            }
            safetensors::Dtype::F16 => {
                let mut bf16_bytes = Vec::with_capacity(view.data().len());
                for chunk in view.data().as_chunks::<2>().0 {
                    let f16 = u16::from_le_bytes(*chunk);
                    let val = owo_qwen3_metal::f16_bits_to_f32(f16);
                    let bf16 = (val.to_bits() >> 16) as u16;
                    bf16_bytes.extend_from_slice(&bf16.to_le_bytes());
                }
                owned_tensors.push((name, "BF16", shape, bf16_bytes));
            }
            other => {
                assert!(
                    matches!(other, safetensors::Dtype::U32 | safetensors::Dtype::F16),
                    "unexpected dtype {other:?}"
                );
            }
        }
    }
    let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned_tensors
        .iter()
        .map(|(n, dt, sh, data)| (n.as_str(), *dt, sh.clone(), data.clone()))
        .collect();
    let bf16_st_res = serialize_aligned_safetensors(&borrowed);
    assert!(bf16_st_res.is_ok());
    let Ok(bf16_st_bytes) = bf16_st_res else {
        return;
    };

    let bf16_rel = std::path::PathBuf::from("model_bf16.safetensors");
    let bf16_path = fixture.model_root.join(&bf16_rel);
    assert!(std::fs::write(&bf16_path, &bf16_st_bytes).is_ok());

    let cfg_json = format!(
        r#"{{
            "num_hidden_layers": {},
            "hidden_size": {},
            "intermediate_size": {},
            "num_attention_heads": {},
            "num_key_value_heads": {},
            "head_dim": {},
            "attention_bias": false,
            "rms_norm_eps": {},
            "rope_theta": {},
            "hidden_act": "silu",
            "tie_word_embeddings": true,
            "vocab_size": {},
            "quantization_config": {{"group_size": 64, "bits": 4}}
        }}"#,
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.rms_norm_eps,
        cfg.rope_theta,
        cfg.vocab_size,
    );
    let cfg_rel = std::path::PathBuf::from("config_alias.json");
    assert!(std::fs::write(fixture.model_root.join(&cfg_rel), cfg_json).is_ok());

    let mut engine_cfg =
        Qwen3MetalConfig::production(fixture.model_root.clone(), cfg_rel.clone(), bf16_rel);
    engine_cfg.require_production_config = false;
    engine_cfg.max_ctx = max_ctx;
    engine_cfg.max_batch = 16;

    let Ok(tok) = ByteFallbackTokenizer::new(cfg.vocab_size, vec![127]) else {
        return;
    };
    let eng_res = Qwen3MetalEngine::load(Arc::clone(&rt), engine_cfg, Box::new(tok));
    assert!(eng_res.is_ok(), "BF16 engine load failed: {eng_res:?}");
    let Ok(mut engine) = eng_res else { return };

    let f16_cfg = Qwen3MetalConfig::synthetic(
        fixture.model_root.clone(),
        fixture.weights_rel.clone(),
        cfg.clone(),
        max_ctx,
    );
    let Ok(tok2) = ByteFallbackTokenizer::new(cfg.vocab_size, vec![127]) else {
        return;
    };
    let f16_res = Qwen3MetalEngine::load(Arc::clone(&rt), f16_cfg, Box::new(tok2));
    assert!(f16_res.is_ok());
    let Ok(mut f16_engine) = f16_res else { return };

    let prompt = [1_u32, 7, 19, 42];
    let bf16_out = engine.forward_batch_logits(&prompt, 0);
    let f16_out = f16_engine.forward_batch_logits(&prompt, 0);
    assert!(bf16_out.is_ok() && f16_out.is_ok());
    let (Ok((bf16_logits, _)), Ok((f16_logits, _))) = (bf16_out, f16_out) else {
        return;
    };
    let diff = max_abs_diff(&bf16_logits, &f16_logits);
    assert!(
        diff < 0.25,
        "BF16->F16 logits diverged too far from F16: {diff}"
    );

    let on_disk_after = std::fs::read(&bf16_path);
    assert!(on_disk_after.is_ok());
    if let Ok(bytes_after) = on_disk_after {
        assert_eq!(bytes_after, bf16_st_bytes);
    }

    // Upstream `mlx-community/Qwen3-1.7B-4bit` has a header that leaves every tensor 2 bytes off
    // 4-byte alignment; the loader must realign it in memory and produce identical logits.
    let shifted_rel = std::path::PathBuf::from("model_bf16_shifted.safetensors");
    let shifted_bytes = shift_safetensors_payload(&bf16_st_bytes, 2);
    assert!(std::fs::write(fixture.model_root.join(&shifted_rel), &shifted_bytes).is_ok());
    let mut shifted_cfg =
        Qwen3MetalConfig::production(fixture.model_root.clone(), cfg_rel, shifted_rel);
    shifted_cfg.require_production_config = false;
    shifted_cfg.max_ctx = max_ctx;
    shifted_cfg.max_batch = 16;
    let Ok(tok3) = ByteFallbackTokenizer::new(cfg.vocab_size, vec![127]) else {
        return;
    };
    let shifted_res = Qwen3MetalEngine::load(Arc::clone(&rt), shifted_cfg, Box::new(tok3));
    assert!(
        shifted_res.is_ok(),
        "misaligned-header engine load failed: {shifted_res:?}"
    );
    let Ok(mut shifted_engine) = shifted_res else {
        return;
    };
    let shifted_out = shifted_engine.forward_batch_logits(&prompt, 0);
    assert!(shifted_out.is_ok());
    if let Ok((shifted_logits, _)) = shifted_out {
        assert_eq!(shifted_logits, bf16_logits);
    }

    fixture.cleanup();
}

/// Pads the `safetensors` JSON header with `pad` spaces, shifting the whole payload by `pad` bytes.
fn shift_safetensors_payload(st_bytes: &[u8], pad: usize) -> Vec<u8> {
    let mut len_arr = [0_u8; 8];
    len_arr.copy_from_slice(&st_bytes[..8]);
    let header_len = u64::from_le_bytes(len_arr) as usize;
    let mut out = ((header_len + pad) as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&st_bytes[8..8 + header_len]);
    out.extend(std::iter::repeat_n(b' ', pad));
    out.extend_from_slice(&st_bytes[8 + header_len..]);
    out
}

/// A 13-token prefill over two chunks gives the same final argmax and layer-0 KV bytes whether
/// every row is evaluated or only the last, and a KV-only chunk runs exactly 4 fewer dispatches
/// (final norm, `lm_head`, two argmax stages).
#[test]
fn test_logits_mode_prefill_parity_and_dispatch_reduction() {
    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let dir = create_private_test_dir("logits_mode_prefill");
    let cfg_res = Qwen3Config::synthetic_for_tests(2, 128, 256, 4, 2, 64, 128, 64, QuantBits::Q4);
    assert!(cfg_res.is_ok());
    let Ok(cfg) = cfg_res else { return };
    let max_ctx = 64_usize;

    let fixture_res = SyntheticModelFixture::generate(
        &dir,
        cfg.clone(),
        QuantBits::Q4,
        QuantBits::Q4,
        max_ctx,
        None,
        7777,
    );
    assert!(fixture_res.is_ok());
    let Ok(fixture) = fixture_res else { return };

    let mut engine_cfg = Qwen3MetalConfig::synthetic(
        fixture.model_root.clone(),
        fixture.weights_rel.clone(),
        cfg.clone(),
        max_ctx,
    );
    engine_cfg.max_batch = 8;

    let Ok(tok) = ByteFallbackTokenizer::new(cfg.vocab_size, vec![127]) else {
        return;
    };
    let eng_res = Qwen3MetalEngine::load(Arc::clone(&rt), engine_cfg, Box::new(tok));
    assert!(eng_res.is_ok());
    let Ok(mut engine) = eng_res else { return };

    let prompt: Vec<u32> = (0..13).map(|i| (i * 7 + 5) % 120).collect();

    let all_rows = engine.eval_batch_argmax(&prompt, 0);
    assert!(all_rows.is_ok());
    let Ok(all_preds) = all_rows else { return };
    let expected_first = all_preds.last().copied();
    let all_rows_dispatches = engine.last_step_stats().dispatches;
    let baseline_kv = engine.read_kv_slot_bytes(0, 0, prompt.len());
    assert!(baseline_kv.is_ok());
    let Ok(baseline_kv) = baseline_kv else { return };

    assert!(engine.zero_kv_cache().is_ok());
    let last_only = engine.eval_prefill_last_argmax(&prompt, 0);
    assert!(last_only.is_ok());
    let Ok(fast_first) = last_only else { return };
    assert_eq!(fast_first, expected_first);
    let fast_kv = engine.read_kv_slot_bytes(0, 0, prompt.len());
    assert!(fast_kv.is_ok());
    let Ok(fast_kv) = fast_kv else { return };
    assert_eq!(fast_kv, baseline_kv);

    assert!(engine.zero_kv_cache().is_ok());
    assert!(engine.eval_prefill_kv_only(&prompt[..5], 0).is_ok());
    let kv_only_dispatches = engine.last_step_stats().dispatches;
    assert_eq!(
        kv_only_dispatches + 4,
        all_rows_dispatches,
        "LogitsMode::None should skip exactly 4 tail dispatches"
    );

    fixture.cleanup();
}

/// An `mlx-lm` adapter (every PEFT tensor transposed, rank and scale in `adapter_config.json`)
/// reads as rank 8, alpha 16, and gives logits within `1e-5` of the PEFT adapter with the same
/// argmax, without changing the file on disk. A file mixing PEFT A with MLX B fails as
/// `InvalidWeights`.
#[test]
fn test_mlx_lora_auto_transpose_matches_peft_logits_and_preserves_disk_file() {
    use owo_qwen3_metal::{
        LoraProjection, MetalEngineError, read_lora_adapter_metadata, serialize_aligned_safetensors,
    };
    use safetensors::SafeTensors;

    let Some(rt) = get_runtime_or_skip() else {
        return;
    };

    let dir = create_private_test_dir("mlx_lora_transpose_parity");
    let cfg_res = Qwen3Config::synthetic_for_tests(2, 128, 256, 4, 2, 64, 128, 64, QuantBits::Q4);
    assert!(cfg_res.is_ok());
    let Ok(cfg) = cfg_res else { return };
    let max_ctx = 64_usize;
    let rank = 8_usize;
    let alpha = 16.0_f32;

    let lora_projs = [
        LoraProjection::Q,
        LoraProjection::K,
        LoraProjection::V,
        LoraProjection::O,
        LoraProjection::Gate,
        LoraProjection::Up,
        LoraProjection::Down,
    ];
    let fixture_res = SyntheticModelFixture::generate(
        &dir,
        cfg.clone(),
        QuantBits::Q4,
        QuantBits::Q4,
        max_ctx,
        Some((rank, alpha, &lora_projs)),
        9001,
    );
    assert!(fixture_res.is_ok());
    let Ok(fixture) = fixture_res else { return };
    let Some(peft_rel) = fixture.lora_rel.clone() else {
        fixture.cleanup();
        return;
    };

    let Ok(peft_bytes) = std::fs::read(fixture.model_root.join(&peft_rel)) else {
        fixture.cleanup();
        return;
    };
    let Ok(peft_st) = SafeTensors::deserialize(&peft_bytes) else {
        fixture.cleanup();
        return;
    };

    let mut mlx_names = Vec::new();
    let mut mlx_meta: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut mixed_names = Vec::new();
    let mut mixed_meta: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::new();

    for (name, view) in peft_st.tensors() {
        let shape = view.shape();
        assert_eq!(shape.len(), 2);
        let rows = shape[0];
        let cols = shape[1];
        let src = view.data();
        let mut transposed = vec![0_u8; src.len()];
        for r in 0..rows {
            for c in 0..cols {
                let s = (r * cols + c) * 2;
                let d = (c * rows + r) * 2;
                transposed[d] = src[s];
                transposed[d + 1] = src[s + 1];
            }
        }
        mlx_names.push(name.clone());
        mlx_meta.push(("F16", vec![cols, rows], transposed.clone()));

        // The mixed file pairs PEFT-layout A with MLX-layout B, which must be rejected.
        mixed_names.push(name.clone());
        if name.ends_with(".lora_b") {
            mixed_meta.push(("F16", vec![cols, rows], transposed));
        } else {
            mixed_meta.push(("F16", vec![rows, cols], src.to_vec()));
        }
    }

    let mlx_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = mlx_names
        .iter()
        .zip(mlx_meta)
        .map(|(n, (dt, sh, d))| (n.as_str(), dt, sh, d))
        .collect();
    let Ok(mlx_bytes) = serialize_aligned_safetensors(&mlx_refs) else {
        fixture.cleanup();
        return;
    };
    let mlx_dir = fixture.model_root.join("mlx_adapters");
    assert!(std::fs::create_dir_all(&mlx_dir).is_ok());
    let mlx_rel = std::path::PathBuf::from("mlx_adapters/adapters.safetensors");
    let mlx_abs = fixture.model_root.join(&mlx_rel);
    assert!(std::fs::write(&mlx_abs, &mlx_bytes).is_ok());
    assert!(
        std::fs::write(
            mlx_dir.join("adapter_config.json"),
            r#"{"lora_parameters":{"rank":8,"scale":2.0}}"#,
        )
        .is_ok()
    );

    let meta_res = read_lora_adapter_metadata(&fixture.model_root, &mlx_rel);
    assert!(meta_res.is_ok(), "metadata read failed: {meta_res:?}");
    if let Ok((meta_rank, meta_alpha)) = meta_res {
        assert_eq!(meta_rank, 8);
        assert!((meta_alpha - 16.0).abs() < 1e-6);
    }

    let mixed_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = mixed_names
        .iter()
        .zip(mixed_meta)
        .map(|(n, (dt, sh, d))| (n.as_str(), dt, sh, d))
        .collect();
    let Ok(mixed_bytes) = serialize_aligned_safetensors(&mixed_refs) else {
        fixture.cleanup();
        return;
    };
    let mixed_rel = std::path::PathBuf::from("mixed_bad_lora.safetensors");
    assert!(std::fs::write(fixture.model_root.join(&mixed_rel), &mixed_bytes).is_ok());

    let make_engine = || {
        let engine_cfg = Qwen3MetalConfig::synthetic(
            fixture.model_root.clone(),
            fixture.weights_rel.clone(),
            cfg.clone(),
            max_ctx,
        );
        let tok = ByteFallbackTokenizer::new(cfg.vocab_size, vec![127]).ok()?;
        Qwen3MetalEngine::load(Arc::clone(&rt), engine_cfg, Box::new(tok)).ok()
    };

    let Some(mut peft_engine) = make_engine() else {
        fixture.cleanup();
        return;
    };
    let Some(mut mlx_engine) = make_engine() else {
        fixture.cleanup();
        return;
    };

    assert!(peft_engine.attach_lora(peft_rel, rank, alpha, None).is_ok());
    assert!(mlx_engine.attach_lora(mlx_rel, rank, alpha, None).is_ok());

    let prompt = [3_u32, 11, 29, 47, 61];
    let peft_out = peft_engine.forward_batch_logits(&prompt, 0);
    let mlx_out = mlx_engine.forward_batch_logits(&prompt, 0);
    assert!(peft_out.is_ok() && mlx_out.is_ok());
    if let (Ok((peft_logits, peft_ids)), Ok((mlx_logits, mlx_ids))) = (peft_out, mlx_out) {
        assert_eq!(peft_ids, mlx_ids);
        let diff = max_abs_diff(&peft_logits, &mlx_logits);
        assert!(
            diff < 1e-5,
            "mlx-lm transposed LoRA diverged from PEFT LoRA: max_abs_diff={diff}"
        );
    }

    let after_bytes = std::fs::read(&mlx_abs);
    assert!(after_bytes.is_ok());
    if let Ok(disk_bytes) = after_bytes {
        assert_eq!(disk_bytes, mlx_bytes);
    }

    let bad_attach = mlx_engine.attach_lora(mixed_rel, rank, alpha, None);
    assert!(
        matches!(bad_attach, Err(MetalEngineError::InvalidWeights { .. })),
        "expected InvalidWeights on mixed PEFT/MLX LoRA, got: {bad_attach:?}"
    );

    fixture.cleanup();
}
