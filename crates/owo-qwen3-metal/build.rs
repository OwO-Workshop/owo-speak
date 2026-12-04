//! Build script for `owo-qwen3-metal`:
//!
//! 1. Generates a combined MSL 3.2 source file (`$OUT_DIR/qwen3_combined.metal`) from
//!    `shaders/common.h` and `shaders/*.metal` so runtime compilation via
//!    `MTLDevice::newLibraryWithSource` always mirrors the exact shader sources.
//! 2. Attempts to precompile every `shaders/*.metal` with `xcrun -sdk macosx metal -c
//!    -std=metal3.2 -mmacosx-version-min=15.0` into `$OUT_DIR/*.air` and link
//!    `$OUT_DIR/qwen3.metallib` via `xcrun -sdk macosx metallib`, emitting
//!    `cargo::rustc-cfg=owo_precompiled_metallib`.
//! 3. Inspects compiler stderr for Xcode 26's `"missing Metal Toolchain"` error:
//!    - Fails loudly with the exact `xcodebuild -downloadComponent MetalToolchain` remediation
//!      command when `OWO_REQUIRE_PRECOMPILED_METALLIB=1` is set.
//!    - Otherwise emits a `cargo::warning=` with that exact remediation command and falls back to
//!      the embedded MSL 3.2 source so CI runners and unmounted dev toolchains still build and run
//!      live GPU tests via `MTLDevice::newLibraryWithSource`.

use std::env;
use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Ordered list of MSL translation units under `shaders/`.
const SHADER_FILES: &[&str] = &[
    "embed_norm.metal",
    "quant_matmul.metal",
    "attention.metal",
    "mlp_lora_util.metal",
];

/// Header included by every `.metal` unit.
const COMMON_HEADER: &str = "common.h";

/// Exact substring emitted by Xcode 26+ when the downloadable Metal Toolchain is not mounted.
const MISSING_TOOLCHAIN_MARKER: &str = "missing Metal Toolchain";

/// Remediation command printed whenever the Metal Toolchain is missing.
const REMEDIATION_CMD: &str = "xcodebuild -downloadComponent MetalToolchain";

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rustc-check-cfg=cfg(owo_precompiled_metallib)");
    println!("cargo::rerun-if-env-changed=OWO_REQUIRE_PRECOMPILED_METALLIB");

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let profile = env::var("PROFILE").unwrap_or_default();
    let is_debug = profile == "debug";
    let require_precompiled = env::var("OWO_REQUIRE_PRECOMPILED_METALLIB")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
        .unwrap_or(false);

    let shader_dir = PathBuf::from("shaders");
    println!("cargo::rerun-if-changed={}", shader_dir.display());
    let common_path = shader_dir.join(COMMON_HEADER);
    println!("cargo::rerun-if-changed={}", common_path.display());

    let common_src = fs::read_to_string(&common_path)?;
    let mut combined = String::with_capacity(64 * 1024);
    combined.push_str("// Auto-generated combined MSL 3.2 source for owo-qwen3-metal.\n");
    combined.push_str(&common_src);
    combined.push('\n');

    let mut metal_paths = Vec::with_capacity(SHADER_FILES.len());
    for file_name in SHADER_FILES {
        let path = shader_dir.join(file_name);
        println!("cargo::rerun-if-changed={}", path.display());
        let src = fs::read_to_string(&path)?;
        combined.push_str("\n// --- ");
        combined.push_str(file_name);
        combined.push_str(" ---\n");
        for line in src.lines() {
            if line.trim() == "#include \"common.h\"" {
                continue;
            }
            combined.push_str(line);
            combined.push('\n');
        }
        metal_paths.push(path);
    }

    let combined_path = out_dir.join("qwen3_combined.metal");
    fs::write(&combined_path, &combined)?;

    match try_compile_metallib(&shader_dir, &metal_paths, &out_dir, is_debug) {
        Ok(()) => {
            println!("cargo::rustc-cfg=owo_precompiled_metallib");
            Ok(())
        }
        Err(CompileOutcome::MissingMetalToolchain(stderr)) => {
            if require_precompiled {
                Err(io::Error::other(format!(
                    "Metal compiler toolchain missing (Xcode 26+).\nRun: {REMEDIATION_CMD}\n\n{stderr}"
                ))
                .into())
            } else {
                println!(
                    "cargo::warning=missing Metal Toolchain (run: {REMEDIATION_CMD}); \
                     falling back to embedded MSL 3.2 source loaded via MTLDevice::newLibraryWithSource"
                );
                Ok(())
            }
        }
        Err(CompileOutcome::Other(err)) => Err(err),
    }
}

enum CompileOutcome {
    MissingMetalToolchain(String),
    Other(Box<dyn Error>),
}

fn try_compile_metallib(
    shader_dir: &Path,
    metal_paths: &[PathBuf],
    out_dir: &Path,
    is_debug: bool,
) -> Result<(), CompileOutcome> {
    let shader_dir_str = shader_dir
        .to_str()
        .ok_or_else(|| CompileOutcome::Other(io::Error::other("non-UTF-8 shader dir").into()))?;

    let mut air_files = Vec::with_capacity(metal_paths.len());
    for path in metal_paths {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| CompileOutcome::Other(io::Error::other("invalid shader stem").into()))?;
        let air_path = out_dir.join(format!("{stem}.air"));

        let mut cmd = Command::new("xcrun");
        cmd.args([
            "-sdk",
            "macosx",
            "metal",
            "-c",
            "-std=metal3.2",
            "-mmacosx-version-min=15.0",
            "-I",
            shader_dir_str,
        ]);
        if is_debug {
            cmd.args(["-gline-tables-only", "-frecord-sources"]);
        } else {
            cmd.arg("-O2");
        }
        let output = cmd
            .arg(path)
            .arg("-o")
            .arg(&air_path)
            .output()
            .map_err(|e| CompileOutcome::Other(e.into()))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            if stderr.contains(MISSING_TOOLCHAIN_MARKER) {
                return Err(CompileOutcome::MissingMetalToolchain(stderr));
            }
            return Err(CompileOutcome::Other(
                io::Error::other(format!(
                    "xcrun metal compilation failed for {}:\n{stderr}",
                    path.display()
                ))
                .into(),
            ));
        }
        air_files.push(air_path);
    }

    let metallib_path = out_dir.join("qwen3.metallib");
    let link_output = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .args(&air_files)
        .arg("-o")
        .arg(&metallib_path)
        .output()
        .map_err(|e| CompileOutcome::Other(e.into()))?;

    if !link_output.status.success() {
        let stderr = String::from_utf8_lossy(&link_output.stderr).into_owned();
        if stderr.contains(MISSING_TOOLCHAIN_MARKER) {
            return Err(CompileOutcome::MissingMetalToolchain(stderr));
        }
        return Err(CompileOutcome::Other(
            io::Error::other(format!("xcrun metallib linking failed:\n{stderr}")).into(),
        ));
    }

    Ok(())
}
