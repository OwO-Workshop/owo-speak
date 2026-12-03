//! Build script compiling optional Apple Silicon Swift static shims for
//! `coreml-ane` and `apple-speech-macos26` features (`aarch64-apple-darwin` only).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let coreml_enabled = env::var_os("CARGO_FEATURE_COREML_ANE").is_some();
    let apple_speech_enabled = env::var_os("CARGO_FEATURE_APPLE_SPEECH_MACOS26").is_some();

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=swift/coreml_ane_shim.swift");
    println!("cargo:rerun-if-changed=swift/apple_speech_shim.swift");

    if !coreml_enabled && !apple_speech_enabled {
        return;
    }

    let out_dir = match env::var_os("OUT_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => {
            println!("cargo:warning=OUT_DIR not set while compiling Swift shims");
            std::process::exit(1);
        }
    };

    let sdk_path = run_xcrun(&["--show-sdk-path"]);
    let sdk_version = run_xcrun(&["--show-sdk-version"]);
    let sdk_major = parse_sdk_major(&sdk_version);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/usr/lib/swift");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");

    if let Some(swift_lib_dir) = locate_swift_toolchain_lib_dir() {
        println!("cargo:rustc-link-search=native={}", swift_lib_dir.display());
    }

    if coreml_enabled {
        compile_swift_static_lib(
            Path::new("swift/coreml_ane_shim.swift"),
            &out_dir.join("libowo_coreml_ane_shim.a"),
            &sdk_path,
            &[],
        );
        println!("cargo:rustc-link-lib=static=owo_coreml_ane_shim");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }

    if apple_speech_enabled {
        let mut extra_flags: Vec<&str> = Vec::new();
        if sdk_major >= 26 {
            extra_flags.push("-DOWO_MACOS26_SPEECH_SDK");
        }
        compile_swift_static_lib(
            Path::new("swift/apple_speech_shim.swift"),
            &out_dir.join("libowo_apple_speech_shim.a"),
            &sdk_path,
            &extra_flags,
        );
        println!("cargo:rustc-link-lib=static=owo_apple_speech_shim");
        println!("cargo:rustc-link-lib=framework=Speech");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}

fn compile_swift_static_lib(
    source_path: &Path,
    output_archive: &Path,
    sdk_path: &str,
    extra_flags: &[&str],
) {
    let mut cmd = Command::new("xcrun");
    cmd.args([
        "swiftc",
        "-emit-library",
        "-static",
        "-parse-as-library",
        "-target",
        "arm64-apple-macos15.0",
        "-O",
        "-whole-module-optimization",
        "-sdk",
        sdk_path,
    ]);
    for flag in extra_flags {
        cmd.arg(flag);
    }
    cmd.arg("-o").arg(output_archive).arg(source_path);

    let output = match cmd.output() {
        Ok(out) => out,
        Err(err) => {
            eprintln!("failed to invoke xcrun swiftc: {err}");
            std::process::exit(1);
        }
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        eprintln!(
            "swiftc failed compiling {} (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            source_path.display(),
            output.status.code()
        );
        std::process::exit(1);
    }
}

fn run_xcrun(args: &[&str]) -> String {
    let output = match Command::new("xcrun").args(args).output() {
        Ok(out) if out.status.success() => out,
        Ok(out) => {
            eprintln!(
                "xcrun {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            std::process::exit(1);
        }
        Err(err) => {
            eprintln!("failed to run xcrun {:?}: {err}", args);
            std::process::exit(1);
        }
    };
    String::from_utf8_lossy(&output.stdout).trim().to_owned()
}

fn parse_sdk_major(version: &str) -> u32 {
    version
        .split('.')
        .next()
        .and_then(|part| part.parse::<u32>().ok())
        .unwrap_or(0)
}

fn locate_swift_toolchain_lib_dir() -> Option<PathBuf> {
    let output = Command::new("xcrun")
        .args(["--find", "swiftc"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let swiftc_path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    let candidate = swiftc_path
        .parent()?
        .parent()?
        .join("lib")
        .join("swift")
        .join("macosx");
    if candidate.is_dir() {
        Some(candidate)
    } else {
        None
    }
}
