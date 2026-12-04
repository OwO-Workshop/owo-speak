//! Build script compiling the minimal audited macOS `libxpc` C bridge (`c/xpc_bridge.c`)
//! for `aarch64-apple-darwin` (zero network libraries, zero external build crates).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=c/xpc_bridge.c");

    let out_dir = match env::var_os("OUT_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => {
            eprintln!("OUT_DIR is unset while building owo-core-xpc C bridge");
            std::process::exit(1);
        }
    };

    let sdk_path = run_checked("xcrun", &["--show-sdk-path"]);
    let obj_path = out_dir.join("xpc_bridge.o");
    let lib_path = out_dir.join("libowo_xpc_bridge.a");

    compile_object(Path::new("c/xpc_bridge.c"), &obj_path, sdk_path.trim());
    archive_static_lib(&obj_path, &lib_path);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=owo_xpc_bridge");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
}

fn compile_object(src: &Path, obj: &Path, sdk_path: &str) {
    let mut cmd = Command::new("xcrun");
    cmd.args([
        "clang",
        "-std=c11",
        "-fblocks",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-target",
        "arm64-apple-macos15.0",
        "-isysroot",
        sdk_path,
        "-c",
    ]);
    cmd.arg(src).arg("-o").arg(obj);

    let output = match cmd.output() {
        Ok(out) => out,
        Err(err) => {
            eprintln!("failed to invoke xcrun clang: {err}");
            std::process::exit(1);
        }
    };
    if !output.status.success() {
        eprintln!(
            "clang failed compiling {}:\nstdout:\n{}\nstderr:\n{}",
            src.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        std::process::exit(1);
    }
}

fn archive_static_lib(obj: &Path, lib: &Path) {
    let output = match Command::new("xcrun")
        .arg("ar")
        .arg("rcs")
        .arg(lib)
        .arg(obj)
        .output()
    {
        Ok(out) => out,
        Err(err) => {
            eprintln!("failed to invoke xcrun ar: {err}");
            std::process::exit(1);
        }
    };
    if !output.status.success() {
        eprintln!(
            "ar failed creating {}:\n{}",
            lib.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        std::process::exit(1);
    }
}

fn run_checked(bin: &str, args: &[&str]) -> String {
    let output = match Command::new(bin).args(args).output() {
        Ok(out) if out.status.success() => out,
        Ok(out) => {
            eprintln!(
                "{bin} {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            std::process::exit(1);
        }
        Err(err) => {
            eprintln!("failed to invoke {bin} {:?}: {err}", args);
            std::process::exit(1);
        }
    };
    String::from_utf8_lossy(&output.stdout).into_owned()
}
