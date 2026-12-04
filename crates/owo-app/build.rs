//! Embeds `/usr/lib/swift` in `LC_RPATH` for `owo-speak` and `owo-ui` binaries
//! so the static Swift shims linked via `owo-asr` resolve Apple's system Swift runtime
//! (`libswift_Concurrency.dylib`) cleanly on macOS 15 Sequoia and macOS 26 Tahoe.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
}
