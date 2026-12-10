//! Links Apple frameworks required by `owo-macos` runtime adapters.

fn main() {
    println!("cargo:rustc-link-lib=framework=AVFoundation");
}
