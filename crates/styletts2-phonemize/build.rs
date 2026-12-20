fn main() {
    // The statically linked eSpeak NG on Windows calls the registry API in
    // espeak_ng_InitializePath; espeak-rs-sys does not emit this link directive.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-lib=advapi32");
    }
}
