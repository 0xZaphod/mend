fn main() {
    // ONNX Runtime is linked statically, but its WebGPU provider (Dawn) is a shared
    // library shipped next to the executable (or in ../lib inside an AppImage).
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("linux") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN:$ORIGIN/../lib:$ORIGIN/../lib/mend");
    } else if target.contains("apple") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Frameworks");
        // ONNX Runtime's CoreML code uses `@available`, which needs clang's runtime
        // (`___isPlatformVersionAtLeast`); rustc doesn't link it by default.
        if let Some(rt) = clang_rt_osx() {
            println!("cargo:rustc-link-arg={}", rt.display());
        }
    }
}

fn clang_rt_osx() -> Option<std::path::PathBuf> {
    let out = std::process::Command::new("clang").arg("--print-resource-dir").output().ok()?;
    let dir = std::path::PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    let lib = dir.join("lib/darwin/libclang_rt.osx.a");
    lib.exists().then_some(lib)
}
