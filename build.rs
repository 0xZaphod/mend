fn main() {
    // ONNX Runtime is linked statically, but its WebGPU provider (Dawn) is a shared
    // library shipped next to the executable (or in ../lib inside an AppImage).
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("linux") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN:$ORIGIN/../lib:$ORIGIN/../lib/mend");
    } else if target.contains("apple") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Frameworks");
    }
}
