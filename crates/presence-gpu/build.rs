fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=macos/metal_studio.m");
        println!("cargo:rerun-if-changed=macos/neural_sr.h");
        println!("cargo:rerun-if-changed=macos/neural_sr.mm");
        println!("cargo:rerun-if-changed=macos/vt_interpolator.m");
        println!("cargo:rerun-if-changed=shaders/studio.metal");
        println!("cargo:rerun-if-changed=shaders/studio_effects.metal");
        cc::Build::new()
            .file("macos/metal_studio.m")
            .file("macos/vt_interpolator.m")
            .flag("-fobjc-arc")
            .flag("-O3")
            .compile("presence_metal_studio");

        cc::Build::new()
            .cpp(true)
            .file("macos/neural_sr.mm")
            .flag("-fobjc-arc")
            .flag("-std=c++17")
            .flag("-O3")
            .compile("presence_neural_sr");

        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalFX");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShadersGraph");
        println!("cargo:rustc-link-lib=framework=VideoToolbox");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
    }
}
