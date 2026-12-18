fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=macos/metal_studio.m");
        println!("cargo:rerun-if-changed=shaders/studio.metal");
        cc::Build::new()
            .file("macos/metal_studio.m")
            .flag("-fobjc-arc")
            .flag("-O3")
            .compile("presence_metal_studio");

        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Metal");
    }
}
