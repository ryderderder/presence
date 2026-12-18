fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=macos/camera_bridge.m");
        println!("cargo:rerun-if-changed=macos/media_bridge.m");
        println!("cargo:rerun-if-changed=macos/recorder_bridge.m");
        println!("cargo:rerun-if-changed=macos/menubar_bridge.m");
        println!("cargo:rerun-if-changed=macos/coreml_bridge.m");
        cc::Build::new()
            .file("macos/camera_bridge.m")
            .file("macos/media_bridge.m")
            .file("macos/recorder_bridge.m")
            .file("macos/menubar_bridge.m")
            .file("macos/coreml_bridge.m")
            .flag("-fobjc-arc")
            .flag("-Wno-deprecated-declarations")
            .compile("presence_camera_bridge");

        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Vision");
        println!("cargo:rustc-link-lib=framework=UniformTypeIdentifiers");
    }
}
