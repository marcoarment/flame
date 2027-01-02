use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/apple.m");
    let has_apple_feature = env::var_os("CARGO_FEATURE_APPLE").is_some();
    let is_apple_target = env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple");
    if !has_apple_feature || !is_apple_target {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("apple.o");
    let lib = out_dir.join("libvelvet_apple.a");

    let target = env::var("TARGET").unwrap_or_default();
    let (sdk, min_flag) = if target.ends_with("apple-ios-sim") || target == "x86_64-apple-ios" {
        let min = env::var("IPHONEOS_DEPLOYMENT_TARGET").unwrap_or_else(|_| "15.0".into());
        ("iphonesimulator", format!("-mios-simulator-version-min={min}"))
    } else if target.ends_with("apple-ios") {
        let min = env::var("IPHONEOS_DEPLOYMENT_TARGET").unwrap_or_else(|_| "15.0".into());
        ("iphoneos", format!("-miphoneos-version-min={min}"))
    } else {
        let min = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "12.0".into());
        ("macosx", format!("-mmacosx-version-min={min}"))
    };
    let sdk_path = Command::new("xcrun")
        .args(["--sdk", sdk, "--show-sdk-path"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());

    let mut cc = Command::new("clang");
    cc.args([
        "-c",
        "-O3",
        "-fobjc-arc",
        "-DACCELERATE_NEW_LAPACK",
        "-x",
        "objective-c",
        "src/apple.m",
        "-o",
    ])
    .arg(&obj);
    cc.arg(&min_flag);
    if let Some(ref p) = sdk_path {
        if !p.is_empty() {
            cc.args(["-isysroot", p]);
        }
    }
    if target.contains("aarch64") {
        cc.args(["-arch", "arm64"]);
    } else if target.contains("x86_64") {
        cc.args(["-arch", "x86_64"]);
    }
    let status = cc.status().expect("failed to invoke clang for src/apple.m");
    assert!(status.success(), "clang failed compiling src/apple.m");

    let status = Command::new("ar")
        .args(["crus"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke ar for libvelvet_apple.a");
    assert!(status.success(), "ar failed creating libvelvet_apple.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=velvet_apple");
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=objc");
}
