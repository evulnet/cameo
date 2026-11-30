//! Gives the Windows executables Cameo's icon (shown in Explorer, the taskbar and the
//! right-click menu entries).

fn main() {
    println!("cargo:rerun-if-changed=../assets/cameo.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("../assets/cameo.ico");
        if let Err(e) = res.compile() {
            // Without the Windows SDK's resource compiler, build without the icon.
            println!("cargo:warning=couldn't embed the icon: {e}");
        }
    }
}
