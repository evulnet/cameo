//! `cameo install`: right-click menu entries and a Start menu shortcut, on Windows, for the
//! current user only (no administrator rights needed). `cameo uninstall` removes them.
//!
//! On Windows 11 the right-click entries are under "Show more options" (Shift+F10, or
//! Shift+right-click): only packaged apps can add to the short menu.

#[cfg(windows)]
pub use imp::{install, is_installed, uninstall};

/// Whether cameo runs from an MSIX package (the Microsoft Store's): its manifest adds the
/// right-click entries and Start menu tile, and its folder can't be written to.
#[cfg(windows)]
pub fn packaged() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentPackageFullName(length: *mut u32, name: *mut u16) -> i32;
    }
    const APPMODEL_ERROR_NO_PACKAGE: i32 = 15700;
    let mut length = 0u32;
    // SAFETY: asks only for the length (no buffer); ERROR_INSUFFICIENT_BUFFER if packaged.
    unsafe { GetCurrentPackageFullName(&mut length, std::ptr::null_mut()) != APPMODEL_ERROR_NO_PACKAGE }
}

#[cfg(not(windows))]
pub fn packaged() -> bool {
    false
}

#[cfg(not(windows))]
pub fn install() -> anyhow::Result<()> {
    anyhow::bail!("`cameo install` adds Windows right-click menu entries; there's nothing to install here")
}

#[cfg(not(windows))]
pub fn uninstall() -> anyhow::Result<()> {
    anyhow::bail!("`cameo uninstall` is for Windows")
}

#[cfg(not(windows))]
pub fn is_installed() -> bool {
    false
}

#[cfg(windows)]
mod imp {
    use std::path::{Path, PathBuf};

    use anyhow::Context;
    use winreg::RegKey;
    use winreg::enums::HKEY_CURRENT_USER;

    use crate::playlist::VIDEO_EXTENSIONS;

    const VERB: &str = "Cameo";
    const CLASSES: &str = r"Software\Classes";

    /// The keys (under HKCU\Software\Classes) that get a "Cameo" verb, and its label and argument.
    fn targets() -> Vec<(String, &'static str, &'static str)> {
        let mut t: Vec<_> = VIDEO_EXTENSIONS
            .iter()
            .chain(&["m3u", "m3u8"])
            .map(|e| (format!(r"SystemFileAssociations\.{e}"), "Play with Cameo", "%1"))
            .collect();
        t.push(("Directory".into(), "Play folder with Cameo", "%1"));
        t.push((r"Directory\Background".into(), "Play this folder with Cameo", "%V"));
        t
    }

    /// cameow.exe next to this executable (so no console window opens), else this one.
    fn launcher_exe() -> anyhow::Result<PathBuf> {
        let exe = std::env::current_exe().context("finding cameo's executable")?;
        let exe = std::fs::canonicalize(&exe).map(strip_verbatim).unwrap_or(exe);
        let quiet = exe.with_file_name("cameow.exe");
        Ok(if quiet.exists() { quiet } else { exe })
    }

    /// `canonicalize` gives \\?\C:\..., which some programs (and shortcuts) don't like.
    fn strip_verbatim(p: PathBuf) -> PathBuf {
        match p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
            Some(rest) if !rest.starts_with("UNC") => PathBuf::from(rest),
            _ => p,
        }
    }

    fn shortcut() -> PathBuf {
        let appdata = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_default();
        appdata.join(r"Microsoft\Windows\Start Menu\Programs\Cameo.lnk")
    }

    pub fn install() -> anyhow::Result<()> {
        if super::packaged() {
            anyhow::bail!("Cameo from the Microsoft Store has these already: they come with its package");
        }
        let exe = launcher_exe()?;
        let classes = RegKey::predef(HKEY_CURRENT_USER).create_subkey(CLASSES)?.0;
        for (key, label, arg) in targets() {
            let (verb, _) = classes.create_subkey(format!(r"{key}\shell\{VERB}"))?;
            verb.set_value("", &label)?;
            verb.set_value("Icon", &format!("\"{}\",0", exe.display()))?;
            let (command, _) = verb.create_subkey("command")?;
            command.set_value("", &format!("\"{}\" play --enqueue \"{arg}\"", exe.display()))?;
        }
        log::info!("added \"Play with Cameo\" to the right-click menu of videos and folders");
        make_shortcut(&exe)?;
        log::info!("added Cameo to the Start menu");
        refresh_explorer();
        log::info!("(on Windows 11 it's under \"Show more options\")");
        Ok(())
    }

    pub fn uninstall() -> anyhow::Result<()> {
        let classes = RegKey::predef(HKEY_CURRENT_USER).open_subkey(CLASSES)?;
        for (key, _, _) in targets() {
            match classes.delete_subkey_all(format!(r"{key}\shell\{VERB}")) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("removing the menu entry for {key}")),
            }
        }
        match std::fs::remove_file(shortcut()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).context("removing the Start menu shortcut"),
        }
        refresh_explorer();
        log::info!("removed Cameo's menu entries and shortcut");
        Ok(())
    }

    pub fn is_installed() -> bool {
        RegKey::predef(HKEY_CURRENT_USER).open_subkey(format!(r"{CLASSES}\Directory\shell\{VERB}")).is_ok()
    }

    /// A .lnk needs COM's IShellLink; PowerShell's WScript.Shell is the short way to it.
    fn make_shortcut(exe: &Path) -> anyhow::Result<()> {
        let quote = |p: &Path| format!("'{}'", p.display().to_string().replace('\'', "''"));
        let dir = exe.parent().unwrap_or(Path::new("."));
        let script = format!(
            "$s = (New-Object -ComObject WScript.Shell).CreateShortcut({}); $s.TargetPath = {}; \
             $s.WorkingDirectory = {}; $s.Description = 'Play video with the background removed'; $s.Save()",
            quote(&shortcut()),
            quote(exe),
            quote(dir),
        );
        if let Some(parent) = shortcut().parent() {
            std::fs::create_dir_all(parent)?;
        }
        let status = cameo_core::no_console(&mut std::process::Command::new("powershell"))
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .stdout(std::process::Stdio::null())
            .status()
            .context("running PowerShell to make the Start menu shortcut")?;
        anyhow::ensure!(status.success(), "PowerShell couldn't make the Start menu shortcut");
        Ok(())
    }

    /// Tells Explorer the menus changed.
    fn refresh_explorer() {
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn SHChangeNotify(event: i32, flags: u32, item1: *const u8, item2: *const u8);
        }
        const SHCNE_ASSOCCHANGED: i32 = 0x0800_0000;
        // SAFETY: this event takes no items.
        unsafe { SHChangeNotify(SHCNE_ASSOCCHANGED, 0, std::ptr::null(), std::ptr::null()) };
    }
}
