//! One launcher at a time: opening another brings the one that's open to the front
//! instead, and so does the overlay's ⚙ button (or O), which opens one if none is open.
//!
//! The open launcher holds a lock on a file in the settings folder; asking it to come to
//! the front is another file there, which it watches for.

use std::fs::{File, OpenOptions, TryLockError};
use std::path::PathBuf;
use std::time::Duration;

use eframe::egui;

use crate::settings;

const WATCH_EVERY: Duration = Duration::from_millis(250);

fn lock_path() -> PathBuf {
    settings::config_dir().join("launcher.lock")
}

fn request_path() -> PathBuf {
    settings::config_dir().join("launcher.show")
}

fn open_lock() -> Option<File> {
    let _ = std::fs::create_dir_all(settings::config_dir());
    OpenOptions::new().create(true).truncate(false).write(true).open(lock_path()).ok()
}

pub(super) enum Claim {
    /// This is the launcher; it stays so while this is kept.
    Mine(#[allow(dead_code)] File),
    /// Another launcher is open.
    Taken,
    /// Couldn't tell (the settings folder can't be written): open anyway.
    Unknown,
}

pub(super) fn claim() -> Claim {
    let Some(file) = open_lock() else { return Claim::Unknown };
    match file.try_lock() {
        Ok(()) => Claim::Mine(file),
        Err(TryLockError::WouldBlock) => Claim::Taken,
        Err(TryLockError::Error(e)) => {
            log::debug!("couldn't lock {}: {e}", lock_path().display());
            Claim::Unknown
        }
    }
}

/// Whether a launcher is open.
fn open() -> bool {
    open_lock().is_some_and(|f| matches!(f.try_lock(), Err(TryLockError::WouldBlock)))
}

/// Asks the open launcher to come to the front.
pub(super) fn ask_to_come_forward() {
    allow_foreground();
    if let Err(e) = std::fs::write(request_path(), b"") {
        log::warn!("couldn't ask the launcher to come to the front: {e}");
    }
}

/// Brings up the launcher: the open one, else a new one.
pub(crate) fn bring_up() {
    if open() {
        ask_to_come_forward();
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    // On Windows, cameow: no console window.
    let gui = exe.with_file_name("cameow.exe");
    let exe = if cfg!(windows) && gui.is_file() { gui } else { exe };
    let spawned = std::process::Command::new(&exe)
        .arg("launch")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    match spawned {
        Ok(_) => log::info!("opened the launcher"),
        Err(e) => log::warn!("couldn't open the launcher ({}): {e}", exe.display()),
    }
}

/// Watches for requests to come to the front, on a thread of its own. `window` is the
/// launcher's window handle on Windows.
pub(super) fn watch(ctx: egui::Context, window: Option<isize>) {
    let _ = std::fs::remove_file(request_path());
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(WATCH_EVERY);
            if std::fs::remove_file(request_path()).is_ok() {
                come_forward(&ctx, window);
            }
        }
    });
}

fn come_forward(ctx: &egui::Context, window: Option<isize>) {
    #[cfg(windows)]
    if let Some(hwnd) = window {
        // Directly: a minimized window may not be drawing, to see egui's commands.
        // SAFETY: plain calls with the launcher's own window handle, which outlives this
        // thread (it ends with the process).
        unsafe {
            win::ShowWindow(hwnd, if win::IsIconic(hwnd) != 0 { win::SW_RESTORE } else { win::SW_SHOW });
            win::SetForegroundWindow(hwnd);
        }
    }
    #[cfg(not(windows))]
    let _ = window;
    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
    ctx.request_repaint();
}

/// Lets the launcher take the foreground: Windows only lets the program the user is using
/// do that, which is this one (they just pressed the button), not the launcher.
fn allow_foreground() {
    #[cfg(windows)]
    // SAFETY: no pointers; ASFW_ANY lets any process take it once.
    unsafe {
        win::AllowSetForegroundWindow(win::ASFW_ANY);
    }
}

/// The launcher's window handle, for `watch`.
pub(super) fn window_handle(cc: &eframe::CreationContext) -> Option<isize> {
    #[cfg(windows)]
    {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        match cc.window_handle().ok()?.as_raw() {
            RawWindowHandle::Win32(h) => Some(h.hwnd.get()),
            _ => None,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = cc;
        None
    }
}

#[cfg(windows)]
mod win {
    pub const SW_SHOW: i32 = 5;
    pub const SW_RESTORE: i32 = 9;
    pub const ASFW_ANY: u32 = u32::MAX;
    #[link(name = "user32")]
    unsafe extern "system" {
        pub fn ShowWindow(window: isize, command: i32) -> i32;
        pub fn IsIconic(window: isize) -> i32;
        pub fn SetForegroundWindow(window: isize) -> i32;
        pub fn AllowSetForegroundWindow(process: u32) -> i32;
    }
}
