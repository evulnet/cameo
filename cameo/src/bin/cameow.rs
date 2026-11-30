//! cameow: Cameo without a console window, for the Start menu and the right-click menu
//! entries on Windows. It runs cameo(.exe) from the same folder with no console, and
//! cameo then logs to cameo.log in the settings folder and shows errors in a dialog. A
//! stub rather than a second copy of Cameo, which would double the download.
#![cfg_attr(windows, windows_subsystem = "windows")]

use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let exe = std::env::current_exe().ok().map(|p| p.with_file_name(if cfg!(windows) { "cameo.exe" } else { "cameo" }));
    let Some(exe) = exe.filter(|p| p.is_file()) else {
        error("cameo.exe should be in the same folder as cameow.exe, but isn't.");
        return ExitCode::FAILURE;
    };
    let mut command = Command::new(&exe);
    command.args(std::env::args_os().skip(1)).env("CAMEO_GUI", "1");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    match command.status() {
        Ok(s) => ExitCode::from(s.code().unwrap_or(1).clamp(0, 255) as u8),
        Err(e) => {
            error(&format!("couldn't start {}: {e}", exe.display()));
            ExitCode::FAILURE
        }
    }
}

#[cfg(windows)]
fn error(message: &str) {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(window: isize, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    const MB_ICONERROR: u32 = 0x10;
    // SAFETY: both strings are NUL-terminated and outlive the call.
    unsafe { MessageBoxW(0, wide(message).as_ptr(), wide("Cameo").as_ptr(), MB_ICONERROR) };
}

#[cfg(not(windows))]
fn error(message: &str) {
    eprintln!("{message}");
}
