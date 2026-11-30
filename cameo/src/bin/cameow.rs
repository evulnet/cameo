//! Cameo without a console window, for the Start menu and right-click menu entries on
//! Windows. It logs to cameo.log in the settings folder and shows errors in a dialog.
#![cfg_attr(windows, windows_subsystem = "windows")]

fn main() -> std::process::ExitCode {
    cameo::main(std::env::args_os().skip(1).collect(), true)
}
