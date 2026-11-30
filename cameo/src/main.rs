fn main() -> std::process::ExitCode {
    // Set by cameow, which runs this without a console.
    let gui = std::env::var_os("CAMEO_GUI").is_some_and(|v| v == "1");
    cameo::main(std::env::args_os().skip(1).collect(), gui)
}
