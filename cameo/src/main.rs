fn main() -> std::process::ExitCode {
    cameo::main(std::env::args_os().skip(1).collect(), false)
}
