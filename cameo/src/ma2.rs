//! Finding, and setting up, MatAnyone 2's Python environment: a `matanyone2-env` folder
//! with its own Python, PyTorch, MatAnyone 2's source and its weights, made by
//! `cameo setup-matanyone2` (scripts/setup-matanyone2.*). It goes in the per-user data
//! directory; one next to cameo (or in the current directory) is used first.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Context;

use crate::settings;

const SCRIPT_PS1: &str = include_str!("../../scripts/setup-matanyone2.ps1");
const SCRIPT_SH: &str = include_str!("../../scripts/setup-matanyone2.sh");

/// Written by the setup script when it has finished, so a half-made one isn't used.
const READY: &str = "ready";

/// What the worker runs with.
#[derive(Debug, Clone, PartialEq)]
pub struct Env {
    pub python: PathBuf,
    pub source: Option<PathBuf>,
    /// The environment's own model cache, if it has one (`HF_HOME`).
    pub hf_home: Option<PathBuf>,
}

/// Where `setup` puts it.
pub fn default_dir() -> PathBuf {
    settings::data_dir().join("matanyone2-env")
}

/// A finished environment: next to cameo or here, else in the data directory.
pub fn find_dir() -> Option<PathBuf> {
    let near = settings::find_resource(Path::new("matanyone2-env"));
    [near, default_dir()].into_iter().find(|d| d.join(READY).is_file() && venv_python(d).is_some())
}

/// The environment Cameo set up itself (not one given with --ma2-python), to remove.
pub fn own_dir() -> Option<PathBuf> {
    find_dir().or_else(|| Some(default_dir()).filter(|d| d.is_dir()))
}

/// Removes an environment `own_dir` found: unmarked as ready first, so one only part
/// removed (a file in use, say) isn't used, and setting up again mends it.
pub fn remove(dir: &Path) -> std::io::Result<()> {
    let _ = std::fs::remove_file(dir.join(READY));
    std::fs::remove_dir_all(dir)
}

fn venv_python(dir: &Path) -> Option<PathBuf> {
    let venv = dir.join("venv");
    [venv.join("Scripts").join("python.exe"), venv.join("bin").join("python")].into_iter().find(|p| p.exists())
}

/// The environment to use: the paths given (from the command line or the settings), and
/// for what's not given, the set-up one. `None` if there's no Python to use.
pub fn locate(python: Option<&Path>, source: Option<&Path>) -> Option<Env> {
    let dir = find_dir();
    let python = python.map(Path::to_path_buf).or_else(|| dir.as_deref().and_then(venv_python))?;
    let source = source
        .map(Path::to_path_buf)
        .or_else(|| dir.as_ref().map(|d| d.join("MatAnyone2")))
        .filter(|d| d.join("matanyone2").is_dir());
    let hf_home = dir.map(|d| d.join("huggingface")).filter(|d| d.is_dir());
    Some(Env { python, source, hf_home })
}

/// What an environment's PyTorch can run MatAnyone 2 faster with (see the worker's
/// `speed_up`), as far as can be told from its files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Speedups {
    /// PyTorch built for NVIDIA GPUs.
    pub cuda: bool,
    pub triton: bool,
    pub tensorrt: bool,
}

impl Speedups {
    pub fn of(python: &Path) -> Self {
        // python is venv/Scripts/python.exe or venv/bin/python.
        let Some(venv) = python.parent().and_then(Path::parent) else { return Self::default() };
        let mut dirs = vec![venv.join("Lib").join("site-packages")];
        if let Ok(lib) = std::fs::read_dir(venv.join("lib")) {
            dirs.extend(lib.flatten().map(|e| e.path().join("site-packages")));
        }
        let mut found = Self::default();
        for dir in dirs.iter().filter(|d| d.is_dir()) {
            found.triton |= dir.join("triton").is_dir();
            found.tensorrt |= dir.join("torch_tensorrt").is_dir();
            // Windows builds come from PyTorch's CUDA index ("+cu128"); Linux ones from
            // PyPI, with NVIDIA's libraries as packages of their own.
            found.cuda |= dir.join("nvidia").is_dir()
                || std::fs::read_dir(dir).into_iter().flatten().flatten().any(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    name.starts_with("torch-") && name.contains("+cu")
                });
        }
        found
    }

    /// What the worker will use, as it decides (CAMEO_MA2_TENSORRT and CAMEO_MA2_COMPILE
    /// turn them off).
    pub fn describe(&self) -> &'static str {
        let off = |var: &str| std::env::var(var).is_ok_and(|v| v == "0");
        if cfg!(target_os = "macos") {
            "on the GPU (Metal)"
        } else if !self.cuda {
            "on the CPU (slow)"
        } else if self.tensorrt && !off("CAMEO_MA2_TENSORRT") {
            "fastest (TensorRT)"
        } else if self.triton && !off("CAMEO_MA2_COMPILE") {
            "fast (compiled)"
        } else {
            "on the GPU"
        }
    }
}

/// The command that sets it up in `dest` (or the default place), writing the setup
/// script out first.
pub fn setup_command(dest: Option<&Path>) -> anyhow::Result<Command> {
    let dest = dest.map_or_else(default_dir, Path::to_path_buf);
    let dir = settings::data_dir();
    std::fs::create_dir_all(&dir).with_context(|| format!("making {}", dir.display()))?;
    let (name, text) =
        if cfg!(windows) { ("setup-matanyone2.ps1", SCRIPT_PS1) } else { ("setup-matanyone2.sh", SCRIPT_SH) };
    let script = dir.join(name);
    std::fs::write(&script, text).with_context(|| format!("writing {}", script.display()))?;
    let mut command = if cfg!(windows) {
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]).arg(&script).arg("-Dest");
        c
    } else {
        let mut c = Command::new("bash");
        c.arg(&script);
        c
    };
    command.arg(dest);
    Ok(command)
}

/// `cameo setup-matanyone2`: sets it up, showing the script's progress; with `tensorrt`,
/// TensorRT too.
pub fn setup(dest: Option<&Path>, tensorrt: bool) -> anyhow::Result<()> {
    let mut command = setup_command(dest)?;
    if tensorrt {
        command.env("CAMEO_SETUP_TENSORRT", "1");
    }
    let status = command.status().context("running the setup script")?;
    anyhow::ensure!(status.success(), "setting up MatAnyone 2 failed ({status})");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_given_paths_and_skips_unfinished_environments() {
        let dir = std::env::temp_dir().join(format!("cameo-ma2-test-{}", std::process::id()));
        let python = dir.join("venv/bin/python");
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(&python, "").unwrap();
        std::fs::create_dir_all(dir.join("src/matanyone2")).unwrap();
        let env = locate(Some(&python), Some(&dir.join("src"))).unwrap();
        assert_eq!(env.python, python);
        assert_eq!(env.source, Some(dir.join("src")));
        // A source folder without the package isn't one.
        assert_eq!(locate(Some(&python), Some(&dir)).unwrap().source, None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
