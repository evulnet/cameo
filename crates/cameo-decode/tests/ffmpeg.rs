//! Integration test against the real ffmpeg CLI. Skipped if ffmpeg is missing.

use std::process::Command;

use cameo_core::FrameSource;
use cameo_decode::{DecodeOptions, FfmpegSource};

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success())
}

#[test]
fn decodes_generated_clip() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not found; skipping");
        return;
    }
    let dir = std::env::temp_dir().join(format!("cameo-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let clip = dir.join("testsrc.mp4");
    let ok = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=10:duration=1",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&clip)
        .status()
        .unwrap()
        .success();
    assert!(ok, "failed to generate test clip");

    let mut src = FfmpegSource::open(&clip, DecodeOptions { width: Some(160), ..Default::default() }).unwrap();
    let info = src.info();
    assert_eq!((info.width, info.height), (160, 120));
    assert!((info.fps - 10.0).abs() < 1e-6);

    let mut count = 0;
    while let Some(frame) = src.next_frame().unwrap() {
        assert_eq!(frame.rgba.len(), 160 * 120 * 4);
        count += 1;
    }
    assert_eq!(count, 10);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn letterboxes_to_exact_size() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not found; skipping");
        return;
    }
    let dir = std::env::temp_dir().join(format!("cameo-test-lb-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let clip = dir.join("white.mp4");
    // A 4:3 white clip into a 16:9 frame: expect black bars left and right.
    let ok = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=white:size=320x240:rate=5:duration=1",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&clip)
        .status()
        .unwrap()
        .success();
    assert!(ok);
    let mut src = FfmpegSource::open(&clip, DecodeOptions { size: Some((320, 180)), ..Default::default() }).unwrap();
    assert_eq!((src.info().width, src.info().height), (320, 180));
    let frame = src.next_frame().unwrap().unwrap();
    let px = |x: usize, y: usize| frame.rgba[(y * 320 + x) * 4];
    assert!(px(5, 90) < 20, "left bar should be black");
    assert!(px(160, 90) > 235, "centre should be white");
    let _ = std::fs::remove_dir_all(&dir);
}
