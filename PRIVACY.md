# Privacy policy

This covers Cameo, including Cameo Player from the Microsoft Store. Last updated
2 December 2026.

**Cameo collects no personal data.** It has no accounts, no analytics, no telemetry and no
ads, and it sends nothing about you, your PC or your videos to anyone.

## Your videos

Cameo plays and processes videos only on your PC. The videos you open, your playlists,
your settings and the mattes it makes (cached so videos play straight away next time) stay
on your PC, in Cameo's own folders. Cameo doesn't upload them anywhere.

## When Cameo connects to the internet

Only to download software you ask for, or to check for a new version:

- **MatAnyone 2** (optional). Setting it up downloads the uv installer, Python and MatAnyone
  2's code from GitHub, PyTorch and the libraries it needs from the Python Package Index
  (pypi.org, pypi.nvidia.com) and download.pytorch.org, and MatAnyone 2's weights from
  Hugging Face (huggingface.co).
- **New versions** (not in Cameo Player). When the launcher opens, it asks GitHub which release
  of Cameo is the newest. You can turn this off in About.
- **Videos from websites** (not in Cameo Player). If you paste a link, Cameo downloads that
  video with yt-dlp, which it first downloads from GitHub with Deno.
- **NVIDIA libraries** (optional, Windows). "Get NVIDIA libraries" in the launcher (or
  `scripts/fetch-gpu-runtime.ps1`) downloads them from pypi.org and pypi.nvidia.com.

These are ordinary downloads. Those sites see what any download sends them, such as your IP
address, and their own privacy policies apply. Cameo sends them nothing else.

## Contact

Questions about this policy: open an issue at https://github.com/evulnet/cameo/issues.
