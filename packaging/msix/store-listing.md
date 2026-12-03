# Cameo Player: Microsoft Store listing

What's entered in Partner Center for the Store version, kept here so it can be reused
and kept up to date. The package is made by `scripts/package-msix.ps1` (see the README's
"Microsoft Store build").

## Identity

| | |
|---|---|
| Name | Cameo Player |
| Package/Identity/Name | `Palmatum.CameoPlayer` |
| Package/Identity/Publisher | `CN=A5B09595-F75D-429E-82CD-5B6F79A0FA7D` |
| Publisher display name | Palmatum |
| Package family name | `Palmatum.CameoPlayer_46z6zwtxhept2` |
| Privacy policy | https://github.com/evulnet/cameo/blob/main/PRIVACY.md |

Partner Center requires the privacy policy URL because of the capabilities the package declares
(runFullTrust): under Properties, "uses personal information" has to stay **Yes**, with the URL,
or the section stays incomplete. Answering No doesn't stick.

## Short description

People from any video, cut out and playing on your desktop.

## Description

Cameo Player turns any video of a person into a cut-out that plays on top of your desktop: a
presenter beside your slides, a dancer on your taskbar, a guest in the corner of your screen.
It removes the background as it plays, on your PC. Nothing is uploaded.

Open a video, or right-click one and choose Play with Cameo, and the person steps onto your
screen with a soft shadow. Click through the empty parts to keep working. Move, resize and
fade them, queue up a playlist, or save the result as a transparent video.

Matting runs on your graphics card: any DirectX 12 GPU works, and NVIDIA cards run faster.
For the cleanest edges there's an optional MatAnyone 2 mode for NVIDIA GPUs (a separate
download of about 6 GB; MatAnyone 2 is licensed for non-commercial use only).

Cameo Player is free and open source (GPL-3.0): github.com/evulnet/cameo

## Features

- Plays videos of people over your desktop with the background removed
- Matting on your own GPU: nothing is uploaded
- Right-click a video to play it with Cameo
- Playlists, sound and volume
- Move, resize, fade and click through the overlay
- Save as transparent video (WebM or ProRes)
- Optional MatAnyone 2 mode for the cleanest edges on NVIDIA GPUs
- Free and open source

## System requirements

Minimum is for RVM (the default matting), recommended for MatAnyone 2. The memory figures
are estimates, not measurements.

| | Minimum | Recommended |
|---|---|---|
| Memory | 4 GB | 16 GB |
| DirectX | DirectX 12 API, Hardware Feature Level 11 | DirectX 12 API, Hardware Feature Level 12 |
| Video memory | 2 GB | 6 GB |
| Processor | 64-bit (x64) quad-core processor, such as Intel Core i5 or AMD Ryzen 5 | 64-bit (x64) processor with 6 or more cores |
| Graphics | Any DirectX 12 graphics card (NVIDIA, AMD or Intel) | NVIDIA GeForce RTX 3060 or newer with 6 GB or more, for MatAnyone 2 and the fastest matting (CUDA/TensorRT) |

## Images

In `packaging/msix/store/`, ready to upload:

| File | Where |
|---|---|
| `screenshot-1.png` | Screenshots, Desktop (required, PNG, 1366×768 or larger): a PNG of `assets/screenshot.jpg` |
| `store-logo-300.png`, `store-logo-1080.png` | Store logos, 1:1 box art (optional); made by `scripts/make_icon.py` |

More screenshots worth adding: the launcher with a playlist, and the same frame before and
after. Use videos you have the rights to.

## Submission notes (for certification)

Cameo Player is a desktop app that draws a transparent overlay window, runs ONNX Runtime
GPU inference and runs a bundled ffmpeg to decode video, so it needs runFullTrust.
MatAnyone 2 is optional and downloaded only on request.
