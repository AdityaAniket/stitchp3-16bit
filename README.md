# StitchP3

A quality-first Android panorama stitching engine and app built around a **16-bit Display P3 lossless PNG** pipeline with support for up to **1000 megapixels** (1 gigapixel). Image quality takes priority over processing speed.

## Core Pipeline & Features
- **Fixed Output Format:** 16-bit per channel (`RGB` / `RGBA` where applicable) **Display P3** lossless PNG with embedded ICC/color-space metadata.
- **High-Resolution Capacity:** Up to **1000 MP** maximum output via out-of-core / tiled memory-mapped processing.
- **Seam Detection:** Optimal anti-ghosting seam finding across overlapping frames.
- **Blending:** Multi-band blending with adjustable **blending strength**.
- **Projection:** Automatic selection between **Equirectangular**, **Cylindrical**, and **Planar** based on field of view, aspect ratio, and distortion, with manual override options.
- **Automatic Corrections:** Auto-straighten, auto-crop, auto-exposure & color balance (with strength control), and auto-lens calibration.
- **Cloud Build:** Compiled via GitHub Actions (`NDK` + `CMake` + `Gradle`) into installable APKs.
