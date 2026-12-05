# GenVix | Windows PNG preview

GenVix is a Python framework for programmatic 3D animation. This preview describes a local JSON-scene-to-PNG workflow on Windows.

## Windows quickstart

Use Windows x64 with CPython 3.13 and an environment containing GenVix and its declared runtime dependencies. Get `examples/first-box.scene.json` from the matching GenVix source archive; the scene is not included in the wheel. From the extracted source archive root, run:

```powershell
python -I -B -m genvix preview examples/first-box.scene.json --width 160 --height 120 --backend win32
```

The command writes `examples/first-render-output/preview.png`. Use a fresh output directory; GenVix does not overwrite an existing preview. PNG preview does not require FFmpeg or ffprobe.

This quickstart is a visual software check, not engineering or numerical validation. It does not qualify production rendering, GPU operation, video export, other platforms or scenes, or PHY-004 precision-aperture behavior. See NOTICE.md and THIRD_PARTY_NOTICES.md for limitations and third-party terms.