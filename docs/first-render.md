# First PNG: a box

Use Windows x64 with CPython 3.13 and an environment containing GenVix and its declared runtime dependencies. Get `examples/first-box.scene.json` from the matching source archive; it is not included in the wheel. Run this command from the extracted archive root:

```powershell
python -I -B -m genvix preview examples/first-box.scene.json --width 160 --height 120 --backend win32
```

The output is `examples/first-render-output/preview.png`. Use a fresh output directory; GenVix does not overwrite an existing preview. PNG preview does not require FFmpeg or ffprobe.

This one-scene preview does not qualify production rendering, GPU operation, video export, other platforms or scenes, numerical accuracy, or PHY-004 precision-aperture behavior. The preview command itself does not provide a whole-process-tree timeout.