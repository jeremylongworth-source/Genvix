# GenVix

![GenVix: programmatic 3D animation for technical visualization.](assets/branding/genvix/promotion/genvix-readme-1280x320.svg)

**Define a 3D scene in JSON. Render a PNG from the command line.**

GenVix is an open-source Python framework for programmatic 3D animation and technical visualization. The current GitHub prerelease gives developers a small, concrete starting point: render the included box scene to a PNG on Windows.

[**Download the Windows preview**](https://github.com/jeremylongworth-source/Genvix/releases/tag/v0.1.0a24) · [Read the first-render guide](docs/first-render.md) · [Visit GenVix.ai](https://genvix.ai/)

**Preview:** 0.1.0a24 · Windows x64 · tested with CPython 3.13.17 · [MIT license](LICENSE)

## GenVix showcase

[Watch the GenVix showcase on YouTube](https://www.youtube.com/watch?v=1ENCDJKuFjk&list=PLLoNccS8p6-w), starting with *Precision in Motion*. The series shows development work. For what you can run with the public Windows prerelease, use the quickstart below.

## What you can try

- Read the [example scene](examples/first-box.scene.json) to see how a scene is described in JSON.
- Run the CLI to render the example using the Win32 backend.
- Inspect the resulting **160 × 120 RGB PNG**. This preview does not require FFmpeg or ffprobe.

## Quickstart: render your first PNG

1. From the [v0.1.0a24 prerelease](https://github.com/jeremylongworth-source/Genvix/releases/tag/v0.1.0a24), download **genvix-0.1.0a24-py3-none-any.whl** and **genvix-0.1.0a24.tar.gz**. Use those named release assets. The wheel does not contain the example scene.
2. In PowerShell, open the download folder. Create a fresh environment using Python 3.13 on Windows x64, then install the local wheel and check its dependencies:

   ```powershell
   py -3.13 -m venv .venv
   $python = (Resolve-Path '.venv/Scripts/python.exe').Path
   & $python -m pip install --only-binary=:all: --index-url https://pypi.org/simple .\genvix-0.1.0a24-py3-none-any.whl
   & $python -m pip check
   ```

   The runtime dependencies are fetched separately from PyPI. They are not bundled in the GenVix release assets.

3. Extract the matching source archive into a fresh folder. In the same PowerShell session, move into the extracted `genvix-0.1.0a24` directory and run:

   ```powershell
   & $python -I -B -m genvix preview examples/first-box.scene.json --width 160 --height 120 --backend win32
   ```

Open `examples/first-render-output/preview.png`. GenVix does not overwrite an existing preview. To run the same example again, start from a fresh extraction.

## Sponsor GenVix

A technical visual is more useful when your team can revise the scene, review what changed, and render it again. GenVix is building an open-source workflow around that idea, starting with scenes you can define in JSON and render from the command line.

If that’s a tool you’d like to build on, become an early sponsor. Your support helps make time for the work that turns a preview into a tool people can rely on: testing on more setups, publishing practical examples, improving the docs, and maintaining the project in the open.

[Become a sponsor on GitHub →](https://github.com/sponsors/jeremylongworth-source)

## Preview scope

The release was checked on one Windows x64 host, with one box scene and one PNG output. It does not qualify production rendering, GPU operation, video export, other platforms or scenes, security, numerical accuracy, or PHY-004 precision-aperture behavior. Use trusted local scene files. See [NOTICE](NOTICE.md) and [third-party notices](THIRD_PARTY_NOTICES.md) for details.

## Project links

- [Releases and asset checksums](https://github.com/jeremylongworth-source/Genvix/releases/tag/v0.1.0a24)
- [Scene schema v0.1](src/genvix/schemas/scene-v0.1.json) and [v0.2](src/genvix/schemas/scene-v0.2.json)
- [Contributing](CONTRIBUTING.md) and [security reporting guidance](SECURITY.md)
- [PMGate open-source ecosystem](https://pmgate.ai/)
