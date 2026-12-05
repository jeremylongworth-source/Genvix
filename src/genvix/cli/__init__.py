import argparse
import json
from genvix import __version__, validate_scene

def main(argv=None):
    parser = argparse.ArgumentParser(prog="genvix", description=f"GenVix {__version__}: programmable 3D animation framework")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate", help="Validate a local scene; does not render")
    check.add_argument("scene")
    check.add_argument("--json", action="store_true", help="Emit structured validation result")
    preview = sub.add_parser("preview", help="Write one new preview.png in scene output directory")
    preview.add_argument("scene")
    preview.add_argument("--width", type=int, default=640)
    preview.add_argument("--height", type=int, default=480)
    preview.add_argument("--projection", choices=["orthographic", "perspective"], default="orthographic")
    preview.add_argument("--backend", choices=["auto", "egl", "win32"], default="auto")
    render = sub.add_parser("render", help="Render or resume a bounded animation (schema 0.2 declarative motion)")
    render.add_argument("scene")
    render.add_argument("--width", type=int, default=640)
    render.add_argument("--height", type=int, default=480)
    render.add_argument("--backend", choices=["auto", "egl", "win32"], default="auto", help="Explicit win32 opts into unqualified Windows production")
    render.add_argument("--frame-budget", type=int)
    render.add_argument("--execution", choices=["direct", "isolated"], default="direct")
    render.add_argument("--worker-timeout", type=float, help="Per-child seconds, isolated only (default 120)")
    sub.add_parser("version", help="Print the installed GenVix version")
    cap = sub.add_parser("capabilities", help="Describe implemented capabilities and limits")
    cap.add_argument("--json", action="store_true", help="Emit structured JSON (default)")
    doc = sub.add_parser("doctor", help="Check local environment; optional render and video probes")
    doc.add_argument("--backend", choices=["auto", "egl", "win32"], default="auto")
    doc.add_argument("--video", action="store_true")
    doc.add_argument("--probe-render", action="store_true")
    doc.add_argument("--json", action="store_true", help="Emit structured JSON (default)")
    inspect = sub.add_parser("inspect-run", help="Inspect local manifest metadata without opening outputs")
    inspect.add_argument("manifest")
    inspect.add_argument("--json", action="store_true", help="Emit structured JSON (default)")
    args = parser.parse_args(argv)
    if args.command in ("capabilities", "doctor", "inspect-run"):
        from genvix import capabilities, doctor, inspect_run
        result = capabilities() if args.command == "capabilities" else doctor(video=args.video, probe_render=args.probe_render, backend=args.backend) if args.command == "doctor" else inspect_run(args.manifest)
        print(json.dumps(result, ensure_ascii=True, sort_keys=True))
        return 0 if result.get("ok", True) else 1
    if args.command == "version":
        print(__version__)
        return 0
    if args.command == "render":
        from genvix import render_animation, RenderOptions, WorkerError
        try:
            r=render_animation(args.scene,RenderOptions(args.width,args.height,backend=args.backend),frame_budget=args.frame_budget,execution=args.execution,worker_timeout=args.worker_timeout)
        except WorkerError as exc:
            print(f"ERROR RENDER: {exc}")
            return {"WORKER_TIMEOUT":124,"WORKER_CANCELLED":130}.get(exc.code,1)
        except KeyboardInterrupt:
            print("ERROR RENDER: interrupted")
            return 130
        except (ValueError,OSError) as exc:
            print(f"ERROR RENDER: {exc}")
            return 1
        print(json.dumps({"status":r.status,"manifest":str(r.manifest_path),"rendered_frames":r.rendered_frames,"reused_frames":r.reused_frames},sort_keys=True))
        return 0 if r.status == "succeeded" else 2
    if args.command == "preview":
        from genvix import save_preview, RenderOptions, CameraView, RenderError
        try:
            result, path = save_preview(args.scene, RenderOptions(args.width, args.height, camera=CameraView(projection=args.projection), backend=args.backend))
        except (RenderError, OSError) as exc:
            print(f"ERROR PREVIEW: {exc}")
            return 1
        print(json.dumps({"path": str(path), "pixel_sha256": result.pixel_sha256, "backend": result.backend, "vtk_version": result.vtk_version}, sort_keys=True))
        return 0
    result = validate_scene(args.scene)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=True, sort_keys=True))
    elif result.valid:
        print(f"VALID: {result.timeline.frame_count} planned frames (no rendering performed)")
    else:
        for d in result.diagnostics:
            print(f"{d.severity.upper()} {d.code} {d.path or '/'}: {d.message}")
    return 0 if result.valid else 1
