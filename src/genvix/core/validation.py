"""Read-only scene validation. No dynamic imports, network or execution of scene data."""
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib.resources import files
import json
from pathlib import Path
from .._workspace import safe_directory as _safe_directory

from jsonschema import Draft202012Validator
from .diagnostics import Diagnostic, ValidationResult
from .timeline import Timeline

MAX_SCENE_BYTES = 1_048_576
_VALIDATORS = {}
for _version in ("0.1", "0.2"):
    _schema = json.loads(files("genvix.schemas").joinpath(f"scene-v{_version}.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(_schema)
    _VALIDATORS[_version] = Draft202012Validator(_schema)

class SceneInputError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)

def _check_nesting(raw):
    # Bound nesting before the JSON decoder sees untrusted input.
    depth = 0
    quoted = escaped = False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            if depth > 64:
                raise SceneInputError("INVALID_JSON", "Scene exceeds JSON nesting limit of 64")
        elif byte in (93, 125):
            depth -= 1

def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise SceneInputError("DUPLICATE_KEY", "Duplicate JSON object key")
        out[key] = value
    return out

def _constant(token):
    raise SceneInputError("NONFINITE_NUMBER", "Nonfinite JSON number is not permitted")

def _decimal(token):
    # Bounded decimals prevent huge exponents from expanding into enormous rational numbers.
    if len(token) > 64:
        raise SceneInputError("NUMBER_LIMIT", "Decimal token exceeds W01 precision limit")
    value = Decimal(token)
    t = value.as_tuple()
    if not value.is_finite() or len(t.digits) > 24 or abs(t.exponent) > 12 or abs(value.adjusted()) > 12:
        raise SceneInputError("NUMBER_LIMIT", "Decimal exceeds W01 precision or exponent limits")
    return value

def _pointer(parts):
    return "".join("/" + str(x).replace("~", "~0").replace("/", "~1") for x in parts)

def _diag(code, path, message):
    return Diagnostic(code, path, "error", message)

def _invalid(code, message, path=""):
    return ValidationResult(False, (_diag(code, path, message),))

def _load_validated_scene(scene_path: str | Path) -> tuple[ValidationResult, dict | None]:
    """Validate a trusted caller-selected local JSON file against the W01 contract."""
    try:
        path = Path(scene_path)
        if path.is_symlink() or not path.is_file():
            return _invalid("INPUT_PATH", "Scene input must be a regular local file, not a symlink"), None
        root = path.parent.resolve(strict=True)
        with path.open("rb") as stream:
            raw = stream.read(MAX_SCENE_BYTES + 1)
        if len(raw) > MAX_SCENE_BYTES:
            return _invalid("INPUT_LIMIT", "Scene exceeds 1 MiB limit"), None
        _check_nesting(raw)
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_decimal)
    except SceneInputError as exc:
        return _invalid(exc.code, str(exc)), None
    except (UnicodeError, json.JSONDecodeError, ValueError, InvalidOperation, RecursionError):
        return _invalid("INVALID_JSON", "Scene must contain valid UTF-8 JSON within W01 limits"), None
    except (OSError, TypeError):
        return _invalid("INPUT_PATH", "Scene input cannot be read"), None
    version = doc.get("schema_version", "0.1") if isinstance(doc, dict) else "0.1"
    if not isinstance(version, str) or version not in _VALIDATORS:
        return _invalid("SCHEMA_VERSION", "Supported schema versions are 0.1 and 0.2", "/schema_version"), None
    try:
        errors = sorted(_VALIDATORS[version].iter_errors(doc), key=lambda x: (_pointer(x.absolute_path), str(x.validator), x.message))
    except (RecursionError, OverflowError, ValueError, TypeError):
        return _invalid("SCHEMA_LIMIT", "Scene exceeds validation limits"), None
    if errors:
        return ValidationResult(False, tuple(_diag("SCHEMA_"+str(x.validator).upper(), _pointer(x.absolute_path), x.message[:300]) for x in errors)), None
    diagnostics = []
    seen = set()
    for index, item in enumerate(doc["objects"]):
        if item["id"] in seen:
            diagnostics.append(_diag("DUPLICATE_ID", f"/objects/{index}/id", "Object identifier must be unique"))
        seen.add(item["id"])
    targets = set()
    for index, track in enumerate(doc.get("animation", {}).get("tracks", [])):
        target = track["target"]
        if target not in seen:
            diagnostics.append(_diag("UNKNOWN_TRACK_TARGET", f"/animation/tracks/{index}/target", "Track target must identify a scene object"))
        if target in targets:
            diagnostics.append(_diag("DUPLICATE_TRACK_TARGET", f"/animation/tracks/{index}/target", "Only one track per object is supported"))
        targets.add(target)
    if not _safe_directory(root, doc["output"]["directory"]):
        diagnostics.append(_diag("UNSAFE_PATH", "/output/directory", "Output must be a confined portable relative directory without symlinks or junctions"))
    t = doc["timeline"]
    timeline = None
    try:
        timeline = Timeline(Fraction(t["duration_seconds"]), t["fps"], Fraction(t["simulation_duration_seconds"]) if "simulation_duration_seconds" in t else None)
    except (TypeError, ValueError, OverflowError):
        diagnostics.append(_diag("INVALID_TIMELINE", "/timeline", "Frame count must be integral and bounded; fps must be an integer"))
    return ValidationResult(not diagnostics, tuple(diagnostics), timeline if not diagnostics else None), doc if not diagnostics else None


def validate_scene(scene_path: str | Path) -> ValidationResult:
    """Validate a local scene without compiling geometry or writing outputs."""
    return _load_validated_scene(scene_path)[0]
