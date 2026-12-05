from dataclasses import dataclass, asdict
from .timeline import Timeline

@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    path: str
    severity: str
    message: str

@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid: bool
    diagnostics: tuple[Diagnostic, ...]
    timeline: Timeline | None = None

    def to_dict(self):
        return {"valid": self.valid, "diagnostics": [asdict(d) for d in self.diagnostics],
                "timeline": None if self.timeline is None else self.timeline.to_dict()}
