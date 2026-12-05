"""Exact presentation time; no numerical integration."""
from dataclasses import dataclass
from fractions import Fraction

MAX_FRAMES = 1_000_000

@dataclass(frozen=True, slots=True)
class Timeline:
    duration: Fraction
    fps: int
    simulation_duration: Fraction | None = None

    def __post_init__(self):
        if not isinstance(self.duration, Fraction) or not 0 < self.duration <= 86400:
            raise ValueError("duration must be a positive Fraction, at most 86400 seconds")
        if type(self.fps) is not int or not 1 <= self.fps <= 240:
            raise ValueError("fps must be an integer in [1, 240]")
        count = self.duration * self.fps
        if count.denominator != 1 or not 1 <= count <= MAX_FRAMES:
            raise ValueError("duration times fps must be an integer in [1, 1000000]")
        if self.simulation_duration is not None and (not isinstance(self.simulation_duration, Fraction) or not 0 < self.simulation_duration <= 86400):
            raise ValueError("simulation_duration must be a positive Fraction, at most 86400 seconds")

    @property
    def frame_count(self) -> int:
        return int(self.duration * self.fps)

    def frame_time(self, index: int) -> Fraction:
        if type(index) is not int or not 0 <= index < self.frame_count:
            raise IndexError("frame index outside half-open presentation interval")
        return Fraction(index, self.fps)

    def simulation_time(self, index: int) -> Fraction | None:
        t = self.frame_time(index)
        if self.simulation_duration is None:
            return None
        return t * self.simulation_duration / self.duration

    @staticmethod
    def _rational(x):
        return None if x is None else {"numerator": x.numerator, "denominator": x.denominator}

    def to_dict(self):
        return {"duration_seconds": self._rational(self.duration), "fps": self.fps,
                "frame_count": self.frame_count, "last_frame_seconds": self._rational(self.frame_time(self.frame_count-1)),
                "simulation_duration_seconds": self._rational(self.simulation_duration),
                "last_simulation_seconds": self._rational(self.simulation_time(self.frame_count-1))}
