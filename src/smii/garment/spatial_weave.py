"""Dimensioned local weave controls; geometric design, not loom authority."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SpatialWeaveControl:
    """Relaxed cell widths/lengths in metres, optional feed/relaxed yarn forces in N.

    Each warp end/pick occupies one positive cell. These are design cells,
    not a claim that a loom can independently set each relaxed pitch.
    Forces are separate fields; density does not imply tension.
    """
    warp_cell_widths_m: np.ndarray
    weft_cell_lengths_m: np.ndarray
    warp_feed_tension_n: np.ndarray | None = None
    weft_feed_tension_n: np.ndarray | None = None
    warp_relaxed_tension_n: np.ndarray | None = None
    weft_relaxed_tension_n: np.ndarray | None = None

    def __post_init__(self):
        for name in ("warp_cell_widths_m", "weft_cell_lengths_m"):
            a = np.array(getattr(self, name), dtype=float, copy=True)
            if a.ndim != 1 or not a.size or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError(f"invalid positive cell geometry: {name}")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        shape = (len(self.weft_cell_lengths_m), len(self.warp_cell_widths_m))
        for name, expected in (
            ("warp_feed_tension_n", shape), ("weft_feed_tension_n", (shape[0],)),
            ("warp_relaxed_tension_n", shape), ("weft_relaxed_tension_n", shape),
        ):
            value = getattr(self, name)
            if value is None:
                continue
            a = np.array(value, dtype=float, copy=True)
            if a.shape != expected or not np.isfinite(a).all() or np.any(a < 0):
                raise ValueError(f"invalid nonnegative force field: {name}")
            a.setflags(write=False)
            object.__setattr__(self, name, a)

    def check_patch(self, rows, cols, width_m, length_m):
        if (len(self.warp_cell_widths_m) != cols or len(self.weft_cell_lengths_m) != rows
                or not np.isclose(self.warp_cell_widths_m.sum(), width_m, rtol=1e-12, atol=0.)
                or not np.isclose(self.weft_cell_lengths_m.sum(), length_m, rtol=1e-12, atol=0.)):
            raise ValueError("spatial cells do not cover declared patch")

    def centres(self):
        return tuple(np.cumsum(a) - .5*a for a in
                     (self.weft_cell_lengths_m, self.warp_cell_widths_m))
