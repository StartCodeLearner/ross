"""Bridge from a radcomp aerodynamic compressor design to a ROSS rotordynamic model.

This package consumes the JSON design produced by ``radcompressor`` (a multi-stage
centrifugal-compressor aerodynamic design), lays out a physically reasonable
between-bearing rotor (shaft, impeller disks and journal bearings), builds the
corresponding :class:`ross.Rotor`, runs a preliminary lateral rotordynamic
screening (modal, critical speeds, Campbell, unbalance response, stability), and
exports a DyRoBeS ASCII input file.

The structural arrangement uses documented, overridable engineering defaults --
see :class:`compressor_rotor.spec.StructuralConfig`.  The rotordynamic results are
a *preliminary screening*; bearing coefficients in particular default to a
size-consistent estimate and should be replaced by real bearing data for a final
analysis.
"""

from .spec import (  # noqa: F401
    StructuralConfig,
    RotorLayout,
    build_layout,
    load_design,
)
from .builder import build_rotor  # noqa: F401
from .analysis import analyze_rotor, RotorAnalysis  # noqa: F401
from .dyrobes import export_dyrobes, dyrobes_text  # noqa: F401

__all__ = [
    "StructuralConfig",
    "RotorLayout",
    "build_layout",
    "load_design",
    "build_rotor",
    "analyze_rotor",
    "RotorAnalysis",
    "export_dyrobes",
    "dyrobes_text",
]
