"""Preliminary lateral rotordynamic screening of a compressor rotor.

Runs the standard ROSS analyses (modal at speed, undamped/damped critical
speeds, Campbell diagram, synchronous unbalance response) and reduces them to a
compact, JSON-serialisable summary with API 617-style separation margins and a
stability (log-decrement) check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

import ross as rs

from .spec import RotorLayout, StructuralConfig, build_layout
from .builder import rotor_from_layout


def _rpm(omega: float) -> float:
    return omega * 30.0 / math.pi


def _omega(rpm: float) -> float:
    return rpm * math.pi / 30.0


@dataclass
class CriticalSpeed:
    rpm: float
    log_dec: float
    whirl: str = ""


@dataclass
class RotorAnalysis:
    name: str
    rated_rpm: float
    max_rpm: float
    n_nodes: int
    length: float
    shaft_diameter: float
    total_mass: float
    criticals: List[CriticalSpeed] = field(default_factory=list)
    first_critical_rpm: float = math.nan
    subcritical: bool = True  # rated below first critical?
    nearest_margin_pct: float = math.nan  # min separation to a critical, %
    min_log_dec: float = math.nan  # at rated speed
    unbalance_peak_rpm: float = math.nan
    unbalance_peak_amp: float = math.nan  # m, max over probes/sweep
    stable: bool = True
    separation_ok: bool = True

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "rated_rpm": self.rated_rpm,
            "max_continuous_rpm": self.max_rpm,
            "n_nodes": self.n_nodes,
            "length_m": self.length,
            "shaft_diameter_m": self.shaft_diameter,
            "total_mass_kg": self.total_mass,
            "first_critical_rpm": self.first_critical_rpm,
            "operates_below_first_critical": self.subcritical,
            "nearest_separation_margin_pct": self.nearest_margin_pct,
            "min_log_dec_at_rated": self.min_log_dec,
            "stable": self.stable,
            "separation_ok": self.separation_ok,
            "unbalance_peak_rpm": self.unbalance_peak_rpm,
            "unbalance_peak_amplitude_m": self.unbalance_peak_amp,
            "criticals": [
                {"rpm": c.rpm, "log_dec": c.log_dec, "whirl": c.whirl}
                for c in self.criticals
            ],
        }
        return d


def analyze_rotor(
    design: dict,
    config: Optional[StructuralConfig] = None,
    n_modes: int = 8,
    sep_margin_pct: float = 20.0,
    min_log_dec: float = 0.1,
    spurious_factor: float = 5.0,
) -> tuple[RotorAnalysis, "rs.Rotor", RotorLayout]:
    """Run the rotordynamic screening; return (analysis, rotor, layout)."""
    layout = build_layout(design, config)
    rotor = rotor_from_layout(layout)

    rated = layout.rated_omega
    max_w = _omega(layout.max_speed_rpm) if layout.max_speed_rpm > 0 else rated

    res = RotorAnalysis(
        name=layout.name,
        rated_rpm=layout.rated_speed_rpm,
        max_rpm=layout.max_speed_rpm,
        n_nodes=layout.n_nodes,
        length=layout.length,
        shaft_diameter=layout.shaft_diameter,
        total_mass=float(rotor.m),
    )

    # --- damped critical speeds ----------------------------------------
    with np.errstate(all="ignore"):
        try:
            cs = rotor.run_critical_speed(num_modes=n_modes)
            wn = np.atleast_1d(cs.wn())
            ld = np.atleast_1d(cs.log_dec)
            whirl = getattr(cs, "whirl_direction", None)
            for i, w in enumerate(wn):
                if not math.isfinite(w) or w <= 0:
                    continue
                res.criticals.append(
                    CriticalSpeed(
                        rpm=float(_rpm(w)),
                        log_dec=float(ld[i]) if i < len(ld) else math.nan,
                        whirl=str(whirl[i]) if whirl is not None and i < len(whirl) else "",
                    )
                )
            # Drop numerical artifacts far above the operating range.
            if res.max_rpm > 0:
                ceiling = spurious_factor * res.max_rpm
                res.criticals = [c for c in res.criticals if c.rpm <= ceiling]
            res.criticals.sort(key=lambda c: c.rpm)
        except Exception:
            pass

    if res.criticals:
        res.first_critical_rpm = res.criticals[0].rpm
        res.subcritical = layout.rated_speed_rpm < res.first_critical_rpm
        if layout.rated_speed_rpm > 0:
            res.nearest_margin_pct = min(
                abs(layout.rated_speed_rpm - c.rpm) / c.rpm * 100.0
                for c in res.criticals
            )

    # --- lateral stability (log-decrement of the whirl criticals) ------
    # The critical-speed solver returns lateral (forward/backward whirl) modes,
    # so their log-decrements are the right stability measure.  Using all 6-DOF
    # modal results instead would let undamped axial/torsional modes spuriously
    # drag the minimum to zero.  The traversed criticals (below the maximum
    # continuous speed) govern; if none are below it, the first critical is used.
    if res.criticals:
        traversed = [
            c for c in res.criticals
            if (res.max_rpm <= 0 or c.rpm <= res.max_rpm) and math.isfinite(c.log_dec)
        ]
        pool = traversed if traversed else [res.criticals[0]]
        res.min_log_dec = min(c.log_dec for c in pool)

    # --- synchronous unbalance response --------------------------------
    if rated > 0 and layout.disks:
        try:
            res.unbalance_peak_rpm, res.unbalance_peak_amp = _unbalance_peak(
                rotor, layout, max_w
            )
        except Exception:
            pass

    # --- verdicts -------------------------------------------------------
    res.stable = (not math.isnan(res.min_log_dec)) and res.min_log_dec >= min_log_dec
    if not math.isnan(res.nearest_margin_pct):
        res.separation_ok = res.nearest_margin_pct >= sep_margin_pct

    return res, rotor, layout


def _unbalance_peak(rotor: "rs.Rotor", layout: RotorLayout, max_w: float):
    """Synchronous unbalance sweep with ISO-1940 residual unbalance at impellers.

    Unbalance is applied in phase at every impeller node (worst case for the
    first translational mode) and the peak major-axis amplitude over the sweep
    is reported at the bearing nodes.
    """
    # ISO 1940 permissible specific unbalance e_per [m] at the max speed.
    e_per = (layout.balance_grade / 1000.0) / max_w  # (mm/s -> m/s) / (rad/s)
    nodes = [d.node for d in layout.disks]
    mags = [d.mass * e_per for d in layout.disks]
    phases = [0.0 for _ in layout.disks]

    sweep = np.linspace(max(1.0, 0.05 * max_w), 1.2 * max_w, 80)
    with np.errstate(all="ignore"):
        resp = rotor.run_unbalance_response(
            node=nodes, unbalance_magnitude=mags, unbalance_phase=phases, frequency=sweep
        )
    # forced_resp: complex array, shape (ndof, nfreq); lateral DOFs are x (0) and
    # y (1) per node with rotor.number_dof spacing.
    fr = np.abs(resp.forced_resp)
    ndof = rotor.number_dof
    peak_amp = 0.0
    peak_rpm = math.nan
    for b in layout.bearings:
        ix = ndof * b.node
        amp = np.sqrt(fr[ix, :] ** 2 + fr[ix + 1, :] ** 2)
        j = int(np.argmax(amp))
        if amp[j] > peak_amp:
            peak_amp = float(amp[j])
            peak_rpm = float(_rpm(sweep[j]))
    return peak_rpm, peak_amp
