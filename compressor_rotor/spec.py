"""Structural arrangement: turn an aerodynamic design into a rotor layout.

The aerodynamic design only fixes the impeller aero geometry (tip radius ``r4``,
eye/hub radius ``r2h``, exit width ``b4``, impeller axial length ``l_comp``) and
the shaft speed.  Producing a rotor requires *structural* decisions -- shaft
diameter, axial spacing, bearing placement, impeller mass model and bearing
coefficients.  Those decisions live in :class:`StructuralConfig` with documented
defaults that can be overridden globally or per element.

The resulting :class:`RotorLayout` is a fully-resolved, units-explicit (SI)
description that :mod:`compressor_rotor.builder` maps directly onto ROSS elements
and :mod:`compressor_rotor.dyrobes` serialises to a DyRoBeS input file.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

G = 9.80665  # m/s^2


@dataclass
class StructuralConfig:
    """Overridable structural-arrangement assumptions (all SI)."""

    # --- material (default: steel) -------------------------------------
    material_name: str = "steel"
    rho: float = 7850.0  # kg/m^3
    E: float = 2.1e11  # Pa
    G_s: float = 8.0e10  # Pa

    # --- shaft sizing --------------------------------------------------
    # Solid shaft diameter.  If ``None`` it is derived so the shaft fits inside
    # the smallest impeller eye: d_shaft = shaft_bore_frac * (2 * min r2h).
    shaft_diameter: Optional[float] = None
    shaft_bore_frac: float = 0.55

    # --- axial layout --------------------------------------------------
    n_elem_per_stage: int = 4  # beam elements spanning each impeller block
    n_elem_end: int = 2  # beam elements in each end (bearing) span
    interstage_gap_factor: float = 1.0  # gap between stages = factor * d_shaft
    bearing_margin_factor: float = 1.5  # end span (bearing->1st impeller) = f*d
    overhang: float = 0.0  # extra shaft beyond each bearing (coupling), m

    # --- impeller mass model -------------------------------------------
    # Real impellers are far lighter than a solid disc of tip diameter; the fill
    # factor scales the solid-annulus mass/inertia to an effective bladed wheel.
    impeller_fill: float = 0.55

    # --- bearings ------------------------------------------------------
    # If ``bearing_stiffness`` is None the principal stiffness is estimated from
    # a target static deflection under the supported weight (size-consistent).
    bearing_stiffness: Optional[float] = None  # N/m, per bearing (kxx=kyy)
    bearing_target_defl: float = 20e-6  # m, used when stiffness auto-estimated
    bearing_damping_ratio: float = 0.1  # used to estimate c from k and mass
    bearing_damping: Optional[float] = None  # N*s/m, overrides the estimate

    # --- speed range / balance -----------------------------------------
    max_speed_frac: float = 1.15  # max continuous speed = frac * rated
    balance_grade: float = 2.5  # ISO 1940 G grade (mm/s) for unbalance

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "StructuralConfig":
        if not d:
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class ShaftSeg:
    """A single shaft beam element (uniform solid section)."""

    L: float
    od: float
    idd: float = 0.0


@dataclass
class DiskSpec:
    """A concentrated impeller wheel attached at a node."""

    node: int
    stage: int  # 1-based aerodynamic stage index
    mass: float  # kg
    Id: float  # transverse (diametral) inertia, kg*m^2
    Ip: float  # polar inertia, kg*m^2
    o_d: float  # tip diameter, m (geometry / DyRoBeS)
    width: float  # axial width, m
    axial: float  # axial position of node from NDE, m


@dataclass
class BearingSpec:
    """A linear bearing support at a node."""

    node: int
    kxx: float
    kyy: float
    cxx: float
    cyy: float
    axial: float  # axial position, m
    tag: str = ""


@dataclass
class RotorLayout:
    """Fully resolved rotor description (SI units)."""

    name: str
    rho: float
    E: float
    G_s: float
    material_name: str
    shaft_diameter: float
    segments: List[ShaftSeg] = field(default_factory=list)
    disks: List[DiskSpec] = field(default_factory=list)
    bearings: List[BearingSpec] = field(default_factory=list)
    rated_speed_rpm: float = 0.0
    max_speed_rpm: float = 0.0
    balance_grade: float = 2.5

    # convenience -------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.segments) + 1

    @property
    def length(self) -> float:
        return sum(s.L for s in self.segments)

    @property
    def node_axial(self) -> List[float]:
        x = [0.0]
        for s in self.segments:
            x.append(x[-1] + s.L)
        return x

    @property
    def rated_omega(self) -> float:
        return self.rated_speed_rpm * math.pi / 30.0


def load_design(path: str) -> dict:
    """Load a radcomp design-result JSON file."""
    with open(path, "r") as fp:
        return json.load(fp)


def _solid_annulus_inertia(rho: float, w: float, o_d: float, i_d: float):
    """Mass and (polar, transverse) inertia of a uniform hollow cylinder."""
    m = rho * math.pi * w * (o_d**2 - i_d**2) / 4.0
    Ip = m * (o_d**2 + i_d**2) / 8.0
    Id = 0.5 * Ip + m * w**2 / 12.0
    return m, Id, Ip


def build_layout(
    design: dict, config: Optional[StructuralConfig] = None
) -> RotorLayout:
    """Lay out a between-bearing rotor from a radcomp design dictionary.

    Only stages carrying a usable geometry are placed.  Bearings are positioned
    at the two shaft ends (outboard of every impeller); impeller wheels are
    distributed along the span at the centre of their stage block.
    """
    cfg = config or StructuralConfig()
    duty = design.get("duty", {})
    name = duty.get("name") or design.get("name") or "compressor_rotor"
    rated_rpm = float(duty.get("speed_rpm", 0.0))

    stages = design.get("stages", [])
    geoms = [(i + 1, s["geometry"]) for i, s in enumerate(stages) if s.get("geometry")]
    if not geoms:
        raise ValueError("Design contains no stage geometry to build a rotor from.")

    # --- shaft diameter -------------------------------------------------
    r2h_min = min(g["r2h"] for _, g in geoms)
    d_s = cfg.shaft_diameter or (cfg.shaft_bore_frac * 2.0 * r2h_min)

    gap = cfg.interstage_gap_factor * d_s
    end = cfg.bearing_margin_factor * d_s

    segments: List[ShaftSeg] = []
    disks: List[DiskSpec] = []

    def add_span(total_len: float, n_elem: int) -> None:
        le = total_len / n_elem
        for _ in range(n_elem):
            segments.append(ShaftSeg(L=le, od=d_s, idd=0.0))

    # optional NDE coupling overhang (outboard of the bearing)
    if cfg.overhang > 0:
        add_span(cfg.overhang, max(1, cfg.n_elem_end))
    nde_bearing_node = len(segments)

    # leading span: bearing -> first impeller
    add_span(end, cfg.n_elem_end)

    n_stages = len(geoms)
    for k, (stage_idx, g) in enumerate(geoms):
        w_imp = max(float(g["l_comp"]), 0.25 * d_s)
        block_len = w_imp + (gap if k < n_stages - 1 else 0.0)
        ne = max(2, cfg.n_elem_per_stage)
        start_node = len(segments)
        add_span(block_len, ne)
        disk_node = start_node + ne // 2

        o_d = 2.0 * float(g["r4"])
        m0, Id0, Ip0 = _solid_annulus_inertia(cfg.rho, w_imp, o_d, d_s)
        f = cfg.impeller_fill
        node_x = sum(s.L for s in segments[:disk_node])
        disks.append(
            DiskSpec(
                node=disk_node,
                stage=stage_idx,
                mass=f * m0,
                Id=f * Id0,
                Ip=f * Ip0,
                o_d=o_d,
                width=w_imp,
                axial=node_x,
            )
        )

    # trailing span: last impeller -> bearing
    add_span(end, cfg.n_elem_end)
    de_bearing_node = len(segments)

    # optional DE coupling overhang
    if cfg.overhang > 0:
        add_span(cfg.overhang, max(1, cfg.n_elem_end))

    layout = RotorLayout(
        name=name,
        rho=cfg.rho,
        E=cfg.E,
        G_s=cfg.G_s,
        material_name=cfg.material_name,
        shaft_diameter=d_s,
        segments=segments,
        disks=disks,
        bearings=[],
        rated_speed_rpm=rated_rpm,
        max_speed_rpm=rated_rpm * cfg.max_speed_frac,
        balance_grade=cfg.balance_grade,
    )

    # --- bearings (size-consistent default coefficients) ----------------
    total_mass = cfg.rho * math.pi * (d_s**2 / 4.0) * layout.length
    total_mass += sum(d.mass for d in disks)
    load_per_brg = 0.5 * total_mass * G
    if cfg.bearing_stiffness is not None:
        k = cfg.bearing_stiffness
    else:
        k = load_per_brg / cfg.bearing_target_defl
    if cfg.bearing_damping is not None:
        c = cfg.bearing_damping
    else:
        c = 2.0 * cfg.bearing_damping_ratio * math.sqrt(k * 0.5 * total_mass)

    node_x = layout.node_axial
    for node, tag in ((nde_bearing_node, "NDE"), (de_bearing_node, "DE")):
        layout.bearings.append(
            BearingSpec(
                node=node, kxx=k, kyy=k, cxx=c, cyy=c, axial=node_x[node], tag=tag
            )
        )
    return layout
