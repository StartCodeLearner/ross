"""Build a :class:`ross.Rotor` from a :class:`compressor_rotor.spec.RotorLayout`."""

from __future__ import annotations

from typing import Optional

import numpy as np
import ross as rs

from .spec import BearingSpec, RotorLayout, StructuralConfig, build_layout


def _cylindrical_bearing(spec: BearingSpec, speed):
    """Build a ROSS speed-dependent cylindrical (fluid-film) journal bearing."""
    from ross.bearing_seal_element import CylindricalBearing

    return CylindricalBearing(
        n=spec.node,
        speed=speed,
        weight=spec.load,
        bearing_length=spec.bearing_length,
        journal_diameter=spec.journal_diameter,
        radial_clearance=spec.radial_clearance,
        oil_viscosity=spec.oil_viscosity,
        tag=spec.tag,
    )


def bearing_coeffs_at(spec: BearingSpec, omega: float) -> dict:
    """Eight bearing coefficients at angular speed ``omega`` [rad/s].

    For a linear bearing these are constant; for a fluid-film bearing they are
    evaluated from a single-speed cylindrical-bearing solve.
    """
    if spec.model != "fluid_film":
        return {
            "kxx": spec.kxx, "kyy": spec.kyy, "kxy": spec.kxy, "kyx": spec.kyx,
            "cxx": spec.cxx, "cyy": spec.cyy, "cxy": spec.cxy, "cyx": spec.cyx,
        }
    b = _cylindrical_bearing(spec, np.array([float(omega)]))
    g = lambda v: float(np.atleast_1d(v)[0])
    return {
        "kxx": g(b.kxx), "kyy": g(b.kyy), "kxy": g(b.kxy), "kyx": g(b.kyx),
        "cxx": g(b.cxx), "cyy": g(b.cyy), "cxy": g(b.cxy), "cyx": g(b.cyx),
    }


def build_rotor(
    design: dict, config: Optional[StructuralConfig] = None
) -> "rs.Rotor":
    """Build a ROSS rotor directly from a radcomp design dictionary."""
    layout = build_layout(design, config)
    return rotor_from_layout(layout)


def rotor_from_layout(layout: RotorLayout) -> "rs.Rotor":
    """Assemble a ROSS rotor from an already-resolved layout."""
    material = rs.Material(
        name=layout.material_name, rho=layout.rho, E=layout.E, G_s=layout.G_s
    )

    shaft_elements = [
        rs.ShaftElement(
            L=seg.L,
            idl=seg.idd,
            odl=seg.od,
            material=material,
            shear_effects=True,
            rotary_inertia=True,
            gyroscopic=True,
        )
        for seg in layout.segments
    ]

    disk_elements = [
        rs.DiskElement(
            n=d.node,
            m=d.mass,
            Id=d.Id,
            Ip=d.Ip,
            tag=f"impeller_{d.stage}",
        )
        for d in layout.disks
    ]

    bearing_elements = []
    for b in layout.bearings:
        if b.model == "fluid_film":
            speed = np.linspace(max(1.0, b.speed_min), b.speed_max, 12)
            bearing_elements.append(_cylindrical_bearing(b, speed))
        else:
            bearing_elements.append(
                rs.BearingElement(
                    n=b.node, kxx=b.kxx, kyy=b.kyy, cxx=b.cxx, cyy=b.cyy, tag=b.tag
                )
            )

    rated = layout.rated_omega
    return rs.Rotor(
        shaft_elements,
        disk_elements,
        bearing_elements,
        rated_w=rated if rated > 0 else None,
        tag=layout.name,
    )
