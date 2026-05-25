"""Build a :class:`ross.Rotor` from a :class:`compressor_rotor.spec.RotorLayout`."""

from __future__ import annotations

from typing import Optional

import ross as rs

from .spec import RotorLayout, StructuralConfig, build_layout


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

    bearing_elements = [
        rs.BearingElement(
            n=b.node, kxx=b.kxx, kyy=b.kyy, cxx=b.cxx, cyy=b.cyy, tag=b.tag
        )
        for b in layout.bearings
    ]

    rated = layout.rated_omega
    return rs.Rotor(
        shaft_elements,
        disk_elements,
        bearing_elements,
        rated_w=rated if rated > 0 else None,
        tag=layout.name,
    )
