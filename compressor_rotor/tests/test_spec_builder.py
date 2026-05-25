"""Tests for the structural layout and ROSS rotor builder."""

import math
import os

import pytest

from compressor_rotor.spec import (
    StructuralConfig,
    build_layout,
    load_design,
    _solid_annulus_inertia,
)
from compressor_rotor.builder import build_rotor, rotor_from_layout

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def argon():
    return load_design(os.path.join(FIX, "argon_4stage.json"))


@pytest.fixture
def co2():
    return load_design(os.path.join(FIX, "co2_1stage.json"))


def test_layout_counts_and_bearings(argon):
    lay = build_layout(argon)
    # four impeller stages -> four disks
    assert len(lay.disks) == 4
    assert [d.stage for d in lay.disks] == [1, 2, 3, 4]
    # bearings at the two shaft ends, outboard of every impeller
    assert len(lay.bearings) == 2
    bnodes = sorted(b.node for b in lay.bearings)
    assert bnodes[0] == 0
    assert bnodes[1] == len(lay.segments)
    for d in lay.disks:
        assert bnodes[0] < d.node < bnodes[1]


def test_shaft_diameter_fits_smallest_eye(argon):
    lay = build_layout(argon)
    r2h_min = min(s["geometry"]["r2h"] for s in argon["stages"])
    assert lay.shaft_diameter == pytest.approx(0.55 * 2 * r2h_min)
    # explicit override is honoured
    lay2 = build_layout(argon, StructuralConfig(shaft_diameter=0.05))
    assert lay2.shaft_diameter == 0.05


def test_axial_positions_monotonic(argon):
    lay = build_layout(argon)
    x = lay.node_axial
    assert len(x) == lay.n_nodes
    assert all(x[i + 1] > x[i] for i in range(len(x) - 1))
    assert lay.length == pytest.approx(x[-1])


def test_impeller_mass_uses_fill_factor(argon):
    cfg = StructuralConfig(impeller_fill=0.5)
    lay = build_layout(argon, cfg)
    g0 = argon["stages"][0]["geometry"]
    m0, Id0, Ip0 = _solid_annulus_inertia(
        cfg.rho, lay.disks[0].width, 2 * g0["r4"], lay.shaft_diameter
    )
    assert lay.disks[0].mass == pytest.approx(0.5 * m0)
    assert lay.disks[0].Ip == pytest.approx(0.5 * Ip0)


def test_rotor_builds_and_mass_consistent(argon):
    lay = build_layout(argon)
    rotor = rotor_from_layout(lay)
    assert len(rotor.nodes) == lay.n_nodes
    disk_mass = sum(d.mass for d in lay.disks)
    # rotor mass = shaft + disks; must exceed the disk mass alone
    assert rotor.m > disk_mass
    assert rotor.L == pytest.approx(lay.length, rel=1e-6)


def test_build_rotor_from_design_single_stage(co2):
    rotor = build_rotor(co2)
    assert len(rotor.disk_elements) == 1


def test_empty_design_raises():
    with pytest.raises(ValueError):
        build_layout({"duty": {}, "stages": []})
