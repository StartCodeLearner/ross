"""Tests for the rotordynamic screening and the DyRoBeS exporter."""

import os

import pytest

from compressor_rotor.spec import build_layout, load_design
from compressor_rotor.analysis import analyze_rotor
from compressor_rotor.dyrobes import dyrobes_text, export_dyrobes

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def argon():
    return load_design(os.path.join(FIX, "argon_4stage.json"))


@pytest.fixture
def co2():
    return load_design(os.path.join(FIX, "co2_1stage.json"))


def test_analysis_summary_fields(co2):
    res, rotor, lay = analyze_rotor(co2)
    d = res.to_dict()
    for key in (
        "rated_rpm",
        "first_critical_rpm",
        "min_log_dec_at_rated",
        "stable",
        "separation_ok",
        "criticals",
    ):
        assert key in d
    assert res.rated_rpm == pytest.approx(27400.0)
    # criticals are found; the first is a real in-range mode, not an artifact
    assert len(res.criticals) >= 1
    assert res.first_critical_rpm < res.max_rpm
    # the small, well-damped single-stage rotor is stable and well separated
    assert res.stable is True
    assert res.min_log_dec > 0
    assert res.separation_ok is True


def test_analysis_is_deterministic(argon):
    a = analyze_rotor(argon)[0].to_dict()
    b = analyze_rotor(argon)[0].to_dict()
    assert a["first_critical_rpm"] == pytest.approx(b["first_critical_rpm"])
    assert [c["rpm"] for c in a["criticals"]] == pytest.approx(
        [c["rpm"] for c in b["criticals"]]
    )


def test_supercritical_flagging(argon):
    # the auto-sized argon rotor (thin eye-limited shaft) runs above its first
    # critical -> the screening must report it as not operating sub-critically
    res = analyze_rotor(argon)[0]
    assert res.first_critical_rpm < res.rated_rpm
    assert res.subcritical is False


def test_dyrobes_structure_and_counts(argon):
    lay = build_layout(argon)
    text = dyrobes_text(lay)
    for section in ("Material", "ShaftElements", "Disks", "Bearings", "Stations_XYZ"):
        assert section in text
    assert f"Stations: {lay.n_nodes}" in text
    assert f"Elements: {len(lay.segments)}" in text
    assert f"Disks: {len(lay.disks)}" in text

    # disk rows map node -> 1-based station and carry mass/inertia
    disk_lines = _section_rows(text, "Disks")
    assert len(disk_lines) == len(lay.disks)
    for line, disk in zip(disk_lines, lay.disks):
        cols = line.split()
        assert int(cols[0]) == disk.node + 1
        assert float(cols[1]) == pytest.approx(disk.mass, rel=1e-4)

    # bearings reference the two end stations
    brg_lines = _section_rows(text, "Bearings")
    stations = {int(l.split()[0]) for l in brg_lines}
    assert stations == {1, lay.n_nodes}


def test_export_dyrobes_writes_file(co2, tmp_path):
    path = tmp_path / "rotor.dyr"
    lay = export_dyrobes(co2, str(path))
    assert path.exists()
    text = path.read_text()
    assert text.startswith("! DyRoBeS rotor model")
    assert f"Stations: {lay.n_nodes}" in text


def test_fluid_film_bearing_builds_and_couples(co2):
    from compressor_rotor.spec import StructuralConfig, build_layout
    from compressor_rotor.builder import build_rotor, bearing_coeffs_at

    cfg = StructuralConfig(bearing_model="fluid_film")
    lay = build_layout(co2, cfg)
    assert all(b.model == "fluid_film" for b in lay.bearings)
    # the rotor assembles with cylindrical journal bearings
    rotor = build_rotor(co2, cfg)
    assert len(rotor.bearing_elements) == 2
    # a fluid-film journal carries non-zero destabilising cross-coupling
    kc = bearing_coeffs_at(lay.bearings[0], lay.rated_omega)
    assert kc["kxx"] > 0
    assert abs(kc["kyx"]) > 0


def test_dyrobes_fluid_film_writes_cross_coupling(co2, tmp_path):
    from compressor_rotor.spec import StructuralConfig
    from compressor_rotor.dyrobes import export_dyrobes

    path = tmp_path / "ff.dyr"
    export_dyrobes(co2, str(path), StructuralConfig(bearing_model="fluid_film"))
    brg_rows = _section_rows(path.read_text(), "Bearings")
    # columns: station speed Kxx Kxy Kyx Kyy Cxx Cxy Cyx Cyy
    cols = brg_rows[0].split()
    assert float(cols[4]) != 0.0  # Kyx cross-coupling present


def _section_rows(text, keyword):
    """Return the data rows (non-comment, non-blank) following a section header."""
    rows = []
    lines = text.splitlines()
    i = lines.index(keyword) + 1 if keyword in lines else len(lines)
    while i < len(lines):
        ln = lines[i].strip()
        if not ln or ln.startswith("!"):
            break
        if ln[0].isalpha():  # next section header
            break
        rows.append(ln)
        i += 1
    return rows
