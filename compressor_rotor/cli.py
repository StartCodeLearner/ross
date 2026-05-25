"""Command-line interface for the compressor rotordynamics bridge.

Examples
--------
    python -m compressor_rotor analyze design.json -o analysis.json
    python -m compressor_rotor dyrobes design.json -o rotor.dyr
    python -m compressor_rotor build  design.json --outdir out/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

from .spec import StructuralConfig, build_layout, load_design
from .dyrobes import export_dyrobes


def _config_from_args(args: argparse.Namespace) -> StructuralConfig:
    cfg = {}
    if getattr(args, "structural", None):
        with open(args.structural) as fp:
            cfg = json.load(fp)
    return StructuralConfig.from_dict(cfg)


def cmd_analyze(args: argparse.Namespace) -> int:
    from .analysis import analyze_rotor

    design = load_design(args.design)
    res, rotor, layout = analyze_rotor(design, _config_from_args(args))
    out = json.dumps(res.to_dict(), indent=2)
    if args.output:
        with open(args.output, "w") as fp:
            fp.write(out)
        print(f"Wrote analysis to {args.output}")
    else:
        print(out)
    return 0


def cmd_dyrobes(args: argparse.Namespace) -> int:
    design = load_design(args.design)
    export_dyrobes(design, args.output, _config_from_args(args))
    print(f"Wrote DyRoBeS model to {args.output}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from .analysis import analyze_rotor
    from .builder import rotor_from_layout

    design = load_design(args.design)
    cfg = _config_from_args(args)
    os.makedirs(args.outdir, exist_ok=True)

    res, rotor, layout = analyze_rotor(design, cfg)
    with open(os.path.join(args.outdir, "analysis.json"), "w") as fp:
        json.dump(res.to_dict(), fp, indent=2)
    export_dyrobes(design, os.path.join(args.outdir, "rotor.dyr"), cfg, layout=layout)
    try:
        rotor.save(os.path.join(args.outdir, "rotor.toml"))
    except Exception:
        pass
    print(f"Wrote analysis.json, rotor.dyr (and rotor.toml) to {args.outdir}/")
    print(
        f"  first critical: {res.first_critical_rpm:.0f} rpm | "
        f"stable={res.stable} separation_ok={res.separation_ok}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="compressor_rotor",
        description="Build a ROSS rotordynamic model from a radcomp design.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("analyze", help="run the rotordynamic screening")
    pa.add_argument("design", help="radcomp design JSON file")
    pa.add_argument("-o", "--output", help="write analysis JSON to this path")
    pa.add_argument("-s", "--structural", help="structural-config JSON override")
    pa.set_defaults(func=cmd_analyze)

    pd = sub.add_parser("dyrobes", help="export a DyRoBeS ASCII input file")
    pd.add_argument("design", help="radcomp design JSON file")
    pd.add_argument("-o", "--output", required=True, help="DyRoBeS file path (.dyr)")
    pd.add_argument("-s", "--structural", help="structural-config JSON override")
    pd.set_defaults(func=cmd_dyrobes)

    pb = sub.add_parser("build", help="analyze + DyRoBeS + rotor.toml into a folder")
    pb.add_argument("design", help="radcomp design JSON file")
    pb.add_argument("--outdir", default="rotor_out", help="output directory")
    pb.add_argument("-s", "--structural", help="structural-config JSON override")
    pb.set_defaults(func=cmd_build)
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
