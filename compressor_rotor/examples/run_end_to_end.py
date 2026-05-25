"""End-to-end design suite: radcomp aerodynamic design -> ROSS rotordynamics.

Runs the seven benchmark duties through the full harness:

  duty -> radcompressor.design_compressor -> design JSON
       -> compressor_rotor.analyze_rotor   -> critical speeds / stability
       -> compressor_rotor.export_dyrobes  -> DyRoBeS .dyr

and prints a single combined table.  Aerodynamically infeasible duties (flagged
by the radcomp validity checks) are reported honestly and skip the rotor stage.

Run from the ross repository root (so both ``radcompressor`` and
``compressor_rotor`` import):

    python -m compressor_rotor.examples.run_end_to_end --outdir e2e_out
"""

from __future__ import annotations

import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")

# The exact seven benchmark duties (SI; temperatures in deg C).
DUTIES = [
    dict(name="case1_co2_PR3.48", fluid="CO2", m=115.5, speed_rpm=32000,
         p_in=7.4e6, t_in=31.1, pr_target=3.48, n_stages=1),
    dict(name="case2_co2_PR1.82", fluid="CO2", m=3.53, speed_rpm=75000,
         p_in=7.687e6, t_in=32.15, pr_target=1.821256667, n_stages=1),
    dict(name="case3_co2_PR1.5", fluid="CO2", m=15.8, speed_rpm=27400,
         p_in=7.6e6, t_in=37.0, pr_target=1.5, n_stages=1),
    dict(name="case4_argon_PR2", fluid="argon", m=17.0, speed_rpm=12000,
         p_in=1.5e6, t_in=320.0, pr_target=2.0, n_stages=4),
    dict(name="case5_air_PR5", fluid="air", m=250.0, speed_rpm=6500,
         p_in=3.0e6, t_in=320.0, pr_target=5.0, n_stages=8),
    dict(name="case6_water_PR2", fluid="water", m=0.94, speed_rpm=23000,
         p_in=0.054e6, t_in=87.0, pr_target=2.0, n_stages=2),
    dict(name="case7_water_PR10", fluid="water", m=2.8, speed_rpm=34500,
         p_in=0.1e6, t_in=100.0, pr_target=10.0, n_stages=4),
]

HEAD = (
    f"{'case':<18}{'fluid':<7}{'st':>3}{'PR/target':>12}{'eff':>7}"
    f"{'1stCrit':>9}{'stable':>8}{'sepOK':>7}{'verdict':>14}"
)


def run(outdir: str) -> None:
    from radcompressor.multistage import DutySpec, design_compressor
    from radcompressor.io_json import save_design
    from compressor_rotor import analyze_rotor, export_dyrobes

    os.makedirs(outdir, exist_ok=True)
    print(HEAD)
    print("-" * len(HEAD))

    for duty in DUTIES:
        spec = DutySpec(t_in_unit="C", **duty)
        t0 = time.time()
        design = design_compressor(spec)
        d = design.to_dict()
        n_valid = sum(1 for s in design.stages if s.performance.valid)
        aero_ok = design.converged and n_valid == spec.n_stages

        case_dir = os.path.join(outdir, duty["name"])
        os.makedirs(case_dir, exist_ok=True)
        save_design(design, os.path.join(case_dir, "design.json"))

        pr_str = f"{design.pr_total:5.2f}/{spec.pr_target:<5.2f}"
        eff_str = f"{design.eff_total:5.3f}" if design.eff_total == design.eff_total else "  -  "

        if not aero_ok:
            verdict = f"AERO {n_valid}/{spec.n_stages} stg"
            print(
                f"{duty['name']:<18}{duty['fluid']:<7}{spec.n_stages:>3}{pr_str:>12}"
                f"{eff_str:>7}{'-':>9}{'-':>8}{'-':>7}{verdict:>14}"
            )
            continue

        # rotor stage
        try:
            res, rotor, layout = analyze_rotor(d)
            export_dyrobes(d, os.path.join(case_dir, "rotor.dyr"), layout=layout)
            import json
            with open(os.path.join(case_dir, "rotor_analysis.json"), "w") as fp:
                json.dump(res.to_dict(), fp, indent=2)
            verdict = "OK" if (res.stable and res.separation_ok) else "ROTOR check"
            print(
                f"{duty['name']:<18}{duty['fluid']:<7}{spec.n_stages:>3}{pr_str:>12}"
                f"{eff_str:>7}{res.first_critical_rpm:>9.0f}"
                f"{str(res.stable):>8}{str(res.separation_ok):>7}{verdict:>14}"
            )
        except Exception as exc:  # rotor build/analysis failure
            print(
                f"{duty['name']:<18}{duty['fluid']:<7}{spec.n_stages:>3}{pr_str:>12}"
                f"{eff_str:>7}{'-':>9}{'-':>8}{'-':>7}{'ROTOR err':>14}"
            )
        _ = time.time() - t0

    print("-" * len(HEAD))
    print(f"Artifacts written under {outdir}/<case>/  (design.json, rotor.dyr, rotor_analysis.json)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run the 7-case end-to-end design suite.")
    p.add_argument("--outdir", default="e2e_out", help="output directory")
    args = p.parse_args(argv)
    run(args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
