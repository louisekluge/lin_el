"""Variance analysis of the laminate runs: two-level, three-level and GP hierarchies side by side.

One column per hierarchy, against the subchain length J: the variance of every term of the multilevel
estimator, and each term's Var/ESS, which add up to the squared multilevel SE, compared with the fine
chain's (ratio printed at each point). See analysis_tools.plot_variance.

    python scripts/plot_el_variance.py --indir results/el_sweep_sf2
    python scripts/plot_el_variance.py --indir results/el_sweep_sf2 --configs "_rand(_noaem)?$" --qoi compliance
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import analysis_tools as at  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--indir", default=os.path.join(at.RESULTS, "el_sweep_sf2"))
p.add_argument("--qoi", default="tip_deflection")
p.add_argument("--configs", default=r"_rand$", help="regex on the configuration names")
p.add_argument("--out", default=None)
args = p.parse_args()

runs = at.load_el_sweep(args.indir)
if not runs:
    raise SystemExit(f"no vr_*.npz in {args.indir}")
at.run_table(runs)
print()
at.term_table(at.group(runs, args.configs), args.qoi)
fig = at.plot_variance(runs, args.qoi, configs=args.configs)
out = args.out or os.path.join(args.indir, f"el_variance_{args.qoi}.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"\nwrote {out}")
