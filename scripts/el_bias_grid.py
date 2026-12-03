"""Discretisation bias of the laminate posterior mean, by quadrature on a parameter grid (no MCMC).

For every level l = 0 .. ref the posterior mean of the tip deflection is computed by quadrature:

    E_l[Q_l] = sum_i w_l(theta_i) Q_l(theta_i) / sum_i w_l(theta_i),   w_l = exp(loglike_l) * prior,

on one n x n grid shared by all levels. With two parameters this is cheap and exact up to quadrature
error. The grid is uniform in whitened coordinates z = L^-1 (theta - MAP_c), with L from the Laplace
approximation of the level-c posterior (--centre-level), |z_i| <= --radius: the posterior is a thin ridge
(corr ~ -0.97), and in z the grid follows it. The coarse posteriors are shifted across that ridge (level 0 by
~7 Laplace sds in the narrow direction), so the box spans the MAPs of all levels 0..c, plus the radius on
each side. The prior is uniform, so it only cuts the grid to the box.

Bias against the reference level (default 4: finer than every level we sample on, coarser than the data
model, which is level 5), split into its two sources:

    total       E_l[Q_l]   - E_ref[Q_ref]      what the estimator on finest level l is off by
    QoI         E_ref[Q_l] - E_ref[Q_ref]      same posterior, coarse QoI
    posterior   E_l[Q_ref] - E_ref[Q_ref]      coarse posterior, fine QoI

Quadrature error is estimated by repeating everything on every second grid point (spacing doubled), and the
weight on the grid's outer ring shows whether the radius is wide enough.

    python scripts/el_bias_grid.py --plan
    python scripts/el_bias_grid.py --jobs 6                          # ref level 4, 41 x 41
    python scripts/el_bias_grid.py --jobs 6 --ref-level 5            # reference = data-model mesh, ~6 h CPU
    python scripts/el_bias_grid.py --replot results/el_bias/bias_ref4_n41.npz

Writes results/el_bias/bias_ref<ref>_n<n>.npz (grid, loglike and QoIs per level, all means) and a .png.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

SOLVE_SECONDS = [0.003, 0.012, 0.08, 0.5, 2.5, 10.6]       # measured per level, one core
LOWER, UPPER = np.array([50.0, 0.1]), np.array([100.0, 50.1])
QOI_NAMES = ("tip_deflection", "mean_von_mises", "compliance")


# ---------------------------------------------------------------------------------------------
# Worker: one hierarchy per process (dolfinx objects cannot be pickled)
# ---------------------------------------------------------------------------------------------

_W = {}


def _init_worker(ref_level, data, noise_sd):
    from lin_el.models import build_hierarchy
    levels, _ = build_hierarchy(n_levels=ref_level + 1, data_refinements=ref_level)
    _W.update(levels=levels, data=data, noise_sd=noise_sd)


def _solve_point(theta):
    ll, q = [], []
    for m in _W["levels"]:
        o, qq = m(theta)
        ll.append(-0.5 * np.sum((_W["data"] - o) ** 2) / _W["noise_sd"] ** 2)
        q.append(qq)
    return np.array(ll), np.array(q)


# ---------------------------------------------------------------------------------------------
# Quadrature
# ---------------------------------------------------------------------------------------------

def posterior_means(ll, qoi, mask):
    """All quantities of the bias split from loglikes (n_pts, L) and QoIs (n_pts, L, q) on the points in mask."""
    ll, qoi = ll[mask], qoi[mask]
    w = np.exp(ll - ll.max(axis=0))
    w /= w.sum(axis=0)                                     # (n_pts, L): posterior weights per level
    ref = ll.shape[1] - 1
    own = np.einsum("pl,plq->lq", w, qoi)                  # E_l[Q_l]
    qoi_only = np.einsum("p,plq->lq", w[:, ref], qoi)      # E_ref[Q_l]
    post_only = np.einsum("pl,pq->lq", w, qoi[:, ref])     # E_l[Q_ref]
    sd_ref = np.sqrt(np.einsum("p,pq->q", w[:, ref], (qoi[:, ref] - own[ref]) ** 2))
    return dict(own=own, qoi_only=qoi_only, post_only=post_only, sd_ref=sd_ref)


def plot(res, path, qoi_index=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = qoi_index
    h = res["h"][:-1]
    m, m2 = res["means"], res["means_coarse_grid"]
    ref = m["own"][-1, k]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, lab, st in (("own", "total  $|E_\\ell[Q_\\ell] - E_{ref}[Q_{ref}]|$", "o-"),
                         ("qoi_only", "QoI  $|E_{ref}[Q_\\ell] - E_{ref}[Q_{ref}]|$", "s--"),
                         ("post_only", "posterior  $|E_\\ell[Q_{ref}] - E_{ref}[Q_{ref}]|$", "^:")):
        ax[0].loglog(h, np.abs(m[key][:-1, k] - ref), st, label=lab)
    quad = np.max(np.abs(m["own"][:, k] - m2["own"][:, k]))
    ax[0].axhline(max(quad, 1e-300), color="0.5", lw=0.8, ls="-.", label=f"quadrature error estimate ({quad:.0e})")
    ax[0].axhline(res["means"]["sd_ref"][k], color="0.3", lw=0.8, label="posterior sd of Q (reference)")
    y0 = np.abs(m["own"][0, k] - ref)
    ax[0].loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=0.8, label="$h^2$")
    ax[0].set_xlabel("mesh size $h_\\ell$ (= 3 / $n_x$)")
    ax[0].set_ylabel(f"bias of the posterior mean of {QOI_NAMES[k]}")
    ax[0].set_title(f"(a) bias against level {res['ref_level']}", loc="left", fontsize=10)
    ax[0].legend(fontsize=7)
    ax[0].grid(True, which="both", alpha=0.25)

    lv = np.arange(len(res["h"]))
    ax[1].errorbar(lv, m["own"][:, k], yerr=np.abs(m["own"][:, k] - m2["own"][:, k]), fmt="o-", capsize=3,
                   label="$E_\\ell[Q_\\ell]$")
    ax[1].axhline(res["q_true"][k], color="C3", lw=0.8, ls="--", label="$Q(\\theta^*)$ on the data model (differs from the posterior mean by data noise)")
    ax[1].set_xticks(lv, [f"{l}\n{50 * 2 ** l}x{10 * 2 ** l}" for l in lv])
    ax[1].set_xlabel("level $\\ell$")
    ax[1].set_ylabel(f"posterior mean of {QOI_NAMES[k]}")
    ax[1].set_title("(b) posterior mean per level (error bars: quadrature estimate)", loc="left", fontsize=10)
    ax[1].legend(fontsize=7)
    ax[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def report(res, qoi_index=0):
    k = qoi_index
    m, m2 = res["means"], res["means_coarse_grid"]
    ref = m["own"][-1, k]
    print(f"\n{QOI_NAMES[k]}: reference E_{res['ref_level']}[Q] = {ref:.8f}, posterior sd {m['sd_ref'][k]:.3e}, "
          f"Q(theta_true) on the data model {res['q_true'][k]:.8f}")
    print(f"{'level':>5} {'h':>7} {'E_l[Q_l]':>13} {'total bias':>11} {'QoI part':>11} {'posterior':>11} "
          f"{'bias / sd':>9} {'quad. err':>9}")
    for l in range(len(res["h"])):
        print(f"{l:5d} {res['h'][l]:7.4f} {m['own'][l, k]:13.8f} {m['own'][l, k] - ref:+11.3e} "
              f"{m['qoi_only'][l, k] - ref:+11.3e} {m['post_only'][l, k] - ref:+11.3e} "
              f"{(m['own'][l, k] - ref) / m['sd_ref'][k]:+9.3f} {abs(m['own'][l, k] - m2['own'][l, k]):9.1e}")
    print(f"largest posterior weight on the grid's outer ring, relative to the peak: {res['edge_weight']:.1e} "
          "(should be tiny, below ~1e-6; otherwise increase --radius)")


def load(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    unpack = lambda prefix: {k: d[f"{prefix}__{k}"] for k in ("own", "qoi_only", "post_only", "sd_ref")}  # noqa: E731
    return dict(h=d["h"], q_true=d["q_true"], ref_level=meta["ref_level"], edge_weight=meta["edge_weight"],
                means=unpack("fine"), means_coarse_grid=unpack("coarse"))


# ---------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref-level", type=int, default=4)
    p.add_argument("--n", type=int, default=41, help="grid points per dimension (odd, so every 2nd point is a grid)")
    p.add_argument("--radius", type=float, default=7.0,
                   help="margin around the levels' MAPs, in Laplace sds of the centre level")
    p.add_argument("--centre-level", type=int, default=2, help="level whose MAP and Laplace fix the grid")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--outdir", default=os.path.join(_REPO_ROOT, "results", "el_bias"))
    p.add_argument("--qoi", default="tip_deflection", choices=QOI_NAMES)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--replot", default=None, help="an existing bias_*.npz: print and plot only")
    args = p.parse_args()
    k = QOI_NAMES.index(args.qoi)

    if args.replot:
        res = load(args.replot)
        report(res, k)
        plot(res, args.replot[:-4] + f"_{args.qoi}.png", k)
        return

    if args.n % 2 == 0:
        raise SystemExit("--n must be odd")
    per_point = sum(SOLVE_SECONDS[: args.ref_level + 1])
    print(f"grid {args.n} x {args.n} = {args.n ** 2} points, levels 0..{args.ref_level}: ~{per_point:.1f} s per point, "
          f"~{args.n ** 2 * per_point / 3600:.1f} core-hours, ~{args.n ** 2 * per_point / 60 / args.jobs:.0f} min "
          f"with {args.jobs} jobs (plus a few minutes of setup)")
    if args.plan:
        return

    from scipy.optimize import minimize

    import tinyDA as tda
    from lin_el.models import SHEAR_FACTOR
    from lin_el.problem import build_problem
    from lin_el.sampling import laplace_covariance

    t0 = time.time()
    problem = build_problem(n_levels=args.centre_level + 1)
    cov = problem.noise_sd ** 2 * np.eye(problem.data.size)
    loglike_c = tda.GaussianLogLike(problem.data, cov)
    post_c = tda.Posterior(problem.prior, loglike_c, problem.levels[args.centre_level])
    neg = lambda t: -loglike_c.loglike(problem.levels[args.centre_level](t)[0])  # noqa: E731
    map_c = problem.map_estimate
    for _ in range(3):                                     # restart: the simplex crawls along the ridge
        map_c = minimize(neg, map_c, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6)).x
    C = laplace_covariance(post_c, map_c)
    L = np.linalg.cholesky(C)
    print(f"setup {time.time() - t0:.0f} s; level-{args.centre_level} MAP {map_c.round(3)}, "
          f"Laplace sd {np.sqrt(np.diag(C)).round(3)}, SHEAR_FACTOR {SHEAR_FACTOR}")

    # MAPs of the coarser levels (cheap), so the grid covers every level's posterior
    maps = {args.centre_level: map_c}
    for l in range(args.centre_level):
        m = problem.levels[l]
        f_l = lambda t, m=m: -loglike_c.loglike(m(t)[0])  # noqa: E731
        x = map_c
        for _ in range(3):
            x = minimize(f_l, x, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6)).x
        maps[l] = x
    L_inv = np.linalg.inv(L)
    z_maps = np.array([L_inv @ (maps[l] - map_c) for l in sorted(maps)])
    z_lo, z_hi = z_maps.min(axis=0) - args.radius, z_maps.max(axis=0) + args.radius
    for l in sorted(maps):
        print(f"  level {l} MAP {maps[l].round(3)}  (z = {z_maps[l].round(2)})")
    print(f"grid box in z: [{z_lo[0]:.1f}, {z_hi[0]:.1f}] x [{z_lo[1]:.1f}, {z_hi[1]:.1f}]")

    za = np.linspace(z_lo[0], z_hi[0], args.n)
    zb = np.linspace(z_lo[1], z_hi[1], args.n)
    Z = np.stack(np.meshgrid(za, zb, indexing="ij"), axis=-1).reshape(-1, 2)
    theta = map_c + Z @ L.T
    inside = np.all((theta > LOWER) & (theta < UPPER), axis=1)
    todo = np.where(inside)[0]
    print(f"{len(todo)} of {len(theta)} grid points inside the prior support")

    n_lev = args.ref_level + 1
    ll = np.full((len(theta), n_lev), -np.inf)
    qoi = np.full((len(theta), n_lev, 3), np.nan)
    t0 = time.time()
    init = (args.ref_level, problem.data, problem.noise_sd)
    if args.jobs == 1:
        _init_worker(*init)
        results = map(_solve_point, theta[todo])
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.jobs, initializer=_init_worker, initargs=init)
        results = pool.imap(_solve_point, theta[todo], chunksize=4)
    step = max(1, len(todo) // 20)
    for j, (i, (l_i, q_i)) in enumerate(zip(todo, results)):
        ll[i], qoi[i] = l_i, q_i
        if (j + 1) % step == 0:
            el = time.time() - t0
            print(f"  {j + 1}/{len(todo)} points, {el / 60:.1f} min, ~{el / (j + 1) * (len(todo) - j - 1) / 60:.0f} min left",
                  flush=True)
    if args.jobs > 1:
        pool.close()
        pool.join()

    # quadrature on the full grid and on every second point
    grid_idx = np.arange(len(theta)).reshape(args.n, args.n)
    coarse = np.zeros(len(theta), bool)
    coarse[grid_idx[::2, ::2].ravel()] = True
    means = posterior_means(ll, qoi, inside)
    means2 = posterior_means(ll, qoi, inside & coarse)
    ring = np.zeros((args.n, args.n), bool)
    ring[[0, -1], :] = ring[:, [0, -1]] = True
    ring = ring.ravel() & inside
    w_max = np.max(ll[inside], axis=0)
    edge_per_level = np.max(np.exp(ll[ring] - w_max), axis=0) if ring.any() else np.zeros(n_lev)
    edge = float(edge_per_level.max())

    h = np.array([3.0 / (50 * 2 ** l) for l in range(n_lev)])
    q_true = np.asarray(problem.qoi_true, dtype=float)
    res = dict(h=h, q_true=q_true, ref_level=args.ref_level, edge_weight=edge, means=means, means_coarse_grid=means2)

    os.makedirs(args.outdir, exist_ok=True)
    stem = os.path.join(args.outdir, f"bias_ref{args.ref_level}_n{args.n}")
    np.savez(stem + ".npz", theta=theta, z=Z, inside=inside, loglike=ll, qoi=qoi, h=h, q_true=q_true,
             map_centre=map_c, laplace_cov=C, data=problem.data, edge_per_level=edge_per_level,
             maps=np.array([maps[l] for l in sorted(maps)]),
             **{f"fine__{k_}": v for k_, v in means.items()}, **{f"coarse__{k_}": v for k_, v in means2.items()},
             meta=np.array(json.dumps(dict(ref_level=args.ref_level, n=args.n, radius=args.radius,
                                           centre_level=args.centre_level, edge_weight=edge, qoi_names=QOI_NAMES,
                                           shear_factor=SHEAR_FACTOR, runtime_seconds=time.time() - t0))))
    print(f"saved {stem}.npz")
    report(res, k)
    plot(res, stem + f"_{args.qoi}.png", k)


if __name__ == "__main__":
    main()
