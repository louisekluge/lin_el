"""Train the GP surrogate level for the laminate (lin_el.surrogate.GPLevel).

Design: a Sobol set in whitened coordinates z = L^-1 (theta - MAP), |z_i| <= --radius, with MAP and L (Cholesky
factor of the Laplace covariance) of the posterior of the level being emulated, mapped back and kept inside
the prior support. (Centring on the level-0 MAP instead puts the level-2 posterior at the edge of the box:
the coarse posteriors are shifted across the thin ridge by up to ~8 sds.) The outputs are those of FEM level
--level (observations and the three QoIs), and all of it uses build_problem's data and noise, i.e. exactly
the problem vr_run.py samples. Validation is on --n-test fresh points drawn from N(MAP, (radius/3)^2 C),
with errors reported relative to the noise sd (observations) and to the posterior spread (QoIs).

--target-level: the fine level of the hierarchy the GP will sit under, if different. A GP of level 0 used
below level 2 has to be accurate around the level-2 posterior too (that is where the AEM-corrected chain
goes), so the box then spans both MAPs, plus --radius on each side, and validation covers both posteriors.

    python scripts/train_gp.py                      # level 2, 256 points -> surrogate/gp_laminate_l2_n256.pkl
    python scripts/train_gp.py --level 0 --target-level 2      # -> surrogate/gp_laminate_l0_n256.pkl
    python scripts/train_gp.py --n-train 64

Train in the environment you sample in: the pickle stores an sklearn object.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
from scipy.stats import qmc

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from sklearn import __version__ as sklearn_version  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel  # noqa: E402

from lin_el.models import QOI_NAMES  # noqa: E402
from lin_el.problem import build_problem  # noqa: E402
from lin_el.sampling import laplace_covariance  # noqa: E402
from lin_el.surrogate import GPLevel  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--level", type=int, default=2, help="FEM level the GP imitates")
p.add_argument("--target-level", type=int, default=None,
               help="fine level of the hierarchy it will be used in, if different (box covers both posteriors)")
p.add_argument("--n-train", type=int, default=256, help="training points = fine solves (a power of 2 suits Sobol)")
p.add_argument("--radius", type=float, default=8.0, help="design box half-width in Laplace sds")
p.add_argument("--n-test", type=int, default=100)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--out", default=None, help="default: surrogate/gp_laminate_l<level>_n<n-train>.pkl")
args = p.parse_args()
out = args.out or os.path.join(_REPO_ROOT, "surrogate", f"gp_laminate_l{args.level}_n{args.n_train}.pkl")

t0 = time.time()
target = args.level if args.target_level is None else args.target_level
problem = build_problem(n_levels=max(args.level, target) + 1)
model = problem.levels[args.level]
import tinyDA as tda  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from lin_el.models import SHEAR_FACTOR  # noqa: E402

loglike = tda.GaussianLogLike(problem.data, problem.noise_sd ** 2 * np.eye(problem.data.size))


def find_map(m, start):
    neg = lambda t: -loglike.loglike(m(t)[0])  # noqa: E731
    x = start
    for _ in range(3):                                     # restarts: the simplex crawls along the ridge
        x = minimize(neg, x, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6)).x
    return x


centre = find_map(model, problem.map_estimate)
C = laplace_covariance(tda.Posterior(problem.prior, loglike, model), centre)
centre_target = centre if target == args.level else find_map(problem.levels[target], centre)
print(f"SHEAR_FACTOR {SHEAR_FACTOR}; level-{args.level} MAP {centre.round(3)}"
      + (f", level-{target} MAP {centre_target.round(3)}" if target != args.level else ""))
L = np.linalg.cholesky(C)
lower, upper = np.array([50.0, 0.1]), np.array([100.0, 50.1])
print(f"problem built in {time.time() - t0:.0f} s; MAP {centre}, Laplace sd {np.sqrt(np.diag(C))}")


def inside(theta):
    return np.all((theta > lower) & (theta < upper), axis=1)


def evaluate(thetas):
    rows = []
    for t in thetas:
        o, q = model(t)
        rows.append(np.concatenate([o, q]))
    return np.array(rows)


# --- design -----------------------------------------------------------------------------------
z_target = np.linalg.solve(L, centre_target - centre)     # 0 unless --target-level differs
z_lo = np.minimum(0.0, z_target) - args.radius
z_hi = np.maximum(0.0, z_target) + args.radius
print(f"design box in whitened coordinates: [{z_lo[0]:.1f}, {z_hi[0]:.1f}] x [{z_lo[1]:.1f}, {z_hi[1]:.1f}]")
z = qmc.scale(qmc.Sobol(d=2, seed=args.seed).random(args.n_train), z_lo, z_hi)
X_theta = centre + z @ L.T
keep = inside(X_theta)
X_theta, z = X_theta[keep], z[keep]
print(f"{len(z)} of {args.n_train} design points inside the prior support")

t0 = time.time()
Y = evaluate(X_theta)
print(f"{len(z)} solves on level {args.level}: {time.time() - t0:.0f} s")
n_obs = problem.data.size

# --- fit --------------------------------------------------------------------------------------
kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=[3.0, 3.0], length_scale_bounds=(0.05, 1e3), nu=2.5)
          + WhiteKernel(1e-8, (1e-12, 1e-4)))
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=args.seed)
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    gp.fit(z, Y)
print(f"fit {time.time() - t0:.0f} s: {gp.kernel_}")

with open(out, "wb") as fh:
    pickle.dump(dict(gp=gp, centre=centre, L=L, n_obs=n_obs, level=args.level, radius=args.radius,
                     target_level=target, box=[z_lo.tolist(), z_hi.tolist()],
                     shear_factor=SHEAR_FACTOR,
                     qoi_names=list(QOI_NAMES), sklearn_version=sklearn_version, X=X_theta, Y=Y), fh)
print(f"saved {out}")

# --- validation -------------------------------------------------------------------------------
rng = np.random.default_rng(args.seed + 100)
T = []
while len(T) < args.n_test:
    c = centre if len(T) % 2 == 0 else centre_target        # alternate: both posteriors
    t = c + (args.radius / 3) * (L @ rng.standard_normal(2))
    if inside(t[None])[0]:
        T.append(t)
T = np.array(T)
Y_true = evaluate(T)
surrogate = GPLevel(out)
Y_gp = surrogate.predict(T)
t0 = time.perf_counter()
for t in T[:50]:
    surrogate(t)
t_gp = (time.perf_counter() - t0) / 50

err = Y_gp - Y_true
obs_err = np.abs(err[:, :n_obs]) / problem.noise_sd
print(f"\nvalidation on {len(T)} points from N(MAP, ({args.radius / 3:.1f})^2 C)" + (f" around both MAPs (levels {args.level} and {target})" if target != args.level else "") + ":")
print(f"  observations: |error| / noise sd   median {np.median(obs_err):.2e}   max {obs_err.max():.2e}")
print(f"  log-likelihood error, max over points: "
      f"{np.max(np.abs(np.sum((problem.data - Y_gp[:, :n_obs]) ** 2 - (problem.data - Y_true[:, :n_obs]) ** 2, axis=1)) / (2 * problem.noise_sd ** 2)):.2e}")
spread = Y_true[:, n_obs:].std(axis=0)
for k, name in enumerate(QOI_NAMES):
    e = np.abs(err[:, n_obs + k])
    print(f"  {name:15s} |error| median {np.median(e):.2e}  max {e.max():.2e}   (spread over the test points {spread[k]:.2e})")
print(f"  GP evaluation {t_gp * 1e3:.2f} ms per call")
