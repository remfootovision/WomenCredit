"""ETAS demo: covariate-dependent excitation that CLEARLY works, on public data.

Temporal marked Hawkes (ETAS) on a USGS earthquake catalog. Each event k has a covariate
M_k (magnitude). The excitation (productivity) of event k is kappa(M_k) = A * exp(a*(M_k-M0)):

    lambda(t) = mu + sum_{t_k < t} A*exp(a*(M_k - M0)) * omega * exp(-omega*(t - t_k))

We compare two nested models by maximum likelihood:
  - M0 (no covariate):   a = 0  -> every event has the same productivity A
  - M1 (covariate):      a free -> productivity grows with magnitude

If the covariate matters, M1 has a much higher log-likelihood and a strongly positive a
(the Utsu productivity law). This is the canonical case where feature-dependent excitation
is real and large -- the contrast with the WSL football result (where role already captures
the signal and covariates add nothing) is the point.

Usage: python -I fit_etas.py /path/to/catalog.csv
"""
import sys
import numpy as np
from scipy.optimize import minimize

M0_REF = 3.0  # reference (minimum) magnitude


def load(path):
    t, m = [], []
    with open(path) as f:
        header = f.readline().strip().split(",")
        it, im = header.index("time"), header.index("mag")
        for line in f:
            parts = line.rstrip("\n").split(",")
            try:
                ts = np.datetime64(parts[it].replace("Z", ""))
                mag = float(parts[im])
            except (ValueError, IndexError):
                continue
            t.append(ts); m.append(mag)
    order = np.argsort(t)
    t = np.array(t)[order]; m = np.array(m)[order]
    days = (t - t[0]) / np.timedelta64(1, "D")
    return days.astype(np.float64), m.astype(np.float64)


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def neg_loglik(params, tt, gg, T, dt, fix_a0=False):
    mu = _softplus(params[0])
    A = _softplus(params[1])
    omega = _softplus(params[2])
    a = 0.0 if fix_a0 else params[3]
    g = np.exp(a * gg)  # productivity multiplier per event, kappa/A

    # closed-form recursion S_i = sum_{k<i} g_k exp(-omega (t_i - t_k))
    N = tt.shape[0]
    decay = np.exp(-omega * dt)        # dt[i] = tt[i]-tt[i-1], dt[0]=0
    S = np.empty(N)
    s = 0.0
    for i in range(N):
        s = decay[i] * s               # bring forward previous events
        S[i] = s
        s = s + g[i]                   # include event i for the next step
    lam = mu + A * omega * S
    comp = mu * T + (A * g * (1.0 - np.exp(-omega * (T - tt)))).sum()
    ll = np.log(lam + 1e-12).sum() - comp
    return -ll


def fit(tt, gg, T, dt, fix_a0):
    x0 = np.array([-1.0, -1.0, 1.0, 0.5])
    res = minimize(neg_loglik, x0, args=(tt, gg, T, dt, fix_a0),
                   method="Nelder-Mead", options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-6})
    p = res.x
    mu = _softplus(p[0]); A = _softplus(p[1]); omega = _softplus(p[2])
    a = 0.0 if fix_a0 else p[3]
    return dict(mu=mu, A=A, omega=omega, a=a, ll=-res.fun)


def main():
    path = sys.argv[1]
    days, mag = load(path)
    N = len(days)
    T = float(days[-1]) + 1e-6
    tt = days
    gg = mag - M0_REF
    dt = np.empty(N); dt[0] = 0.0; dt[1:] = np.diff(tt)
    print(f"catalog: {N} events over {T:.0f} days, mag {mag.min():.1f}-{mag.max():.1f} "
          f"(ref M0={M0_REF})\n", flush=True)

    print("Fitting M0 (magnitude-independent excitation, a=0) ...", flush=True)
    r0 = fit(tt, gg, T, dt, fix_a0=True)
    print("Fitting M1 (magnitude-dependent excitation, a free) ...", flush=True)
    r1 = fit(tt, gg, T, dt, fix_a0=False)

    print("\n==== Results (per-event log-likelihood, higher = better) ====")
    print(f"{'model':40s}{'LL/N':>12s}{'a (Utsu exp)':>14s}")
    print(f"{'M0  no covariate (a=0)':40s}{r0['ll']/N:12.4f}{r0['a']:14.3f}")
    print(f"{'M1  magnitude-dependent excitation':40s}{r1['ll']/N:12.4f}{r1['a']:14.3f}")
    dll = (r1['ll'] - r0['ll']) / N
    # likelihood-ratio test (1 dof): 2*(ll1 - ll0) ~ chi2_1
    lr = 2.0 * (r1['ll'] - r0['ll'])
    print(f"\nΔ LL/N (covariate - none) = {dll:+.4f}")
    print(f"Likelihood-ratio stat = {lr:.1f}  (chi2_1; >10.8 => p<0.001)")
    print(f"productivity multiplier per +1 magnitude = exp(a) = {np.exp(r1['a']):.2f}x")
    verdict = "covariate STRONGLY improves excitation" if dll > 0.01 and r1['a'] > 0.2 \
        else "covariate adds little"
    print(f"==> {verdict}")
    print(f"\n(fitted M1: mu={r1['mu']:.3f}/day, A={r1['A']:.3f}, omega={r1['omega']:.3f}/day)")


if __name__ == "__main__":
    main()
