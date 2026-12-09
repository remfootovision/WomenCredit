"""ETAS in the project's own framework: openhawkes.models.HawkesMarkMLE.

Same earthquake experiment as fit_etas.py, but fitted with the library's per-event-mark
Hawkes class (magnitude as the mark). Shows the framework recovers the Utsu productivity law
(a > 0) and that the mark strongly improves the fit -- the "covariate-dependent excitation
works where the covariate is informative" brick, inside the same codebase as the football model.

Usage: python -I fit_etas_framework.py /abs/path/catalog.csv
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openhawkes.models import HawkesMarkMLE

M0_REF = 3.0


def load(path):
    t, m = [], []
    with open(path) as f:
        h = f.readline().strip().split(",")
        it, im = h.index("time"), h.index("mag")
        for line in f:
            p = line.rstrip("\n").split(",")
            try:
                ts = np.datetime64(p[it].replace("Z", "")); mag = float(p[im])
            except (ValueError, IndexError):
                continue
            t.append(ts); m.append(mag)
    o = np.argsort(t); t = np.array(t)[o]; m = np.array(m)[o]
    days = (t - t[0]) / np.timedelta64(1, "D")
    return days.astype(np.float64), m.astype(np.float64)


def fit(times, types, marks, T, fix_mark):
    model = HawkesMarkMLE(nb_types=1)
    with torch.no_grad():
        model._omega.fill_(2.0)
    opt = torch.optim.LBFGS(model.parameters(), lr=0.3, max_iter=200,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        nll = -model(times, types, marks, T, fix_mark=fix_mark)
        nll.backward()
        return nll

    opt.step(closure)
    with torch.no_grad():
        ll = model(times, types, marks, T, fix_mark=fix_mark).item()
        a = 0.0 if fix_mark else model.a.item()
        omega = torch.nn.functional.softplus(model._omega).item()
        mu = torch.nn.functional.softplus(model._mu).item()
    return dict(ll=ll, a=a, omega=omega, mu=mu)


def main():
    days, mag = load(sys.argv[1])
    N = len(days)
    T = float(days[-1]) + 1e-6
    times = torch.tensor(days, dtype=torch.float64)
    types = torch.zeros(N, dtype=torch.long)
    marks = torch.tensor(mag - M0_REF, dtype=torch.float64)
    # use double precision throughout for the long recursion
    torch.set_default_dtype(torch.float64)
    print(f"catalog: {N} events, mag {mag.min():.1f}-{mag.max():.1f}, horizon {T:.0f} days\n",
          flush=True)

    print("Fitting M0 (mark-independent, a=0) ...", flush=True)
    r0 = fit(times, types, marks, T, fix_mark=True)
    print("Fitting M1 (magnitude mark, a free) ...", flush=True)
    r1 = fit(times, types, marks, T, fix_mark=False)

    print("\n==== HawkesMarkMLE (openhawkes) results ====")
    print(f"{'model':34s}{'LL/N':>12s}{'a':>10s}")
    print(f"{'M0 mark-independent (a=0)':34s}{r0['ll']/N:12.4f}{r0['a']:10.3f}")
    print(f"{'M1 magnitude-marked excitation':34s}{r1['ll']/N:12.4f}{r1['a']:10.3f}")
    lr = 2.0 * (r1['ll'] - r0['ll'])
    print(f"\nΔ LL/N = {(r1['ll']-r0['ll'])/N:+.4f}   LR stat = {lr:.1f} (chi2_1)")
    print(f"productivity x per +1 magnitude = exp(a) = {np.exp(r1['a']):.2f}")
    print(f"(fitted: mu={r1['mu']:.3f}/day, omega={r1['omega']:.3f}/day)")


if __name__ == "__main__":
    main()
