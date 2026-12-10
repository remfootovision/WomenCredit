"""Reviewer ask #2: do the conclusions survive a richer kernel?

The body uses a single exponential kernel and admits two plausible timescales. Here we fit a
SUM-OF-TWO-EXPONENTIALS kernel and check that (a) the attribution D_OUT still matches real
per-touch xG, and (b) the extra timescale, while it may improve the fit, does not change the
role-to-danger ordering. We keep a SHARED excitation matrix alpha and a two-component normalised
kernel

    phi(t) = w * b1 * exp(-b1 t) + (1-w) * b2 * exp(-b2 t),   each component integrates to 1,

so the branching integral of role j into role i is still exactly alpha_ij: the descendant matrix
D = B(I-B)^{-1} is unchanged in form, and only the temporal shape of the excitation is enriched.
We fit both the one- and two-exponential kernels with the same optimiser on the pooled match-long
WSL corpus and compare per-event log-likelihood and the attribution's agreement with xG.

CPU by default. Usage: python -I 22_kernel_sumexp.py
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline import positions as pos
from pipeline import timelines as tl
from pipeline import statsbomb_io as sb
from openhawkes.utils import fill_tril, event_batching
from openhawkes.inference import fit_hawkes

SEASON = "2020/2021"
TEAMS = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
         "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC",
         "Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
MATCH_CAP = int(os.environ.get("MATCH_CAP", "12"))
DEV = torch.device("cpu")
torch.set_num_threads(max(1, (os.cpu_count() or 2)))
OUT = pos.OUTCOME_DIM - 1
NR = pos.N_ROLES
D = pos.N_TYPES
L1 = 2.0
EPOCHS = 600
LR = 0.05
torch.manual_seed(0)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


class HawkesSumExp(nn.Module):
    """Multivariate Hawkes with a normalised sum-of-K-exponentials kernel and shared alpha.
    Timescales 1/beta are bounded to a burst range [TAU_MIN, TAU_MAX] seconds so no component can
    degenerate into a near-constant (match-long) tail that merely inflates alpha."""
    TAU_MIN = 0.3
    TAU_MAX = 30.0

    def __init__(self, nb_types, n_comp=2):
        super().__init__()
        self.D = nb_types; self.K = n_comp
        self.gamma = nn.Parameter(torch.full((nb_types, nb_types), -2.0))  # alpha = sigmoid(gamma)
        self.logmu = nn.Parameter(torch.full((nb_types,), -2.0))
        self.logb = nn.Parameter(torch.zeros(n_comp))                      # -> bounded tau via sigmoid
        self.wlogit = nn.Parameter(torch.zeros(n_comp))                    # softmax -> mixture weights

    @property
    def alpha(self):
        return torch.sigmoid(self.gamma)

    def betas(self):
        tau = self.TAU_MIN + (self.TAU_MAX - self.TAU_MIN) * torch.sigmoid(self.logb)
        return 1.0 / tau

    def forward(self, event_times, event_types, mask, t0, t1):
        dev = event_times.device
        S, N = event_times.shape
        mu = torch.nn.functional.softplus(self.logmu)
        alpha = self.alpha.unsqueeze(0).repeat(S, 1, 1)
        betas = self.betas()                                            # (K,) bounded burst rates
        w = torch.softmax(self.wlogit, dim=0)                            # (K,)
        t0 = t0.reshape(S, 1); t1 = t1.reshape(S, 1)

        dt = event_times[:, :, None] - event_times[:, None]
        dt = fill_tril(dt, -1) * mask.unsqueeze(2)
        row = event_types.unsqueeze(2).expand(S, N, N)
        col = event_types.unsqueeze(1).expand(S, N, N)
        batch = torch.arange(S, device=dev).view(S, 1, 1).expand(-1, N, N)
        a_vals = alpha[batch, row, col]

        # normalised sum-of-exponentials kernel: sum_k w_k b_k exp(-b_k dt)
        kernel = torch.zeros_like(dt)
        for k in range(self.K):
            kernel = kernel + w[k] * betas[k] * torch.exp(-betas[k] * dt)
        kernel = kernel * mask.unsqueeze(2)
        excitation = fill_tril(a_vals * kernel, -1).sum(2)
        lam = mu[event_types] * mask + excitation
        log_int = (torch.log(lam.clamp_min(1e-15)) * mask).sum(1)

        Tm = (t1 - t0).squeeze(-1)
        comp_base = Tm * mu.sum()
        diff_t = (t1 - event_times).clamp_min(0.0)
        integ = torch.zeros_like(diff_t)
        for k in range(self.K):
            integ = integ + w[k] * (1 - torch.exp(-betas[k] * diff_t))
        integ = integ * mask
        s_idx = torch.arange(S, device=dev).view(S, 1, 1)
        i_idx = torch.arange(self.D, device=dev).view(1, self.D, 1)
        j_idx = event_types.unsqueeze(1)
        a_ij = alpha[s_idx, i_idx, j_idx]
        comp = (a_ij * integ.unsqueeze(1)).sum(2).sum(1)
        return log_int - (comp + comp_base)


def build():
    st_all, sy_all = [], []
    for t in TEAMS:
        st, sy, _, _ = pos.team_season_streams(SEASON, t)
        st_all += st[:MATCH_CAP]; sy_all += sy[:MATCH_CAP]
    bt, by, bm = event_batching([list(s) for s in st_all], [list(s) for s in sy_all])
    et = torch.tensor(bt, dtype=torch.float32, device=DEV)
    ey = torch.tensor(by, dtype=torch.long, device=DEV)
    m = torch.tensor(bm, dtype=torch.float32, device=DEV)
    t0 = torch.tensor([[min(s) if len(s) else 0.0 for s in st_all]], dtype=torch.float32, device=DEV)
    t1 = torch.tensor([[max(s) if len(s) else 0.0 for s in st_all]], dtype=torch.float32, device=DEV)
    n_ev = int(m.sum().item())
    return (et, ey, m, t0, t1), n_ev, (st_all, sy_all)


def observed_xg_per_touch():
    numer = np.zeros(NR); denom = np.zeros(NR)
    for t in TEAMS:
        seen = 0
        for g in sb.team_matches(SEASON, t):
            if seen >= MATCH_CAP:
                break
            ev = sb.load_events(g["match_id"]); dmap = pos.player_dim_map(ev, t)
            if dmap is None:
                continue
            seen += 1
            poss = defaultdict(list)
            for e in ev:
                if (e.get("possession_team") or {}).get("name") != t:
                    continue
                poss[(e.get("period"), e.get("possession"))].append(e)
            for es in poss.values():
                touches = defaultdict(int); xg = 0.0
                for e in es:
                    et = e["type"]["name"]; pid = (e.get("player") or {}).get("id")
                    if et in tl.ONBALL_TYPES and pid in dmap:
                        touches[dmap[pid]] += 1
                    if et == "Shot":
                        xg += e["shot"].get("statsbomb_xg") or 0.0
                for r, c in touches.items():
                    numer[r - 1] += xg * c; denom[r - 1] += c
    return numer / np.clip(denom, 1.0, None)


def _dout_rho(B):
    Dm = B @ np.linalg.inv(np.eye(D) - B)
    rho = float(np.max(np.abs(np.linalg.eigvals(B))))
    return Dm[OUT, :NR], rho


def _load_sumexp(n_comp, B, beta_list, w_list, mu):
    """Build a HawkesSumExp with GIVEN parameters (for consistent-forward evaluation)."""
    model = HawkesSumExp(D, n_comp=n_comp).to(DEV)
    with torch.no_grad():
        p = np.clip(B, 1e-4, 1 - 1e-4)
        model.gamma.copy_(torch.tensor(np.log(p / (1 - p)), dtype=torch.float32))
        tau = np.clip(1.0 / np.asarray(beta_list, float), HawkesSumExp.TAU_MIN + 1e-3, HawkesSumExp.TAU_MAX - 1e-3)
        s = (tau - HawkesSumExp.TAU_MIN) / (HawkesSumExp.TAU_MAX - HawkesSumExp.TAU_MIN)
        model.logb.copy_(torch.tensor(np.log(s / (1 - s)), dtype=torch.float32))  # logit for bounded tau
        model.wlogit.copy_(torch.tensor(np.log(np.array(w_list) + 1e-9), dtype=torch.float32))
        mu_c = np.clip(mu, 1e-6, None)
        model.logmu.copy_(torch.tensor(np.log(np.expm1(mu_c) + 1e-9), dtype=torch.float32))  # softplus^-1
    return model


def fit_1exp(data, n_ev, streams):
    """Single-exponential kernel via the library's proven estimator (the paper's fit).
    LL is re-evaluated through the SAME HawkesSumExp forward used for the 2-exp, so the two
    kernels' log-likelihoods are directly comparable."""
    st_all, sy_all = streams
    model = fit_hawkes(nb_types=D, seq_times=st_all, seq_types=sy_all,
                       beta_unique=True, lambda_l1=L1, lr=5e-4, max_epochs=250,
                       start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
    B = model.alpha.detach().cpu().numpy()
    beta = float(model.beta.detach().cpu().item())
    mu = np.clip(model.mu.detach().cpu().numpy(), 1e-6, None)
    et, ey, m, t0, t1 = data
    m1 = _load_sumexp(1, B, [beta], [1.0], mu)
    with torch.no_grad():
        ll = m1(et, ey, m, t0, t1).sum().item()
    d, rho = _dout_rho(B)
    return d, rho, beta, ll / n_ev, B, mu


def fit_2exp_warm(data, n_ev, B_init, beta_init, mu_init):
    """Two-exponential kernel, WARM-STARTED at the 1-exp solution: alpha, mu and the first
    timescale are taken from the fitted 1-exp model; only the second component and a light alpha
    refinement are learned, so it converges in a few dozen epochs."""
    et, ey, m, t0, t1 = data
    model = _load_sumexp(2, B_init, [beta_init, beta_init / 4.0], [0.88, 0.12], mu_init)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    best = -1e18; stall = 0
    for ep in range(400):
        opt.zero_grad()
        ll = model(et, ey, m, t0, t1).sum()
        B = model.alpha
        # keep sub-critical: Gershgorin bound rho(B) <= max row sum; penalise it above 0.8
        subcrit = torch.relu(B.sum(dim=1).max() - 0.8)
        loss = -ll + L1 * B.abs().sum() + 100.0 * n_ev * subcrit
        loss.backward(); opt.step()
        v = ll.item()
        if v > best + 1e-2:
            best = v; stall = 0
        else:
            stall += 1
        if ep % 25 == 0:
            print(f"  [2exp] ep {ep:4d}  per-event LL = {v/n_ev:+.4f}", flush=True)
        if stall > 30 and ep > 60:
            break
    with torch.no_grad():
        B = model.alpha.cpu().numpy()
        betas = model.betas().detach().cpu().numpy()
        w = torch.softmax(model.wlogit, dim=0).detach().cpu().numpy()
        ll_final = model(et, ey, m, t0, t1).sum().item()
    d, rho = _dout_rho(B)
    return d, rho, betas, w, ll_final / n_ev


def main():
    print("building pooled match-long corpus...", flush=True)
    data, n_ev, streams = build()
    print(f"  {n_ev} events\ncomputing observed per-touch xG...", flush=True)
    obs = observed_xg_per_touch()

    print("\n=== fitting 1-exponential kernel (library estimator) ===", flush=True)
    d1, rho1, beta1, ll1, B1, mu1 = fit_1exp(data, n_ev, streams)
    b1 = np.array([beta1]); w1 = np.array([1.0])
    print(f"  1-exp done: per-event LL={ll1:+.4f}, rho(B)={rho1:.3f}, 1/beta={1.0/beta1:.2f}", flush=True)
    print("\n=== fitting 2-exponential kernel (warm-started at 1-exp) ===", flush=True)
    d2, rho2, b2, w2, ll2 = fit_2exp_warm(data, n_ev, B1, beta1, mu1)

    sp1 = spearman(d1, obs); pr1 = float(np.corrcoef(d1, obs)[0, 1])
    sp2 = spearman(d2, obs); pr2 = float(np.corrcoef(d2, obs)[0, 1])
    print("\n==== Kernel robustness (pooled match-long, 2020/21) ====")
    print(f"{'kernel':10s}{'per-event LL':>14s}{'rho(B)':>9s}{'Spearman(D_OUT,xG)':>20s}{'Pearson':>9s}")
    print(f"{'1-exp':10s}{ll1:14.4f}{rho1:9.3f}{sp1:+20.3f}{pr1:+9.3f}")
    print(f"{'2-exp':10s}{ll2:14.4f}{rho2:9.3f}{sp2:+20.3f}{pr2:+9.3f}")
    print(f"\n1-exp timescale 1/beta = {1.0/b1[0]:.2f}")
    print(f"2-exp timescales: 1/beta_1={1.0/b2[0]:.2f} (w={w2[0]:.2f}), "
          f"1/beta_2={1.0/b2[1]:.2f} (w={w2[1]:.2f})")
    print(f"2-exp LL gain over 1-exp: {ll2-ll1:+.4f} nat/event")
    print(f"\nrank agreement of the two attributions (D_OUT 1-exp vs 2-exp): "
          f"Spearman {spearman(d1, d2):+.3f}")
    print("\nTop-3 danger roles:")
    print("  1-exp:", [pos.ROLE_NAMES[i] for i in np.argsort(d1)[::-1][:3]])
    print("  2-exp:", [pos.ROLE_NAMES[i] for i in np.argsort(d2)[::-1][:3]])


if __name__ == "__main__":
    main()
