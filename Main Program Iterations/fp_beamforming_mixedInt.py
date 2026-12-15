import os
# One math thread per worker process; must be set BEFORE numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
import time
import warnings

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt

try:
    from joblib import Parallel, delayed
    HAVE_JOBLIB = True
except ImportError:
    HAVE_JOBLIB = False

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


class InfeasibleError(Exception):
    pass


# ==========================================
# 0. Configuration
# ==========================================
N_USERS, N_ANT = 5, 4
SIGMA2, P_MAX = 0.1, 1.0

# Mixed-integer part: these users may only transmit at EXACTLY one of POWER_LEVELS.
# All other users keep continuous power in [0, P_MAX]. Levels must be > 0 and <= P_MAX.
DISCRETE_USERS = [0, 1]
POWER_LEVELS = [0.3, 0.6]

N_JOBS = max(1, (os.cpu_count() or 2) // 2)   # half the cores keeps the machine cooler

NUM_REPS = 10          # independent channel sets (replications)
NUM_CHANNELS = 100     # channels per replication
NUM_SEEDS = 3         # starting beamformers per channel (0 = MRT, 1 = SLNR, rest random)
# Rmin = 0 is the unconstrained reference. Rates are in nats/s/Hz (natural log).
RMIN_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0]
MIN_FEASIBLE_FRAC = 0.2   # a plain feasible-channel mean (CSV only) needs >= 20% feasible channels
COMMON_MAX_FAIL = 50      # common-set curves only over Rmin values with mean channel failure <= 50%

assert all(0 < p <= P_MAX for p in POWER_LEVELS), "levels must be in (0, P_MAX]"
assert all(0 <= u < N_USERS for u in DISCRETE_USERS), "discrete user index out of range"


# ==========================================
# 1. Core functions
# ==========================================

def link_terms(V, H, sigma2):
    S = np.einsum('ijt,jt->ij', H.conj(), V)
    P = np.abs(S) ** 2
    d = np.diag(S)
    interf = P.sum(axis=1) - np.abs(d) ** 2 + sigma2
    return S, d, interf


def sum_rate(V, H, w, sigma2):
    _, d, interf = link_terms(V, H, sigma2)
    return np.sum(w * np.log1p(np.abs(d) ** 2 / interf))


def per_user_rates(V, H, sigma2):
    _, d, interf = link_terms(V, H, sigma2)
    return np.log1p(np.abs(d) ** 2 / interf)


def update_y(V, H, sigma2):
    _, d, interf = link_terms(V, H, sigma2)
    return d / interf


def normalize_rows(V, P_max):
    return np.sqrt(P_max) * V / np.linalg.norm(V, axis=1, keepdims=True)


# ==========================================
# 2. Initializations (diverse, so seeds actually differ)
# ==========================================

def make_inits(H, sigma2, P_max, n_seeds, rep, ch):
    n, _, Nt = H.shape
    inits = [normalize_rows(H[np.arange(n), np.arange(n)].copy(), P_max)]  # MRT

    if n_seeds > 1:  # SLNR / regularized leakage-suppression beamformer
        V = np.zeros((n, Nt), dtype=complex)
        for j in range(n):
            A = (sigma2 / P_max) * np.eye(Nt, dtype=complex)
            for i in range(n):
                if i != j:
                    A += np.outer(H[i, j], H[i, j].conj())
            V[j] = np.linalg.solve(A, H[j, j])
        inits.append(normalize_rows(V, P_max))

    for s in range(2, n_seeds):  # random starts
        rng = np.random.default_rng([rep, ch, s, 1])
        V = rng.standard_normal((n, Nt)) + 1j * rng.standard_normal((n, Nt))
        inits.append(normalize_rows(V, P_max))

    return inits[:n_seeds]


# ==========================================
# 3. CVXPY problems: built ONCE per channel, parameters updated per iteration
# ==========================================

def build_problem(H, w, sigma2, P_max, fixed_users=()):
    """Convex FP subproblem. With fixed_users, those users' beamformers are PINNED to the
    values in the (vfr, vfi) parameters, so only the other users are optimized."""
    n, _, Nt = H.shape
    v = cp.Variable((n, Nt), complex=True)
    yr = cp.Parameter(n)                 # Re(y)
    yi = cp.Parameter(n)                 # Im(y)
    y2 = cp.Parameter(n, nonneg=True)    # |y|^2
    rq = cp.Parameter(n, nonneg=True)    # exp(Rmin)
    vfr = cp.Parameter((n, Nt))          # Re of the pinned beamformers
    vfi = cp.Parameter((n, Nt))          # Im of the pinned beamformers

    S = [[cp.sum(cp.multiply(H[i, j].conj(), v[j])) for j in range(n)]
         for i in range(n)]

    obj = 0
    cons = [cp.norm(v[i], 2) <= np.sqrt(P_max) for i in range(n) if i not in fixed_users]
    cons += [cp.real(v[i]) == vfr[i] for i in fixed_users]
    cons += [cp.imag(v[i]) == vfi[i] for i in fixed_users]
    for i in range(n):
        interf = sigma2 + sum(cp.square(cp.abs(S[i][j])) for j in range(n) if j != i)
        # Re(conj(y) * S) = yr*Re(S) + yi*Im(S)
        arg = 1 + 2 * (yr[i] * cp.real(S[i][i]) + yi[i] * cp.imag(S[i][i])) - y2[i] * interf
        obj += w[i] * cp.log(arg)
        cons.append(arg >= rq[i])   # log(arg) >= Rmin  <=>  arg >= exp(Rmin)

    prob = cp.Problem(cp.Maximize(obj), cons)
    assert prob.is_dpp(), "Problem is not DPP; parameters are not being used correctly."
    return prob, v, (yr, yi, y2, rq, vfr, vfi)


def fp_beamforming(prob, v, params, H, w, sigma2, Rmin, V0, tol=1e-4, max_iter=30):
    yr, yi, y2, rq = params[:4]
    rq.value = np.exp(Rmin)

    V = V0.copy()
    history = [sum_rate(V, H, w, sigma2)]

    for it in range(max_iter):
        y = update_y(V, H, sigma2)
        yr.value = y.real
        yi.value = y.imag
        y2.value = np.abs(y) ** 2

        try:
            prob.solve(solver=cp.CLARABEL, verbose=False)
        except cp.error.SolverError:
            if it == 0:
                raise InfeasibleError("solver failed")
            break

        if prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE) or v.value is None:
            if it == 0:
                raise InfeasibleError("infeasible at first iteration")
            break  # keep last feasible V

        V = v.value
        history.append(sum_rate(V, H, w, sigma2))
        if abs(history[-1] - history[-2]) < tol:
            break

    return V, np.array(history)


# ==========================================
# 4. One channel -> results for every Rmin (problems compiled once)
# ==========================================

def make_channel(rep, ch, n, Nt):
    """Channel (rep, ch) is fixed and reproducible; different reps give independent draws."""
    rng = np.random.default_rng([rep, ch])
    H = (rng.standard_normal((n, n, Nt)) + 1j * rng.standard_normal((n, n, Nt))) / np.sqrt(2)
    H[np.arange(n), np.arange(n)] *= 3
    return H


def snap_to_level(Vstar, H, users, combo):
    """Keep each discrete user's beam DIRECTION from the continuous solution, but set its
    power to exactly the chosen level."""
    Vq = Vstar.copy()
    for i, level in zip(users, combo):
        base = Vstar[i] if np.linalg.norm(Vstar[i]) > 1e-9 else H[i, i]
        Vq[i] = base * np.sqrt(level) / np.linalg.norm(base)
    return Vq


def run_channel(rep, ch, n, Nt, w, sigma2, P_max, Rmin_values, n_seeds, disc, levels):
    """For each Rmin returns (best continuous sum rate or None, runs, violating runs,
    best mixed-power sum rate or None)."""
    H = make_channel(rep, ch, n, Nt)
    prob, v, params = build_problem(H, w, sigma2, P_max)
    inits = make_inits(H, sigma2, P_max, n_seeds, rep, ch)

    combos = list(itertools.product(levels, repeat=len(disc))) if disc else []
    if combos:
        probf, vf, paramsf = build_problem(H, w, sigma2, P_max, fixed_users=tuple(disc))

    out = []
    dead = False    # no feasible continuous run -> larger Rmin (only harder) is skipped
    mdead = False   # same for the mixed-power problem
    for rmin in Rmin_values:
        if dead:
            out.append((None, n_seeds, n_seeds, None))   # counted as failed
            continue
        Rmin = np.full(n, rmin)

        # ---- Stage 1: continuous power (as before), keep the best feasible solution ----
        best, runs, viol, bestV = -np.inf, 0, 0, None
        for V0 in inits:
            runs += 1
            try:
                V, hist = fp_beamforming(prob, v, params, H, w, sigma2, Rmin, V0)
            except InfeasibleError:
                viol += 1
                continue
            if np.all(per_user_rates(V, H, sigma2) >= Rmin - 1e-3):
                if hist[-1] > best:
                    best, bestV = hist[-1], V
            else:
                viol += 1
        if not np.isfinite(best):
            dead = True
            out.append((None, runs, viol, None))
            continue

        # ---- Stage 2: mixed power. Enumerate the level of each discrete user, pin those
        # beamformers (exact power), and re-optimize everyone else with the Rmin guarantee. ----
        if not combos:
            mbest = best
        elif mdead:
            mbest = None
        else:
            mb = -np.inf
            for combo in combos:
                Vq = snap_to_level(bestV, H, disc, combo)
                paramsf[4].value = Vq.real
                paramsf[5].value = Vq.imag
                try:
                    V, hist = fp_beamforming(probf, vf, paramsf, H, w, sigma2, Rmin, Vq)
                except InfeasibleError:
                    continue
                if np.all(per_user_rates(V, H, sigma2) >= Rmin - 1e-3):
                    mb = max(mb, hist[-1])
            mbest = mb if np.isfinite(mb) else None
            if mbest is None:
                mdead = True
        out.append((best, runs, viol, mbest))
    return out


# ==========================================
# 5. Experiment: one replication at a time, checkpointed to disk
# ==========================================

def run_experiment(num_reps, num_channels, num_seeds, Rmin_values, n_jobs=N_JOBS):
    assert list(Rmin_values) == sorted(Rmin_values), "Rmin_values must be ascending"
    n, Nt = N_USERS, N_ANT
    w = np.ones(n)
    args = (n, Nt, w, SIGMA2, P_MAX, Rmin_values, num_seeds, list(DISCRETE_USERS), list(POWER_LEVELS))
    R, C, K = num_reps, num_channels, len(Rmin_values)
    cfg = np.array([N_USERS, N_ANT, SIGMA2, P_MAX, num_seeds, C, len(DISCRETE_USERS),
                    *DISCRETE_USERS, *POWER_LEVELS], dtype=float)
    best = np.full((R, C, K), np.nan)
    mbest = np.full((R, C, K), np.nan)
    runs = np.zeros((R, C, K))
    viol = np.zeros((R, C, K))

    for r in range(R):
        ckpt = f"fp_mixed_ckpt_rep{r}.npz"
        if os.path.exists(ckpt):
            d = np.load(ckpt)
            if (d["cfg"].shape == cfg.shape and np.allclose(d["cfg"], cfg)
                    and d["rmin"].shape == (K,) and np.allclose(d["rmin"], Rmin_values)):
                best[r], mbest[r] = d["best"], d["mbest"]
                runs[r], viol[r] = d["runs"], d["viol"]
                print(f"  replication {r + 1}/{R}: loaded from {ckpt}")
                continue

        t0 = time.time()
        print(f"  replication {r + 1}/{R}: started ({C} channels)", flush=True)
        if HAVE_JOBLIB and n_jobs != 1:
            res = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(run_channel)(r, c, *args) for c in range(C))
        else:
            res = []
            for c in range(C):
                res.append(run_channel(r, c, *args))
                if (c + 1) % 5 == 0 or c + 1 == C:
                    print(f"    channel {c + 1}/{C} done ({time.time() - t0:.0f} s)", flush=True)
        for c, row in enumerate(res):
            for k, (b_, n_runs, n_viol, mb_) in enumerate(row):
                if b_ is not None:
                    best[r, c, k] = b_
                if mb_ is not None:
                    mbest[r, c, k] = mb_
                runs[r, c, k], viol[r, c, k] = n_runs, n_viol
        np.savez(ckpt, best=best[r], mbest=mbest[r], runs=runs[r], viol=viol[r], cfg=cfg,
                 rmin=np.asarray(Rmin_values, dtype=float))
        print(f"  replication {r + 1}/{R} done in {time.time() - t0:.0f} s (saved to {ckpt})",
              flush=True)
    return best, mbest, runs, viol


# ==========================================
# 6. Statistics per replication, then across replications
# ==========================================

def summarize(best, mbest, runs, viol):
    R, C, K = best.shape
    feas = ~np.isnan(best)
    mfeas = ~np.isnan(mbest)          # mixed feasible is a subset of continuous feasible
    names = ("mean", "common_mean", "mcommon_mean", "chan_fail", "mchan_fail",
             "run_viol", "n_feas")
    per = {k: np.full((R, K), np.nan) for k in names}

    for r in range(R):
        for k in range(K):
            f, m = feas[r, :, k], mfeas[r, :, k]
            per["n_feas"][r, k] = f.sum()
            if f.sum() >= max(1, MIN_FEASIBLE_FRAC * C):
                per["mean"][r, k] = best[r, f, k].mean()
            per["chan_fail"][r, k] = 100 * (C - f.sum()) / C
            per["mchan_fail"][r, k] = 100 * (C - m.sum()) / C
            per["run_viol"][r, k] = 100 * viol[r, :, k].sum() / runs[r, :, k].sum()

    # Common set: channels where the MIXED problem is feasible at every Rmin up to k_common.
    # Both curves are averaged over these same channels, so they can be compared directly.
    ok = per["mchan_fail"].mean(axis=0) <= COMMON_MAX_FAIL
    k_common = (K - 1) if ok.all() else int(np.argmin(ok)) - 1
    n_common = np.zeros(R, dtype=int)
    if k_common >= 0:
        for r in range(R):
            common = mfeas[r, :, :k_common + 1].all(axis=1)
            n_common[r] = common.sum()
            if common.any():
                per["common_mean"][r, :k_common + 1] = best[r, common, :k_common + 1].mean(axis=0)
                per["mcommon_mean"][r, :k_common + 1] = mbest[r, common, :k_common + 1].mean(axis=0)
    return per, n_common, k_common


def print_and_save(Rmin_values, per, n_common, k_common, path="fp_mixed_results.csv"):
    R = per["mean"].shape[0]
    ddof = 1 if R > 1 else 0
    cm, mm = per["common_mean"], per["mcommon_mean"]
    dloss_r = cm - mm                       # cost of discrete power (same channels)
    qos_r = cm[:, [0]] - cm                 # cost of the Rmin guarantee (continuous power)
    cols = {
        "n_feas": per["n_feas"].mean(axis=0),
        "mean": per["mean"].mean(axis=0),
        "cont": cm.mean(axis=0),
        "mixed": mm.mean(axis=0),
        "dloss": dloss_r.mean(axis=0),
        "dloss_std": dloss_r.std(axis=0, ddof=ddof),
        "qos": qos_r.mean(axis=0),
        "cfail": per["chan_fail"].mean(axis=0),
        "mfail": per["mchan_fail"].mean(axis=0),
        "rviol": per["run_viol"].mean(axis=0),
    }

    print(f"\n  Averages over {R} independent replications ('std' = spread between them).")
    print(f"  Discrete users {DISCRETE_USERS} may only use power levels {POWER_LEVELS}; others are continuous.")
    print("  'cont' and 'mixed' are averaged over the SAME channels (mixed problem feasible up to the cutoff).")
    print("  Rmin | cont sum rate | mixed sum rate | discrete loss | loss std | "
          "cost of QoS | fail% cont | fail% mixed | run viol%")
    for k, r in enumerate(Rmin_values):
        print(f"  {r:4.2f} | {cols['cont'][k]:13.3f} | {cols['mixed'][k]:14.3f} | "
              f"{cols['dloss'][k]:13.3f} | {cols['dloss_std'][k]:8.3f} | {cols['qos'][k]:11.3f} | "
              f"{cols['cfail'][k]:10.1f} | {cols['mfail'][k]:11.1f} | {cols['rviol'][k]:9.1f}")
    if k_common >= 0:
        print(f"\n  Common set = channels feasible (mixed) at every Rmin <= {Rmin_values[k_common]:g}; "
              f"size per replication: {n_common.tolist()}")

    table = np.column_stack([Rmin_values, cols["n_feas"], cols["mean"], cols["cont"], cols["mixed"],
                             cols["dloss"], cols["dloss_std"], cols["qos"],
                             cols["cfail"], cols["mfail"], cols["rviol"]])
    np.savetxt(path, table, delimiter=",", comments="",
               header="Rmin,n_feasible_channels_cont,avg_sum_rate_feasible_cont,"
                      "common_set_sum_rate_cont,common_set_sum_rate_mixed,"
                      "discrete_loss,discrete_loss_std_across_reps,qos_cost_cont,"
                      "channel_fail_pct_cont,channel_fail_pct_mixed,run_violation_pct_cont")
    print(f"  Saved table to {path}")


# ==========================================
# 7. Paper figure (three panels; thin lines = individual replications)
# ==========================================

def make_figure(Rmin_values, per, n_common, k_common, num_channels, num_seeds,
                path_stem="fp_mixed_results"):
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(16, 4.9))
    R = np.asarray(Rmin_values)
    n_reps = per["mean"].shape[0]
    xlim = (R.min() - 0.1, R.max() + 0.1)
    cm, mm = per["common_mean"], per["mcommon_mean"]
    has_common = k_common >= 0 and not np.all(np.isnan(cm))
    xl = "Minimum rate constraint $R_{min}$ (nats/s/Hz)"

    # (a) sum rate: continuous vs mixed power, same channels
    if has_common:
        for r in range(n_reps):
            ax_a.plot(R, cm[r], "-", color="tab:green", lw=1, alpha=0.3,
                      label=f"Individual replications ({n_reps} x {num_channels} channels)"
                      if r == 0 else None)
            ax_a.plot(R, mm[r], "-", color="tab:purple", lw=1, alpha=0.3)
        ax_a.plot(R, cm.mean(axis=0), "s-", color="tab:green", lw=2.2, label="All users continuous")
        ax_a.plot(R, mm.mean(axis=0), "D--", color="tab:purple", lw=2.2,
                  label=f"{len(DISCRETE_USERS)} users discrete, rest continuous")
    ax_a.set_xlim(xlim)
    ax_a.set_xlabel(xl)
    ax_a.set_ylabel("Average sum rate (nats/s/Hz)")
    ax_a.set_title("(a) Sum rate")
    ax_a.legend(fontsize=8.5, loc="best")

    # (b) the cost of discrete power
    if has_common:
        loss = cm - mm
        for r in range(n_reps):
            ax_b.plot(R, loss[r], "-", color="tab:purple", lw=1, alpha=0.3)
        ax_b.plot(R, loss.mean(axis=0), "D-", color="tab:purple", lw=2.2,
                  label="Mean over replications")
        ax_b.axhline(0, color="k", lw=0.8)
        ax_b.legend(fontsize=8.5, loc="best")
    ax_b.set_xlim(xlim)
    ax_b.set_xlabel(xl)
    ax_b.set_ylabel("Sum-rate loss, continuous $-$ mixed (nats/s/Hz)")
    ax_b.set_title("(b) Cost of discrete power")

    # (c) infeasibility
    for r in range(n_reps):
        ax_c.plot(R, per["chan_fail"][r], "-", color="tab:red", lw=1, alpha=0.3)
        ax_c.plot(R, per["mchan_fail"][r], "-", color="tab:purple", lw=1, alpha=0.3)
    ax_c.plot(R, per["chan_fail"].mean(axis=0), "s-", color="tab:red", lw=2.2,
              label="Continuous: channels with no feasible run")
    ax_c.plot(R, per["mchan_fail"].mean(axis=0), "D--", color="tab:purple", lw=2.2,
              label="Mixed: channels with no feasible solution")
    ax_c.plot(R, per["run_viol"].mean(axis=0), "^:", color="tab:orange", lw=2,
              label="Continuous: individual runs violating $R_{min}$")
    ax_c.set_xlim(xlim)
    ax_c.set_xlabel(xl)
    ax_c.set_ylabel("Failure rate (%)")
    ax_c.set_ylim(-3, 103)
    ax_c.set_title("(c) Constraint violation / infeasibility")
    ax_c.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"{N_USERS} users, {N_ANT} Tx antennas, {n_reps} independent channel sets, "
                 f"{num_seeds} inits per channel; discrete users {DISCRETE_USERS} use power levels "
                 f"{POWER_LEVELS} ($R_{{min}}=0$: unconstrained)", fontsize=10)
    if k_common >= 0:
        fig.text(0.5, 0.005, f"Panels (a)-(b): the same channels at every point "
                 f"(mixed problem feasible for all $R_{{min}}\\leq{R[k_common]:g}$).",
                 ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.savefig(f"{path_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{path_stem}.png", dpi=300, bbox_inches="tight")
    print(f"  Saved figure to {path_stem}.pdf and {path_stem}.png")
    plt.show()


# ==========================================
# 8. Main
# ==========================================

def main(num_reps=NUM_REPS, num_channels=NUM_CHANNELS, num_seeds=NUM_SEEDS,
         Rmin_values=RMIN_VALUES, n_jobs=N_JOBS):
    print(f"{num_reps} replications x {num_channels} channels x {num_seeds} inits "
          f"x {len(Rmin_values)} Rmin values; discrete users {DISCRETE_USERS}, levels {POWER_LEVELS}")
    t0 = time.time()
    best, mbest, runs, viol = run_experiment(num_reps, num_channels, num_seeds, Rmin_values, n_jobs)
    print(f"Done in {time.time() - t0:.1f} s")

    per, n_common, k_common = summarize(best, mbest, runs, viol)
    print_and_save(Rmin_values, per, n_common, k_common)
    make_figure(Rmin_values, per, n_common, k_common, num_channels, num_seeds)


if __name__ == "__main__":
    main()