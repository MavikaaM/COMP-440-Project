import os
# One math thread per worker process; must be set BEFORE numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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


# 0. Configuration

N_USERS, N_ANT = 5, 4
SIGMA2, P_MAX = 0.1, 1.0

N_JOBS = max(1, (os.cpu_count() or 2) // 2)   # worker processes: half the cores keeps the machine cooler

NUM_REPS = 10          # independent channel sets (replications); e.g. 10 for the final run


NUM_CHANNELS = 100     # channels per replication; e.g. 100 for the final run (10 x 100 = 1000)
NUM_SEEDS = 3         # inits per channel (0 = MRT, 1 = SLNR, rest random); notes say 10
# Rmin = 0 is the unconstrained reference. Rates are in nats/s/Hz (natural log).
RMIN_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0]
MIN_FEASIBLE_FRAC = 0.2   # report a sum-rate average only if >= 20% of channels are feasible
SHOW_FEASIBLE_MEAN = False  # also plot the mean over channels feasible at each Rmin (biased as channels drop out)
COMMON_MAX_FAIL = 50      # common-set curve only over Rmin values with mean channel failure <= 50%



# 1. Core functions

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


# 2. Initializations (diverse, so seeds actually differ)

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

    for s in range(2, n_seeds):  # random starts; [rep, ch, s, 1] never collides with channel seeds
        rng = np.random.default_rng([rep, ch, s, 1])
        V = rng.standard_normal((n, Nt)) + 1j * rng.standard_normal((n, Nt))
        inits.append(normalize_rows(V, P_max))

    return inits[:n_seeds]


# 3. CVXPY problem: built ONCE per channel, parameters updated per iteration


def build_problem(H, w, sigma2, P_max):
    n, _, Nt = H.shape
    v = cp.Variable((n, Nt), complex=True)
    yr = cp.Parameter(n)                 # Re(y)
    yi = cp.Parameter(n)                 # Im(y)
    y2 = cp.Parameter(n, nonneg=True)    # |y|^2
    rq = cp.Parameter(n, nonneg=True)    # exp(Rmin)

    S = [[cp.sum(cp.multiply(H[i, j].conj(), v[j])) for j in range(n)]
         for i in range(n)]

    obj = 0
    cons = [cp.norm(v[i], 2) <= np.sqrt(P_max) for i in range(n)]
    for i in range(n):
        interf = sigma2 + sum(cp.square(cp.abs(S[i][j])) for j in range(n) if j != i)
        # Re(conj(y) * S) = yr*Re(S) + yi*Im(S)
        arg = 1 + 2 * (yr[i] * cp.real(S[i][i]) + yi[i] * cp.imag(S[i][i])) - y2[i] * interf
        obj += w[i] * cp.log(arg)
        cons.append(arg >= rq[i])

    prob = cp.Problem(cp.Maximize(obj), cons)
    assert prob.is_dpp(), "Problem is not DPP; parameters are not being used correctly."
    return prob, v, (yr, yi, y2, rq)


def fp_beamforming(prob, v, params, H, w, sigma2, Rmin, V0, tol=1e-4, max_iter=30):
    yr, yi, y2, rq = params
    rq.value = np.exp(Rmin)   # arg lower-bounds 1+SINR, so log(arg) >= Rmin <=> arg >= exp(Rmin)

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



# 4. One channel -> results for every Rmin (problem compiled once)


def make_channel(rep, ch, n, Nt):
    """Channel (rep, ch) is fixed and reproducible; different reps give independent draws."""
    rng = np.random.default_rng([rep, ch])
    H = (rng.standard_normal((n, n, Nt)) + 1j * rng.standard_normal((n, n, Nt))) / np.sqrt(2)
    H[np.arange(n), np.arange(n)] *= 3
    return H


def run_channel(rep, ch, n, Nt, w, sigma2, P_max, Rmin_values, n_seeds):
    """For each Rmin returns (best feasible sum rate or None, runs, violating runs)."""
    H = make_channel(rep, ch, n, Nt)
    prob, v, params = build_problem(H, w, sigma2, P_max)
    inits = make_inits(H, sigma2, P_max, n_seeds, rep, ch)

    out = []
    dead = False   # once no init is feasible, larger Rmin (only harder) is skipped
    for rmin in Rmin_values:
        if dead:
            out.append((None, n_seeds, n_seeds))   # counted as failed
            continue
        Rmin = np.full(n, rmin)
        best, runs, viol = -np.inf, 0, 0
        for V0 in inits:
            runs += 1
            try:
                V, hist = fp_beamforming(prob, v, params, H, w, sigma2, Rmin, V0)
            except InfeasibleError:
                viol += 1
                continue
            if np.all(per_user_rates(V, H, sigma2) >= Rmin - 1e-3):
                best = max(best, hist[-1])       # only feasible runs compete
            else:
                viol += 1
        out.append((best if np.isfinite(best) else None, runs, viol))
        if not np.isfinite(best):
            dead = True
    return out



# 5. Experiment: (replication, channel) pairs are the outermost loop (parallel)


def run_experiment(num_reps, num_channels, num_seeds, Rmin_values, n_jobs=N_JOBS):
    """One replication at a time; each finished replication is saved to disk, so a long
    run can be stopped (Ctrl-C) and resumed, or split over several sessions."""
    assert list(Rmin_values) == sorted(Rmin_values), "Rmin_values must be ascending"
    n, Nt = N_USERS, N_ANT
    w = np.ones(n)
    args = (n, Nt, w, SIGMA2, P_MAX, Rmin_values, num_seeds)
    R, C, K = num_reps, num_channels, len(Rmin_values)
    cfg = np.array([N_USERS, N_ANT, SIGMA2, P_MAX, num_seeds, C])
    best = np.full((R, C, K), np.nan)
    runs = np.zeros((R, C, K))
    viol = np.zeros((R, C, K))

    for r in range(R):
        ckpt = f"fp_ckpt_rep{r}.npz"
        if os.path.exists(ckpt):
            d = np.load(ckpt)
            if (d["cfg"].shape == cfg.shape and np.allclose(d["cfg"], cfg)
                    and d["rmin"].shape == (K,) and np.allclose(d["rmin"], Rmin_values)):
                best[r], runs[r], viol[r] = d["best"], d["runs"], d["viol"]
                print(f"  replication {r + 1}/{R}: loaded from {ckpt}")
                continue

        t0 = time.time()
        print(f"  replication {r + 1}/{R}: started ({C} channels)", flush=True)
        if HAVE_JOBLIB and n_jobs != 1:
            # verbose=5 makes joblib print periodic "Done k out of C" progress lines
            res = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(run_channel)(r, c, *args) for c in range(C))
        else:
            res = []
            for c in range(C):
                res.append(run_channel(r, c, *args))
                if (c + 1) % 5 == 0 or c + 1 == C:
                    print(f"    channel {c + 1}/{C} done ({time.time() - t0:.0f} s)", flush=True)
        for c, row in enumerate(res):
            for k, (b_, n_runs, n_viol) in enumerate(row):
                if b_ is not None:
                    best[r, c, k] = b_
                runs[r, c, k], viol[r, c, k] = n_runs, n_viol
        np.savez(ckpt, best=best[r], runs=runs[r], viol=viol[r], cfg=cfg,
                 rmin=np.asarray(Rmin_values, dtype=float))
        print(f"  replication {r + 1}/{R} done in {time.time() - t0:.0f} s (saved to {ckpt})", flush=True)
    return best, runs, viol



# 6. Statistics per replication, then across replications


def summarize(best, runs, viol):
    R, C, K = best.shape
    feasible = ~np.isnan(best)
    per = {k: np.full((R, K), np.nan) for k in
           ("mean", "common_mean", "chan_fail", "run_viol", "n_feas")}

    for r in range(R):
        for k in range(K):
            f = feasible[r, :, k]
            per["n_feas"][r, k] = f.sum()
            # report a sum-rate average only if enough channels are feasible (avoids survivor bias)
            if f.sum() >= max(1, MIN_FEASIBLE_FRAC * C):
                per["mean"][r, k] = best[r, f, k].mean()
            per["chan_fail"][r, k] = 100 * (C - f.sum()) / C
            per["run_viol"][r, k] = 100 * viol[r, :, k].sum() / runs[r, :, k].sum()

    # Common set: channels feasible at EVERY Rmin up to k_common (a fair, fixed set of channels).
    # k_common = last Rmin in the leading stretch where mean channel failure <= COMMON_MAX_FAIL.
    ok = per["chan_fail"].mean(axis=0) <= COMMON_MAX_FAIL
    k_common = (K - 1) if ok.all() else int(np.argmin(ok)) - 1
    n_common = np.zeros(R, dtype=int)
    if k_common >= 0:
        for r in range(R):
            common = feasible[r, :, :k_common + 1].all(axis=1)
            n_common[r] = common.sum()
            if common.sum() >= 1:
                per["common_mean"][r, :k_common + 1] = \
                    best[r, common, :k_common + 1].mean(axis=0)
    return per, n_common, k_common


def print_and_save(Rmin_values, per, n_common, k_common, path="fp_results.csv"):
    R = per["mean"].shape[0]
    ddof = 1 if R > 1 else 0
    # plain mean/std on purpose: NaN unless EVERY replication has a valid value,
    # so the average is never taken over a shrinking subset of replications
    mean = per["mean"].mean(axis=0)
    std = per["mean"].std(axis=0, ddof=ddof)          # spread BETWEEN replications
    cmean = per["common_mean"].mean(axis=0)
    loss_r = per["common_mean"][:, [0]] - per["common_mean"]   # same channels, vs first Rmin
    loss = loss_r.mean(axis=0)
    loss_std = loss_r.std(axis=0, ddof=ddof)
    nfeas = per["n_feas"].mean(axis=0)
    cfail = per["chan_fail"].mean(axis=0)
    rviol = per["run_viol"].mean(axis=0)

    print(f"\n  Averages over {R} independent replications; 'std' is the spread between them.")
    print("  common-set avg / loss use the SAME channels at every Rmin (feasible for all Rmin <= cutoff);")
    print("  avg(feasible) is over channels feasible at that Rmin and is biased once channels drop out.")
    print("  Rmin | feasible ch. | avg(feasible) | common-set avg | loss vs first Rmin | "
          "loss std | ch. fail % | run viol %")
    for k, r in enumerate(Rmin_values):
        print(f"  {r:4.2f} | {nfeas[k]:12.1f} | {mean[k]:13.3f} | {cmean[k]:14.3f} | "
              f"{loss[k]:18.3f} | {loss_std[k]:8.3f} | {cfail[k]:10.1f} | {rviol[k]:9.1f}")
    if k_common >= 0:
        print(f"\n  Common set = channels feasible at every Rmin <= {Rmin_values[k_common]:g}; "
              f"size per replication: {n_common.tolist()}")

    table = np.column_stack([Rmin_values, nfeas, mean, std, cmean, loss, loss_std, cfail, rviol])
    np.savetxt(path, table, delimiter=",", comments="",
               header="Rmin,n_feasible_channels,avg_sum_rate_feasible,std_across_reps,"
                      "common_set_avg_sum_rate,loss_vs_first_rmin,loss_std_across_reps,"
                      "channel_fail_pct,run_violation_pct")
    print(f"  Saved table to {path}")


# 7. Paper figure (two panels; thin lines = individual replications)

def make_figure(Rmin_values, per, n_common, k_common, num_channels, num_seeds,
                path_stem="fp_results"):
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.9))
    R = np.asarray(Rmin_values)
    n_reps = per["mean"].shape[0]
    xlim = (R.min() - 0.1, R.max() + 0.1)

    # (a) throughput cost of the QoS constraint
    has_common = k_common >= 0 and not np.all(np.isnan(per["common_mean"]))
    if has_common:
        for r in range(n_reps):
            ax_a.plot(R, per["common_mean"][r], "-", color="tab:green", lw=1, alpha=0.35,
                      label=f"Individual replications ({n_reps} x {num_channels} channels)"
                      if r == 0 else None)
        ax_a.plot(R, per["common_mean"].mean(axis=0), "s-", color="tab:green", lw=2.2,
                  label=f"Mean over replications (same channels at every point)")
    if SHOW_FEASIBLE_MEAN:
        ax_a.plot(R, per["mean"].mean(axis=0), "o:", color="tab:blue", lw=1.8,
                  label="Mean over channels feasible at each $R_{min}$ (biased)")
    ax_a.set_xlim(xlim)
    ax_a.set_xlabel("Minimum rate constraint $R_{min}$ (nats/s/Hz)")
    ax_a.set_ylabel("Average sum rate (nats/s/Hz)")
    ax_a.set_title("(a) Sum rate vs. QoS constraint")
    ax_a.legend(fontsize=8.5, loc="best")

    # (b) how often the constraint cannot be met
    for r in range(n_reps):
        ax_b.plot(R, per["chan_fail"][r], "-", color="tab:red", lw=1, alpha=0.3)
        ax_b.plot(R, per["run_viol"][r], "-", color="tab:orange", lw=1, alpha=0.3)
    ax_b.plot(R, per["chan_fail"].mean(axis=0), "s-", color="tab:red", lw=2.2,
              label="Channels with no feasible run")
    ax_b.plot(R, per["run_viol"].mean(axis=0), "^--", color="tab:orange", lw=2.2,
              label="Individual runs violating $R_{min}$")
    ax_b.set_xlim(xlim)
    ax_b.set_xlabel("Minimum rate constraint $R_{min}$ (nats/s/Hz)")
    ax_b.set_ylabel("Failure rate (%)")
    ax_b.set_ylim(-3, 103)
    ax_b.set_title("(b) Constraint violation / infeasibility")
    ax_b.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(f"{N_USERS} users, {N_ANT} Tx antennas, {n_reps} independent channel sets, "
                 f"{num_seeds} inits per channel ($R_{{min}}=0$: unconstrained)", fontsize=10)
    if k_common >= 0:
        fig.text(0.5, 0.005, f"Panel (a): channels that can meet every $R_{{min}}\\leq{R[k_common]:g}$ "
                 "(the same channels at each point).", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.savefig(f"{path_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{path_stem}.png", dpi=300, bbox_inches="tight")
    print(f"  Saved figure to {path_stem}.pdf and {path_stem}.png")
    plt.show()



# 8. Main


def main(num_reps=NUM_REPS, num_channels=NUM_CHANNELS, num_seeds=NUM_SEEDS,
         Rmin_values=RMIN_VALUES, n_jobs=N_JOBS):
    print(f"{num_reps} replications x {num_channels} channels x {num_seeds} inits "
          f"x {len(Rmin_values)} Rmin values")
    t0 = time.time()
    best, runs, viol = run_experiment(num_reps, num_channels, num_seeds, Rmin_values, n_jobs)
    print(f"Done in {time.time() - t0:.1f} s")

    per, n_common, k_common = summarize(best, runs, viol)
    print_and_save(Rmin_values, per, n_common, k_common)
    make_figure(Rmin_values, per, n_common, k_common, num_channels, num_seeds)


if __name__ == "__main__":
    main()