"""
Algorithm 2: Direct FP for (complex-channel) beamforming / power control, CVXPY version

    maximize  sum_i w_i * log(1 + SINR_i)
    s.t.      ||v_i||^2 <= P_max

    SINR_i = |h_ii^H v_i|^2 / (sum_{j!=i} |h_ij^H v_j|^2 + sigma2)

H[i, j, :] is the complex channel (length Nt) from transmitter j to receiver i.
v_i is the complex beamformer of transmitter i.  With Nt = 1, v_i = sqrt(p_i) * (phase)
and G[i,j] = |H[i,j,0]|^2, so this reduces to the original real-valued problem.
"""
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt

def link_terms(V, H, sigma2):
    """Return S[i,j] = h_ij^H v_j, the effective signal d_i = S[i,i], and interference + noise."""

    S = np.einsum('ijt,jt->ij', H.conj(), V)       # S[i,j] = h_ij^H v_j (complex)
    P = np.abs(S) ** 2                             # received power from tx j at rx i
 
    d = np.diag(S)                                 # desired (complex) signal per receiver
    interf = P.sum(axis=1) - np.abs(d) ** 2 + sigma2   # sum_{j!=i} |h_ij^H v_j|^2 + sigma2
    return S, d, interf


"To check monotonicity and monitor progress"
def sum_rate(V, H, w, sigma2):

    """True objective (29): sum_i w_i log(1 + SINR_i)."""
    _, d, interf = link_terms(V, H, sigma2)
    return np.sum(w * np.log1p(np.abs(d) ** 2 / interf))


"eq 33 (complex form): the closed form optimal auxiliary variable"
def update_y(V, H, sigma2):
    """y_i = h_ii^H v_i / (sum_{j!=i} |h_ij^H v_j|^2 + sigma2).  Complex: no sqrt, phase matters."""
    _, d, interf = link_terms(V, H, sigma2)
    return d / interf


"eq 31/32: concave problem in V for fixed y, solved with CVXPY"
def solve_v_cvx(V, y, H, w, sigma2, P_max):
    n, _, Nt = H.shape
    v = cp.Variable((n, Nt), complex=True)

    # S[i][j] = h_ij^H v_j  (affine in v)
    S = [[cp.sum(cp.multiply(H[i, j].conj(), v[j])) for j in range(n)] for i in range(n)]

    obj = 0
    for i in range(n):
        interf = sigma2 + sum(cp.square(cp.abs(S[i][j])) for j in range(n) if j != i)  # convex
        # quadratic-transformed SINR proxy: affine - convex = concave
        arg = 1 + 2 * cp.real(np.conj(y[i]) * S[i][i]) - np.abs(y[i]) ** 2 * interf
        obj += w[i] * cp.log(arg)                                                       # log(concave) = concave

    cons = [cp.norm(v[i], 2) <= np.sqrt(P_max) for i in range(n)]   # power constraint (SOC)
    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL)              # handles exp cone (log) + SOC; SCS also works
    except cp.error.SolverError:
        return V                                    # keep the old iterate if the solver fails
    return v.value if v.value is not None else V


#H = complex channel tensor, w = weights, sigma2 = noise power, P_max = max power,
# V0 = initial beamformers, tol = tolerance for convergence, max_iter = maximum iterations
def direct_fp_beamforming(H, w, sigma2, P_max, V0=None, tol=1e-8, max_iter=200, seed=0):
    n, _, Nt = H.shape
    if V0 is None:
        # Step 0: feasible init, every tx at half max power with a random complex direction
        rng = np.random.default_rng(seed)
        V = rng.standard_normal((n, Nt)) + 1j * rng.standard_normal((n, Nt))
        V *= np.sqrt(P_max / 2) / np.linalg.norm(V, axis=1, keepdims=True)
    else:
        V = V0.copy()
    history = [sum_rate(V, H, w, sigma2)]

    for _ in range(max_iter):
        y = update_y(V, H, sigma2)                    # Step 1: complex eq (33)
        V = solve_v_cvx(V, y, H, w, sigma2, P_max)    # Step 2: concave problem (31) for fixed y
        history.append(sum_rate(V, H, w, sigma2))
        if abs(history[-1] - history[-2]) < tol:      # until f converges
            break
    return V, np.array(history)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, Nt = 5, 4

    H = (rng.standard_normal((n, n, Nt)) + 1j * rng.standard_normal((n, n, Nt))) / np.sqrt(2)
    H[np.arange(n), np.arange(n)] *= 3

    w = np.ones(n)
    sigma2, P_max = 0.1, 1.0

    V, hist = direct_fp_beamforming(H, w, sigma2, P_max)
    print("tx powers       :", np.round(np.sum(np.abs(V) ** 2, axis=1), 4))
    print("sum rate        :", hist[-1])
    print("iterations      :", len(hist) - 1)
    print("monotone?       :", bool(np.all(np.diff(hist) >= -1e-6)))

    # ---- NEW LINES: must be indented 4 spaces, inside the if-block ----
    _, d, interf = link_terms(V, H, sigma2)
    rates = np.log1p(np.abs(d) ** 2 / interf)
    print("per-user rates :", np.round(rates, 4))
    print("min rate       :", rates.min())
    # -------------------------------------------------------------------

    V_mrt = H[np.arange(n), np.arange(n)]
    V_mrt = np.sqrt(P_max) * V_mrt / np.linalg.norm(V_mrt, axis=1, keepdims=True)
    print("full-power  :", sum_rate(V_mrt, H, w, sigma2))

 # --- MRT baseline: full power, matched filter toward own receiver ---
    V_mrt = H[np.arange(n), np.arange(n)]
    V_mrt = np.sqrt(P_max) * V_mrt / np.linalg.norm(V_mrt, axis=1, keepdims=True)
    sr_mrt = sum_rate(V_mrt, H, w, sigma2)
    print("MRT sum rate    :", sr_mrt)
    print("FP gain over MRT:", hist[-1] - sr_mrt)

""" # --- Plot: FP progression vs. MRT baseline ---
    it = np.arange(len(hist))
    plt.figure(figsize=(7, 4.5))
    plt.plot(it, hist, marker='o', markersize=4, linewidth=1.5, label="Direct FP")
    plt.axhline(sr_mrt, color='C1', linestyle='--', linewidth=1.5,
                label=f"Full Power - Baseline ({sr_mrt:.3f})")
    plt.scatter([0], [sr_mrt], color='C1', zorder=5)   # mark MRT at iteration 0
    plt.xlabel("Iteration")
    plt.ylabel("Sum rate (bits/s/Hz)")
    plt.title("Direct FP convergence vs. Full Power - Baseline")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fp_vs_mrt.png", dpi=150)
    plt.show()"""

    