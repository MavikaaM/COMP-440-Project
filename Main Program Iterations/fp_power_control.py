"""
Algorithm 2: Direct FP for Power Control 

    maximize  sum_i w_i * log(1 + SINR_i)
    s.t.      0 <= p_i <= P_max

    SINR_i = G[i,i] p_i / (sum_{j!=i} G[i,j] p_j + sigma2),   G[i,j] = |h_ij|^2
"""
import numpy as np
from scipy.optimize import minimize


"To check monotonacity and monitor progress"

def sum_rate(p, G, w, sigma2):
    """True objective (29): sum_i w_i log(1 + SINR_i)."""
    signal = np.diag(G) * p                        # G_ii * p_i
    interf = G @ p - signal + sigma2               # sum_{j≠i} G_ij p_j + sigma^2
    return np.sum(w * np.log1p(signal / interf))   # log1p(x) = log(1+x)


"eq 33: the closed form optimal auxiliary variable"
def update_y(p, G, sigma2):
    """Eq (33): y_i = sqrt(G_ii p_i) / (sum_{j!=i} G_ij p_j + sigma^2)."""
    d = np.diag(G)                                 #signal gains - extracts the diagonal elements of G (2d matrix to 1D array)
    interf = G @ p - d * p + sigma2                # interference + noise per receiver
    return np.sqrt(d * p) / interf                 # sqrt(signal) / (interference + noise)
#this gives y values per one link

def f_q(p, y, G, w, sigma2):
    """Eq (32): quadratic-transformed objective (value and gradient wrt p)."""
    d = np.diag(G)
    off = G - np.diag(d)                       # off-diagonal (interference) gains
    arg = 1 + 2 * y * np.sqrt(d * p) - y**2 * (off @ p + sigma2) #log argument for each link(quad transformed SINR) proxy
    arg = np.maximum(arg, 1e-12)               # guard: keep log argument positive
    val = np.sum(w * np.log(arg))              #weighted sum of log arguments (objective value)

    # gradient: d/dp_k of sum_i w_i log(arg_i)
    coef = w / arg                                                 #w_i / arg_i
    grad = coef * y * np.sqrt(d) / np.sqrt(np.maximum(p, 1e-18))   # own-signal term
    grad -= off.T @ (coef * y**2)                                  # interference terms
    return val, grad


#G = channel gain matrix, w = weights, sigma2 = noise power, P_max = max power, p0 = initial power allocation, 
# tol = tolerance for convergence, max_iter = maximum iterations (cap for safety)
def direct_fp_power_control(G, w, sigma2, P_max, p0=None, tol=1e-8, max_iter=200):
    n = G.shape[0]  #number of users
    p = np.full(n, P_max / 2) if p0 is None else p0.copy()    # Step 0: feasible init, paper suggests half max power
    eps = 1e-10                                               # avoid sqrt(0) gradient
    history = [sum_rate(p, G, w, sigma2)]

    for _ in range(max_iter):
        y = update_y(p, G, sigma2)                            # Step 1: eq (33)
                                                              #using current p to find the auxiliary variable y (which is a function of p)

        # Step 2: convex problem (31) over p for fixed y
        res = minimize(lambda x: tuple(-v for v in f_q(x, y, G, w, sigma2)),
                       p, jac=True, method="L-BFGS-B",
                       bounds=[(eps, P_max)] * n)
        p = res.x

        #basically finding the min of the negative of the quadratic transformed objective function f_q, which is equivalent to maximizing f_q. The bounds ensure that the power allocations remain within the feasible range.
        #which is the same as the max of the original objective function f(p) = sum_i w_i log(1 + SINR_i) (eq 29)

        history.append(sum_rate(p, G, w, sigma2))
        if abs(history[-1] - history[-2]) < tol:              # until f converges
            break
    return p, np.array(history)


if __name__ == "__main__":

    #rng = np.random.default_rng(0)
    #n = 5
    # Constant (fixed) example: strong direct links, weaker cross links
    #G = rng.uniform(0.01, 0.2, (n, n))    #toy model of channel gains - uniform
                                          #cross channels: small (interference)
   # np.fill_diagonal(G, rng.uniform(0.8, 1.2, n)) # direct channels: large (signal)

   #w = np.ones(n)
  #  sigma2, P_max = 0.1, 1.0

  #  p, hist = direct_fp_power_control(G, w, sigma2, P_max)
  #  print("optimal powers :", np.round(p, 4))
  #  print("sum rate       :", hist[-1])
  #  print("iterations     :", len(hist) - 1)
  #  print("monotone?      :", bool(np.all(np.diff(hist) >= -1e-9)))
  #  print("all full power :", sum_rate(np.full(n, P_max), G, w, sigma2))


    rng = np.random.default_rng(0)
    n = 5
    # complex Rayleigh channels h_ij, then power gains G = |h|^2
    h = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2)
    G = np.abs(h) ** 2

    w = np.ones(n)
    sigma2, P_max = 0.1, 1.0

    p, hist = direct_fp_power_control(G, w, sigma2, P_max)
    print("optimal powers :", np.round(p, 4))
    print("Maximized sum rate       :", hist[-1])
    print("iterations     :", len(hist) - 1)
    print("monotone?      :", bool(np.all(np.diff(hist) >= -1e-9)))
    print("Sum rate when all at full power :", sum_rate(np.full(n, P_max), G, w, sigma2))



    