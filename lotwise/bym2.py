"""BYM2 area model with lot features, for the fee multiples (2026-12-03).

    y_i = b0 + x_i . beta + u_area(i) + e_i,        e_i ~ N(0, sigma_e^2)
    u   = sigma_u * (sqrt(rho) * phi + sqrt(1 - rho) * theta)

y_i is a past sale's log(actual $/BSF / its 5-comp base), x_i its standardized lot features. phi is an intrinsic CAR
(ICAR) effect on the NTA adjacency graph, scaled per connected piece of the map so its typical marginal variance is 1
(Riebler et al. 2016); NTAs with no neighbor get only theta. theta is iid N(0, 1). rho is the share of the area
variation that is spatially smooth and sigma_u its size. NTAs with few or no sales borrow from their neighbors through phi
and from the overall level through b0, by as much as the data supports.

Fitted the INLA way but simpler: given (sigma_e, sigma_u, rho) everything is Gaussian, so the exact marginal likelihood and
the posterior of (b0, beta, u) come from small dense matrices (about 270 x 270). The hyperparameters are set at their
posterior mode with a PC prior on sigma_u (P(sigma_u > 0.5) = 0.01), a uniform prior on rho and a weak prior on sigma_e;
then the posterior mean and sd of every NTA's b0 + u_k and of beta are reported (empirical Bayes)."""
import math
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore", message=".*encountered in (matmul|det|slogdet).*")   # macOS Accelerate false alarms


def scaled_icar_cov(K: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """Generalized inverse of the ICAR precision, block by connected piece, each scaled so the geometric mean of its
    marginal variances is 1. Isolated nodes get variance 1 (they act as iid)."""
    W = np.zeros((K, K))
    for a, b in edges:
        if a != b:
            W[a, b] = W[b, a] = 1.0
    ncomp, lab = connected_components(W, directed=False)
    R = np.zeros((K, K))
    for c in range(ncomp):
        idx = np.nonzero(lab == c)[0]
        if len(idx) == 1:
            R[idx[0], idx[0]] = 1.0
            continue
        Wc = W[np.ix_(idx, idx)]
        Q = np.diag(Wc.sum(1)) - Wc
        Qp = np.linalg.pinv(Q + 1e-9 * np.eye(len(idx)))            # sum-to-zero generalized inverse
        Qp -= Qp.mean(0, keepdims=True)
        Qp -= Qp.mean(1, keepdims=True)
        s = math.exp(np.mean(np.log(np.clip(np.diag(Qp), 1e-12, None))))
        R[np.ix_(idx, idx)] = Qp / s
    return R


def fit(y: np.ndarray, X: np.ndarray, area: np.ndarray, K: int, edges: list[tuple[int, int]], beta_sd: float = 1.0,
        b0_sd: float = 10.0, pc_sigma_u: float = 0.5, w: np.ndarray | None = None) -> dict:
    """b0_sd: prior sd of the intercept around 0 (small = stay near the default); pc_sigma_u: P(sigma_u > pc_sigma_u) = 0.01;
    w: observation weights (noise variance sigma_e^2 / w_i)."""
    n, p = X.shape
    R = scaled_icar_cov(K, edges)
    sw = np.sqrt(w) if w is not None else np.ones(n)
    H = np.zeros((n, 1 + p + K))
    H[:, 0] = 1.0
    H[:, 1:1 + p] = X
    H[np.arange(n), 1 + p + area] = 1.0
    Hw, yw = H * sw[:, None], y * sw
    HtH, Hty, yy = Hw.T @ Hw, Hw.T @ yw, float(yw @ yw)
    logw = float(np.sum(np.log(sw ** 2)))
    lam = -math.log(0.01) / pc_sigma_u                               # PC prior rate on sigma_u
    P_fix = np.diag([1 / b0_sd ** 2] + [1 / beta_sd ** 2] * p)       # intercept around 0, ridge on beta

    def parts(h):
        se, su, rho = math.exp(h[0]), math.exp(h[1]), 1 / (1 + math.exp(-h[2]))
        Su = su ** 2 * (rho * R + (1 - rho) * np.eye(K))
        Pu = np.linalg.inv(Su)
        P0 = np.zeros((1 + p + K, 1 + p + K))
        P0[:1 + p, :1 + p] = P_fix
        P0[1 + p:, 1 + p:] = Pu
        Ppost = P0 + HtH / se ** 2
        L = np.linalg.cholesky(Ppost)
        m = np.linalg.solve(L.T, np.linalg.solve(L, Hty / se ** 2))
        resid2 = yy - 2 * m @ Hty + m @ HtH @ m
        _, logdet_P0u = np.linalg.slogdet(Pu)
        logdet_P0 = logdet_P0u + float(np.sum(np.log(np.diag(P_fix))))
        loglik = (-0.5 * n * math.log(2 * math.pi * se ** 2) + 0.5 * logw - 0.5 * resid2 / se ** 2 - 0.5 * m @ P0 @ m
                  + 0.5 * logdet_P0 - float(np.sum(np.log(np.diag(L)))))
        # log priors on the working scale (Jacobians included): PC on sigma_u, uniform rho, half-normal(1) on sigma_e
        lp = (math.log(lam) - lam * su + h[1]) + (math.log(rho) + math.log(1 - rho)) + (-0.5 * se ** 2 + h[0])
        return loglik + lp, m, L, (se, su, rho)

    best = None
    for start in ([math.log(0.5), math.log(0.2), 0.0], [math.log(0.4), math.log(0.1), 1.5], [math.log(0.6), math.log(0.3), -1.5]):
        r = minimize(lambda h: -parts(h)[0], np.array(start), method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    obj, m, L, (se, su, rho) = parts(best.x)
    Linv = np.linalg.inv(L)
    cov = Linv.T @ Linv
    idx_u = 1 + p + np.arange(K)
    area_mean = m[0] + m[idx_u]
    area_var = cov[0, 0] + np.diag(cov)[idx_u] + 2 * cov[0, idx_u]
    return {"b0": float(m[0]), "beta": m[1:1 + p].tolist(), "beta_sd": np.sqrt(np.diag(cov)[1:1 + p]).tolist(),
            "area_log": area_mean.tolist(), "area_se": np.sqrt(area_var).tolist(), "u": m[idx_u].tolist(),
            "sigma_e": se, "sigma_u": su, "rho": rho, "log_post": float(obj), "n": n}
