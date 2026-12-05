"""CBF safety filter as a QP (CasADi):

    min_u,s  (u_ref - u)^T (W + I/2) (u_ref - u) + w_s |s|^2
    s.t.     A u + s >= b,  s >= 0          (one row per CBF; slack only with a slack weight)
             lb <= u <= ub

For a barrier h(x, t) with dh/dt = dh/dq u + dh/dt|_obstacles the CBF row is dh/dq u >= -kappa(h) - dh/dt|_obstacles.
"""
from __future__ import annotations

import casadi as cs
import numpy as np

_FUNCTIONS = {
    "linear": lambda x: x,
    "quadratic": lambda x: x ** 2,
    "exponential": np.expm1,          # e^x - 1, so that kappa(0) = 0
    "logarithmic": np.log1p,
    "tanh": np.tanh,
}


class ClassK:
    """Extended class-K function: scale_pos * f_pos(x) for x >= 0, -scale_neg * f_neg(-x) for x < 0."""

    def __init__(self, type_pos: str = "linear", scale_pos: float = 1.0, type_neg: str = "linear", scale_neg: float = 1.0):
        for t in (type_pos, type_neg):
            if t not in _FUNCTIONS:
                raise ValueError(f"class-K function type '{t}': one of {', '.join(_FUNCTIONS)}")
        if scale_pos <= 0 or scale_neg <= 0:
            raise ValueError("class-K scales must be positive")
        self.f_pos, self.f_neg, self.scale_pos, self.scale_neg = _FUNCTIONS[type_pos], _FUNCTIONS[type_neg], scale_pos, scale_neg

    def __call__(self, x: float) -> float:
        return self.scale_pos * self.f_pos(x) if x >= 0 else -self.scale_neg * self.f_neg(-x)


class CbfQp:
    def __init__(self, n_u: int, n_rows: int, n_slack: int = 0, slack_weight: float = 1e6, solver: str = "osqp"):
        """``n_rows`` CBF rows, the first ``n_slack`` of them softened by a slack variable."""
        self.n_u, self.n_rows, self.n_slack = n_u, n_rows, n_slack
        u, s = cs.SX.sym("u", n_u), cs.SX.sym("s", n_slack)
        u_ref, W, A = cs.SX.sym("u_ref", n_u), cs.SX.sym("W", n_u, n_u), cs.SX.sym("A", n_rows, n_u)
        e = u_ref - u
        cost = e.T @ (W + 0.5 * cs.DM.eye(n_u)) @ e + slack_weight * s.T @ s
        g = A @ u + cs.vertcat(s, cs.DM.zeros(n_rows - n_slack))
        options = {"osqp": {"verbose": False}} if solver == "osqp" else {"printLevel": "none"} if solver == "qpoases" else {}
        self.solver = cs.qpsol("cbf_qp", solver, {"x": cs.vertcat(u, s), "p": cs.vertcat(u_ref, cs.vec(W), cs.vec(A)),
                                                  "f": cost, "g": g}, options)

    def solve(self, u_ref, W, A, b, lb, ub) -> np.ndarray:
        """The filtered input; raises RuntimeError if the QP has no solution."""
        p = np.concatenate([u_ref, np.ravel(W, order="F"), np.ravel(A, order="F")])
        lbx = np.concatenate([lb, np.zeros(self.n_slack)])
        ubx = np.concatenate([ub, np.full(self.n_slack, np.inf)])
        sol = self.solver(p=p, lbx=lbx, ubx=ubx, lbg=b, ubg=np.inf)
        u = np.asarray(sol["x"]).ravel()[:self.n_u]
        if not self.solver.stats()["success"] or not np.isfinite(u).all():
            raise RuntimeError(self.solver.stats().get("return_status", "QP failed"))
        return u
