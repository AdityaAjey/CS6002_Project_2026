"""
hrc_ip_solver.py
----------------
Exact Integer Programming solver for MIN BP HRC.

Implements the full IP model from Section D of the online supplement to:
  Manlove, McBride & Trimble (2017), Constraints 22:50-72.

Variables (Section D.2):
  x[i,p]     : binary, 1 iff resident r_i is assigned to his p-th choice hospital
               (p = l(r_i)+1 means unassigned)
  alpha[j,q] : binary, auxiliary for "h_j not full with better-than-rank-q assignees"
               (Constraint 13) -- used in Type 3a and 3d
  beta[j,q]  : binary, auxiliary for "h_j has < c_j-1 better-than-rank-q assignees"
               (Constraint 14) -- used in Type 3d
  theta[i,p] : binary, 1 iff r_i is in a blocking pair with his p-th choice hospital

Constraints (Section D.3):
  (1)-(4)  : binary domains
  (5)      : each resident assigned exactly once (or unassigned)
  (6)      : hospital capacity
  (7)      : couple consistency
  (8)      : Type 1  -- single resident blocking pairs
  (9)-(10) : Type 2a -- couple blocking (r2i stays)
  (11)-(12): Type 2b -- couple blocking (r2i-1 stays)
  (13)     : alpha definition
  (14)     : beta definition
  (15)     : Type 3a -- couple + two different hospitals
  (16)     : Type 3b/c -- couple + same hospital, free posts
  (17)     : Type 3d  -- couple + same hospital, full

Objective (Section D.4):
  Phase 1: minimize sum(theta[i,p])         -- find most-stable matching
  Phase 2: maximize sum(x[i,p])             -- maximise cardinality subject to k BPs

Uses scipy.optimize.milp which calls HiGHS (free, fast, exact).
"""

from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csc_matrix

from hrc_core import HRCInstance, Matching


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------

class IPIndex:
    """
    Assigns a flat integer index to every variable in the IP.
    Variable ordering: x vars, then alpha vars, then beta vars, then theta vars.
    """

    def __init__(self, inst: HRCInstance):
        self.inst = inst
        self._build(inst)

    def _build(self, inst: HRCInstance):
        idx = 0

        # x[i, p]  for each resident i, positions 1..l(r_i)+1
        # We use 0-based internally: position 0..l(r_i) where l(r_i) = unassigned
        self._x: dict[tuple[int, int], int] = {}
        for s in inst.singles:
            for p in range(len(s.pref_list) + 1):   # 0..l inclusive (l = unassigned)
                self._x[(s.rid, p)] = idx
                idx += 1
        for c in inst.couples:
            for rid in [c.r1, c.r2]:
                plen = len(c.joint_pref)
                for p in range(plen + 1):
                    self._x[(rid, p)] = idx
                    idx += 1

        self._x_end = idx

        # alpha[j, q]  hospital j, rank q (0-based rank)
        self._alpha: dict[tuple[int, int], int] = {}
        for h in inst.hospitals:
            for q in range(len(h.pref_list)):
                self._alpha[(h.hid, q)] = idx
                idx += 1

        self._alpha_end = idx

        # beta[j, q]
        self._beta: dict[tuple[int, int], int] = {}
        for h in inst.hospitals:
            for q in range(len(h.pref_list)):
                self._beta[(h.hid, q)] = idx
                idx += 1

        self._beta_end = idx

        # theta[i, p]  (only for actual pref positions, not unassigned)
        self._theta: dict[tuple[int, int], int] = {}
        for s in inst.singles:
            for p in range(len(s.pref_list)):
                self._theta[(s.rid, p)] = idx
                idx += 1
        for c in inst.couples:
            # Only track theta for r2i-1 (odd member); r2i theta is zero by convention
            for p in range(len(c.joint_pref)):
                self._theta[(c.r1, p)] = idx
                idx += 1

        self._theta_end = idx
        self.n_vars = idx

    def x(self, rid: int, p: int) -> int:
        return self._x[(rid, p)]

    def alpha(self, hid: int, q: int) -> int:
        return self._alpha[(hid, q)]

    def beta(self, hid: int, q: int) -> int:
        return self._beta[(hid, q)]

    def theta(self, rid: int, p: int) -> int:
        return self._theta[(rid, p)]

    def has_theta(self, rid: int, p: int) -> bool:
        return (rid, p) in self._theta

    def x_range(self):
        return range(self._x_end)

    def alpha_range(self):
        return range(self._x_end, self._alpha_end)

    def beta_range(self):
        return range(self._alpha_end, self._beta_end)

    def theta_range(self):
        return range(self._beta_end, self._theta_end)


# ---------------------------------------------------------------------------
# Constraint builder
# ---------------------------------------------------------------------------

class ConstraintBuilder:
    """
    Builds the sparse constraint matrix row by row using lil_matrix.
    Each call to add_constraint() adds one row: lb <= A_row * x <= ub.
    """

    def __init__(self, n_vars: int):
        self.n_vars = n_vars
        self.rows: list[dict[int, float]] = []
        self.lbs: list[float] = []
        self.ubs: list[float] = []

    def add(self, coeffs: dict[int, float], lb: float, ub: float):
        self.rows.append(coeffs)
        self.lbs.append(lb)
        self.ubs.append(ub)

    def build(self) -> tuple:
        n_rows = len(self.rows)
        A = lil_matrix((n_rows, self.n_vars), dtype=float)
        for r, row in enumerate(self.rows):
            for col, val in row.items():
                A[r, col] += val
        return csc_matrix(A), np.array(self.lbs), np.array(self.ubs)


# ---------------------------------------------------------------------------
# Build the full IP model
# ---------------------------------------------------------------------------

def build_ip(inst: HRCInstance) -> tuple[IPIndex, ConstraintBuilder, np.ndarray, np.ndarray]:
    """
    Build the full IP from Section D.
    Returns (index, cb, c_obj_min_bp, c_obj_max_size)
    where c_obj_* are the objective coefficient vectors.
    """
    idx = IPIndex(inst)
    cb  = ConstraintBuilder(idx.n_vars)
    INF = np.inf

    # Pre-build lookup tables
    hosp_by_id = {h.hid: h for h in inst.hospitals}
    single_by_rid = {s.rid: s for s in inst.singles}
    couple_by_r1  = {c.r1: c for c in inst.couples}
    couple_by_r2  = {c.r2: c for c in inst.couples}

    # R(h_j, q): set of (rid, p) such that h_j ranks rid at rank q (0-based)
    # and h_j is at position p (0-based) on rid's individual pref list
    R: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for h in inst.hospitals:
        for q, rid in enumerate(h.pref_list):
            if rid in single_by_rid:
                s = single_by_rid[rid]
                for p, hid in enumerate(s.pref_list):
                    if hid == h.hid:
                        R.setdefault((h.hid, q), []).append((rid, p))
            elif rid in couple_by_r1:
                c = couple_by_r1[rid]
                for p, (hp, hq) in enumerate(c.joint_pref):
                    if hp == h.hid:
                        R.setdefault((h.hid, q), []).append((rid, p))
            elif rid in couple_by_r2:
                c = couple_by_r2[rid]
                for p, (hp, hq) in enumerate(c.joint_pref):
                    if hq == h.hid:
                        R.setdefault((h.hid, q), []).append((rid, p))

    def sum_R_better_than(hid: int, q: int) -> dict[int, float]:
        """Sum of x[i',p'] for (i',p') in R(hj, q') for q' < q."""
        coeffs: dict[int, float] = {}
        for qq in range(q):
            for (rid2, p2) in R.get((hid, qq), []):
                v = idx.x(rid2, p2)
                coeffs[v] = coeffs.get(v, 0) + 1.0
        return coeffs

    def sum_R_better_than_exc(hid: int, q: int, exc_rid: int) -> dict[int, float]:
        """Same but skip (exc_rid, *) entries — used for same-hospital couple case."""
        coeffs: dict[int, float] = {}
        for qq in range(q):
            for (rid2, p2) in R.get((hid, qq), []):
                if rid2 == exc_rid:
                    continue
                v = idx.x(rid2, p2)
                coeffs[v] = coeffs.get(v, 0) + 1.0
        return coeffs

    # -----------------------------------------------------------------------
    # Constraint (5): each resident assigned to exactly one option
    # -----------------------------------------------------------------------
    for s in inst.singles:
        plen = len(s.pref_list)
        coeffs = {idx.x(s.rid, p): 1.0 for p in range(plen + 1)}
        cb.add(coeffs, 1.0, 1.0)

    for c in inst.couples:
        plen = len(c.joint_pref)
        for rid in [c.r1, c.r2]:
            coeffs = {idx.x(rid, p): 1.0 for p in range(plen + 1)}
            cb.add(coeffs, 1.0, 1.0)

    # -----------------------------------------------------------------------
    # Constraint (6): hospital capacity
    # -----------------------------------------------------------------------
    for h in inst.hospitals:
        coeffs: dict[int, float] = {}
        for s in inst.singles:
            for p, hid in enumerate(s.pref_list):
                if hid == h.hid:
                    v = idx.x(s.rid, p)
                    coeffs[v] = coeffs.get(v, 0) + 1.0
        for c in inst.couples:
            for p, (hp, hq) in enumerate(c.joint_pref):
                if hp == h.hid:
                    v = idx.x(c.r1, p)
                    coeffs[v] = coeffs.get(v, 0) + 1.0
                if hq == h.hid:
                    v = idx.x(c.r2, p)
                    coeffs[v] = coeffs.get(v, 0) + 1.0
        if coeffs:
            cb.add(coeffs, -INF, float(h.capacity))

    # -----------------------------------------------------------------------
    # Constraint (7): couple consistency  x[2i-1, p] = x[2i, p]
    # -----------------------------------------------------------------------
    for c in inst.couples:
        plen = len(c.joint_pref)
        for p in range(plen + 1):
            # x[r1, p] - x[r2, p] = 0
            cb.add({idx.x(c.r1, p): 1.0, idx.x(c.r2, p): -1.0}, 0.0, 0.0)

    # -----------------------------------------------------------------------
    # Constraint (8): Type 1 blocking pairs (single residents)
    # For each single ri and position p (0-based):
    #   c_j * (sum_{p'>p} x[i,p'] - theta[i,p]) <= sum_{q'<q} R(hj, q')
    # -----------------------------------------------------------------------
    for s in inst.singles:
        plen = len(s.pref_list)
        for p in range(plen):
            hid = s.pref_list[p]
            h   = hosp_by_id[hid]
            q   = h.rank_of(s.rid)
            if q is None:
                continue
            cj = float(h.capacity)

            # LHS: c_j * (sum_{p'>p} x[i,p'] - theta[i,p])  <= RHS
            # Rearranged: c_j * sum_{p'>p} x[i,p'] - c_j*theta[i,p] - RHS <= 0
            # As lb <= Ax <= ub:  the row is:
            #   c_j * sum_{p'>p} x - c_j*theta - sum_R_better <= 0, lb=-inf
            coeffs: dict[int, float] = {}
            for pp in range(p + 1, plen + 1):
                v = idx.x(s.rid, pp)
                coeffs[v] = coeffs.get(v, 0) + cj
            coeffs[idx.theta(s.rid, p)] = coeffs.get(idx.theta(s.rid, p), 0) - cj
            rhs = sum_R_better_than(hid, q)
            for v, coef in rhs.items():
                coeffs[v] = coeffs.get(v, 0) - coef
            cb.add(coeffs, -INF, 0.0)

    # -----------------------------------------------------------------------
    # Constraints (9)-(12): Type 2a and 2b blocking pairs (couples)
    # -----------------------------------------------------------------------
    for c in inst.couples:
        plen = len(c.joint_pref)
        r1, r2 = c.r1, c.r2

        for p1 in range(plen):
            hj1_id, hj2_id = c.joint_pref[p1]

            # --- Type 2a (Constraint 9 / 10) ---
            # r2 stays at same hospital as p2, r1 wants hj1
            # Find all p2 > p1 where pref(r2, p1) == pref(r2, p2)
            for p2 in range(p1 + 1, plen):
                _, hj2_p2 = c.joint_pref[p2]
                if hj2_id != hj2_p2:
                    continue
                # General case (Constraint 9)
                h = hosp_by_id[hj1_id]
                q = h.rank_of(r1)
                if q is None:
                    continue
                cj1 = float(h.capacity)
                # c_j1*(x[r1,p2] - theta[r1,p1]) <= sum_R_better(hj1, q)
                coeffs: dict[int, float] = {}
                coeffs[idx.x(r1, p2)] = cj1
                coeffs[idx.theta(r1, p1)] = -cj1
                rhs = sum_R_better_than(hj1_id, q)
                for v, coef in rhs.items():
                    coeffs[v] = coeffs.get(v, 0) - coef
                cb.add(coeffs, -INF, 0.0)

                # Special case: hj1 == hj2 (same hospital) (Constraint 10)
                if hj1_id == hj2_id:
                    q_r2 = h.rank_of(r2)
                    if q_r2 is None:
                        continue
                    # (c_j1-1)*(x[r1,p2] - theta[r1,p1]) <= sum_R_better_exc(hj1,q, r2)
                    coeffs2: dict[int, float] = {}
                    coeffs2[idx.x(r1, p2)] = cj1 - 1
                    coeffs2[idx.theta(r1, p1)] = -(cj1 - 1)
                    rhs2 = sum_R_better_than_exc(hj1_id, q, r2)
                    for v, coef in rhs2.items():
                        coeffs2[v] = coeffs2.get(v, 0) - coef
                    cb.add(coeffs2, -INF, 0.0)

            # --- Type 2b (Constraint 11 / 12) ---
            # r1 stays at same hospital as p2, r2 wants hj2
            for p2 in range(p1 + 1, plen):
                hj1_p2, _ = c.joint_pref[p2]
                if hj1_id != hj1_p2:
                    continue
                h = hosp_by_id[hj2_id]
                q = h.rank_of(r2)
                if q is None:
                    continue
                cj2 = float(h.capacity)
                # Constraint 11
                coeffs: dict[int, float] = {}
                coeffs[idx.x(r1, p2)] = cj2
                coeffs[idx.theta(r1, p1)] = -cj2
                rhs = sum_R_better_than(hj2_id, q)
                for v, coef in rhs.items():
                    coeffs[v] = coeffs.get(v, 0) - coef
                cb.add(coeffs, -INF, 0.0)

                # Special case: hj1 == hj2 (Constraint 12)
                if hj1_id == hj2_id:
                    q_r1 = h.rank_of(r1)
                    if q_r1 is None:
                        continue
                    coeffs2: dict[int, float] = {}
                    coeffs2[idx.x(r1, p2)] = cj2 - 1
                    coeffs2[idx.theta(r1, p1)] = -(cj2 - 1)
                    rhs2 = sum_R_better_than_exc(hj2_id, q, r1)
                    for v, coef in rhs2.items():
                        coeffs2[v] = coeffs2.get(v, 0) - coef
                    cb.add(coeffs2, -INF, 0.0)

    # -----------------------------------------------------------------------
    # Constraint (13): alpha definition
    # alpha[j,q] >= 1 - (sum_R_better(hj, q)) / c_j
    # i.e.  c_j * alpha[j,q] + sum_R_better(hj,q) >= c_j  (rearranged)
    #   =>  -c_j*alpha - sum_R_better <= -c_j  never; keep as:
    #  sum_R_better + c_j * alpha >= c_j  ... but we want >= 1 - stuff/cj
    # Directly: alpha[j,q] >= 1 - (1/c_j)*sum_R
    # As linear:  c_j * alpha[j,q] + sum_R_better >= c_j
    # i.e. lb = c_j, row = c_j*alpha + sum_R_better, ub = inf
    # -----------------------------------------------------------------------
    for h in inst.hospitals:
        cj = float(h.capacity)
        for q in range(len(h.pref_list)):
            rhs = sum_R_better_than(h.hid, q)
            coeffs: dict[int, float] = {idx.alpha(h.hid, q): cj}
            for v, coef in rhs.items():
                coeffs[v] = coeffs.get(v, 0) + coef
            cb.add(coeffs, cj, INF)

    # -----------------------------------------------------------------------
    # Constraint (14): beta definition
    # beta[j,q] >= 1 - (sum_R_better(hj,q)) / (c_j - 1)
    # =>  (c_j-1)*beta[j,q] + sum_R_better >= c_j - 1
    # -----------------------------------------------------------------------
    for h in inst.hospitals:
        cj = float(h.capacity)
        if cj < 2:
            # c_j - 1 = 0: beta is always 1 (hospital can never have c_j-1=0 better assignees)
            # Enforce beta[j,q] = 1 for all q
            for q in range(len(h.pref_list)):
                cb.add({idx.beta(h.hid, q): 1.0}, 1.0, 1.0)
            continue
        for q in range(len(h.pref_list)):
            rhs = sum_R_better_than(h.hid, q)
            coeffs: dict[int, float] = {idx.beta(h.hid, q): cj - 1}
            for v, coef in rhs.items():
                coeffs[v] = coeffs.get(v, 0) + coef
            cb.add(coeffs, cj - 1, INF)

    # -----------------------------------------------------------------------
    # Constraint (15): Type 3a blocking pairs (couple + two different hospitals)
    # sum_{p'>p} x[r1,p'] + alpha[j1,q1] + alpha[j2,q2] - theta[r1,p] <= 2
    # -----------------------------------------------------------------------
    for c in inst.couples:
        plen = len(c.joint_pref)
        r1, r2 = c.r1, c.r2
        for p in range(plen):
            hj1_id, hj2_id = c.joint_pref[p]
            if hj1_id == hj2_id:
                continue
            hj1 = hosp_by_id[hj1_id]
            hj2 = hosp_by_id[hj2_id]
            q1 = hj1.rank_of(r1)
            q2 = hj2.rank_of(r2)
            if q1 is None or q2 is None:
                continue

            coeffs: dict[int, float] = {}
            for pp in range(p + 1, plen + 1):
                v = idx.x(r1, pp)
                coeffs[v] = coeffs.get(v, 0) + 1.0
            coeffs[idx.alpha(hj1_id, q1)] = coeffs.get(idx.alpha(hj1_id, q1), 0) + 1.0
            coeffs[idx.alpha(hj2_id, q2)] = coeffs.get(idx.alpha(hj2_id, q2), 0) + 1.0
            coeffs[idx.theta(r1, p)]      = coeffs.get(idx.theta(r1, p), 0) - 1.0
            cb.add(coeffs, -INF, 2.0)

    # -----------------------------------------------------------------------
    # Constraint (16): Type 3b/c blocking pairs (couple + same hospital, free posts)
    # c_j*(sum_{p'>p} x[r1,p'] - theta[r1,p]) - (sum_R_better(hj,q))/(c_j-1)
    #   <= sum_R_all(hj)
    # where q = min(rank(hj, r1), rank(hj, r2))
    # Written as a linear constraint (multiply through):
    # c_j*(sum x - theta) - sum_R_better*(c_j/(c_j-1)) <= sum_R_all*(c_j-1)/c_j
    # Cleaner form from paper directly:
    # c_j*(sum x - theta) - sum_R_better / (c_j-1) <= sum_R_all
    # Since we need integer coefficients, multiply through by (c_j-1):
    # c_j*(c_j-1)*(sum x - theta) - sum_R_better*c_j <= sum_R_all*(c_j-1)
    # But paper's Eq(16) isn't in integer form — re-read it:
    # LHS = c_j*(stuff - theta) - sum_R_better(q)/(c_j-1)  <= sum_R_all(hj)
    # Multiply by (c_j-1):
    # c_j*(c_j-1)*(sum x - theta) - sum_R_better <= sum_R_all*(c_j-1)
    # -----------------------------------------------------------------------
    for c in inst.couples:
        plen = len(c.joint_pref)
        r1, r2 = c.r1, c.r2
        for p in range(plen):
            hj1_id, hj2_id = c.joint_pref[p]
            if hj1_id != hj2_id:
                continue
            hj = hosp_by_id[hj1_id]
            q1 = hj.rank_of(r1)
            q2 = hj.rank_of(r2)
            if q1 is None or q2 is None:
                continue
            q = min(q1, q2)
            cj = float(hj.capacity)
            cj1 = cj - 1.0 if cj > 1 else 1.0

            # Multiply Eq(16) by (c_j-1):
            # c_j*(c_j-1)*(sum x[r1,p'>p] - theta) - sum_R_better(q) <= sum_R_all*(c_j-1)
            factor = cj * cj1
            coeffs: dict[int, float] = {}
            for pp in range(p + 1, plen + 1):
                v = idx.x(r1, pp)
                coeffs[v] = coeffs.get(v, 0) + factor
            coeffs[idx.theta(r1, p)] = coeffs.get(idx.theta(r1, p), 0) - factor

            rhs_better = sum_R_better_than(hj1_id, q)
            for v, coef in rhs_better.items():
                coeffs[v] = coeffs.get(v, 0) - coef

            # RHS: sum_R_all * (c_j-1)
            rhs_all: dict[int, float] = {}
            for qq in range(len(hj.pref_list)):
                for (rid2, p2) in R.get((hj1_id, qq), []):
                    v = idx.x(rid2, p2)
                    rhs_all[v] = rhs_all.get(v, 0) + cj1

            for v, coef in rhs_all.items():
                coeffs[v] = coeffs.get(v, 0) - coef

            cb.add(coeffs, -INF, 0.0)

    # -----------------------------------------------------------------------
    # Constraint (17): Type 3d blocking pairs (couple + same hospital, full)
    # sum_{p'>p} x[r1,p'] + alpha[j,q_max] + beta[j,q_min] - theta[r1,p] <= 2
    # where q_min = min(rank(hj,r1), rank(hj,r2)), q_max = max(...)
    # -----------------------------------------------------------------------
    for c in inst.couples:
        plen = len(c.joint_pref)
        r1, r2 = c.r1, c.r2
        for p in range(plen):
            hj1_id, hj2_id = c.joint_pref[p]
            if hj1_id != hj2_id:
                continue
            hj = hosp_by_id[hj1_id]
            q1 = hj.rank_of(r1)
            q2 = hj.rank_of(r2)
            if q1 is None or q2 is None:
                continue
            q_min = min(q1, q2)
            q_max = max(q1, q2)

            coeffs: dict[int, float] = {}
            for pp in range(p + 1, plen + 1):
                v = idx.x(r1, pp)
                coeffs[v] = coeffs.get(v, 0) + 1.0
            coeffs[idx.alpha(hj1_id, q_max)] = coeffs.get(idx.alpha(hj1_id, q_max), 0) + 1.0
            coeffs[idx.beta(hj1_id, q_min)]  = coeffs.get(idx.beta(hj1_id, q_min), 0)  + 1.0
            coeffs[idx.theta(r1, p)]          = coeffs.get(idx.theta(r1, p), 0) - 1.0
            cb.add(coeffs, -INF, 2.0)

    # -----------------------------------------------------------------------
    # Objective vectors
    # -----------------------------------------------------------------------
    # Phase 1: minimize sum(theta)
    c_min_bp = np.zeros(idx.n_vars)
    for v in idx.theta_range():
        c_min_bp[v] = 1.0

    # Phase 2: maximize sum(x[i,p]) for p < l(r_i)+1  (i.e. not the unassigned slot)
    c_max_size = np.zeros(idx.n_vars)
    for s in inst.singles:
        for p in range(len(s.pref_list)):
            c_max_size[idx.x(s.rid, p)] = -1.0   # negative because milp minimises
    for c in inst.couples:
        for p in range(len(c.joint_pref)):
            c_max_size[idx.x(c.r1, p)] = -1.0

    return idx, cb, c_min_bp, c_max_size


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def solve_min_bp_ip(inst: HRCInstance, time_limit: float = 120.0
                    ) -> tuple[Matching, int, float]:
    """
    Solve MIN BP HRC exactly using the IP from Section D.

    Returns (matching, n_blocking_pairs, solve_time_seconds).
    """
    t0 = time.perf_counter()

    idx, cb, c_min_bp, c_max_size = build_ip(inst)
    A, lb_vec, ub_vec = cb.build()

    n_vars = idx.n_vars
    integrality = np.ones(n_vars)          # all binary
    bounds = Bounds(lb=0.0, ub=1.0)
    constraints = LinearConstraint(A, lb_vec, ub_vec)

    # ---- Phase 1: minimise blocking pairs ----
    res1 = milp(
        c_min_bp,
        constraints=constraints,
        integrality=integrality,
        bounds=bounds,
        options={"time_limit": time_limit, "mip_rel_gap": 1e-6}
    )

    if res1.x is None:
        # Infeasible / timed out — return empty matching
        print(res1.status)
        print(res1.message)
        return Matching(inst), -1, time.perf_counter() - t0


    k = int(round(res1.fun))

    # ---- Phase 2: maximise cardinality subject to k BPs ----
    # Add constraint: sum(theta) <= k
    from scipy.sparse import vstack
    theta_row = np.zeros((1, n_vars))
    for v in idx.theta_range():
        theta_row[0, v] = 1.0
    A2 = vstack([A, csc_matrix(theta_row)])
    lb2 = np.append(lb_vec, -np.inf)
    ub2 = np.append(ub_vec, float(k))
    constraints2 = LinearConstraint(A2, lb2, ub2)

    res2 = milp(
        c_max_size,
        constraints=constraints2,
        integrality=integrality,
        bounds=bounds,
        options={"time_limit": time_limit, "mip_rel_gap": 1e-6}
    )

    x_sol = res2.x if res2.x is not None else res1.x

    # ---- Decode solution into Matching ----
    matching = Matching(inst)
    for s in inst.singles:
        for p, hid in enumerate(s.pref_list):
            if x_sol[idx.x(s.rid, p)] > 0.5:
                matching.assign(s.rid, hid)
                break
    for c in inst.couples:
        for p, (hp, hq) in enumerate(c.joint_pref):
            if x_sol[idx.x(c.r1, p)] > 0.5:
                matching.assign(c.r1, hp)
                matching.assign(c.r2, hq)
                break

    elapsed = time.perf_counter() - t0
    return matching, k, elapsed
