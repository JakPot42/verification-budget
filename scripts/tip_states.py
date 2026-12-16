"""The two-state tip model. The one-state verification budget (scripts/verification_budget.py)
gives every step the same p, d, r and f. Here the tip is good (G) or degraded (D) and changes attempt by attempt;
a tip check on the inspection image can flag a degraded tip, and a flag sends the tip to reconditioning, off the
build site (the paper, Section IV.F).

Per attempt, in this order:
  1. the attempt, with the tip's success rate p (p_D <= p_G);
  2. on a failure: detection d and repair r, and a retry if both; on a success: a false alarm f, then damage delta.
     As in the one-state model, with the tip's own d, r and f;
  3. aging: a good tip becomes degraded with probability a; a degraded one recovers by itself with probability b;
  4. the tip check, on the same inspection image: it flags a degraded tip with probability q, a good one with w;
  5. on a flag, reconditioning: each event restores a good tip with probability c (a good tip stays good), and the
     check is repeated until it passes. A missed check (1 - q) sends a degraded tip back to building.

Exact, no simulation: within a step the attempts form an absorbing Markov chain on the tip state (2 x 2, solved in
closed form), and a build of N steps is a product of 2 x 2 matrices. Pure Python floats, so the committed tables are
the same on every machine.

Every parameter value is illustrative: no source gives them for mechanosynthesis. The one anchor is Achal et al.
2018's rate of minor tip changes in hydrogen lithography, about one per 10 dangling bonds (a = 0.1, the pessimistic
end of the sweep). Every table says so.

Writes the CSVs docs/verification-budget/tip-states-*.csv and docs/verification-budget/tip-states.md, rendered from
the same numbers.

Usage (from the repository root):
    python scripts/tip_states.py           # write the tables
    python scripts/tip_states.py --check   # exit 1 if a committed table is out of date
"""

from __future__ import annotations

import argparse
import functools
import itertools
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import verification_budget as vb  # the one-state model, in this folder

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "verification-budget"

G, D = 0, 1  # tip states, as indices into every pair, vector and matrix below
GOOD = (1.0, 0.0)  # a build that starts with a good tip

# ------------------------------------------------------------------ the illustrative values

D_G = R_G = 0.995  # so d r = 0.990025, about the one-state results' 0.99
# The supplementary table's values (with d_D = d_G, r_D = r_G and f = 0); the least-q and false-alarm tables take
# their other values from here too.
BASE = {"p_g": 0.93, "p_d": 0.84, "q": 0.9, "w": 0.01}
# Table IV, the correlated-failure effect: one row per (p_D, a, d_D / d_G), with r_D = r_G, f = 0 and N = 1,000.
TABLE_IV = {"p_g": 0.97, "c": 0.9, "q": 0.9, "w": 0.01}
TABLE_IV_P_DS = (0.84, 0.5)
TABLE_IV_AS = (0.01, 0.1)
STATIONARY_COLUMN_IF = 0.001  # Table IV shows the stationary start only if it moves a yield by more than this
AS =(0.001, 0.01, 0.1)  # per attempt; 0.1 is Achal et al. 2018's minor tip changes in lithography, conservatively
CS = (0.25, 0.5, 0.9, 1.0)
P_GS = (0.97, 0.93)
P_DS = (0.84, 0.7, 0.5)  # 0.84 is CBN's lowest step yield, reused as a value only
QS = (0.5, 0.9, 0.99)
WS = (0.0, 0.01, 0.05)
D_RATIOS = (1.0, 0.9, 0.5)  # d_D / d_G
R_RATIOS = (1.0, 0.9)  # r_D / r_G
F_G, DELTA, F_RATIOS = 0.005, 0.05, (1.0, 2.0, 5.0)  # the false-alarm sensitivity case; f_D / f_G
NS = (100, 1_000)  # the sweep's build lengths; the supplementary table shows N = 1,000 only
NS_CURVE = (10, 100, 1_000, 10_000)
TARGET, TARGET_N = 0.5, 1_000  # for the least q
LABEL = "Illustrative values: no source gives these parameters for mechanosynthesis."


# ------------------------------------------------------------------ 2 x 2 arithmetic (tuples of floats)


def _mul(x, y):
    return ((x[0][0] * y[0][0] + x[0][1] * y[1][0], x[0][0] * y[0][1] + x[0][1] * y[1][1]),
            (x[1][0] * y[0][0] + x[1][1] * y[1][0], x[1][0] * y[0][1] + x[1][1] * y[1][1]))


def _add(x, y):
    return ((x[0][0] + y[0][0], x[0][1] + y[0][1]), (x[1][0] + y[1][0], x[1][1] + y[1][1]))


def _col(x, v):
    """x v, v a column."""
    return (x[0][0] * v[0] + x[0][1] * v[1], x[1][0] * v[0] + x[1][1] * v[1])


def _row(v, x):
    """v x, v a row."""
    return (v[0] * x[0][0] + v[1] * x[1][0], v[0] * x[0][1] + v[1] * x[1][1])


def _dot(u, v):
    return u[0] * v[0] + u[1] * v[1]


def _scale_rows(v, x):
    """diag(v) x."""
    return ((v[0] * x[0][0], v[0] * x[0][1]), (v[1] * x[1][0], v[1] * x[1][1]))


def _inv_one_minus(x):
    """(I - x)^-1."""
    a, b, c, d = 1.0 - x[0][0], -x[0][1], -x[1][0], 1.0 - x[1][1]
    det = a * d - b * c
    return ((d / det, -b / det), (-c / det, a / det))


I2 = ((1.0, 0.0), (0.0, 1.0))
Z2 = ((0.0, 0.0), (0.0, 0.0))


def _power_sum(x, n: int):
    """(x^n, x^0 + x^1 + ... + x^(n-1)), by binary powering: (P, S) for k + m steps is (P_k P_m, S_k + P_k S_m)."""
    p, s = I2, Z2
    bp, bs = x, I2
    while n:
        if n & 1:
            p, s = _mul(p, bp), _add(s, _mul(p, bs))
        bp, bs = _mul(bp, bp), _add(bs, _mul(bp, bs))
        n >>= 1
    return p, s


# ------------------------------------------------------------------ the model


@dataclass(frozen=True)
class Tip:
    """One parameter set. Each pair is (good tip, degraded tip)."""

    p: tuple[float, float]
    d: tuple[float, float]
    r: tuple[float, float]
    a: float
    c: float
    q: float
    w: float
    f: tuple[float, float] = (0.0, 0.0)
    delta: float = 0.0
    b: float = 0.0

    def __post_init__(self):
        for name in ("p", "d", "r", "f"):
            for x in getattr(self, name):
                vb._check(name, x)
        for name in ("a", "b", "c", "q", "w", "delta"):
            vb._check(name, getattr(self, name))
        p, d, r, f = self.p, self.d, self.r, self.f
        if p[D] > p[G] or d[D] > d[G] or r[D] > r[G] or f[D] < f[G]:
            raise ValueError("a degraded tip is no better than a good one: p_D <= p_G, d_D <= d_G, r_D <= r_G, "
                             "f_D >= f_G")
        if self.w == 1.0:
            raise ValueError("w = 1: the check flags every good tip, so reconditioning never ends")
        if self.q == 1.0 and self.c == 0.0:
            raise ValueError("q = 1 and c = 0: a degraded tip is flagged forever and never restored")
        if any((1.0 - p[i]) * d[i] * r[i] == 1.0 for i in (G, D)):
            raise ValueError("p = 0 with perfect detection and repair: the step retries forever")


def tip(p_g: float, p_d: float, a: float, c: float, q: float, w: float, *, d_g: float = D_G, r_g: float = R_G,
        d_ratio: float = 1.0, r_ratio: float = 1.0, f_g: float = 0.0, f_ratio: float = 1.0, delta: float = 0.0,
        b: float = 0.0) -> Tip:
    """A parameter set with the degraded tip's d, r and f given as ratios to the good tip's."""
    return Tip(p=(p_g, p_d), d=(d_g, d_g * d_ratio), r=(r_g, r_g * r_ratio), a=a, c=c, q=q, w=w,
               f=(f_g, f_g * f_ratio), delta=delta, b=b)


def recondition(q: float, w: float, c: float):
    """The check after aging, repeated until it passes. Returns K (row: the tip before the check; column: after) and
    e, the expected reconditioning events, by the tip before the check.
    A good tip stays good; each check flags it again with w, so e_G = w + w e_G = w / (1 - w).
    A degraded tip leaves still degraded with x = (1 - q) + q (1 - c) x, so x = (1 - q) / [1 - q (1 - c)], and
    e_D = q [1 + c e_G + (1 - c) e_D]."""
    e_g = w / (1.0 - w)
    loop = 1.0 - q * (1.0 - c)
    return ((1.0, 0.0), (q * c / loop, (1.0 - q) / loop)), (e_g, q * (1.0 + c * e_g) / loop)


def per_attempt(t: Tip):
    """T, the tip's transition over one attempt (aging, then the check and any reconditioning), and the expected
    reconditioning events per attempt, by the tip at the attempt."""
    aging = ((1.0 - t.a, t.a), (t.b, 1.0 - t.b))
    k, e = recondition(t.q, t.w, t.c)
    return _mul(aging, k), _col(aging, e)


@dataclass(frozen=True)
class Step:
    """One step, by the tip at its first attempt (rows) and at the next step's first attempt (columns)."""

    correct: tuple  # A: the step ends correct
    escaped: tuple  # E: it ends with an escaped defect
    visits: tuple  # the fundamental matrix (I - R)^-1: expected attempts with each tip
    attempts: tuple[float, float]
    repairs: tuple[float, float]  # repair runs: on detected failures and on false alarms
    reconditionings: tuple[float, float]


def step(t: Tip) -> Step:
    """Per attempt with tip i: correct with p_i (1 - f_i delta); a retry with (1 - p_i) d_i r_i; otherwise an escaped
    defect. The tip then moves by T. With R = diag(retry) T, (I - R) X = diag(outcome) T gives A and E."""
    tr, events = per_attempt(t)
    p, d, r, f = t.p, t.d, t.r, t.f
    ok = tuple(p[i] * (1.0 - f[i] * t.delta) for i in (G, D))
    esc = tuple((1.0 - p[i]) * (1.0 - d[i] * r[i]) + p[i] * f[i] * t.delta for i in (G, D))
    retry = tuple((1.0 - p[i]) * d[i] * r[i] for i in (G, D))
    visits = _inv_one_minus(_scale_rows(retry, tr))
    repair_runs = tuple(p[i] * f[i] + (1.0 - p[i]) * d[i] for i in (G, D))
    return Step(correct=_mul(visits, _scale_rows(ok, tr)), escaped=_mul(visits, _scale_rows(esc, tr)), visits=visits,
                attempts=_col(visits, (1.0, 1.0)), repairs=_col(visits, repair_runs),
                reconditionings=_col(visits, events))


def step_tip_chain(s: Step):
    """M = A + E: the tip at the start of one step to the start of the next, whether or not the step ended correct."""
    return _add(s.correct, s.escaped)


def stationary(t: Tip) -> tuple[float, float] | None:
    """pi M = pi, sum 1. None if the tip never changes state (then every distribution is stationary)."""
    m = step_tip_chain(step(t))
    out, back = m[G][D], m[D][G]
    if out + back == 0.0:
        return None
    return back / (out + back), out / (out + back)


@dataclass(frozen=True)
class Build:
    """A build of n steps. The counts are totals over all n steps, every step counted (as the one-state model counts
    attempts), whether or not an earlier step ended with an escaped defect."""

    n: int
    yield_: float  # every step ends correct: start A^n 1
    attempts: float
    repairs: float
    reconditionings: float
    share_good: float  # the share of the attempts made with a good tip


def build(t: Tip, n: int, start: tuple[float, float] = GOOD) -> Build:
    s = step(t)
    a_n, _ = _power_sum(s.correct, n)
    _, m_sum = _power_sum(step_tip_chain(s), n)
    starts = _row(start, m_sum)  # the expected number of steps that start with each tip
    visits = _row(starts, s.visits)  # the expected attempts with each tip
    return Build(n=n, yield_=sum(_row(start, a_n)), attempts=visits[G] + visits[D], repairs=_dot(starts, s.repairs),
                 reconditionings=_dot(starts, s.reconditionings), share_good=visits[G] / (visits[G] + visits[D]))


def averaged(t: Tip, b: Build) -> dict[str, float]:
    """p, d, r and f averaged over the build's attempts."""
    def avg(pair):
        return b.share_good * pair[G] + (1.0 - b.share_good) * pair[D]
    return {"p": avg(t.p), "d": avg(t.d), "r": avg(t.r), "f": avg(t.f)}


def one_state_yield(t: Tip, b: Build) -> float:
    """The one-state model (verification_budget.py) at the build's attempt-averaged p, d, r and f."""
    m = averaged(t, b)
    return vb.build_yield(vb.step_success(m["p"], m["d"] * m["r"], m["f"] * t.delta), b.n)


def escapes_per_attempt(t: Tip, b: Build) -> tuple[float, float]:
    """Expected escaped defects per attempt over the build: (two-state, one-state). The two-state model's is the
    attempt-weighted average of each tip's (1 - p)(1 - d r) + p f delta; the one-state model's is the same
    expression at the attempt-averaged p, d, r and f. With f = 0 the first is the average of a product and the second
    the product of the averages; with r_D = r_G as well they differ by s_G s_D (p_G - p_D)(d_G - d_D) r (tested)."""
    s = b.share_good
    two = s * _escape(t, t.p[G], t.d[G], t.r[G], t.f[G]) + (1.0 - s) * _escape(t, t.p[D], t.d[D], t.r[D], t.f[D])
    m = averaged(t, b)
    return two, _escape(t, m["p"], m["d"], m["r"], m["f"])


def _escape(t: Tip, p: float, d: float, r: float, f: float) -> float:
    return (1.0 - p) * (1.0 - d * r) + p * f * t.delta


def degraded_shares(t: Tip, b: Build) -> tuple[float, float]:
    """The degraded tip's share of the build's attempts and of its expected escaped defects."""
    s = (b.share_good, 1.0 - b.share_good)
    esc = [s[i] * _escape(t, t.p[i], t.d[i], t.r[i], t.f[i]) for i in (G, D)]
    return s[D], esc[D] / (esc[G] + esc[D])


def least_q(t: Tip, n: int = TARGET_N, target: float = TARGET, iterations: int = 60) -> float | None:
    """The least q at which a build of n steps from a good tip reaches the target yield (the yield does not fall as
    q rises; tested). None if q = 1 does not reach it. Bisection to 2^-60."""
    def reaches(q):
        return build(replace(t, q=q), n).yield_ >= target
    if t.c == 0.0:
        raise ValueError("c = 0: q = 1 is not allowed, so the least q is not defined")
    if reaches(0.0):
        return 0.0
    if not reaches(1.0):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if reaches(mid) else (mid, hi)
    return hi


def paper2_time_per_step(p: float, d: float, r: float, f: float, t_a: float, t_i: float, t_r: float) -> float:
    """The paper's expected time to finish one step, retries included (one-state):
    T = [t_a + t_i + (p f + (1 - p) d) t_r] / [1 - (1 - p) d r]."""
    return (t_a + t_i + (p * f + (1.0 - p) * d) * t_r) / (1.0 - (1.0 - p) * d * r)


def time_coefficients(b: Build) -> dict[str, float]:
    """Expected time per step, averaged over the build, as coefficients of the symbols: t_a and t_i once per attempt
    (the tip check reads the same inspection image, so it adds no time), t_r per repair run, t_c per reconditioning
    event. With one tip state and no reconditioning, these give the paper's T."""
    return {"t_a": b.attempts / b.n, "t_i": b.attempts / b.n, "t_r": b.repairs / b.n, "t_c": b.reconditionings / b.n}


# ------------------------------------------------------------------ tables


full = vb.full


def _per_1000(b: Build) -> float:
    return 1_000 * b.reconditionings / b.n


def _base_tip(a: float, c: float, **kw) -> Tip:
    return tip(BASE["p_g"], BASE["p_d"], a, c, BASE["q"], BASE["w"], **kw)


def _table_iv_tip(p_d: float, a: float, d_ratio: float) -> Tip:
    return tip(TABLE_IV["p_g"], p_d, a, TABLE_IV["c"], TABLE_IV["q"], TABLE_IV["w"], d_ratio=d_ratio)


@functools.cache
def tables() -> dict[str, tuple[list[str], list[list]]]:
    """name -> (header, rows), the rows as written to CSV."""
    t = {}
    rows = []
    for p_d, a, dq in itertools.product(TABLE_IV_P_DS, TABLE_IV_AS, D_RATIOS):
        x = _table_iv_tip(p_d, a, dq)
        g = build(x, TARGET_N)
        one = one_state_yield(x, g)
        m = averaged(x, g)
        rows.append([p_d, a, dq, TARGET_N, full(g.yield_), full(one), full(g.yield_ / one), full(_per_1000(g)),
                     full(build(x, TARGET_N, stationary(x)).yield_), *map(full, escapes_per_attempt(x, g)),
                     full(m["p"]), full(m["d"]), full(g.share_good)])
    t["tip-states-table-iv"] = (["p_d", "a", "d_ratio", "n", "yield_good_start",
                                 "yield_one_state_averaged", "yield_ratio_two_state_to_one_state",
                                 "reconditionings_per_1000_steps", "yield_stationary_start",
                                 "escapes_per_attempt_two_state", "escapes_per_attempt_one_state", "p_averaged",
                                 "d_averaged", "attempt_share_good"], rows)

    rows = []
    for a, c in itertools.product(AS, CS):
        x = _base_tip(a, c)
        pi = stationary(x)
        for n in NS:
            g, s = build(x, n), build(x, n, pi)
            tc = time_coefficients(g)
            rows.append([a, c, n, full(g.yield_), full(s.yield_), full(one_state_yield(x, g)), full(averaged(x, g)["p"]),
                         full(_per_1000(g)), full(tc["t_a"]), full(tc["t_r"]), full(tc["t_c"]), full(pi[G])])
    t["tip-states-supplementary-a-c"] = (["a", "c", "n", "yield_good_start", "yield_stationary_start",
                                          "yield_one_state_averaged", "p_averaged", "reconditionings_per_1000_steps",
                                          "attempts_per_step", "repair_runs_per_step", "reconditionings_per_step",
                                          "stationary_good_share"], rows)

    rows = []
    for p_g, p_d, a, c, q, w, dq, rq in itertools.product(P_GS, P_DS, AS, CS, QS, WS, D_RATIOS, R_RATIOS):
        x = tip(p_g, p_d, a, c, q, w, d_ratio=dq, r_ratio=rq)
        pi = stationary(x)
        row = [p_g, p_d, a, c, q, w, dq, rq]
        for n in NS:
            g = build(x, n)
            row += [full(g.yield_), full(build(x, n, pi).yield_), full(one_state_yield(x, g)), full(_per_1000(g))]
        rows.append(row + [full(pi[G])])
    t["tip-states-sweep"] = (["p_g", "p_d", "a", "c", "q", "w", "d_ratio", "r_ratio"]
                             + [f"{k}_{n}" for n in NS for k in ("yield_good_start", "yield_stationary_start",
                                                                  "yield_one_state_averaged",
                                                                  "reconditionings_per_1000_steps")]
                             + ["stationary_good_share"], rows)

    rows = []
    for a, c in itertools.product(AS, CS):
        x = _base_tip(a, c)
        for n in NS_CURVE:
            g = build(x, n)
            rows.append([a, c, n, full(g.yield_), full(one_state_yield(x, g))])
    t["tip-states-yield-vs-n"] = (["a", "c", "n", "yield_good_start", "yield_one_state_averaged"], rows)

    rows = []
    for p_g, p_d, a, c in itertools.product(P_GS, P_DS, AS, CS):
        lq = least_q(tip(p_g, p_d, a, c, BASE["q"], BASE["w"]))
        rows.append([p_g, p_d, a, c, "none" if lq is None else full(lq)])
    t["tip-states-least-q"] = (["p_g", "p_d", "a", "c", f"least_q_for_yield_{TARGET}_at_n_{TARGET_N}"], rows)

    rows = []
    for p_g, p_d, a, c, fq in itertools.product(P_GS, P_DS, AS, CS, F_RATIOS):
        x = tip(p_g, p_d, a, c, BASE["q"], BASE["w"], f_g=F_G, f_ratio=fq, delta=DELTA)
        g = build(x, TARGET_N)
        rows.append([p_g, p_d, a, c, F_G, fq, DELTA, full(g.yield_), full(one_state_yield(x, g))])
    t["tip-states-f-sensitivity"] = (["p_g", "p_d", "a", "c", "f_g", "f_ratio", "delta", f"yield_good_start_{TARGET_N}",
                                      f"yield_one_state_averaged_{TARGET_N}"], rows)
    return t


def _always_good(n: int = TARGET_N) -> float:
    """A tip that never degrades: the one-state model at p_G."""
    return vb.build_yield(vb.step_success(BASE["p_g"], D_G * R_G), n)


def headline() -> dict[str, str]:
    """The numbers the paper quotes, formatted as it gives them
    (tests/test_tip_states.py checks that it does)."""
    t = tables()
    supp = [r for r in t["tip-states-supplementary-a-c"][1] if r[2] == TARGET_N]
    supp_all = t["tip-states-supplementary-a-c"][1]
    h, sweep = t["tip-states-sweep"]
    ix = {k: i for i, k in enumerate(h)}

    def gap(r, n, other):
        return abs(float(r[ix[f"yield_good_start_{n}"]]) - float(r[ix[f"{other}_{n}"]]))

    p_only = [r for r in sweep if r[ix["d_ratio"]] == 1.0 and r[ix["r_ratio"]] == 1.0]
    worst = max(sweep, key=lambda r: gap(r, TARGET_N, "yield_one_state_averaged"))
    lq = [float(r[4]) for r in t["tip-states-least-q"][1] if r[:2] == [0.97, 0.84]]
    false_flags = _per_1000(build(_base_tip(0.0, 1.0), TARGET_N))  # a = 0: every event is a false flag
    worst_tip = tip(**dict(zip(h[:8], worst[:8])))  # the sweep's first columns are tip()'s parameter names
    worst_shares = degraded_shares(worst_tip, build(worst_tip, TARGET_N))
    iv = [[float(v) for v in r] for r in t["tip-states-table-iv"][1]]
    iv_worst = min(iv, key=lambda r: r[6])
    equal = sorted({f"{r[6]:.4f}" for r in iv if r[2] == 1.0})
    return {
        "iv_equal_ratio": " to ".join(equal),
        "iv_worst_params": tuple(iv_worst[:3]),
        "iv_worst_two_state": f"{iv_worst[4]:.4f}",
        "iv_worst_one_state": f"{iv_worst[5]:.4f}",
        "iv_worst_ratio": f"{iv_worst[6]:.4f}",
        "iv_reconditionings_range": f"{min(r[7] for r in iv):.1f} to {max(r[7] for r in iv):.1f}",
        "iv_escape_factor": f"{max(r[9] / r[10] for r in iv):.1f}",
        "iv_gap_stationary": vb.sci(max(abs(r[4] - r[8]) for r in iv), 1),
        **{f"sweep_gap_stationary_{n}": "{:.4f}".format(max(gap(r, n, "yield_stationary_start") for r in sweep))
           for n in NS},
        "least_dr_base": vb.percent(vb.min_dr(BASE["p_g"], vb.error_budget(TARGET_N, TARGET))) + "%",
        "supp_yield_range": "{:.4f} to {:.4f}".format(min(float(r[3]) for r in supp), max(float(r[3]) for r in supp)),
        "always_good": f"{_always_good():.4f}",
        "supp_reconditionings_range": "{:.1f} to {:.1f}".format(min(float(r[7]) for r in supp),
                                                                max(float(r[7]) for r in supp)),
        "supp_false_flags": f"{false_flags:.1f}",
        "supp_gap_averaged": vb.sci(max(abs(float(r[3]) - float(r[5])) for r in supp_all), 1),
        "supp_gap_stationary": vb.sci(max(abs(float(r[3]) - float(r[4])) for r in supp_all), 1),
        "p_only_gap": "{:.4f}".format(max(gap(r, n, "yield_one_state_averaged") for r in p_only for n in NS)),
        "worst_d_params": dict(zip(h[:8], worst[:8])),
        "worst_d_two_state": "{:.4f}".format(float(worst[ix[f"yield_good_start_{TARGET_N}"]])),
        "worst_d_averaged": "{:.4f}".format(float(worst[ix[f"yield_one_state_averaged_{TARGET_N}"]])),
        "worst_d_share_attempts": f"{100 * worst_shares[0]:.1f}%",
        "worst_d_share_escapes": f"{100 * worst_shares[1]:.0f}%",
        "least_q_range": f"{min(lq):.4f} to {max(lq):.4f}",
    }


def _fixed() -> str:
    return (f"p_G = {BASE['p_g']}, p_D = {BASE['p_d']}, q = {BASE['q']}, w = {BASE['w']}, "
            f"d_G = r = {D_G} (d·r = {D_G * R_G:.6g}), d_D = d_G, f = 0, b = 0")


def _md(t: dict) -> str:
    n = TARGET_N
    L = ["# Verification budget: the two-state tip model", "", f"**{LABEL}**", "",
         "The one anchor is a = 0.1 per placement, Achal et al. 2018's rate of minor tip changes in hydrogen",
         "lithography, stated conservatively; it is the pessimistic end of the sweep. See the paper,",
         "Section IV.F.", "",
         "Generated by `scripts/tip_states.py`; do not edit by hand. Each table is also a CSV in this folder",
         "(`tip-states-*.csv`, 10 significant figures, N = 100 as well except in Table IV); the full sweep is",
         "`tip-states-sweep.csv`. Builds start with a good tip unless the column says otherwise.", ""]

    h = headline()
    hiv, iv = t["tip-states-table-iv"]
    ix = {k: i for i, k in enumerate(hiv)}
    cols = [("yield, two-state model", "yield_good_start", ".4f"),
            ("yield, one-state model at the averaged p and d", "yield_one_state_averaged", ".4f"),
            ("ratio", "yield_ratio_two_state_to_one_state", ".4f"),
            ("reconditionings per 1,000 steps", "reconditionings_per_1000_steps", ".1f")]
    stationary_shown = max(abs(float(r[ix["yield_good_start"]]) - float(r[ix["yield_stationary_start"]]))
                           for r in iv) > STATIONARY_COLUMN_IF
    if stationary_shown:
        cols.insert(1, ("yield, stationary start", "yield_stationary_start", ".4f"))
    L += [f"## Table IV: correlated failures, yield at N = {n:,}", "",
          f"{LABEL} One row per (p_D, a, d_D / d_G), with", "",
          f"p_G = {TABLE_IV['p_g']}, c = {TABLE_IV['c']}, q = {TABLE_IV['q']}, w = {TABLE_IV['w']}, d_G = r = {D_G} "
          f"(d·r = {D_G * R_G:.6g}), r_D = r_G, f = 0, b = 0.", "",
          "| p_D | a | d_D / d_G | " + " | ".join(c[0] for c in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for r in iv:
        L.append(f"| {r[0]:g} | {r[1]:g} | {r[2]:g} | "
                 + " | ".join(format(float(r[ix[k]]), fmt) for _, k, fmt in cols) + " |")
    L += ["", "The ratio is the two-state yield over the one-state yield, with p and d averaged over the build's",
          "attempts. An undetected error needs a failed attempt and a missed detection; when a degraded tip makes",
          "both more likely, the one-state model, which multiplies the averages, undercounts them (see",
          "the paper, Section IV.F). The escaped defects per attempt in both models",
          "are in `tip-states-table-iv.csv`."]
    if not stationary_shown:
        L += [f"A stationary start instead of a good tip changes no yield here by more than {h['iv_gap_stationary']},",
              f"below the {STATIONARY_COLUMN_IF} at which the table would show it; that column is in the CSV."]
    L.append("")

    supp = {(r[0], r[1], r[2]): r for r in t["tip-states-supplementary-a-c"][1]}
    L += [f"## Supplementary table: yield against a and c at N = {n:,}", "",
          f"{LABEL} One row per (a, c), with", "", f"{_fixed()}.", "",
          "Only p differs between the tip's states here. When that is so, the two-state model and the one-state",
          f"model at the averaged p and d agree within {h['p_only_gap']} anywhere in the sweep (N = 100 and 1,000),",
          "and the cost of a degrading tip shows up as reconditionings:",
          f"{h['supp_reconditionings_range']} per 1,000 steps here.", "",
          "| a | c | yield, good tip at the start | yield, stationary start | one-state model, averaged p and d |"
          " reconditionings per 1,000 steps |", "|---|---|---|---|---|---|"]
    for a, c in itertools.product(AS, CS):
        r = supp[(a, c, n)]
        L.append(f"| {a:g} | {c:g} | {float(r[3]):.4f} | {float(r[4]):.4f} | {float(r[5]):.4f} | {float(r[7]):.1f} |")
    good_only = _always_good(n)
    L += ["", "The one-state column uses p and d averaged over the build's attempts (from a good tip), in the",
          "one-state model of `tables.md`. The stationary start draws the first step's tip from the long-run share",
          "of good and degraded tips at the start of a step. For comparison, a tip that is always good gives",
          f"{good_only:.4f} (the one-state model at p = {BASE['p_g']}).", ""]

    curve = {(r[0], r[1], r[2]): r for r in t["tip-states-yield-vs-n"][1]}
    for col, title in ((3, "two-state model"), (4, "one-state model at the averaged p and d")):
        L += [f"## Yield against N: {title}", "", f"{LABEL} With", "", f"{_fixed()}.", "",
              "| a | c | " + " | ".join(f"N = {m:,}" for m in NS_CURVE) + " |", "|---|---|" + "---|" * len(NS_CURVE)]
        for a, c in itertools.product(AS, CS):
            L.append(f"| {a:g} | {c:g} | " + " | ".join(f"{float(curve[(a, c, m)][col]):.4f}" for m in NS_CURVE) + " |")
        L.append("")

    lq = {(r[0], r[1], r[2], r[3]): r[4] for r in t["tip-states-least-q"][1]}
    cols = list(itertools.product(P_GS, P_DS))
    L += [f"## Least q for yield {TARGET} at N = {n:,}", "",
          f"{LABEL} q = {BASE['q']} is replaced by the least q that reaches the target; w = {BASE['w']},",
          f"d_G = r = {D_G}, d_D = d_G, f = 0. \"none\": not even q = 1 does. Rounded to nearest, so a printed value",
          "can sit just below the exact least q.", "",
          "| a | c | " + " | ".join(f"p_G = {pg}, p_D = {pd}" for pg, pd in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for a, c in itertools.product(AS, CS):
        L.append(f"| {a:g} | {c:g} | " + " | ".join(
            v if (v := lq[(pg, pd, a, c)]) == "none" else f"{float(v):.4f}" for pg, pd in cols) + " |")
    L += ["", f"At p_G = {BASE['p_g']} a tip that is always good gives {good_only:.4f} < {TARGET}, so no q reaches it:",
          f"at p = {BASE['p_g']} the one-state model needs d·r >= {h['least_dr_base']} for a yield of {TARGET} at",
          f"N = {n:,}, and d_G·r_G = {D_G}² = {D_G * R_G:.6g}.", ""]

    fs = {(r[0], r[1], r[2], r[3], r[5]): r for r in t["tip-states-f-sensitivity"][1]}
    L += [f"## False alarms higher on a degraded tip: yield at N = {n:,}", "", f"{LABEL} With", "",
          f"{_fixed().replace(', f = 0', '')}, f_G = {F_G}, delta = {DELTA}.", "",
          "All (p_G, p_D) are in `tip-states-f-sensitivity.csv`.", "",
          "| a | c | " + " | ".join(f"f_D / f_G = {fq:g}" for fq in F_RATIOS) + " |", "|---|---|" + "---|" * len(F_RATIOS)]
    for a, c in itertools.product(AS, CS):
        L.append(f"| {a:g} | {c:g} | " + " | ".join(
            f"{float(fs[(BASE['p_g'], BASE['p_d'], a, c, fq)][7]):.4f}" for fq in F_RATIOS) + " |")
    L.append("")

    L += ["## Time per step", "",
          "The paper's time per step, T = [t_a + t_i + (p·f + (1 - p)·d)·t_r] / [1 - (1 - p)·d·r], becomes, averaged",
          "over the build, E[attempts]·(t_a + t_i) + E[repair runs]·t_r + E[R]·t_c, where E[R] is the expected",
          "number of reconditioning events per step. The tip check reads the same inspection image, so it adds no",
          f"time beyond t_i. t_c has no value until step times are known. {LABEL} Per step, N = {n:,}, with", "",
          f"{_fixed()}:", "",
          "| a | c | E[attempts] (t_a + t_i) | E[repair runs] (t_r) | E[R] (t_c) |", "|---|---|---|---|---|"]
    for a, c in itertools.product(AS, CS):
        r = supp[(a, c, n)]
        L.append(f"| {a:g} | {c:g} | {float(r[8]):.4f} | {float(r[9]):.4f} | {float(r[10]):.4f} |")
    L.append("")
    return "\n".join(L)


def outputs() -> dict[Path, str]:
    t = tables()
    out = {OUT / f"{name}.csv": vb._csv(*t[name]) for name in t}
    out[OUT / "tip-states.md"] = _md(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if a committed table is out of date; write nothing")
    args = ap.parse_args()
    files = outputs()
    if args.check:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)}")
        return 1 if stale else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for p, text in files.items():
        p.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
