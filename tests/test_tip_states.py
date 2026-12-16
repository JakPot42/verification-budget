"""scripts/tip_states.py, the two-state tip model. It reduces to the one-state model where it
should, its closed forms agree with an attempt-by-attempt calculation that uses none of them and with a seeded Monte
Carlo of the definitions, it reproduces the paper's attempts per step and time per step, it moves the right way as
each parameter changes, Table IV is a slice of the sweep and its per-attempt comparison holds, the document quotes
its numbers, and its committed tables are up to date."""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import sys
from dataclasses import replace

import pytest
from conftest import ROOT

sys.path.append(str(ROOT / "scripts"))  # tip_states imports verification_budget from its own folder


def _load():
    spec = importlib.util.spec_from_file_location("tip_states", ROOT / "scripts" / "tip_states.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


ts = _load()
vb = ts.vb
G, D = ts.G, ts.D
DEGRADED = (0.0, 1.0)

# Parameter sets with every option away from its default, for the checks that should hold whatever the values.
CASES = [
    ts.Tip(p=(0.9, 0.6), d=(0.95, 0.8), r=(0.95, 0.9), a=0.05, c=0.5, q=0.8, w=0.1, f=(0.02, 0.06), delta=0.3,
           b=0.02),
    ts.Tip(p=(0.95, 0.5), d=(0.99, 0.7), r=(0.99, 0.99), a=0.1, c=0.25, q=0.3, w=0.0),
    ts.Tip(p=(0.97, 0.84), d=(0.995, 0.995), r=(0.995, 0.995), a=0.01, c=1.0, q=1.0, w=0.05, f=(0.005, 0.025),
           delta=0.05),
    ts.Tip(p=(0.93, 0.7), d=(0.9, 0.45), r=(0.99, 0.891), a=0.2, c=0.0, q=0.6, w=0.3, b=0.1),
]


def _one_state(p, d, r, f=0.0, delta=0.0):
    return vb.step_success(p, d * r, f * delta)


# ------------------------------------------------------------------ where it is the one-state model


@pytest.mark.parametrize("x", CASES)
def test_with_no_aging_a_good_tip_is_the_one_state_model(x):
    """a = 0 (and b = 0): the tip stays good. Every count is the one-state model's; every event is a false flag."""
    x = replace(x, a=0.0, b=0.0)
    s = _one_state(x.p[G], x.d[G], x.r[G], x.f[G], x.delta)
    att = 1.0 / (1.0 - (1.0 - x.p[G]) * x.d[G] * x.r[G])
    for n in (1, 10, 1_000):
        b = ts.build(x, n)
        assert b.yield_ == pytest.approx(vb.build_yield(s, n), rel=1e-12)
        assert b.attempts / n == pytest.approx(vb.attempts(x.p[G], x.d[G] * x.r[G]), rel=1e-12)
        assert b.repairs / n == pytest.approx((x.p[G] * x.f[G] + (1 - x.p[G]) * x.d[G]) * att, rel=1e-12)
        assert b.reconditionings / n == pytest.approx(att * x.w / (1 - x.w), rel=1e-12, abs=1e-15)
        assert b.share_good == 1.0


@pytest.mark.parametrize("x", CASES)
def test_with_equal_states_it_is_the_one_state_model_whatever_the_tip_does(x):
    same = replace(x, p=(x.p[G],) * 2, d=(x.d[G],) * 2, r=(x.r[G],) * 2, f=(x.f[G],) * 2)
    s = _one_state(same.p[G], same.d[G], same.r[G], same.f[G], same.delta)
    for n, start in itertools.product((1, 10, 1_000), (ts.GOOD, DEGRADED, (0.3, 0.7))):
        b = ts.build(same, n, start)
        assert b.yield_ == pytest.approx(vb.build_yield(s, n), rel=1e-11)
        assert b.attempts / n == pytest.approx(vb.attempts(same.p[G], same.d[G] * same.r[G]), rel=1e-12)
        assert ts.one_state_yield(same, b) == pytest.approx(b.yield_, rel=1e-11)


def test_a_perfect_check_and_reconditioning_keep_every_attempt_on_a_good_tip():
    """q = 1, w = 0, c = 1: a tip that degrades is caught and restored before the next attempt, so the yield is the
    one-state model at p_G, and there is one reconditioning event per degradation: a per attempt."""
    for x in CASES:
        x = replace(x, q=1.0, w=0.0, c=1.0, b=0.0)
        b = ts.build(x, 1_000)
        assert b.yield_ == pytest.approx(vb.build_yield(_one_state(x.p[G], x.d[G], x.r[G], x.f[G], x.delta), 1_000),
                                         rel=1e-11)
        assert b.share_good == 1.0
        assert b.reconditionings / b.attempts == pytest.approx(x.a, rel=1e-12)


def test_with_no_check_there_are_no_reconditionings_and_the_yield_is_the_no_check_yield():
    """q = 0: no degraded tip is flagged. With w = 0 as well, nothing is reconditioned; the yield is then that of
    the tip aging freely, which the attempt-by-attempt calculation below computes without the closed forms."""
    for x in CASES:
        x = replace(x, q=0.0)
        y = ts.build(x, 30).yield_
        assert y == ts.build(replace(x, w=0.0), 30).yield_
        assert ts.build(replace(x, w=0.0), 30).reconditionings == 0.0
        assert y == pytest.approx(_forward(replace(x, w=0.0), 30, ts.GOOD)["yield"], rel=1e-10)


def test_the_yield_does_not_depend_on_w():
    """Reconditioning a good tip leaves it good and never touches the structure: w changes the event count only."""
    for x in CASES:
        ys = [ts.build(replace(x, w=w), 1_000).yield_ for w in (0.0, 0.01, 0.05, 0.5)]
        assert len(set(ys)) == 1
        ev = [ts.build(replace(x, w=w), 1_000).reconditionings for w in (0.0, 0.01, 0.05, 0.5)]
        assert ev == sorted(ev) and ev[0] < ev[-1]


# ------------------------------------------------------------------ the paper's attempts and time per step

# "with d·r = 0.99 and f = 0, the expected attempts per step, 1/[1 - (1 - p)·d·r], are 1.1882, 1.0745 and 1.0306
# at p = 0.84, 0.93 and 0.97, matching the paper."
PAPER2_ATTEMPTS = {0.84: "1.1882", 0.93: "1.0745", 0.97: "1.0306"}


@pytest.mark.parametrize("p", sorted(PAPER2_ATTEMPTS))
def test_paper2_attempts_per_step(p):
    one = ts.Tip(p=(p, p), d=(0.99, 0.99), r=(1.0, 1.0), a=0.0, c=1.0, q=0.0, w=0.0)
    assert f"{ts.step(one).attempts[G]:.4f}" == PAPER2_ATTEMPTS[p] == f"{vb.attempts(p, 0.99):.4f}"
    aged = replace(one, a=0.1, q=0.9, w=0.01, c=0.5)  # both states the same: the tip's aging changes nothing
    assert f"{ts.build(aged, 1_000).attempts / 1_000:.4f}" == PAPER2_ATTEMPTS[p]
    t_a, t_i, t_r = 3.0, 1.0, 7.0
    assert ts.paper2_time_per_step(p, 0.99, 1.0, 0.0, t_a, t_i, t_r) == pytest.approx(
        (t_a + t_i + (1 - p) * 0.99 * t_r) * float(PAPER2_ATTEMPTS[p]), rel=1e-4)


def test_the_time_per_step_is_paper2s_plus_the_reconditioning_term():
    """Averaged over a build: E[attempts] (t_a + t_i) + E[repair runs] t_r + E[R] t_c. With one tip state this is
    the paper's T plus E[R] t_c, and with no check (q = w = 0) exactly T."""
    rng = random.Random(7)
    for x in CASES:
        same = replace(x, p=(x.p[G],) * 2, d=(x.d[G],) * 2, r=(x.r[G],) * 2, f=(x.f[G],) * 2)
        t_a, t_i, t_r, t_c = (rng.uniform(0.1, 10) for _ in range(4))
        T = ts.paper2_time_per_step(same.p[G], same.d[G], same.r[G], same.f[G], t_a, t_i, t_r)
        for y in (same, replace(same, q=0.0, w=0.0)):
            k = ts.time_coefficients(ts.build(y, 500))
            got = k["t_a"] * t_a + k["t_i"] * t_i + k["t_r"] * t_r + k["t_c"] * t_c
            assert got == pytest.approx(T + k["t_c"] * t_c, rel=1e-12)
        assert ts.time_coefficients(ts.build(replace(same, q=0.0, w=0.0), 500))["t_c"] == 0.0


# ------------------------------------------------------------------ independent calculations


def _check_rounds(pre, q, w, c):
    """The check on the tip distribution `pre`, repeated round by round until it passes, with no closed form.
    Returns the distribution after, and the expected events."""
    out, events, cur = [0.0, 0.0], 0.0, list(pre)
    while cur[0] + cur[1] > 1e-18:
        flagged = (cur[0] * w, cur[1] * q)
        out[0] += cur[0] - flagged[0]
        out[1] += cur[1] - flagged[1]
        events += flagged[0] + flagged[1]
        cur = [flagged[0] + flagged[1] * c, flagged[1] * (1 - c)]
    return out, events


def _after_attempt(x, i, mass):
    """Aging, then the check, for probability `mass` on tip i after an attempt."""
    aged = (mass * (1 - x.a), mass * x.a) if i == G else (mass * x.b, mass * (1 - x.b))
    return _check_rounds(aged, x.q, x.w, x.c)


def _forward(x, n, start):
    """Attempt by attempt, following each step's retries until their probability is negligible. `alive` is the
    probability that every step so far ended correct, by the tip at the next attempt; `tip` is the tip's
    distribution at the next attempt, whatever happened (for the counts, every step counted)."""
    alive, tip = list(start), list(start)
    attempts = repairs = events = 0.0
    attempts_by_tip, escapes_by_tip = [0.0, 0.0], [0.0, 0.0]
    for _ in range(n):
        for counting in (False, True):
            pend, done = (tip if counting else alive), [0.0, 0.0]
            while sum(pend) > 1e-18:
                nxt = [0.0, 0.0]
                for i in (G, D):
                    p, d, r, f = x.p[i], x.d[i], x.r[i], x.f[i]
                    retry = pend[i] * (1 - p) * d * r
                    ended = pend[i] * p * (1 - f * x.delta) if not counting else pend[i] - retry
                    if counting:
                        attempts += pend[i]
                        repairs += pend[i] * (p * f + (1 - p) * d)
                        attempts_by_tip[i] += pend[i]
                        escapes_by_tip[i] += pend[i] * ((1 - p) * (1 - d * r) + p * f * x.delta)
                    for mass, target in ((ended, done), (retry, nxt)):
                        after, ev = _after_attempt(x, i, mass)
                        target[0] += after[0]
                        target[1] += after[1]
                        events += ev if counting else 0.0
                pend = nxt
            if counting:
                tip = done
            else:
                alive = done
    return {"yield": sum(alive), "attempts": attempts, "repairs": repairs, "reconditionings": events,
            "attempts_by_tip": attempts_by_tip, "escapes_by_tip": escapes_by_tip}


@pytest.mark.parametrize("x", CASES)
def test_the_closed_forms_agree_with_an_attempt_by_attempt_calculation(x):
    for start in (ts.GOOD, DEGRADED):
        ref = _forward(x, 20, start)
        b = ts.build(x, 20, start)
        assert b.yield_ == pytest.approx(ref["yield"], rel=1e-10)
        assert (b.attempts, b.repairs, b.reconditionings) == pytest.approx(
            (ref["attempts"], ref["repairs"], ref["reconditionings"]), rel=1e-10)


@pytest.mark.parametrize("x", CASES)
def test_the_escapes_per_attempt_agree_with_an_attempt_by_attempt_calculation(x):
    """Table IV's per-attempt comparison and the degraded tip's shares: the attempt share by tip and the escaped
    defects by tip, counted attempt by attempt; and escapes per attempt times attempts is the expected number of
    steps that end with an escaped defect (from E)."""
    n = 20
    ref = _forward(x, n, ts.GOOD)
    att, esc = ref["attempts_by_tip"], ref["escapes_by_tip"]
    b = ts.build(x, n)
    assert b.share_good == pytest.approx(att[G] / sum(att), rel=1e-10)
    assert ts.escapes_per_attempt(x, b)[0] == pytest.approx(sum(esc) / sum(att), rel=1e-10)
    assert ts.degraded_shares(x, b) == pytest.approx((att[D] / sum(att), esc[D] / sum(esc)), rel=1e-10)
    s = ts.step(x)
    starts = ts._row(ts.GOOD, ts._power_sum(ts.step_tip_chain(s), n)[1])
    escaped_steps = ts._dot(starts, ts._col(s.escaped, (1.0, 1.0)))
    assert ts.escapes_per_attempt(x, b)[0] * b.attempts == pytest.approx(escaped_steps, rel=1e-12)


def test_table_iv_compares_the_average_of_a_product_with_the_product_of_the_averages():
    """With f = 0 and r_D = r_G the two-state escapes per attempt exceed the one-state model's by
    s_G s_D (p_G - p_D)(d_G - d_D) r: nothing when d_D = d_G, and more as d_D falls."""
    for p_d, a in itertools.product(ts.TABLE_IV_P_DS, ts.TABLE_IV_AS):
        excess = []
        for dq in ts.D_RATIOS:
            x = ts._table_iv_tip(p_d, a, dq)
            b = ts.build(x, 1_000)
            two, one = ts.escapes_per_attempt(x, b)
            s = b.share_good
            want = s * (1 - s) * (x.p[G] - x.p[D]) * (x.d[G] - x.d[D]) * x.r[G]
            assert two - one == pytest.approx(want, rel=1e-9, abs=1e-17)
            excess.append(two / one)
        assert excess[0] == pytest.approx(1.0, rel=1e-12) and excess == sorted(excess)  # d_D / d_G = 1, 0.9, 0.5


def test_table_iv_is_a_slice_of_the_sweep():
    t = ts.tables()
    h, sweep = t["tip-states-sweep"]
    ix = {k: i for i, k in enumerate(h)}
    by = {tuple(r[:8]): r for r in sweep}
    hiv, iv = t["tip-states-table-iv"]
    assert len(iv) == len(ts.TABLE_IV_P_DS) * len(ts.TABLE_IV_AS) * len(ts.D_RATIOS) == 12
    v = ts.TABLE_IV
    ratios = {}
    for r in iv:
        p_d, a, dq, n = r[:4]
        row = by[(v["p_g"], p_d, a, v["c"], v["q"], v["w"], dq, 1.0)]
        for col in ("yield_good_start", "yield_stationary_start", "yield_one_state_averaged",
                    "reconditionings_per_1000_steps"):
            assert r[hiv.index(col)] == row[ix[f"{col}_{n}"]], col
        ratio = float(r[hiv.index("yield_ratio_two_state_to_one_state")])
        assert ratio == pytest.approx(float(r[hiv.index("yield_good_start")])
                                      / float(r[hiv.index("yield_one_state_averaged")]), rel=1e-9)
        ratios.setdefault((p_d, a), []).append(ratio)
    for rs in ratios.values():  # d_D / d_G = 1, 0.9, 0.5: equal, then falling
        assert abs(rs[0] - 1.0) < 1e-4 and rs[0] > rs[1] > rs[2]


def test_table_iv_shows_the_stationary_start_only_if_it_matters():
    hiv, iv = ts.tables()["tip-states-table-iv"]
    good, stat = hiv.index("yield_good_start"), hiv.index("yield_stationary_start")
    gap = max(abs(float(r[good]) - float(r[stat])) for r in iv)
    md = (ROOT / "docs" / "verification-budget" / "tip-states.md").read_text(encoding="utf-8")
    section = md.split("## Table IV")[1].split("\n## ")[0]
    header = next(line for line in section.splitlines() if line.startswith("| p_D"))
    assert ("stationary" in header) == (gap > ts.STATIONARY_COLUMN_IF)
    assert gap < ts.STATIONARY_COLUMN_IF  # as the values stand, so the column is left out


def test_the_reconditioning_loop_in_closed_form():
    for q, w, c in [(0.9, 0.01, 0.25), (0.5, 0.0, 1.0), (1.0, 0.3, 0.1), (0.3, 0.5, 0.0), (0.0, 0.2, 0.7)]:
        k, e = ts.recondition(q, w, c)
        for i, pre in ((G, (1.0, 0.0)), (D, (0.0, 1.0))):
            after, events = _check_rounds(pre, q, w, c)
            assert k[i] == pytest.approx(tuple(after), abs=1e-15)
            assert e[i] == pytest.approx(events, rel=1e-12, abs=1e-15)
    # A degraded tip is flagged with q; once flagged, it leaves good with c / [c + (1 - c)(1 - q)].
    k, _ = ts.recondition(0.9, 0.01, 0.25)
    assert k[D][G] == pytest.approx(0.9 * 0.25 / (0.25 + 0.75 * 0.1), rel=1e-15)


def _simulate(x, n, builds, rng, start):
    """The definitions, attempt by attempt, in the model's order; d, r, f and delta drawn separately."""
    ok_builds, events, attempts = 0, [], []
    for _ in range(builds):
        tip = G if rng.random() < start[G] else D
        all_ok, ev, att = True, 0, 0
        for _ in range(n):
            while True:
                i, att = tip, att + 1
                if rng.random() < x.p[i]:
                    outcome = "escaped" if rng.random() < x.f[i] and rng.random() < x.delta else "correct"
                else:
                    outcome = "retry" if rng.random() < x.d[i] and rng.random() < x.r[i] else "escaped"
                if i == G:
                    tip = D if rng.random() < x.a else G
                else:
                    tip = G if rng.random() < x.b else D
                while rng.random() < (x.q if tip == D else x.w):  # flagged: recondition, then check again
                    ev += 1
                    if tip == D and rng.random() < x.c:
                        tip = G
                if outcome != "retry":
                    break
            all_ok = all_ok and outcome == "correct"
        ok_builds += all_ok
        events.append(ev)
        attempts.append(att)
    return ok_builds / builds, events, attempts


def _mean_sigma(xs):
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((v - m) ** 2 for v in xs) / (len(xs) - 1) / len(xs))


@pytest.mark.parametrize("case, start", [(0, "good"), (1, "good"), (0, "stationary")])
def test_the_model_matches_a_monte_carlo_of_its_definitions(case, start):
    x, n, builds = CASES[case], 20, 20_000
    start_vec = ts.GOOD if start == "good" else ts.stationary(x)
    y, events, attempts = _simulate(x, n, builds, random.Random(20_000 + case), start_vec)
    b = ts.build(x, n, start_vec)
    assert 0.05 < b.yield_ < 0.95 and b.reconditionings > 1  # a test with something to find
    assert abs(y - b.yield_) < 4 * math.sqrt(b.yield_ * (1 - b.yield_) / builds)
    for got, want in ((events, b.reconditionings), (attempts, b.attempts)):
        m, sigma = _mean_sigma(got)
        assert abs(m - want) < 4 * sigma


# ------------------------------------------------------------------ the stationary start


@pytest.mark.parametrize("x", CASES)
def test_the_stationary_vector(x):
    pi = ts.stationary(x)
    m = ts.step_tip_chain(ts.step(x))
    assert sum(pi) == pytest.approx(1.0, rel=1e-15)
    assert ts._row(pi, m) == pytest.approx(pi, rel=1e-12)
    assert sum(m[G]) == pytest.approx(1.0, rel=1e-12) and sum(m[D]) == pytest.approx(1.0, rel=1e-12)


def test_with_no_way_back_every_tip_ends_degraded():
    """b = 0, a > 0 and q c = 0: no degraded tip is ever restored, so pi = (0, 1). With a = 0 too the tip never
    changes, and every distribution is stationary."""
    for x in CASES:
        for no_way_back in (replace(x, b=0.0, q=0.0), replace(x, b=0.0, c=0.0, q=min(x.q, 0.9))):
            assert ts.stationary(no_way_back) == (0.0, 1.0)
        assert ts.stationary(replace(x, a=0.0, b=0.0, q=0.0)) is None


def test_the_stationary_start_is_never_better_than_a_good_tip():
    h, rows = ts.tables()["tip-states-sweep"]
    ix = {k: i for i, k in enumerate(h)}
    for n in ts.NS:
        assert all(float(r[ix[f"yield_stationary_start_{n}"]]) <= float(r[ix[f"yield_good_start_{n}"]]) for r in rows)


# ------------------------------------------------------------------ direction


def _y(n=1_000, **kw):
    base = dict(p_g=0.93, p_d=0.7, a=0.05, c=0.5, q=0.6, w=0.01, d_ratio=0.9, r_ratio=0.9, f_g=0.005, f_ratio=2.0,
                delta=0.05)
    base.update(kw)
    return ts.build(ts.tip(**base), n).yield_


@pytest.mark.parametrize("name, values, rising", [
    ("q", (0.0, 0.3, 0.6, 0.9, 1.0), True), ("c", (0.0, 0.25, 0.5, 0.9, 1.0), True),
    ("p_d", (0.3, 0.5, 0.7, 0.84, 0.93), True), ("d_ratio", (0.3, 0.5, 0.9, 1.0), True),
    ("r_ratio", (0.5, 0.9, 1.0), True), ("a", (0.0, 0.001, 0.01, 0.1, 0.5), False),
    ("f_ratio", (1.0, 2.0, 5.0, 20.0), False),
])
def test_the_yield_moves_the_right_way(name, values, rising):
    for n in (100, 1_000):
        ys = [_y(n, **{name: v}) for v in values]
        assert ys == sorted(ys, reverse=not rising) and ys[0] != ys[-1], (name, n, ys)


# ------------------------------------------------------------------ inputs, least q


def test_inputs_are_checked():
    ok = dict(p=(0.9, 0.6), d=(0.95, 0.95), r=(0.95, 0.95), a=0.1, c=0.5, q=0.5, w=0.1)
    ts.Tip(**ok)
    for bad in (dict(p=(0.6, 0.9)), dict(d=(0.9, 0.95)), dict(r=(0.9, 0.95)), dict(f=(0.1, 0.05)),
                dict(w=1.0), dict(q=1.0, c=0.0), dict(a=1.5), dict(p=(0.0, 0.0), d=(1.0, 1.0), r=(1.0, 1.0))):
        with pytest.raises(ValueError):
            ts.Tip(**{**ok, **bad})
    with pytest.raises(ValueError):
        ts.least_q(ts.Tip(**{**ok, "c": 0.0}))


def test_the_least_q_is_least():
    for p_g, p_d, a, c in itertools.product(ts.P_GS, ts.P_DS, ts.AS, ts.CS):
        x = ts.tip(p_g, p_d, a, c, ts.BASE["q"], ts.BASE["w"])
        lq = ts.least_q(x)
        if lq is None:
            assert ts.build(replace(x, q=1.0), 1_000).yield_ < 0.5
            continue
        assert ts.build(replace(x, q=lq), 1_000).yield_ >= 0.5
        assert lq == 0.0 or ts.build(replace(x, q=lq - 1e-9), 1_000).yield_ < 0.5
    # At p_G = 0.93 not even a tip that never degrades reaches 0.5, so the column is "none".
    assert ts._always_good() < 0.5
    assert {r[4] for r in ts.tables()["tip-states-least-q"][1] if r[0] == 0.93} == {"none"}


# ------------------------------------------------------------------ the document, the committed tables




def test_committed_tables_are_up_to_date():
    for path, text in ts.outputs().items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name}: run scripts/tip_states.py"
