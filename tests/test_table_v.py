"""scripts/table_v.py: Table V and the numbers of Section IV.G, as the paper gives them, and its committed tables are
up to date."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
from conftest import ROOT

sys.path.append(str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tv, ts, vb = _load("table_v"), _load("tip_states"), _load("verification_budget")

# The paper's Table V: p_D, d_D/d_G, two-state yield, one-state yield (averaged), ratio, reconditionings per 1,000 steps.
PAPER_TABLE_V = [(0.84, 1.0, "0.7333", "0.7333", "1.000", "189.5"),
                 (0.84, 0.5, "0.6618", "0.7190", "0.920", "189.5"),
                 (0.5, 1.0, "0.7299", "0.7299", "1.000", "189.6"),
                 (0.5, 0.5, "0.5354", "0.7155", "0.748", "189.5")]


def test_table_v_is_the_papers():
    got = [(x["p_d"], x["d_ratio"], f"{x['two_state']:.4f}", f"{x['one_state']:.4f}", f"{x['ratio']:.3f}",
            f"{x['reconditionings']:.1f}") for x in tv.rows()]
    assert got == PAPER_TABLE_V


def test_the_proxy_rates_and_their_intervals_as_printed():
    r = tv.rates()
    assert (f"{r['q']:.3f}", f"{r['w']:.3f}", f"{r['c']:.3f}", f"{r['a']:.4f}") == ("0.960", "0.133", "0.203", "0.0062")
    printed = {"q": ("0.949", "0.969"), "w": ("0.105", "0.167"), "c": ("0.172", "0.238")}
    for k, (x, n) in tv.counts().items():
        if k in printed:
            assert tuple(f"{v:.3f}" for v in vb.wilson(x, n)) == printed[k], k
    assert round(562 / 4.93) == 114 and 562 / 4.93 == pytest.approx(114, abs=0.01)


def test_the_reconditioning_counts_in_the_text():
    rs = tv.rows()
    assert all(round(x["reconditionings"], -1) == 190 for x in rs)  # "about 190 ... per 1,000 steps"
    assert all(round(x["false_flag"]) == 157 for x in rs)  # "about 157 of the 190 follow a false flag on a good tip"
    assert all(round(x["reconditionings_w_low"]) == 42 for x in rs)  # "With w = 0.01 ... the count falls to 42"


def test_against_table_iv():
    """"The yields are within 0.003 of the a = 0.01 rows of Table IV", which have about 22 reconditionings per
    1,000 steps."""
    p = ts.TABLE_IV
    for x in tv.rows():
        b = ts.build(ts.tip(p["p_g"], x["p_d"], 0.01, p["c"], p["q"], p["w"], d_ratio=x["d_ratio"]), tv.N)
        assert abs(b.yield_ - x["two_state"]) < 0.003
        assert round(b.reconditionings * 1_000 / tv.N) == 22


def _independent(p_g, p_d, d_g, d_d, r, a, q, w, c, n):
    """Table V's quantities from a second implementation that shares no code with tip_states.py: numpy matrices,
    the step's fundamental matrix by inversion, and the tip distribution carried step by step. Returns the two-state
    yield, the one-state yield at the attempt-averaged p and d, reconditionings and those after a false flag."""
    p, d = np.array([p_g, p_d]), np.array([d_g, d_d])
    g_d = c / (c + (1 - c) * (1 - q))  # a flagged degraded tip leaves good
    e_g, e_d = w / (1 - w), q * (1 + c * w / (1 - w)) / (1 - (1 - c) * q)  # events per check, by tip before it
    leave_bad = a * ((1 - q) + q * (1 - g_d))
    move = np.array([[1 - leave_bad, leave_bad], [q * g_d, 1 - q * g_d]])  # tip after attempt, aging and check
    retry, ok, bad = (np.diag(x) @ move for x in ((1 - p) * d * r, p, (1 - p) * (1 - d * r)))
    visits = np.linalg.inv(np.eye(2) - retry)
    correct, onward = visits @ ok, visits @ (ok + bad)
    start, y, att, rec, false = np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.zeros(2), 0.0, 0.0
    for _ in range(n):
        v = start @ visits
        att += v
        rec += v[0] * ((1 - a) * e_g + a * e_d) + v[1] * e_d
        false += v[0] * (1 - a) * e_g
        start, y = start @ onward, y @ correct
    share = att / att.sum()
    pb, db = share @ p, share @ d
    one = (pb / (1 - (1 - pb) * db * r)) ** n
    return y.sum(), one, rec, false


def test_table_v_by_a_second_implementation():
    r = tv.rates()
    for x in tv.rows():
        two, one, rec, false = _independent(tv.P_G, x["p_d"], ts.D_G, ts.D_G * x["d_ratio"], ts.R_G, r["a"], r["q"],
                                            r["w"], r["c"], tv.N)
        assert two == pytest.approx(x["two_state"], rel=1e-9)
        assert one == pytest.approx(x["one_state"], rel=1e-9)
        assert rec * 1_000 / tv.N == pytest.approx(x["reconditionings"], rel=1e-9)
        assert false * 1_000 / tv.N == pytest.approx(x["false_flag"], rel=1e-9)


def test_committed_tables_are_up_to_date():
    for path, text in tv.outputs().items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name}: run scripts/table_v.py"
