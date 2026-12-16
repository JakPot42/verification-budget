"""scripts/verification_budget.py reproduces the paper's numbers, follows from the model's
definitions (a seeded Monte Carlo of the retry loop), agrees with the CBN patent's no-correction examples, and its
committed tables are up to date."""

from __future__ import annotations

import importlib.util
import math
import random

import pytest
from conftest import ROOT


def _load():
    spec = importlib.util.spec_from_file_location("verification_budget", ROOT / "scripts" / "verification_budget.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vb = _load()
NS = (100, 1_000, 10_000)

# ------------------------------------------------------------------ the paper's numbers

# Least d·r (%), f·delta = 0; rows p = 0.97, 0.93, 0.84; columns N = 100, 1,000, 10,000. The paper's table. DRAFT_SLIP
# is the one cell an earlier draft gave differently.
MIN_DR = {
    0.5: {0.97: ("77.51", "97.76", "99.78"), 0.93: ("90.76", "99.08", "99.91"), 0.84: ("96.35", "99.64", "99.96")},
    0.9: {0.97: ("96.59", "99.66", "99.97"), 0.93: ("98.60", "99.86", "99.99"), 0.84: ("99.45", "99.94", "99.99")},
}
# An earlier draft gave 99.95 for Y* = 0.9, p = 0.84, N = 1,000. The model gives 99.9447 (50-digit arithmetic
# agrees), which rounds to 99.94, as the paper now gives it; the paper rounds to nearest everywhere (77.5104 is given
# as 77.51).
DRAFT_SLIP = (0.9, 0.84, 1_000, "99.95", "99.94")

# N50 for p = 0.84, 0.93, 0.97.
DRAFT_N50 = {0.0: (4, 10, 23), 0.9: (37, 93, 225), 0.99: (365, 922, 2242), 0.999: (3640, 9210, 22413),
             0.9999: (36391, 92090, 224118)}


def test_eps_star():
    assert vb.headline()["eps_star_1000_0.5"] == "6.929e-4"


@pytest.mark.parametrize("target", [0.5, 0.9])
@pytest.mark.parametrize("p", [0.97, 0.93, 0.84])
def test_least_dr(target, p):
    got = tuple(vb.percent(vb.min_dr(p, vb.error_budget(n, target))) for n in NS)
    assert got == MIN_DR[target][p]


def test_the_one_draft_number_the_model_does_not_give():
    target, p, n, draft, model = DRAFT_SLIP
    exact = vb.min_dr(p, vb.error_budget(n, target))
    assert vb.percent(exact) == model != draft
    assert 0.999446 < exact < 0.999447  # not near a rounding boundary
    assert math.ceil(exact * 10_000) / 100 == 99.95  # 99.95 is what rounding up would give ...
    assert vb.percent(vb.min_dr(0.97, vb.error_budget(100, 0.5))) == "77.51"  # ... but the draft rounds to nearest
    assert math.ceil(vb.min_dr(0.97, vb.error_budget(100, 0.5)) * 10_000) / 100 == 77.52


@pytest.mark.parametrize("dr", sorted(DRAFT_N50))
def test_n50(dr):
    assert tuple(vb.n50(p, dr) for p in (0.84, 0.93, 0.97)) == DRAFT_N50[dr]


def test_p_without_inspection():
    assert [f"{vb.p_without_inspection(n, 0.5):.6f}" for n in NS] == ["0.993092", "0.999307", "0.999931"]


def test_false_alarm_budget():
    h = vb.headline()
    assert (h["fa_dr_min"], h["fa_fdelta_max"], h["fa_delta_max"]) == ("0.99540", "3.4657e-4", "0.0693")
    fa = vb.false_alarm_budget(**vb.FALSE_ALARM)
    assert fa["eps_check"] == pytest.approx(fa["eps_star"], rel=1e-12)  # the two halves use the whole budget
    assert vb.build_yield(1 - fa["eps_check"], 1000) == pytest.approx(0.5, rel=1e-9)


def test_attempts_per_step():
    assert [f"{vb.attempts(p, 0.99):.4f}" for p in (0.84, 0.93, 0.97)] == ["1.1882", "1.0745", "1.0306"]


def test_cbn_four_step_product():
    h = vb.headline()
    assert h["cbn_product_reported"] == "0.6971"
    assert h["cbn_product_counts"] == "0.7039"  # the same four steps from the outcome counts, unrounded
    assert [round(100 * k / n) for _, _, k, n, _ in vb.CBN_STEPS] == [pct for *_, pct in vb.CBN_STEPS]
    low, high = vb.cbn_intervals()["product_beta"]
    assert low < vb.cbn_intervals()["product_beta_median"] < 0.6971 < 0.7039 < high


# ------------------------------------------------------------------ the CBN counts (data/cbn_build_outcomes.yaml)

# What the text of Cowie et al., arXiv:2605.27250v1, page 6, states for each step.
TEXT_COUNTS = [("IR-C2", 184, 197), ("2IR-C2", 71, 73), ("IR-C2/C4", 45, 49), ("2IR-C4", 27, 32)]


def _printed(x_percent: float, printed) -> bool:
    """x, in percent, rounds to the number as the paper prints it (to the printed number's decimals)."""
    decimals = len(str(printed).split(".")[1]) if "." in str(printed) else 0
    return round(x_percent, decimals) == printed


def test_the_data_file_has_the_texts_counts_and_closes():
    assert [(s, k, n) for s, _, k, n, _ in vb.CBN_STEPS] == TEXT_COUNTS
    assert "2605.27250v1" in vb.CBN["source"]["citation"] and "Wilson score" in vb.CBN["source"]["intervals"]
    for step in vb.CBN["steps"]:
        assert set(step["counts"]) == set(vb.CATEGORIES)
        assert step["counts_source"].startswith("Figure 5") and step["reported_source"].startswith("page 6")
        k, n = step["counts"]["desired"], sum(step["counts"].values())
        assert f"({k}/{n}," in step["reported_source"] and f"{step['reported']['yield_percent']}%" in step["reported_source"]
        assert "{}-{}%".format(*step["reported"]["ci_percent"]) in step["reported_source"]
    total = vb.CBN["across_all_steps"]["interactions"]
    assert total == 351 == sum(n for *_, n, _ in vb.CBN_STEPS)
    assert sum(k for _, _, k, _, _ in vb.CBN_STEPS) == 327


def test_the_texts_side_outcomes_against_the_figures_categories():
    """H abstraction (9) and other (11) are the sums of Figure 5's categories over the steps. Si-atom abstraction (1)
    is not a category: the four categories already hold all 351 interactions, so it is counted inside one of them."""
    total = vb.CBN["across_all_steps"]["interactions"]
    side = {o["outcome"]: o for o in vb.CBN["across_all_steps"]["outcomes"]}
    assert {o: side[o]["count"] for o in side} == {"h_abstraction": 9, "si_atom_abstraction": 1, "other": 11,
                                                   "undesired_c2": None}
    for o in side.values():
        if o["figure_category"]:
            assert o["count"] in (None, sum(s["counts"][o["figure_category"]] for s in vb.CBN["steps"]))
    assert sum(s["counts"]["undesired_c2"] for s in vb.CBN["steps"]) == vb.CBN["steps"][-1]["counts"]["undesired_c2"] == 4
    assert side["si_atom_abstraction"]["figure_category"] is None
    assert sum(sum(s["counts"].values()) for s in vb.CBN["steps"]) == total  # so the 1 is nested, not a 5th category
    desired = sum(s["counts"]["desired"] for s in vb.CBN["steps"])
    text_side = sum(o["count"] for o in side.values() if o["count"] is not None)  # 9 + 1 + 11
    undesired = sum(s["counts"]["undesired_c2"] for s in vb.CBN["steps"])
    assert desired + text_side + undesired == total + 1  # one interaction counted twice: the Si-atom abstraction


def test_wilson_reproduces_every_interval_the_paper_prints():
    for (_, _, k, n, pct), step in zip(vb.CBN_STEPS, vb.CBN["steps"]):
        low, high = vb.wilson(k, n)
        assert _printed(100 * k / n, pct)
        assert _printed(100 * low, step["reported"]["ci_percent"][0]) and _printed(100 * high, step["reported"]["ci_percent"][1])
    total = vb.CBN["across_all_steps"]["interactions"]
    for o in vb.CBN["across_all_steps"]["outcomes"]:
        if o["count"] is None:
            continue
        low, high = vb.wilson(o["count"], total)
        assert _printed(100 * o["count"] / total, o["reported"]["percent"]), o["outcome"]
        assert _printed(100 * low, o["reported"]["ci_percent"][0]), o["outcome"]
        assert _printed(100 * high, o["reported"]["ci_percent"][1]), o["outcome"]


def test_wilson_bounds_solve_the_score_equation():
    """Independent of the closed form: each bound p solves (k/n - p)^2 = z^2 p (1 - p) / n."""
    z = 1.959963984540054
    for k, n in [(184, 197), (27, 32), (1, 351), (0, 10), (10, 10)]:
        for p in vb.wilson(k, n):
            assert (k / n - p) ** 2 == pytest.approx(z * z * p * (1 - p) / n, abs=1e-12)
    with pytest.raises(ValueError):
        vb.wilson(5, 4)


def _exact_beta_quantiles(a: float, b: float, qs) -> list[float]:
    """Beta quantiles from the density integrated on a fine grid; no sampling, no scipy."""
    import numpy as np

    x = np.linspace(0.0, 1.0, 2_000_001)[1:-1]
    pdf = np.exp((a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))
    cdf = np.concatenate([[0.0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(x))])
    return list(np.interp(qs, cdf / cdf[-1], x))


def test_the_monte_carlo_beta_intervals_match_exact_quantiles():
    a, b = vb.PRIOR
    for (_, _, k, n, _), st in zip(vb.CBN_STEPS, vb.cbn_intervals()["steps"]):
        exact = _exact_beta_quantiles(k + a, n - k + b, [0.025, 0.975])
        assert st["beta"] == pytest.approx(exact, abs=5e-4)




def test_the_monte_carlo_is_pinned_and_seed_independent():
    """Seed 12345 with numpy's legacy RandomState: the stream is fixed, so the first draws are pinned; another seed
    gives the product's interval to within Monte Carlo error."""
    assert (vb.PRIOR, vb.MC_DRAWS, vb.MC_SEED) == ((1, 1), 1_000_000, 12345)
    first = vb.beta_posterior_draws(draws=3)[0]
    assert [f"{v:.10f}" for v in first] == ["0.9214096258", "0.9160475387", "0.9121465876"]
    other = vb.central_interval(vb.beta_posterior_draws(seed=54321).prod(axis=0))
    assert other == pytest.approx(vb.cbn_intervals()["product_beta"], abs=2e-3)


# ------------------------------------------------------------------ the model's own consistency


def test_the_threshold_gives_exactly_the_target_yield():
    for target in (0.5, 0.9):
        for p in (0.97, 0.93, 0.84):
            for n in NS:
                dr = vb.min_dr(p, vb.error_budget(n, target))
                assert vb.build_yield(vb.step_success(p, dr), n) == pytest.approx(target, rel=1e-9)


def test_eps_is_one_minus_s():
    for p, dr, fd in [(0.84, 0.9, 0.0), (0.93, 0.99, 3e-4), (0.5, 0.0, 0.1), (1.0, 0.5, 0.0)]:
        s = p * (1 - fd) / (1 - (1 - p) * dr)
        assert vb.step_success(p, dr, fd) == pytest.approx(s, rel=1e-12)
        assert vb.step_error(p, dr, fd) == pytest.approx(((1 - p) * (1 - dr) + p * fd) / (1 - (1 - p) * dr), rel=1e-12)


def test_no_inspection_needed_when_attempts_alone_suffice():
    assert vb.min_dr(0.9999, vb.error_budget(100, 0.5)) == 0.0


def test_inputs_are_checked():
    with pytest.raises(ValueError):
        vb.step_success(1.2, 0.5)
    with pytest.raises(ValueError):
        vb.step_success(0.9, -0.1)
    with pytest.raises(ValueError):
        vb.step_success(0.0, 1.0)  # retries forever


def test_the_retry_loop_matches_the_formula_by_monte_carlo():
    """Simulate the definitions directly, with d and r drawn separately: only d·r and f·delta should matter."""
    rng = random.Random(4242)
    p, d, r, f, delta = 0.84, 0.95, 0.95, 0.05, 0.2
    steps, ok, tries = 200_000, 0, 0
    for _ in range(steps):
        while True:
            tries += 1
            if rng.random() < p:  # correct placement
                ok += not (rng.random() < f and rng.random() < delta)  # a false alarm, then damage from the repair
                break
            if rng.random() < d and rng.random() < r:  # error detected and repaired: try again
                continue
            break  # escaped defect
    s = vb.step_success(p, d * r, f * delta)
    sigma = math.sqrt(s * (1 - s) / steps)
    assert abs(ok / steps - s) < 4 * sigma
    assert tries / steps == pytest.approx(vb.attempts(p, d * r), rel=0.01)


# ------------------------------------------------------------------ the CBN patent's no-correction examples


def test_the_no_correction_case_is_the_patents_reliability_to_the_power_of_reactions():
    """US9244097 B1: "A simple calculation (Reliability^#Reactions = Yield) shows that 95% reliability would give a
    54% yield" for twelve reactions; 50 reactions give 7.7%, 100 under 1%; 50% yield at 1,000 reactions needs
    99.93%, and at 1,000,000 reactions 99.99993%."""
    y = lambda rel, n: vb.build_yield(vb.step_success(rel, 0.0), n)  # noqa: E731
    assert round(100 * y(0.95, 12)) == 54
    assert round(100 * y(0.95, 50), 1) == 7.7
    assert y(0.95, 100) < 0.01
    assert f"{100 * vb.p_without_inspection(1_000, 0.5):.2f}" == "99.93"
    assert f"{100 * vb.p_without_inspection(1_000_000, 0.5):.5f}" == "99.99993"


# ------------------------------------------------------------------ committed tables


def test_committed_tables_are_up_to_date():
    for path, text in vb.outputs().items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name}: run scripts/verification_budget.py"
