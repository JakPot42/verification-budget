"""The verification budget. How good per-step detection and repair must be for a build of N steps
to reach a target yield, in our model (derivation and sources: the paper, A Verification Budget).

Per step: an attempt succeeds with probability p. An error is detected with probability d and repaired with
probability r, which restores the state before the step, and the step is retried. A correct placement raises a
false alarm with probability f, and the repair then run on the good site damages it, undetected, with
probability delta. A missed error, a failed repair or such damage is an escaped defect.

    s = p (1 - f delta) / [1 - (1 - p) d r]          (the step ends correct)
    eps = 1 - s,  Y = s^N,  eps* = 1 - Y*^(1/N)     (eps* is the most eps can be for yield Y*)

Only the products d r and f delta enter. The model is closed-form arithmetic (the test file adds a small seeded
Monte Carlo check of s).

The step yields p come from Cowie et al.'s four-step build, whose outcome counts are in data/cbn_build_outcomes.yaml
with their sources. For each step: the Wilson score interval (the paper's method) and, side by side, the central
interval of the Beta posterior under the prior PRIOR; for the four-step product, the central interval of the product
of the posteriors, by a seeded Monte Carlo (MC_DRAWS draws, seed MC_SEED). One process.

Writes one CSV per table and docs/verification-budget/tables.md, rendered from the same numbers.

Usage (from the repository root):
    python scripts/verification_budget.py           # write the tables
    python scripts/verification_budget.py --check   # exit 1 if a committed table is out of date
"""

from __future__ import annotations

import argparse
import csv
import functools
import io
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "verification-budget"
CBN_FILE = ROOT / "data" / "cbn_build_outcomes.yaml"

NS = (100, 1_000, 10_000)
TARGETS = (0.5, 0.9)
PS = (0.97, 0.93, 0.84)  # three of the four step yields in Cowie et al. 2026 (CBN_STEPS)
DRS = (0.0, 0.9, 0.99, 0.999, 0.9999)
ATTEMPTS_DR = 0.99
FALSE_ALARM = {"p": 0.93, "n": 1_000, "target": 0.5, "f": 0.005}

# Cowie et al., "Atomically precise mechanosynthesis of carbon structures on hydrogenated Si(100) by inverted-mode
# STM", arXiv:2605.27250v1 (CBN Nano Technologies, 2026), Figure 5I-L and text: each step's outcome counts, starting
# from the required precursor, by Figure 5's categories, with sources (data/cbn_build_outcomes.yaml).
CBN = yaml.safe_load(CBN_FILE.read_text(encoding="utf-8"))
CATEGORIES = tuple(CBN["categories"])
# (step, built from, successes, attempts, the yield the text reports in rounded percent), in build order.
CBN_STEPS = tuple((s["step"], s["built_from"], s["counts"]["desired"], sum(s["counts"].values()),
                   s["reported"]["yield_percent"]) for s in CBN["steps"])

CONFIDENCE = 0.95
PRIOR = (1, 1)  # Beta(1, 1): uniform on each step's yield; the posterior is Beta(k + 1, n - k + 1)
MC_DRAWS = 1_000_000
MC_SEED = 12345


# ------------------------------------------------------------------ the model


def _check(name: str, x: float, low: float = 0.0, high: float = 1.0) -> None:
    if not low <= x <= high:
        raise ValueError(f"{name} = {x} is outside [{low}, {high}]")


def step_error(p: float, dr: float, fdelta: float = 0.0) -> float:
    """eps = 1 - s = [(1-p)(1-dr) + p f delta] / [1 - (1-p) dr], computed without cancelling near s = 1."""
    _check("p", p)
    _check("d r", dr)
    _check("f delta", fdelta)
    q = 1.0 - p
    denom = 1.0 - q * dr
    if denom <= 0.0:
        raise ValueError("p = 0 with perfect detection and repair: the step retries forever")
    return (q * (1.0 - dr) + p * fdelta) / denom


def step_success(p: float, dr: float, fdelta: float = 0.0) -> float:
    """s = p (1 - f delta) / [1 - (1-p) d r]."""
    return 1.0 - step_error(p, dr, fdelta)


def build_yield(s: float, n: int) -> float:
    """Y = s^N: the steps' outcomes are independent."""
    return s ** n


def error_budget(n: int, target: float) -> float:
    """eps* = 1 - Y*^(1/N), the largest per-step error rate that still gives yield Y* over N steps."""
    _check("Y*", target)
    return -math.expm1(math.log(target) / n)


def min_dr(p: float, eps: float) -> float:
    """The least d r with f delta = 0 for a per-step error of at most eps: [(1-p) - eps] / [(1-p)(1-eps)].
    0 when the attempts alone are good enough (1 - p <= eps)."""
    q = 1.0 - p
    if q <= eps:
        return 0.0
    return (q - eps) / (q * (1.0 - eps))


def n50(p: float, dr: float, fdelta: float = 0.0) -> int:
    """The number of steps at which the yield falls to 50%: ln 2 / (-ln s), rounded up."""
    return math.ceil(math.log(2.0) / -math.log1p(-step_error(p, dr, fdelta)))


def p_without_inspection(n: int, target: float) -> float:
    """With no detection or repair (d r = 0, f delta = 0), s = p and Y = p^N, so p = Y*^(1/N)."""
    return 1.0 - error_budget(n, target)


def attempts(p: float, dr: float) -> float:
    """Expected attempts per step, every step counted: 1 / [1 - (1-p) d r]."""
    return 1.0 / (1.0 - (1.0 - p) * dr)


def false_alarm_budget(p: float, n: int, target: float, f: float) -> dict:
    """Each term of eps gets half of eps*. The error term (1-p)(1-dr)/[1-(1-p)dr] = eps*/2 sets d r; then the
    false-alarm term p f delta/[1-(1-p)dr] = eps*/2 gives f delta, and delta at the given f."""
    eps = error_budget(n, target)
    dr = min_dr(p, eps / 2)
    fdelta = (eps / 2) * (1.0 - (1.0 - p) * dr) / p
    return {"p": p, "n": n, "target": target, "f": f, "eps_star": eps, "dr_min": dr, "fdelta_max": fdelta,
            "delta_max": fdelta / f, "eps_check": step_error(p, dr, fdelta)}


def product(values) -> float:
    out = 1.0
    for v in values:
        out *= v
    return out


# ------------------------------------------------------------------ the step yields' uncertainty


def wilson(k: int, n: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """The Wilson score interval for k successes in n trials, the method of Cowie et al.'s Figure 5."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k = {k}, n = {n}")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    centre = (k + z * z / 2) / (n + z * z)
    half = z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
    return centre - half, centre + half


def central_interval(x: np.ndarray, confidence: float = CONFIDENCE) -> tuple[float, float]:
    low, high = np.quantile(x, [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(low), float(high)


def beta_posterior_draws(draws: int = MC_DRAWS, seed: int = MC_SEED) -> np.ndarray:
    """Draws from each step's posterior Beta(k + a, n - k + b) under the prior Beta(a, b) = PRIOR, one row per step
    in build order. numpy's legacy RandomState is used because its stream is fixed across numpy versions, so the
    committed tables reproduce."""
    rs = np.random.RandomState(seed)
    a, b = PRIOR
    return np.stack([rs.beta(k + a, n - k + b, size=draws) for _, _, k, n, _ in CBN_STEPS])


@functools.cache
def cbn_intervals() -> dict:
    """Per step: the Wilson interval and the Beta posterior's central interval; for the four-step product (steps
    independent), the central interval of the product of the posterior draws."""
    x = beta_posterior_draws()
    steps = [{"wilson": wilson(k, n), "beta": central_interval(row)} for (_, _, k, n, _), row in zip(CBN_STEPS, x)]
    prod = x.prod(axis=0)
    return {"steps": steps, "product_beta": central_interval(prod), "product_beta_median": float(np.median(prod))}


# ------------------------------------------------------------------ formatting


def sci(x: float, digits: int) -> str:
    """6.929e-4, not 6.929e-04."""
    mant, exp = f"{x:.{digits}e}".split("e")
    return f"{mant}e{int(exp)}"


def full(x: float) -> str:
    return f"{x:.10g}"


def percent(x: float) -> str:
    return f"{100 * x:.2f}"


def percent_range(interval: tuple[float, float]) -> str:
    """(0.8904, 0.9611) -> 89.04-96.11%."""
    return f"{100 * interval[0]:.2f}-{100 * interval[1]:.2f}%"


def reported_range(ci_percent: list) -> str:
    """The paper's interval as it prints it: [89, 96] -> 89-96%."""
    return f"{ci_percent[0]:g}-{ci_percent[1]:g}%"


# ------------------------------------------------------------------ tables


def tables() -> dict[str, tuple[list[str], list[list]]]:
    """name -> (header, rows), the rows as written to CSV."""
    t = {}
    t["error-budget"] = (["n", "target_yield", "eps_star"],
                         [[n, y, full(error_budget(n, y))] for y in TARGETS for n in NS])
    t["min-dr"] = (["target_yield", "p", "n", "eps_star", "dr_min", "dr_min_percent"],
                   [[y, p, n, full(error_budget(n, y)), full(min_dr(p, error_budget(n, y))),
                     percent(min_dr(p, error_budget(n, y)))] for y in TARGETS for p in PS for n in NS])
    t["n50"] = (["dr", "p", "s", "n50"],
                [[dr, p, full(step_success(p, dr)), n50(p, dr)] for dr in DRS for p in sorted(PS)])
    t["p-without-inspection"] = (["n", "target_yield", "p"],
                                 [[n, 0.5, f"{p_without_inspection(n, 0.5):.6f}"] for n in NS])
    fa = false_alarm_budget(**FALSE_ALARM)
    t["false-alarm-budget"] = (["p", "n", "target_yield", "f", "eps_star", "dr_min", "fdelta_max", "delta_max",
                                "eps_at_both_limits"],
                               [[fa["p"], fa["n"], fa["target"], fa["f"], full(fa["eps_star"]), full(fa["dr_min"]),
                                 full(fa["fdelta_max"]), full(fa["delta_max"]), full(fa["eps_check"])]])
    t["attempts"] = (["p", "dr", "attempts_per_step"],
                     [[p, ATTEMPTS_DR, full(attempts(p, ATTEMPTS_DR))] for p in sorted(PS)])
    iv = cbn_intervals()
    t["cbn-steps"] = (["step", "built_from", "successes", "attempts", "yield_reported_percent", "yield_from_counts",
                       "ci_reported_percent", "wilson_low", "wilson_high", "beta_low", "beta_high"],
                      [[s, b, k, n, pct, full(k / n), reported_range(src["reported"]["ci_percent"]),
                        full(st["wilson"][0]), full(st["wilson"][1]), full(st["beta"][0]), full(st["beta"][1])]
                       for (s, b, k, n, pct), src, st in zip(CBN_STEPS, CBN["steps"], iv["steps"])])
    t["cbn-outcomes"] = (["step", "attempts", *CATEGORIES],
                         [[src["step"], n, *(src["counts"][c] for c in CATEGORIES)]
                          for (*_, n, _), src in zip(CBN_STEPS, CBN["steps"])]
                         + [["all steps", sum(n for *_, n, _ in CBN_STEPS),
                             *(sum(src["counts"][c] for src in CBN["steps"]) for c in CATEGORIES)]])
    total = CBN["across_all_steps"]["interactions"]
    t["cbn-side-outcomes"] = (["outcome", "count", "interactions", "percent_reported", "ci_reported_percent",
                               "wilson_low", "wilson_high", "figure_category"],
                              [[o["outcome"], o["count"], total, f"{o['reported']['percent']:g}",
                                reported_range(o["reported"]["ci_percent"]), *map(full, wilson(o["count"], total)),
                                o["figure_category"] or ""]
                               for o in CBN["across_all_steps"]["outcomes"] if o["count"] is not None])
    low, high = iv["product_beta"]
    t["cbn-product"] = (["quantity", "value"],
                        [["product_of_reported_yields", full(product(pct / 100 for *_, pct in CBN_STEPS))],
                         ["product_from_counts", full(product(k / n for _, _, k, n, _ in CBN_STEPS))],
                         ["beta_posterior_low", full(low)], ["beta_posterior_median", full(iv["product_beta_median"])],
                         ["beta_posterior_high", full(high)],
                         ["confidence", CONFIDENCE], ["prior", f"Beta({PRIOR[0]}, {PRIOR[1]})"],
                         ["monte_carlo_draws", MC_DRAWS], ["monte_carlo_seed", MC_SEED],
                         ["generator", "numpy.random.RandomState (legacy, fixed stream)"]])
    return t


def headline() -> dict[str, str]:
    """The paper's numbers, formatted as the paper gives them (tests/test_verification_budget.py)."""
    fa = false_alarm_budget(**FALSE_ALARM)
    return {
        "eps_star_1000_0.5": sci(error_budget(1000, 0.5), 3),
        "fa_dr_min": f"{fa['dr_min']:.5f}",
        "fa_fdelta_max": sci(fa["fdelta_max"], 4),
        "fa_delta_max": f"{fa['delta_max']:.4f}",
        "cbn_product_reported": f"{product(pct / 100 for *_, pct in CBN_STEPS):.4f}",
        "cbn_product_counts": f"{product(k / n for _, _, k, n, _ in CBN_STEPS):.4f}",
        "cbn_product_beta": "{:.4f} to {:.4f}".format(*cbn_intervals()["product_beta"]),
        "cbn_product_beta_median": f"{cbn_intervals()['product_beta_median']:.4f}",
    }


def _csv(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def _md(t: dict) -> str:
    h = headline()
    L = ["# Verification budget: tables", "",
         "Generated by `scripts/verification_budget.py` from the model in the paper; do not edit",
         "by hand. Each table is also a CSV in this folder, with 10 significant figures; the tables below round to",
         "nearest, as the paper does.", ""]

    L += ["## Error budget", "", "eps* = 1 - Y*^(1/N), the largest per-step error rate that still gives yield Y*.", "",
          "| Y* | " + " | ".join(f"N = {n:,}" for n in NS) + " |", "|---|" + "---|" * len(NS)]
    for y in TARGETS:
        L.append(f"| {y} | " + " | ".join(sci(error_budget(n, y), 3) for n in NS) + " |")
    L += ["", f"For N = 1,000 and Y* = 0.5, eps* = {h['eps_star_1000_0.5']}.", ""]

    L += ["## Least d·r for the target yield, with f·delta = 0", "",
          "d·r >= [(1-p) - eps*] / [(1-p)(1 - eps*)], in percent.", ""]
    for y in TARGETS:
        L += [f"Y* = {y}:", "", "| p | " + " | ".join(f"N = {n:,}" for n in NS) + " |", "|---|" + "---|" * len(NS)]
        for p in PS:
            L.append(f"| {p} | " + " | ".join(percent(min_dr(p, error_budget(n, y))) for n in NS) + " |")
        L.append("")

    L += ["## N50: steps until the yield falls to 50%", "", "N50 = ln 2 / (-ln s), rounded up, with f·delta = 0.", "",
          "| d·r | " + " | ".join(f"p = {p}" for p in sorted(PS)) + " |", "|---|" + "---|" * len(PS)]
    for dr in DRS:
        L.append(f"| {dr:g} | " + " | ".join(f"{n50(p, dr):,}" for p in sorted(PS)) + " |")
    L += ["", "d·r = 0 is no inspection: s = p.", ""]

    L += ["## p needed for 50% yield with no inspection", "", "p = 0.5^(1/N) (d·r = 0, f·delta = 0).", "",
          "| N | p |", "|---|---|"]
    L += [f"| {n:,} | {p_without_inspection(n, 0.5):.6f} |" for n in NS]
    L.append("")

    fa = false_alarm_budget(**FALSE_ALARM)
    L += ["## False-alarm budget", "",
          f"p = {fa['p']}, N = {fa['n']:,}, Y* = {fa['target']}; each term of eps gets half of eps* "
          f"({sci(fa['eps_star'], 4)}).", "",
          "| | limit |", "|---|---|",
          f"| d·r | >= {h['fa_dr_min']} |",
          f"| f·delta | <= {h['fa_fdelta_max']} |",
          f"| delta, at f = {fa['f']} | <= {h['fa_delta_max']} |", "",
          f"At both limits eps = {sci(fa['eps_check'], 4)} = eps*.", ""]

    L += ["## Attempts per step", "", f"1 / [1 - (1-p) d·r] at d·r = {ATTEMPTS_DR}, every step counted.", "",
          "| p | attempts per step |", "|---|---|"]
    L += [f"| {p} | {attempts(p, ATTEMPTS_DR):.4f} |" for p in sorted(PS)]
    L.append("")

    iv = cbn_intervals()
    names = CBN["categories"]
    L += ["## A four-step build with no correction (CBN Nano Technologies)", "",
          "Cowie et al., arXiv:2605.27250v1 (2026), Figure 5I-L: each step's outcomes, starting from the required",
          "precursor, in the figure's four categories (counts and sources: `data/cbn_build_outcomes.yaml`). With no",
          "correction the build yield is the product of the step yields (Y = s^N with unequal s).", "",
          "| step | built from | attempts | " + " | ".join(names[c] for c in CATEGORIES) + " |",
          "|---|---|---|" + "---|" * len(CATEGORIES)]
    for row in t["cbn-outcomes"][1]:
        built_from = next((b for s, b, *_ in CBN_STEPS if s == row[0]), "")
        L.append(f"| {row[0]} | {built_from} | " + " | ".join(str(v) for v in row[1:]) + " |")
    L += ["", f"Step yields with 95% intervals, side by side: the Wilson score interval (the paper's method, Figure 5",
          f"caption) and the central interval of the posterior Beta(k + {PRIOR[0]}, n - k + {PRIOR[1]}) under the prior",
          f"Beta({PRIOR[0]}, {PRIOR[1]}) (uniform), by Monte Carlo ({MC_DRAWS:,} draws, seed {MC_SEED}).", "",
          "| step | successes / attempts | reported | from the counts | reported 95% CI | Wilson 95% |"
          f" Beta({PRIOR[0]}, {PRIOR[1]}) posterior 95% |", "|---|---|---|---|---|---|---|"]
    for (s, _, k, n, pct), src, st in zip(CBN_STEPS, CBN["steps"], iv["steps"]):
        L.append(f"| {s} | {k} / {n} | {pct}% | {k / n:.4f} | {reported_range(src['reported']['ci_percent'])} |"
                 f" {percent_range(st['wilson'])} | {percent_range(st['beta'])} |")
    smallest = min(CBN_STEPS, key=lambda s: s[3])
    L += ["", "The four-step product (the steps independent):", "",
          "| | value | 95% interval |", "|---|---|---|",
          f"| product of the reported, rounded yields (the paper) | {h['cbn_product_reported']} | |",
          f"| product of the yields from the counts | {h['cbn_product_counts']} | {h['cbn_product_beta']}"
          f" (Beta({PRIOR[0]}, {PRIOR[1]}) posteriors, Monte Carlo; median {h['cbn_product_beta_median']}) |", "",
          "A Wilson interval is for one proportion; the product's interval comes from the Monte Carlo only. The uniform",
          "prior moves each step's estimate toward 1/2, to (k + 1) / (n + 2) as its mean, most for the smallest step",
          f"({smallest[0]}, {smallest[3]} attempts), so the posterior median of the product sits below the product of",
          "the counts' yields.", ""]
    L += [f"Side outcomes the text states across all {CBN['across_all_steps']['interactions']} interactions:", "",
          "| outcome | count | reported | reported 95% CI | Wilson 95% | Figure 5 category |", "|---|---|---|---|---|---|"]
    side = {o["outcome"]: o for o in CBN["across_all_steps"]["outcomes"]}
    labels = {"h_abstraction": "nearby H abstraction", "si_atom_abstraction": "Si-atom abstraction", "other": "other"}
    for row in t["cbn-side-outcomes"][1]:
        o = side[row[0]]
        cat = (f"{names[o['figure_category']]} (the steps' sum: "
               + " + ".join(str(src["counts"][o["figure_category"]]) for src in CBN["steps"]) + ")"
               if o["figure_category"] else "none: counted inside one of the four; see the data file")
        L.append(f"| {labels[row[0]]} | {row[1]} / {row[2]} | {row[3]}% | {row[4]} |"
                 f" {percent_range(wilson(row[1], row[2]))} | {cat} |")
    L.append("")
    return "\n".join(L)


def outputs() -> dict[Path, str]:
    t = tables()
    out = {OUT / f"{name}.csv": _csv(*t[name]) for name in t}
    out[OUT / "tables.md"] = _md(t)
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
