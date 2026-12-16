# verification-budget

Code and data for **A Verification Budget** (Jak Potvin, working paper, version 1, December 2026), which asks how
good per-step inspection and repair must be for an atom-by-atom build of N steps to reach a target yield.

Paper: [doi:10.5281/zenodo.25271360](https://doi.org/10.5281/zenodo.25271360). This code, archived on Zenodo:
[doi:10.5281/zenodo.25271246](https://doi.org/10.5281/zenodo.25271246) (all versions; v1.0.0 is
[10.5281/zenodo.25271247](https://doi.org/10.5281/zenodo.25271247)).

Every number the paper computes in its results section (Section IV) comes from the three scripts here, and the
tests check that it does. Numbers it cites from other papers are cited there, not computed.

| Script | What it computes | Writes |
| --- | --- | --- |
| `scripts/verification_budget.py` | The one-state model: the least detection-and-repair rate d·r for a target yield, error and false-alarm budgets, expected attempts per step, and the step yields of the CBN build with their intervals | `docs/verification-budget/tables.md` and its CSVs |
| `scripts/tip_states.py` | The two-state tip model (good or degraded tip, tip check, reconditioning): Table IV, the parameter sweep and the supplementary tables | `docs/verification-budget/tip-states.md` and `tip-states-*.csv` |
| `scripts/table_v.py` | Table V and the reconditioning counts of Section IV.G, at proxy rates from Krull et al.'s autonomous STM run | `docs/verification-budget/table-v.md` and `table-v.csv` |

The models are exact: absorbing Markov chains solved in closed form, no simulation, so the tables are the same on
every machine. The tests also check the closed forms against attempt-by-attempt calculations, seeded Monte Carlo runs
and, for Table V, a second implementation that shares no code with the first.

## Run it

Python 3.10 or later.

```
pip install numpy pyyaml pytest
python -m pytest                          # about 80 tests, a few seconds
python scripts/verification_budget.py     # rewrite the tables
python scripts/tip_states.py
python scripts/table_v.py
python scripts/table_v.py --check         # each script: exit 1 if a committed table is out of date
```

## Data

- `data/cbn_build_outcomes.yaml`: outcome counts of the four-step carbon build in M. Cowie et al., "Atomically precise
  mechanosynthesis of carbon structures on hydrogenated Si(100) by inverted-mode STM", arXiv:2605.27250 (2026), read
  from Figure 5, with the quoted text they were checked against.
- `data/krull_deepspm_counts.yaml`: classifier and run counts from A. Krull et al., "Artificial-intelligence-driven
  scanning probe microscopy", Communications Physics 3, 54 (2020), and its Supplementary Information.

The measured parameters behind the paper's Table I are also in mechdb, an open dataset of mechanosynthesis outcome
counts in which every number carries its source: https://github.com/JakPot42/mechdb (version 0.0.1, a data preview,
archived as doi:10.5281/zenodo.25309140).

Every parameter of the two-state model other than the Table V proxy rates is illustrative: no source gives them for
mechanosynthesis, and every table says so.

## License and citation

Apache License 2.0 (see `LICENSE` and `NOTICE`). To cite, use `CITATION.cff` or the paper.

Author: Jak Potvin, ORCID https://orcid.org/0009-0000-1700-0435
