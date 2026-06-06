# Barrier-Aware Metric-Laguerre Partitioning (BAMLP)

BAMLP is a deterministic framework for capacity-balanced assignment under a
chosen distance or cost. Its motivating use case is territorial design:
partition households, parcels, or jobs into operational zones that respect
workload targets, barriers, and realistic travel geometry.

The core object is the capacity dual. Each site receives an additive weight, and
the assignment rule

```text
x -> argmin_i (c_i(x) - omega_i)
```

moves cell boundaries until the cell workloads match prescribed masses. In
squared Euclidean space this gives Laguerre, or power, cells. On a pedestrian or
road graph it gives additively weighted graph-geodesic cells. The same dual is
cost-agnostic, so the framework also covers non-geographic capacity assignment
problems when the cost is not physical distance.

## Impact

BAMLP turns "make balanced territories" into a reproducible optimization object
with diagnostics:

- it balances to the unavoidable atomic indivisibility floor rather than an
  arbitrary tolerance;
- it exposes when Euclidean distance is the wrong model by comparing Euclidean
  and graph-geodesic assignments;
- it supports unequal capacities, such as different school seats, shelter beds,
  workforce capacity, or service quotas;
- it produces auditable outputs from fixed inputs, seeds, tie-breaks, and
  tolerances.

The main boundary is just as important: BAMLP balances assignment mass under a
chosen cost. It does not sequence routes, enforce time windows, decide what is
fair, or guarantee connected Euclidean polygons after barrier clipping without a
separate contiguity check or graph model.

## Repository layout

- `tex/paper/bamlp.tex` - manuscript source.
- `tex/paper/bamlp.pdf` - compiled manuscript.
- `code/bamlp.py` - reference implementation.
- `code/make_figs.py` - deterministic figure and table generator.
- `code/README.md` - reproduction notes for code artifacts.

## Reproducing artifacts

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib shapely networkx
python make_figs.py
```

Then build the manuscript from `tex/paper`:

```bash
latexmk -pdf bamlp.tex
```

---

Copyright (c) 2026 Belna, all rights reserved.
