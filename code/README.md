# BAMLP reference implementation

Deterministic reference code for *Barrier-Aware Metric-Laguerre Partitioning*
(BAMLP). It reproduces every figure and the results table in the manuscript.

## Contents

- `bamlp.py` — the library: Euclidean power (Laguerre) assignment and capacity
  balancing (BAMLP-E), convex power-cell polygons via half-plane clipping,
  graph-geodesic additively weighted cells and balancing (BAMLP-G), the Voronoi
  and Lloyd `k`-means baselines, quality metrics (workload imbalance,
  Polsby–Popper compactness, components, travel), and the aspatial greedy
  least-loaded rule used in the indivisibility-bound experiment.
- `make_figs.py` — driver that regenerates all five figures and the table.

## Reproducing the paper artifacts

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib shapely networkx
python make_figs.py
```

Outputs are written to `../tex/paper/figures/*.pdf` and
`../tex/paper/tables/results.tex`. All randomness is seeded
(`RNG_SEED = 20240531`), so the outputs are
bit-reproducible. `make_figs.py` also prints, among other diagnostics, the
maximum violation of the indivisibility bound of Theorem (Tight indivisibility
bound) across 1200 random instances; it is `0` to machine precision, confirming
both achievability and tightness.

## Mapping to the manuscript

| Output | Manuscript object |
| --- | --- |
| `voronoi_vs_power.pdf` | Fig. (Voronoi vs balanced power); Thm. (Laguerre cells) |
| `convergence.pdf` | Fig. (convergence); Thm. (Convergence of capacity balancing) |
| `barrier_disconnect.pdf` | Fig. (clipping disconnects); Prop. (clipping preserves disjointness) |
| `graph_vs_euclid.pdf` | Fig. (Euclidean vs graph); model-selection diagnostics |
| `atomic_bound.pdf` | Fig. (indivisibility bound); Thm. (Tight indivisibility bound) |
| `results.tex` | Method-comparison table |
