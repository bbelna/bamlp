"""
Generate all figures and the results table for the BAMLP manuscript.

Outputs (relative to repo root):
  tex/paper/figures/voronoi_vs_power.pdf
  tex/paper/figures/convergence.pdf
  tex/paper/figures/barrier_disconnect.pdf
  tex/paper/figures/graph_vs_euclid.pdf
  tex/paper/figures/atomic_bound.pdf
  tex/paper/tables/results.tex

All experiments are synthetic, seeded, and deterministic.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Polygon, MultiPolygon, box

import bamlp as B

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.normpath(os.path.join(HERE, "..", "tex", "paper", "figures"))
TAB = os.path.normpath(os.path.join(HERE, "..", "tex", "paper", "tables"))
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)

CMAP = plt.get_cmap("tab10")
RNG_SEED = 20240531


# --------------------------------------------------------------------------
# Shared synthetic instance
# --------------------------------------------------------------------------

def make_instance(seed=RNG_SEED, N=1500, K=6, region=(0, 10, 0, 10)):
    """Heterogeneous household cloud: a few Gaussian blobs of unit-weight
    households over a square region."""
    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax = region
    centers = rng.uniform([xmin + 1, ymin + 1], [xmax - 1, ymax - 1], size=(5, 2))
    pts = []
    for c in centers:
        pts.append(rng.normal(c, 1.1, size=(N // 5, 2)))
    X = np.vstack(pts)
    X = np.clip(X, [xmin + 0.05, ymin + 0.05], [xmax - 0.05, ymax - 0.05])
    a = np.ones(len(X))
    # deterministic initial sites: weighted k-means++ style farthest-ish seeding
    sites = kpp_seed(X, K, seed)
    return X, a, sites, region, K


def kpp_seed(X, K, seed):
    rng = np.random.default_rng(seed + 1)
    idx = [int(rng.integers(len(X)))]
    d2 = np.sum((X - X[idx[0]]) ** 2, axis=1)
    for _ in range(1, K):
        j = int(np.argmax(d2))  # deterministic farthest-point seeding
        idx.append(j)
        d2 = np.minimum(d2, np.sum((X - X[j]) ** 2, axis=1))
    return X[idx].copy()


def region_xy(region):
    xmin, xmax, ymin, ymax = region
    return np.array(
        [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=float
    )


# --------------------------------------------------------------------------
# Figure 1: ordinary Voronoi vs balanced power cells
# --------------------------------------------------------------------------

def fig_voronoi_vs_power():
    X, a, sites0, region, K = make_instance()
    tau = a.sum() / K
    m = np.full(K, a.sum() / K)

    # Voronoi: omega = 0, fixed sites
    lab_v = B.power_assign(X, sites0, np.zeros(K))
    W_v = B.workloads(lab_v, a, K)

    # Balanced power (BAMLP-E): seed sites by weighted clustering (Alg. 2),
    # then dual ascent on weights with fixed sites.
    _, sites_seed = B.lloyd_kmeans(X, a, sites0, iters=50)
    lab_p, sites_p, omega, hist = B.balance_power(
        X, a, sites_seed, m, eta=0.6 / tau, iters=400
    )
    W_p = B.workloads(lab_p, a, K)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))
    reg = region_xy(region)
    for ax, (lab, sites, omg, title, W) in zip(
        axes,
        [
            (lab_v, sites0, np.zeros(K), "Ordinary Voronoi", W_v),
            (lab_p, sites_p, omega, "Balanced power cells (BAMLP-E)", W_p),
        ],
    ):
        for i in range(K):
            cell = B.power_cell_polygon(reg, sites, omg, i)
            if not cell.is_empty:
                xs, ys = cell.exterior.xy
                ax.add_patch(
                    MplPolygon(
                        np.column_stack([xs, ys]),
                        closed=True,
                        facecolor=CMAP(i % 10),
                        edgecolor="k",
                        lw=0.6,
                        alpha=0.30,
                    )
                )
        ax.scatter(X[:, 0], X[:, 1], c=[CMAP(l % 10) for l in lab], s=2, alpha=0.6)
        ax.scatter(sites[:, 0], sites[:, 1], c="k", marker="*", s=60, zorder=5)
        ax.set_title(
            f"{title}\nmax rel. imbalance = {B.max_rel_imbalance(W, tau):.2%}"
        )
        ax.set_xlim(region[0], region[1])
        ax.set_ylim(region[2], region[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "voronoi_vs_power.pdf"))
    plt.close(fig)
    print(f"[fig1] Voronoi imbalance={B.max_rel_imbalance(W_v,tau):.3f}  "
          f"power imbalance={B.max_rel_imbalance(W_p,tau):.4f}")
    return hist


# --------------------------------------------------------------------------
# Figure 2: convergence of capacity balancing
# --------------------------------------------------------------------------

def fig_convergence():
    X, a, sites0, region, K = make_instance(N=3000, K=8)
    tau = a.sum() / K
    m = np.full(K, a.sum() / K)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for eta_label, eta in [("$\\eta=0.3/\\tau$", 0.3 / tau),
                           ("$\\eta=0.7/\\tau$", 0.7 / tau),
                           ("$\\eta=1.0/\\tau$", 1.0 / tau)]:
        _, _, _, hist = B.balance_power(X, a, sites0, m, eta=eta, iters=300)
        ax.semilogy(np.arange(1, len(hist) + 1), hist, label=eta_label, lw=1.3)
    ax.set_xlabel("iteration $t$")
    ax.set_ylabel(r"max relative imbalance $\mathcal{B}_\infty^{(t)}$")
    ax.set_title("Capacity-balancing convergence (BAMLP-E)")
    ax.grid(True, which="both", ls=":", lw=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "convergence.pdf"))
    plt.close(fig)
    print("[fig2] convergence written")


# --------------------------------------------------------------------------
# Figure 3: barrier clipping breaks connectedness
# --------------------------------------------------------------------------

def fig_barrier_disconnect():
    # Two sites; a single power cell that a barrier wall splits into two pieces.
    region = (0, 10, 0, 10)
    reg = region_xy(region)
    sites = np.array([[3.0, 5.0], [7.0, 5.0]])
    omega = np.zeros(2)
    # Barrier: vertical wall at x in [4.7,5.3], y in [2,8], with a gap? No gap:
    # it splits the right cell's left part. Use a wall inside cell 0 region.
    # Make cell 0 large via weight so it wraps around the wall.
    omega = np.array([6.0, 0.0])  # expand cell 0
    cell0 = B.power_cell_polygon(reg, sites, omega, 0)
    # barrier: horizontal wall protruding from left, splitting cell0 top/bottom
    barrier = Polygon([(0, 4.6), (6.2, 4.6), (6.2, 5.4), (0, 5.4)])
    clipped = cell0.difference(barrier)

    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    # draw region
    ax.add_patch(MplPolygon(reg, closed=True, facecolor="none", edgecolor="k", lw=1.0))
    # draw clipped cell components
    geoms = clipped.geoms if isinstance(clipped, MultiPolygon) else [clipped]
    for k, g in enumerate(geoms):
        xs, ys = g.exterior.xy
        ax.add_patch(
            MplPolygon(np.column_stack([xs, ys]), closed=True,
                       facecolor=CMAP(k), edgecolor="k", lw=0.8, alpha=0.45)
        )
        cx, cy = g.representative_point().x, g.representative_point().y
        ax.text(cx, cy, f"comp. {k+1}", ha="center", va="center", fontsize=8)
    # barrier
    bx, by = barrier.exterior.xy
    ax.add_patch(MplPolygon(np.column_stack([bx, by]), closed=True,
                            facecolor="0.3", edgecolor="k", hatch="////", alpha=0.7))
    ax.scatter(sites[:, 0], sites[:, 1], c="k", marker="*", s=70, zorder=5)
    ncc = B.num_components(clipped)
    ax.set_title(f"Clipping disconnects a convex cell\n($\\#\\mathrm{{cc}} = {ncc}$ after barrier removal)")
    ax.set_xlim(region[0], region[1]); ax.set_ylim(region[2], region[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "barrier_disconnect.pdf"))
    plt.close(fig)
    print(f"[fig3] barrier disconnect: components after clip = {ncc}")


# --------------------------------------------------------------------------
# Figure 4: graph-geodesic vs Euclidean across a river with one bridge
# --------------------------------------------------------------------------

def river_instance(seed=RNG_SEED, N=900, K=4):
    rng = np.random.default_rng(seed)
    region = (0, 10, 0, 10)
    barrier = (4.7, 5.3)   # river band
    bridge_x = (4.5, 5.5)  # single bridge
    # households on both banks, avoiding the river band
    pts = []
    while len(pts) < N:
        p = rng.uniform([0.2, 0.2], [9.8, 9.8])
        if not (barrier[0] <= p[1] <= barrier[1]):
            pts.append(p)
    X = np.array(pts[:N])
    a = np.ones(len(X))
    sites = kpp_seed(X, K, seed)
    return X, a, sites, region, barrier, bridge_x, K


def fig_graph_vs_euclid():
    X, a, sites, region, barrier, bridge_x, K = river_instance()
    tau = a.sum() / K
    m = np.full(K, a.sum() / K)

    G, pos = B.build_grid_graph(0, 10, 0, 10, 0.5, barrier=barrier, bridge_x=bridge_x)
    proj = B.project_to_nodes(X, pos)
    # sources: nearest nodes to the seed sites
    src = B.project_to_nodes(sites, pos)
    nodes, idx, D = B.graph_distance_matrix(G, src)

    # Euclidean balanced assignment
    lab_E, sitesE, omegaE, _ = B.balance_power(X, a, sites, m, eta=0.6 / tau, iters=400)
    # Graph balanced assignment
    lab_G, theta, _ = B.balance_graph(proj, a, idx, D, m, eta=0.6 / tau, iters=400)

    disagree = (a * (lab_E != lab_G)).sum() / a.sum()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    for ax, lab, title in [
        (axes[0], lab_E, "Euclidean (BAMLP-E)"),
        (axes[1], lab_G, "Graph-geodesic (BAMLP-G)"),
    ]:
        # draw graph edges faintly
        for u, v in G.edges():
            (x1, y1), (x2, y2) = pos[u], pos[v]
            ax.plot([x1, x2], [y1, y2], color="0.85", lw=0.4, zorder=0)
        ax.scatter(X[:, 0], X[:, 1], c=[CMAP(l % 10) for l in lab], s=4, zorder=2)
        # river band
        ax.axhspan(barrier[0], barrier[1], color="0.5", alpha=0.5, zorder=1)
        ax.add_patch(plt.Rectangle((bridge_x[0], barrier[0]),
                                   bridge_x[1] - bridge_x[0],
                                   barrier[1] - barrier[0],
                                   color="white", zorder=1))
        ax.text(5.0, 5.0, "bridge", ha="center", va="center", fontsize=6, zorder=3)
        ax.set_title(title)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Workload-weighted assignment disagreement = {disagree:.1%}", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "graph_vs_euclid.pdf"))
    plt.close(fig)
    print(f"[fig4] graph-vs-euclid disagreement = {disagree:.3f}")
    return disagree


# --------------------------------------------------------------------------
# Figure 5: atomic imbalance bound envelope
# --------------------------------------------------------------------------

def fig_atomic_bound():
    rng = np.random.default_rng(RNG_SEED)
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    Ks = [2, 4, 8]
    max_violation = 0.0
    for K in Ks:
        xs, ys = [], []
        for _ in range(400):
            N = int(rng.integers(K, 60))
            # weights with a controlled a_max/tau by mixing small and big atoms
            a = rng.uniform(0.1, 1.0, size=N)
            if rng.random() < 0.5:
                a[rng.integers(N)] = rng.uniform(1.0, 6.0)  # inject a heavy atom
            tau = a.sum() / K
            amax = a.max()
            W = B.greedy_least_loaded(a, K)
            achieved = B.max_rel_imbalance(W, tau)
            bound = (1 - 1.0 / K) * amax / tau
            max_violation = max(max_violation, achieved - bound)
            xs.append(amax / tau)
            ys.append(achieved)
        ax.scatter(xs, ys, s=6, alpha=0.5, color=CMAP(Ks.index(K)),
                   label=f"$K={K}$")
    xline = np.linspace(0, max(2.0, 1.0), 100)
    # The tight bound (1 - 1/K) a_max / tau ; plot the loosest (largest) one for K=8
    for K in Ks:
        ax.plot(xline, (1 - 1.0 / K) * xline, ls="--", lw=1.0,
                color=CMAP(Ks.index(K)))
    ax.set_xlabel(r"indivisibility scale $a_{\max}/\tau$")
    ax.set_ylabel(r"achieved $\mathcal{B}_\infty$")
    ax.set_title("Atomic imbalance bound (greedy least-loaded)")
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 2.0)
    ax.legend(frameon=False, title="dashed: $(1-1/K)a_{\\max}/\\tau$",
              title_fontsize=7, fontsize=7)
    ax.grid(True, ls=":", lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "atomic_bound.pdf"))
    plt.close(fig)
    print(f"[fig5] atomic bound written; max (achieved - bound) over all "
          f"instances = {max_violation:.3e} (should be <= 0)")


# --------------------------------------------------------------------------
# Results table: four methods on two synthetic regions
# --------------------------------------------------------------------------

def compute_method_metrics(X, a, sites0, region, K, labels, sites, omega):
    tau = a.sum() / K
    W = B.workloads(labels, a, K)
    nrmse = np.sqrt(np.mean((W - tau) ** 2)) / tau
    maxdev = B.max_rel_imbalance(W, tau)
    reg = region_xy(region)
    pps, ncc = [], 0
    for i in range(K):
        cell = B.power_cell_polygon(reg, sites, omega, i)
        if not cell.is_empty:
            pps.append(B.polsby_popper(cell))
    # mean within-territory Euclidean travel (to site)
    travel = np.mean([np.linalg.norm(X[j] - sites[labels[j]]) for j in range(len(X))])
    return dict(nrmse=nrmse, maxdev=maxdev, pp=np.mean(pps), travel=travel)


def make_table():
    rows = []
    # Region A: open (no barrier)
    X, a, sites0, region, K = make_instance(N=1500, K=6)
    tau = a.sum() / K
    m = np.full(K, a.sum() / K)

    # Voronoi
    lab = B.power_assign(X, sites0, np.zeros(K))
    rows.append(("Open", "Voronoi", compute_method_metrics(X, a, sites0, region, K, lab, sites0, np.zeros(K))))
    # k-means
    labk, sitesk = B.lloyd_kmeans(X, a, sites0, iters=50)
    rows.append(("Open", "$k$-means", compute_method_metrics(X, a, sites0, region, K, labk, sitesk, np.zeros(K))))
    # BAMLP-E (prescribed-mass power cells; sites seeded by weighted clustering)
    _, sites_seed = B.lloyd_kmeans(X, a, sites0, iters=50)
    labp, sitesp, omega, _ = B.balance_power(X, a, sites_seed, m, eta=0.6 / tau, iters=400)
    rows.append(("Open", "BAMLP-E", compute_method_metrics(X, a, sites0, region, K, labp, sitesp, omega)))

    # Region B: river
    Xr, ar, sitesr, regionr, barrier, bridge_x, Kr = river_instance(N=900, K=4)
    taur = ar.sum() / Kr
    mr = np.full(Kr, ar.sum() / Kr)
    G, pos = B.build_grid_graph(0, 10, 0, 10, 0.5, barrier=barrier, bridge_x=bridge_x)
    proj = B.project_to_nodes(Xr, pos)
    src = B.project_to_nodes(sitesr, pos)
    nodes, idx, D = B.graph_distance_matrix(G, src)

    # Voronoi on river
    labv = B.power_assign(Xr, sitesr, np.zeros(Kr))
    rows.append(("River", "Voronoi", compute_method_metrics(Xr, ar, sitesr, regionr, Kr, labv, sitesr, np.zeros(Kr))))
    # BAMLP-E on river (sites seeded by weighted clustering)
    _, sitesr_seed = B.lloyd_kmeans(Xr, ar, sitesr, iters=50)
    labpe, sitespe, omegae, _ = B.balance_power(Xr, ar, sitesr_seed, mr, eta=0.6 / taur, iters=400)
    rows.append(("River", "BAMLP-E", compute_method_metrics(Xr, ar, sitespe, regionr, Kr, labpe, sitespe, omegae)))
    # BAMLP-G on river: workload metrics + graph travel
    labg, theta, _ = B.balance_graph(proj, ar, idx, D, mr, eta=0.6 / taur, iters=400)
    Wg = B.workloads(labg, ar, Kr)
    nrmse_g = np.sqrt(np.mean((Wg - taur) ** 2)) / taur
    maxdev_g = B.max_rel_imbalance(Wg, taur)
    # Euclidean travel to the source node position (consistent with other rows)
    src_pos = np.array([pos[s] for s in src])
    gtravel = np.mean([np.linalg.norm(Xr[j] - src_pos[labg[j]]) for j in range(len(Xr))])
    rows.append(("River", "BAMLP-G", dict(nrmse=nrmse_g, maxdev=maxdev_g, pp=float("nan"), travel=gtravel)))

    # write LaTeX
    lines = []
    lines.append(r"\begin{tabular}{llrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Region & Method & $\mathrm{NRMSE}_W$ & $\mathrm{MaxDev}_W$ & mean PP & mean travel \\")
    lines.append(r"\midrule")
    last_region = None
    for region_name, method, mt in rows:
        rn = region_name if region_name != last_region else ""
        last_region = region_name
        pp = "--" if (mt["pp"] != mt["pp"]) else f"{mt['pp']:.3f}"
        lines.append(
            f"{rn} & {method} & {mt['nrmse']:.3f} & {mt['maxdev']:.3f} & {pp} & {mt['travel']:.2f} \\\\"
        )
        if rn == "" and region_name == "Open" and method == "BAMLP-E":
            lines.append(r"\midrule")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    with open(os.path.join(TAB, "results.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("[table] written; rows:")
    for r in rows:
        print("   ", r[0], r[1], {k: round(v, 4) if v == v else "nan" for k, v in r[2].items()})


if __name__ == "__main__":
    fig_voronoi_vs_power()
    fig_convergence()
    fig_barrier_disconnect()
    fig_graph_vs_euclid()
    fig_atomic_bound()
    make_table()
    print("ALL OUTPUTS DONE")
