"""
Reference implementation for Barrier-Aware Metric-Laguerre Partitioning (BAMLP).

This is a compact, deterministic reference implementation used to produce the
figures and the results table in the manuscript. It is intentionally simple and
readable rather than optimized. All randomness is seeded.

Components:
  - Euclidean power (Laguerre) cells and capacity balancing (BAMLP-E).
  - Convex power-cell polygons via Sutherland-Hodgman half-plane clipping,
    with shapely used for barrier subtraction / area / perimeter / topology.
  - Graph-geodesic additively-weighted cells and capacity balancing (BAMLP-G).
  - Baselines: ordinary Voronoi and (weighted) Lloyd k-means.
  - Quality metrics: workload imbalance, Polsby-Popper compactness, #components,
    travel burden.
  - Aspatial greedy least-loaded balancing (for the atomic-bound experiment).
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union
import networkx as nx


# --------------------------------------------------------------------------
# Euclidean power (Laguerre) assignment and capacity balancing  (BAMLP-E)
# --------------------------------------------------------------------------

def power_scores(X, sites, omega):
    """Power scores d_i^omega(x) = ||x - s_i||^2 - omega_i for all (x_j, s_i).

    Returns an (N, K) array.
    """
    # ||x - s||^2 = ||x||^2 - 2 x.s + ||s||^2 ; the ||x||^2 term is common to
    # all sites for a fixed x and so does not affect the argmin, but we keep it
    # for exact score values used in margins.
    d2 = (
        np.sum(X ** 2, axis=1)[:, None]
        - 2.0 * X @ sites.T
        + np.sum(sites ** 2, axis=1)[None, :]
    )
    return d2 - omega[None, :]


def power_assign(X, sites, omega):
    """Assign each point to argmin_i (||x - s_i||^2 - omega_i).

    Deterministic tie-breaking: lowest index wins (np.argmin convention).
    """
    return np.argmin(power_scores(X, sites, omega), axis=1)


def workloads(labels, a, K):
    """Territory workloads W_i = sum_{j: z_j = i} a_j."""
    W = np.zeros(K)
    np.add.at(W, labels, a)
    return W


def max_rel_imbalance(W, tau):
    return np.max(np.abs(W - tau)) / tau


def balance_power(X, a, sites, m, eta, iters, recompute_sites=False, tol=0.0):
    """Capacity-balancing dual ascent on the power weights (BAMLP-E).

    omega_i <- omega_i + eta (m_i - W_i), followed by mean-zero gauge.
    Optionally recompute sites as workload-weighted centroids (Lloyd step).

    Returns (labels, sites, omega, history) where history[t] is the max
    relative imbalance after iteration t.
    """
    K = len(m)
    tau = m.mean()
    omega = np.zeros(K)
    sites = sites.copy()
    history = []
    labels = power_assign(X, sites, omega)
    for _ in range(iters):
        labels = power_assign(X, sites, omega)
        W = workloads(labels, a, K)
        history.append(max_rel_imbalance(W, tau))
        omega = omega + eta * (m - W)
        omega = omega - omega.mean()
        if recompute_sites:
            for i in range(K):
                mask = labels == i
                if a[mask].sum() > 0:
                    sites[i] = (a[mask, None] * X[mask]).sum(0) / a[mask].sum()
        if history[-1] <= tol:
            break
    labels = power_assign(X, sites, omega)
    return labels, sites, omega, np.array(history)


def lloyd_kmeans(X, a, sites, iters):
    """Weighted Lloyd k-means baseline (no capacity control): omega == 0."""
    sites = sites.copy()
    for _ in range(iters):
        labels = power_assign(X, sites, np.zeros(len(sites)))
        for i in range(len(sites)):
            mask = labels == i
            if a[mask].sum() > 0:
                sites[i] = (a[mask, None] * X[mask]).sum(0) / a[mask].sum()
    labels = power_assign(X, sites, np.zeros(len(sites)))
    return labels, sites


# --------------------------------------------------------------------------
# Power-cell polygons (Sutherland-Hodgman half-plane clipping)
# --------------------------------------------------------------------------

def _clip_halfplane(poly_xy, a_vec, b):
    """Clip a convex polygon (Nx2 array, CCW) by the half-plane a . x <= b.

    Sutherland-Hodgman against a single half-plane. Returns Nx2 array (possibly
    empty).
    """
    if len(poly_xy) == 0:
        return poly_xy
    out = []
    n = len(poly_xy)
    inside = (poly_xy @ a_vec) <= b + 1e-12
    for i in range(n):
        cur = poly_xy[i]
        nxt = poly_xy[(i + 1) % n]
        cur_in = inside[i]
        nxt_in = inside[(i + 1) % n]
        if cur_in:
            out.append(cur)
        if cur_in != nxt_in:
            # intersection of segment with line a.x = b
            d = nxt - cur
            denom = a_vec @ d
            if abs(denom) > 1e-15:
                t = (b - a_vec @ cur) / denom
                out.append(cur + t * d)
    return np.array(out) if out else np.zeros((0, 2))


def power_cell_polygon(region_xy, sites, omega, i):
    """Convex (unclipped-by-barrier) power cell of site i intersected with the
    rectangular/convex region given by region_xy (CCW Nx2). Returns a shapely
    Polygon (possibly empty).
    """
    poly = np.asarray(region_xy, dtype=float)
    K = len(sites)
    for ell in range(K):
        if ell == i:
            continue
        # 2 (s_ell - s_i) . x <= ||s_ell||^2 - ||s_i||^2 + omega_i - omega_ell
        a_vec = 2.0 * (sites[ell] - sites[i])
        b = (
            sites[ell] @ sites[ell]
            - sites[i] @ sites[i]
            + omega[i]
            - omega[ell]
        )
        poly = _clip_halfplane(poly, a_vec, b)
        if len(poly) == 0:
            return Polygon()
    if len(poly) < 3:
        return Polygon()
    return Polygon(poly)


def polsby_popper(geom):
    """Polsby-Popper compactness 4 pi A / P^2 in (0, 1]. 0 for empty geom."""
    if geom.is_empty or geom.length == 0:
        return 0.0
    return 4.0 * np.pi * geom.area / (geom.length ** 2)


def num_components(geom):
    if geom.is_empty:
        return 0
    if isinstance(geom, MultiPolygon):
        return len(geom.geoms)
    return 1


# --------------------------------------------------------------------------
# Graph-geodesic model (BAMLP-G)
# --------------------------------------------------------------------------

def build_grid_graph(xmin, xmax, ymin, ymax, step, barrier=None, bridge_x=None):
    """4-neighbor grid graph with Euclidean edge weights. Edges crossing the
    horizontal barrier band `barrier=(y_lo, y_hi)` are removed unless their
    x lies within `bridge_x=(x_lo, x_hi)`.

    Returns (G, pos) where pos maps node -> (x, y).
    """
    xs = np.arange(xmin, xmax + 1e-9, step)
    ys = np.arange(ymin, ymax + 1e-9, step)
    G = nx.Graph()
    pos = {}
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            G.add_node((ix, iy))
            pos[(ix, iy)] = (float(x), float(y))

    def crosses_barrier(p, q):
        if barrier is None:
            return False
        (x1, y1), (x2, y2) = pos[p], pos[q]
        ylo, yhi = barrier
        # edge crosses band if its y-range straddles the band midline
        ymid = 0.5 * (ylo + yhi)
        straddles = (y1 - ymid) * (y2 - ymid) < 0 or (ylo <= y1 <= yhi) or (ylo <= y2 <= yhi)
        if not straddles:
            return False
        if bridge_x is not None:
            xlo, xhi = bridge_x
            if xlo <= x1 <= xhi and xlo <= x2 <= xhi:
                return False  # bridge keeps the edge
        return True

    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            for dx, dy in ((1, 0), (0, 1)):
                nb = (ix + dx, iy + dy)
                if nb in pos:
                    if not crosses_barrier((ix, iy), nb):
                        (x1, y1), (x2, y2) = pos[(ix, iy)], pos[nb]
                        w = np.hypot(x2 - x1, y2 - y1)
                        G.add_edge((ix, iy), nb, weight=w)
    return G, pos


def project_to_nodes(X, pos):
    """Project household points to nearest graph node (by Euclidean distance)."""
    nodes = list(pos.keys())
    P = np.array([pos[n] for n in nodes])
    proj = []
    for x in X:
        k = np.argmin(np.sum((P - x) ** 2, axis=1))
        proj.append(nodes[k])
    return proj


def graph_distance_matrix(G, sources):
    """Shortest-path distances rho_G(q_i, v) for all sources -> all nodes.

    Returns dict node -> np.array of length K.
    """
    nodes = list(G.nodes())
    idx = {n: j for j, n in enumerate(nodes)}
    D = np.full((len(sources), len(nodes)), np.inf)
    for i, q in enumerate(sources):
        dist = nx.single_source_dijkstra_path_length(G, q, weight="weight")
        for n, d in dist.items():
            D[i, idx[n]] = d
    return nodes, idx, D


def graph_assign(proj_nodes, idx, D, theta):
    """Assign each household (by its projected node) to argmin_i (rho_G - theta_i)."""
    labels = []
    for n in proj_nodes:
        scores = D[:, idx[n]] - theta
        labels.append(int(np.argmin(scores)))
    return np.array(labels)


def balance_graph(proj_nodes, a, idx, D, m, eta, iters):
    """Capacity-balancing on the additively-weighted graph cells (BAMLP-G)."""
    K = len(m)
    tau = m.mean()
    theta = np.zeros(K)
    history = []
    for _ in range(iters):
        labels = graph_assign(proj_nodes, idx, D, theta)
        W = workloads(labels, a, K)
        history.append(max_rel_imbalance(W, tau))
        theta = theta + eta * (m - W)
        theta = theta - theta.mean()
    labels = graph_assign(proj_nodes, idx, D, theta)
    return labels, theta, np.array(history)


# --------------------------------------------------------------------------
# Aspatial greedy least-loaded balancing (atomic-bound experiment)
# --------------------------------------------------------------------------

def greedy_least_loaded(a, K):
    """Assign atoms (in given order) to the currently least-loaded territory.

    Returns the workload vector W. This realizes the constructive upper bound
    max_i |W_i - tau| <= (1 - 1/K) a_max of the atomic-imbalance theorem.
    """
    W = np.zeros(K)
    for w in a:
        i = int(np.argmin(W))
        W[i] += w
    return W
