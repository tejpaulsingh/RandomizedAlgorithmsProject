import functools
import os
import time
import types
import urllib.request
 
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit
 
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR, RESULTS_DIR = os.path.join(HERE, "data"), os.path.join(HERE, "results")
 
 
def from_edges(n, sources, targets, dedup=True):
    sources, targets = np.asarray(sources, np.int64), np.asarray(targets, np.int64)
    if dedup:
        arcs = np.unique(sources * n + targets)
        sources, targets = arcs // n, arcs % n
    dangling = np.setdiff1d(np.arange(n), sources)
    sources, targets = np.concatenate([sources, dangling]), np.concatenate([targets, dangling])
    order = np.lexsort((targets, sources))
    sources, targets = sources[order], targets[order]
    out_start = np.concatenate([[0], np.cumsum(np.bincount(sources, minlength=n))])
    in_start = np.concatenate([[0], np.cumsum(np.bincount(targets, minlength=n))])
    out_degree = np.diff(out_start)
    return types.SimpleNamespace(
        n=n, m=len(targets), out_start=out_start, out_neighbors=targets.astype(np.int32), in_start=in_start,
        in_neighbors=sources[np.lexsort((sources, out_degree[sources], targets))].astype(np.int32),
        out_degree=out_degree, in_degree=np.diff(in_start))
 
 
def ring_graph(n, in_degree, seed, skew=None):
    rng = np.random.default_rng(seed)
    vertices = np.arange(n)
    extra_targets = np.repeat(vertices, in_degree - 1)
    if skew is None:
        extra_sources = (extra_targets + rng.integers(1, n, size=extra_targets.size)) % n
    else:
        extra_sources = (n * rng.random(extra_targets.size) ** skew).astype(np.int64)
        extra_sources = np.where(extra_sources == extra_targets, (extra_targets + 1) % n, extra_sources)
    return from_edges(n, np.concatenate([vertices, extra_sources]),
                      np.concatenate([(vertices + 1) % n, extra_targets]), dedup=False)
 
 
def concentrated_graph(n, out_degree, window, seed):
    sources = np.repeat(np.arange(n), out_degree)
    return from_edges(n, sources, (sources + np.random.default_rng(seed).integers(1, window + 1, size=sources.size)) % n)
 
 
def popular_graph(n, mean_degree, skew, seed, two_way=False):
    rng = np.random.default_rng(seed)
    sources = np.repeat(np.arange(n), 1 + rng.poisson((mean_degree / 2 if two_way else mean_degree) - 1, size=n))
    targets = (n * rng.random(sources.size) ** skew).astype(np.int64)
    if two_way:
        extra = n * mean_degree // 2
        sources = np.concatenate([sources, (n * rng.random(extra) ** skew).astype(np.int64)])
        targets = np.concatenate([targets, rng.integers(0, n, size=extra)])
    keep = sources != targets
    return from_edges(n, sources[keep], targets[keep])
 
 
def read_pairs(path):
    pairs = []
    with open(path) as file:
        for line in file:
            try:
                source, target = line.replace(",", " ").split()[:2]
                pairs.append((int(float(source)), int(float(target))))
            except ValueError:
                pass
    return np.array(pairs, dtype=np.int64)
 
 
RAW = "https://raw.githubusercontent.com/"
REAL_GRAPHS = {
    "web-Stanford": (RAW + "wangsibovictor/fora/b1526fd66512afe16652d3256e60bef04f981715/"
                     "data/webstanford/graph.txt", 281903, 2312497),
    "wiki-Vote": (RAW + "networkit/networkit/81664f058c5fab70683cd76e61202e76db0acf91/"
                  "input/wiki-Vote.txt", 7115, 103689),
    "email-Eu-core": (RAW + "rapidsai/cugraph/d6ef7af03e4e4d29d2fb257fa756c54455bfcd8e/"
                      "datasets/email-Eu-core.csv", 1005, 25571),
}
 
 
def real_graph_file(name):
    return os.path.join(DATA_DIR, name + os.path.splitext(REAL_GRAPHS[name][0])[1])
 
 
def download():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, (url, snap_nodes, snap_arcs) in REAL_GRAPHS.items():
        if not os.path.exists(real_graph_file(name)):
            urllib.request.urlretrieve(url, real_graph_file(name))
        pairs = read_pairs(real_graph_file(name))
        nodes, arcs = len(np.unique(pairs)), len(pairs)
 
 
def load_real(name):
    ids, compact_ids = np.unique(read_pairs(real_graph_file(name)).ravel(), return_inverse=True)
    arcs = compact_ids.reshape(-1, 2)
    arcs = arcs[arcs[:, 0] != arcs[:, 1]]
    return from_edges(len(ids), arcs[:, 0], arcs[:, 1])
 
 
GRAPHS = {
    "ring": lambda: ring_graph(100_000, 3, seed=12),
    "concentrated": lambda: concentrated_graph(100_000, 8, 1000, seed=13),
    "popular": lambda: popular_graph(100_000, 6, 3, seed=11),
    "popular_sources": lambda: ring_graph(100_000, 3, seed=14, skew=3),
    "popular_sources_targets": lambda: popular_graph(100_000, 6, 3, seed=15, two_way=True),
    **{name: functools.partial(load_real, name) for name in REAL_GRAPHS},
}
GRAPH_LABEL = {"ring": "Ring", "concentrated": "Concentrated Ring", "popular": "Popular Nodes",
               "popular_sources": "Popular Sources", "popular_sources_targets": "Popular Sources and Targets",
               "web-Stanford": "web-Stanford", "wiki-Vote": "wiki-Vote", "email-Eu-core": "email-Eu-core"}
 
 
def exact_pagerank(g, alpha, tolerance=1e-15, max_iterations=2000):
    in_arcs = sp.csr_matrix((np.ones(g.m), g.in_neighbors, g.in_start), shape=(g.n, g.n))
    pi = np.full(g.n, 1.0 / g.n)
    for _ in range(max_iterations):
        pi, previous = alpha / g.n + (1 - alpha) * (in_arcs @ (pi / g.out_degree)), pi
        if np.abs(pi - previous).sum() < tolerance:
            break
    return pi
 
 
@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)
 
 
@njit(cache=True)
def random_walks(out_start, out_neighbors, alpha, count, max_draws, forced_steps):
    n = out_start.shape[0] - 1
    ends, steps = np.empty(count, np.int32), np.empty(count, np.int32)
    for w in range(count):
        v = min(int(np.random.random() * n), n - 1)
        length, draws, forced = 0, 1, 0
        while draws < max_draws:
            u = np.random.random()
            draws += 1
            if u < alpha:
                break
            degree = out_start[v + 1] - out_start[v]
            v = out_neighbors[out_start[v] + min(int((u - alpha) / (1.0 - alpha) * degree), degree - 1)]
            length += 1
        while forced < forced_steps and draws < max_draws:
            degree = out_start[v + 1] - out_start[v]
            v = out_neighbors[out_start[v] + min(int(np.random.random() * degree), degree - 1)]
            draws += 1
            forced += 1
        ends[w], steps[w] = v, length + forced
    return ends, steps


@njit(cache=True)
def backward_push(out_start, in_start, in_neighbors, alpha, target, r_max):
    n = in_start.shape[0] - 1
    residue, in_queue, queue = np.zeros(n), np.zeros(n, np.bool_), np.empty(n, np.int64)
    residue[target], in_queue[target], queue[0] = 1.0, True, target
    head, queue_size, reserves, queries = 0, 1, 0.0, 0
    while queue_size > 0:
        v = queue[head]
        head, queue_size, in_queue[v] = (head + 1) % n, queue_size - 1, False
        mass, residue[v] = residue[v], 0.0
        reserves += alpha * mass
        queries += 1 + 2 * (in_start[v + 1] - in_start[v])
        share = (1.0 - alpha) * mass
        for u in in_neighbors[in_start[v]:in_start[v + 1]]:
            residue[u] += share / (out_start[u + 1] - out_start[u])
            if residue[u] >= r_max and not in_queue[u]:
                in_queue[u] = True
                queue[(head + queue_size) % n] = u
                queue_size += 1
    return reserves, queries, residue
 
 
@njit(cache=True)
def rounding_push(out_start, in_start, in_neighbors, alpha, target, pi_estimate, heavy_threshold, levels, r_max):
    n = in_start.shape[0] - 1
    residue, next_residue = np.zeros(n), np.zeros(n)
    level, next_level = np.empty(n, np.int64), np.empty(n, np.int64)
    residue[target], level[0], level_size = 1.0, target, 1
    reserves, heavy, queries = 0.0, 0.0, 0
    for _ in range(levels):
        next_size = 0
        for v in level[:level_size]:
            mass, residue[v] = residue[v], 0.0
            if pi_estimate[v] >= heavy_threshold:
                heavy += pi_estimate[v] * mass
                continue
            if mass < r_max:
                if np.random.random() >= mass / r_max:
                    continue
                mass = r_max
            reserves += alpha * mass
            queries += 1 + 2 * (in_start[v + 1] - in_start[v])
            share = (1.0 - alpha) * mass
            for u in in_neighbors[in_start[v]:in_start[v + 1]]:
                if next_residue[u] == 0.0:
                    next_level[next_size] = u
                    next_size += 1
                next_residue[u] += share / (out_start[u + 1] - out_start[u])
        residue, next_residue, level, next_level, level_size = next_residue, residue, next_level, level, next_size
        if level_size == 0:
            break
    return reserves / n + heavy, queries
 
 
def rounding_push_parameters(n, m, alpha, max_in, max_out):
    rho = (1 - alpha) * max_in
    if rho > 1:
        i_star = np.log(n / min(max_in, max_out, np.sqrt(m))) / np.log((1 - alpha) * max_in ** 2)
    else:
        i_star = np.log(n) / np.log(1 / (1 - alpha))
    forced_steps = int(np.floor(i_star))
    heavy_threshold = alpha / n * (forced_steps + 1) * max(rho ** i_star, 1.0)
    walks = int(np.ceil((1 - alpha ) ** forced_steps * np.log(40 * n) / heavy_threshold))
    levels = int(np.ceil(np.log(alpha / (400 * n)) / np.log(1 - alpha))) + 1
    return forced_steps, heavy_threshold, walks, levels

@njit(cache=True)
def _expand(node, amount, out_start, in_start, in_neighbors, alpha, inside, x, residue, frontier_coefficient,
            on_frontier, frontier, frontier_size, queue, queued, tolerance):
    n = in_start.shape[0] - 1
    inside[node] = True
    residue[node] += amount
    queue[0], queued[node] = node, True
    head, queue_size, added = 0, 1, 0.0
    while queue_size > 0:
        z = queue[head]
        head, queue_size, queued[z] = (head + 1) % n, queue_size - 1, False
        mass, residue[z] =  residue[z], 0.0
        x[z] += mass
        added += mass
        for u in in_neighbors[in_start[z]:in_start[z + 1]]:
            share = (1.0 - alpha) * mass / (out_start[u + 1] - out_start[u])
            if inside[u]:
                residue[u] += share
                if residue[u] > tolerance and not queued[u]:
                    queued[u] = True
                    queue[(head + queue_size) % n] = u
                    queue_size += 1
            else:
                frontier_coefficient[u] += share
                if not on_frontier[u]:
                    on_frontier[u] = True
                    frontier[frontier_size] = u
                    frontier_size += 1
    return frontier_size, added

@njit(cache=True)
def weighted_estimator(out_start, in_start, in_neighbors, alpha, target, blacklisted, expansions, query_cap,
                       tolerance=1e-10):
    n = in_start.shape[0] - 1
    inside, on_frontier, queued = np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    x, residue, frontier_coefficient, weighted = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    frontier, expanded, queue = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64)
    snapshots = expansions.shape[0]
    start, constants, queries_at = np.zeros(snapshots + 1, np.int64), np.zeros(snapshots), np.zeros(snapshots, np.int64)
    ids, coefficients= np.empty(1024, np.int64), np.empty(1024)
    queries = 1 + 2 * (in_start[target + 1] - in_start[target])
    frontier_size, x_sum = _expand(target, 1.0, out_start, in_start, in_neighbors, alpha, inside, x, residue,
                                   frontier_coefficient, on_frontier, frontier, 0, queue, queued, tolerance)
    constant, inner_coefficient = alpha / n * x_sum, 0.0
    for j in range(frontier_size):
        u = frontier[j]
        weighted[u] = frontier_coefficient[u]
        if not blacklisted[u]:
            inner_coefficient = max(inner_coefficient, weighted[u])
    expanded_size, taken, k, chosen, exhausted = 0, 0, 0, -1, False
    while taken < snapshots:
        if exhausted or k == expansions[taken]:
            if ids.shape[0] < start[taken] + frontier_size + expanded_size:
                grow = 2 * ids.shape[0] + frontier_size + expanded_size
                ids = np.concatenate((ids, np.empty(grow, np.int64)))
                coefficients = np.concatenate((coefficients, np.empty(grow)))
            position = start[taken]
            for j in range(frontier_size):
                u = frontier[j]
                if not inside[u]:
                    ids[position], coefficients[position] = u, weighted[u]
                    position += 1
            for j in range(expanded_size):
                ids[position], coefficients[position] = expanded[j], inner_coefficient
                position += 1
            start[taken + 1], constants[taken] = position, constant
            queries_at[taken] = queries + (1 + 2 * (in_start[chosen + 1] - in_start[chosen]) if chosen >= 0 else 0)
            taken += 1
            continue
        if chosen >= 0:
            queries += 1 + 2 * (in_start[chosen + 1] - in_start[chosen])
            frontier_size, added = _expand(chosen, frontier_coefficient[chosen], out_start, in_start, in_neighbors, alpha,
                                           inside, x, residue, frontier_coefficient, on_frontier, frontier,
                                           frontier_size, queue, queued, tolerance)
            x_sum += added
            expanded[expanded_size] = chosen
            expanded_size, chosen = expanded_size + 1, -1
            if queries > query_cap:
                break
        best, beta = -1, 2.0
        for j in range(frontier_size):
            u= frontier[j]
            if inside[u] or blacklisted[u] or frontier_coefficient[u] <= 0.0:
                continue
            gap = max(inner_coefficient - weighted[u], 0.0)
            if gap / (gap + frontier_coefficient[u]) < beta:
                best, beta = u, gap / (gap + frontier_coefficient[u])
        if best < 0:
            exhausted = True
            continue
        inner_coefficient *= 1.0 - beta
        constant = (1.0 - beta) * constant + beta * alpha / n * x_sum
        for j in range(frontier_size):
            u = frontier[j]
            if not inside[u]:
                weighted[u] = (1.0 - beta) * weighted[u] + beta * frontier_coefficient[u]
        chosen, k = best, k + 1
    if chosen >= 0:
        expanded[expanded_size], expanded_size = chosen, expanded_size + 1
    queries_at[taken:] = queries
    return (start,ids[:start[taken]].copy(), coefficients[:start[taken]].copy(), constants, queries_at, taken,
            frontier[:frontier_size].copy(), expanded[:expanded_size].copy())


def reusable(build,  blacklisted):
    frontier, chosen, was_blacklisted = build[6], build[7], build[8]
    return blacklisted[frontier[was_blacklisted]].all() and not blacklisted[chosen].any()

ALPHA = 0.2
REPS = 20
WEIGHTED_ESTIMATORS_REPS = 10
EXPANSIONS = np.array([0, 1, 4, 16, 64, 256, 1024, 4096])
WALK_COUNTS = 2 ** np.arange(4, 23)
PUSH_RMAX = 2.0 ** -np.arange(2, 21, 2)
BIPPR_RMAX = 2.0 ** -np.arange(1, 16, 2)
WALK_FACTORS = np.array([1, 4, 16, 64, 256, 1024])
ROUNDING_WALK_SCALES = np.array([1 / 16, 1 / 8, 1 / 4, 1, 4, 16])
ROUNDING_RMAX_SCALES = np.array([1 / 64, 1 / 16, 1 / 4, 1, 4, 16, 64])
BLACKLIST_HITS = 8
MAX_DRAWS = 128
PUSH_QUERY_CAP = 5e7
 
 
def pick_targets(pi, rng, k=10):
    top = np.argsort(pi)[::-1][:max(k, len(pi) // 100)]
    return np.concatenate([rng.choice(len(pi), k, replace=False), rng.choice(top, k, replace=False)])
 
 
def queries_after(steps, counts):
    return np.cumsum(1 + 2 * steps, dtype=np.int64)[counts - 1]
 
 
def summarize(name, rows):
    runs = pd.DataFrame(rows)
    runs["error"] = (runs.estimate / runs.true - 1).abs()
    summary = runs.groupby(["method", "setting"]).agg(
        targets=("target", "nunique"), mean_queries=("queries", "mean"),
        p90_error=("error", lambda error: np.quantile(error, 0.9)),
        within_10pct=("error", lambda error: (error <= 0.1).mean()),
        within_50pct=("error", lambda error: (error <= 0.5).mean())).reset_index()
    summary.insert(0, "graph", name)
    return summary[summary.targets == runs.target.nunique()].drop(columns="targets")
 
 
def run(name):
    start_time, g = time.time(), GRAPHS[name]()
    n, push_arrays = g.n, (g.out_start, g.in_start, g.in_neighbors)
    pi = exact_pagerank(g, ALPHA)
    targets = pick_targets(pi,  np.random.default_rng(0))
    rows = []
 
 
    def add(method, setting, target, estimate, queries):
        rows.append(dict(method=method, setting=setting, target=target, estimate=estimate, true=pi[target], queries=queries))
 
    def walks(count, forced_steps=0):
        return random_walks(g.out_start, g.out_neighbors, ALPHA, count, MAX_DRAWS + forced_steps, forced_steps)
 
    print(f"n = {n}, m = {g.m}")
    for target in targets:
        for r_max in PUSH_RMAX:
            reserves, queries, _ = backward_push(*push_arrays, ALPHA, target, r_max)
            add("BackwardPush", f"r_max=2^{int(np.log2(r_max))}", target, reserves / n, queries)
            if queries > PUSH_QUERY_CAP:
                break
    print("backward push done")
    runs = []
    for rep in range(REPS):
        seed_numba(rep)
        ends, steps = walks(WALK_COUNTS[-1])
        run_walks = dict(ends=ends, queries=queries_after(steps, WALK_COUNTS))
        if rep < WEIGHTED_ESTIMATORS_REPS:
            pilot, pilot_steps = walks(WALK_COUNTS[-1])
            run_walks.update(pilot=pilot, pilot_queries=queries_after(pilot_steps, WALK_COUNTS))
        runs.append(run_walks)
        for target in targets:
            hits = np.cumsum(ends == target)[WALK_COUNTS - 1]
            for K, i in zip(WALK_FACTORS, np.searchsorted(WALK_COUNTS, WALK_FACTORS / pi[target])):
                if i < len(WALK_COUNTS):
                    add("MonteCarlo", f"K={K}", target, hits[i] / WALK_COUNTS[i], run_walks["queries"][i])
    print("walks and Monte Carlo done")
    for target in targets:
        for r_max in BIPPR_RMAX:
            reserves, push_queries, residue = backward_push(*push_arrays, ALPHA, target, r_max)
            if push_queries > PUSH_QUERY_CAP:
                break
            grid = np.searchsorted(WALK_COUNTS, WALK_FACTORS * r_max / pi[target])
            if grid[0] >= len(WALK_COUNTS):
                continue
            last = grid[grid < len(WALK_COUNTS)].max()
            tag = f"r_max=2^{int(np.log2(r_max))}"
            for run_walks in runs:
                end_sums = np.cumsum(residue[run_walks["ends"][:WALK_COUNTS[last]]])
                for K, i in zip(WALK_FACTORS, grid):
                    if i < len(WALK_COUNTS):
                        add("BidirectionalPPR", f"{tag},K={K}", target,
                            reserves / n + end_sums[WALK_COUNTS[i] - 1] / WALK_COUNTS[i], push_queries + run_walks["queries"][i])
    print("Bidirectional-PPR done")

    builds = {target: [] for target in targets}
    for run_walks in runs[:WEIGHTED_ESTIMATORS_REPS]:
        for i, count in enumerate(WALK_COUNTS):
            sample_hits, pilot_hits = np.bincount(run_walks["ends"][:count], minlength=n), np.bincount(run_walks["pilot"][:count], minlength=n)
            blacklisted = pilot_hits >= BLACKLIST_HITS
            for target in targets:
                build = next((b for b in builds[target] if reusable(b, blacklisted)), None)
                if build is None:
                    build = weighted_estimator(*push_arrays, ALPHA, target, blacklisted, EXPANSIONS, PUSH_QUERY_CAP)
                    build = build + (blacklisted[build[6]],)
                    builds[target] = [build] + builds[target][:3]
                start, ids, coefficients, constants, expansion_queries, reached = build[:6]
                for j, k in enumerate(EXPANSIONS):
                    hits = np.where(blacklisted[ids[start[j]:start[j + 1]]], pilot_hits[ids[start[j]:start[j + 1]]],
                                    sample_hits[ids[start[j]:start[j + 1]]])
                    add("WeightedEstimators", f"k={k},walks=2^{int(np.log2(count))}", target,
                        constants[j] + (coefficients[start[j]:start[j + 1]] * hits).sum() / count if j < reached else 0.0,
                        expansion_queries[j] + run_walks["queries"][i] + run_walks["pilot_queries"][i])
    del runs
    print("Weighted Estimators done")
 
    forced_steps, heavy_threshold, formula_walks, levels = rounding_push_parameters(
        n, g.m, ALPHA, int(g.in_degree.max()), int(g.out_degree.max()))
    counts = np.unique(np.ceil(ROUNDING_WALK_SCALES * formula_walks).astype(np.int64))
    counts = counts[counts <= WALK_COUNTS[-1]]
    for rep in range(REPS):
        seed_numba(rep)
        ends, steps = walks(counts[-1], forced_steps=forced_steps)
        for count, walk_queries in zip(counts, queries_after(steps, counts)):
            pi_estimate = np.bincount(ends[:count], minlength=n) * ((1 - ALPHA) ** forced_steps / count)
            for target in targets:
                for rmax_scale in ROUNDING_RMAX_SCALES:
                    estimate, push_queries = rounding_push(*push_arrays, ALPHA, target, pi_estimate, heavy_threshold, levels,
                                                           pi[target] / (rmax_scale * levels * heavy_threshold))
                    add("RoundingPush", f"sN={count / formula_walks:.3g},sR={rmax_scale:g}", target, estimate,
                        push_queries + walk_queries)
    print(f"RoundingPush done, {len(rows)} runs")
    return summarize(name, rows), dict(
        graph=GRAPH_LABEL[name], n=n, arcs=g.m, max_in=int(g.in_degree.max()), max_out=int(g.out_degree.max()),
        rounding_forced_steps=forced_steps, rounding_heavy_threshold=heavy_threshold, rounding_walks=formula_walks,
        rounding_levels=levels)


METHODS = {"MonteCarlo": ("Monte Carlo", "#999999", "o"),
           "BackwardPush": ("Backward Push (deterministic)", "#000000", "s"),
           "BidirectionalPPR": ("Bidirectional-PPR", "#0072B2", "^"),
           "WeightedEstimators": ("Weighted Estimators", "#56B4E9", "v"),
           "RoundingPush": ("RoundingPush", "#CC79A7", "X")}
ERROR_FLOOR = 1e-3
 
 
def results_file(name):
    return os.path.join(RESULTS_DIR, name)
 
 
def best_vals(summary):
    rows = summary.sort_values("mean_queries")
    return rows[rows.p90_error < rows.p90_error.cummin().shift(fill_value=np.inf)]
 
 
def get_graph(summary, graphs, plt, columns=3):
    rows = int(np.ceil(len(graphs) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5.5, 1.8 * rows + 0.6), sharey=True, squeeze=False,
                             layout="constrained")
    axes, ymax = axes.ravel(), 3.0
    for ax, graph in zip(axes, graphs):
        for method, (label, color, marker) in METHODS.items():
            front = best_vals(summary[(summary.graph == graph) & (summary.method == method)])
            if len(front):
                ax.plot(front.mean_queries, np.maximum(front.p90_error, ERROR_FLOOR), color=color, marker=marker,
                        ms=3.5, lw=1.2, label=label)
                ymax = max(ymax, 1.3 * front.p90_error.max())
        ax.axhline(0.1, color="#000000", lw=0.6, ls=":", zorder=1)
        ax.set(xscale="log", yscale="log", title=GRAPH_LABEL[graph])
        ax.margins(x=0.08)
    axes[0].set_ylim(ERROR_FLOOR * 0.7, ymax)
    for ax in axes[len(graphs):]:
        ax.axis("off")
    handles = {label: handle for ax in axes[:len(graphs)] for handle, label in zip(*ax.get_legend_handles_labels())}
    labels = [label for label, _, _ in METHODS.values() if label in handles]
    if len(graphs) < len(axes):
        axes[-1].legend([handles[label] for label in labels], labels, loc="center", handlelength=1.5)
    else:
        fig.legend([handles[label] for label in labels], labels, loc="outside upper center", ncol=3)
    fig.supxlabel("Mean queries per estimate", fontsize=9)
    fig.supylabel("90th-percentile relative error", fontsize=9)
    return fig
 
 
def analyze():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    summary = pd.read_csv(results_file("summary.csv"), float_precision="round_trip")
    graphs = [graph for graph in GRAPHS if graph in set(summary.graph)]
    pd.concat({c: summary[summary[column] >= 0.9].groupby(["method", "graph"]).mean_queries.min().unstack()
               .reindex(index=list(METHODS), columns=graphs)
               for c, column in ((0.1, "within_10pct"), (0.5, "within_50pct"))}, names=["c", "method"]).round().astype(
        "Int64").rename(index={method: label for method, (label, _, _) in METHODS.items()}, columns=GRAPH_LABEL).to_csv(
        results_file("cheapest.csv"))
    for real, file_name in ((False, "fig.png"), (True, "fig_real.png")):
        if shown := [graph for graph in graphs if (graph in REAL_GRAPHS) == real]:
            fig = get_graph(summary, shown, plt)
            fig.savefig(results_file(file_name))
            plt.close(fig)
    print("wrote the table and figures to", RESULTS_DIR)
 
 
if __name__ == "__main__":
    download()
    if os.path.exists(results_file("summary.csv")):
        print("results/summary.csv exists")
    else:
        summaries, graph_rows = zip(*map(run, GRAPHS))
        os.makedirs(RESULTS_DIR, exist_ok=True)
        pd.DataFrame(graph_rows).to_csv(results_file("graphs.csv"), index=False)
        pd.concat(summaries).to_csv(results_file("summary.csv"), index=False)
    analyze()
