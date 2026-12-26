"""Moonshot entry: a compact 2-edge-connected peak backbone plus greedy population coverage.

Reads city.json (people + peaks) and writes network.json.
Deterministic: fixed arithmetic order, no random seeds, step-count loops only.
"""
import json, math, sys
import numpy as np
import networkx as nx
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path

DET_TARGET = 1.36
COVER_TARGET = 0.80
MID_COVER_TARGET = 0.86
HIGH_COVER_TARGET = 0.90
MID_DENSITY = 3000.0
HIGH_DENSITY = 10000.0
SPLIT_STEP = 1.5
MAX_EDGE = 3.0
SAMPLE = 0.25


def coverage_target(people):
    """Pick a coverage target from population-weighted median 1 km cell density.

    Sparse cities need less coverage to beat their real railway; very dense
    compact cities (where a real network can cover almost everyone) need more.
    """
    W = np.asarray(people, float)[:, 2]
    total = float(W.sum())
    if total <= 0:
        return COVER_TARGET
    order = np.argsort(W, kind='stable')
    ws = W[order]
    cw = np.cumsum(ws) / total
    med = float(np.interp(0.5, cw, ws))
    if med >= HIGH_DENSITY:
        return HIGH_COVER_TARGET
    if med >= MID_DENSITY:
        return MID_COVER_TARGET
    return COVER_TARGET


def backbone(P, target=DET_TARGET):
    n = len(P)
    L0 = cdist(P, P)
    np.fill_diagonal(L0, 1e9)
    tri = Delaunay(P)
    cand = set()
    for t in tri.simplices:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for u, v in ((a, b), (b, c), (a, c)):
            if u != v:
                cand.add((min(u, v), max(u, v)))
    cand = sorted(cand)

    def is2(es):
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(es)
        if not nx.is_connected(G):
            return False
        return not bool(list(nx.bridges(G)))

    E = set(cand)
    for e in sorted(E, key=lambda e: (-L0[e[0], e[1]], e)):
        if is2(E - {e}):
            E.remove(e)

    def det_from(E_edges):
        L = np.full((n, n), 1e9)
        np.fill_diagonal(L, 0.0)
        for a, b in sorted(E_edges):
            L[a, b] = L[b, a] = L0[a, b]
        sp = shortest_path(L, method='D', directed=False)
        vals = [sp[i, j] / L0[i, j] for i in range(n) for j in range(i + 1, n) if np.isfinite(sp[i, j])]
        return float(np.mean(vals))

    cur = det_from(E)
    while cur > target:
        best = None
        for e in cand:
            if e in E:
                continue
            a, b = e
            L2 = np.full((n, n), 1e9)
            np.fill_diagonal(L2, 0.0)
            for x, y in sorted(E):
                L2[x, y] = L2[y, x] = L0[x, y]
            L2[a, b] = L2[b, a] = L0[a, b]
            sp = shortest_path(L2, method='D', directed=False)
            vals = [sp[i, j] / L0[i, j] for i in range(n) for j in range(i + 1, n) if np.isfinite(sp[i, j])]
            d2 = float(np.mean(vals))
            gain = (cur - d2) / (L0[a, b] + 1e-9)
            if gain > 0 and (best is None or gain > best[0] + 1e-15):
                best = (gain, e, d2)
        if best is None:
            break
        E.add(best[1])
        cur = best[2]

    changed = True
    while changed:
        changed = False
        for e in sorted(E, key=lambda e: (-L0[e[0], e[1]], e)):
            tr = E - {e}
            if not is2(tr):
                continue
            d2 = det_from(tr)
            if d2 <= target + 1e-6:
                E = tr
                cur = d2
                changed = True
    return sorted(E), L0


def split_edges(nodes, links, step=SPLIT_STEP):
    nodes = [list(map(float, p)) for p in nodes]
    out = []
    nid = len(nodes)
    for a, b in links:
        p = np.array(nodes[a]); q = np.array(nodes[b])
        d = float(np.linalg.norm(q - p))
        m = max(1, int(d / step))
        prev = a
        for k in range(1, m):
            pt = p + (q - p) * (k / m)
            nodes.append([float(pt[0]), float(pt[1])])
            out.append((prev, nid))
            prev = nid
            nid += 1
        out.append((prev, b))
    return nodes, out


def grow_coverage(people, bb_nodes, bb_links, target=COVER_TARGET):
    people = np.asarray(people, float)
    P = people[:, :2]
    W = people[:, 2]
    total = W.sum()
    nodes, base_edges = split_edges(bb_nodes, bb_links, SPLIT_STEP)
    base_n = len(nodes)
    C = P.copy()
    ncell = len(C)
    tree = cKDTree(P)
    pairs = tree.query_pairs(MAX_EDGE, output_type='ndarray')
    cand = set()
    for i, j in pairs:
        cand.add((base_n + int(i), base_n + int(j)))
    btree = cKDTree(np.array(nodes))
    dbs, ibs = btree.query(C, k=min(4, base_n))
    for i in range(ncell):
        for k in range(dbs.shape[1]):
            if dbs[i, k] <= MAX_EDGE:
                cand.add((int(ibs[i, k]), base_n + i))
    cand = sorted(cand)
    allnodes = np.vstack([np.array(nodes), C])
    adj = [[] for _ in range(len(allnodes))]
    for ei, (u, v) in enumerate(cand):
        adj[u].append((v, ei))
        adj[v].append((u, ei))
    lens = np.zeros(len(cand))
    sets = [None] * len(cand)

    def get_edge(ei):
        if sets[ei] is None:
            u, v = cand[ei]
            p = allnodes[u]; q = allnodes[v]
            l = float(np.linalg.norm(q - p)); lens[ei] = l
            m = max(2, int(l / SAMPLE) + 1)
            pts = p + (q - p) * np.linspace(0, 1, m)[:, None]
            found = set()
            for pt in pts:
                for ii in tree.query_ball_point(pt, 1.0001):
                    found.add(int(ii))
            sets[ei] = np.array(sorted(found), dtype=np.int32)
        return sets[ei], lens[ei]

    covered = np.zeros(ncell, bool)
    for a, b in base_edges:
        p = allnodes[a]; q = allnodes[b]
        l = float(np.linalg.norm(q - p))
        m = max(2, int(l / SAMPLE) + 1)
        pts = p + (q - p) * np.linspace(0, 1, m)[:, None]
        for pt in pts:
            for ii in tree.query_ball_point(pt, 1.0001):
                covered[int(ii)] = True
    active = np.zeros(len(allnodes), bool)
    active[:base_n] = True
    frontier = set()
    for u in range(base_n):
        for v, ei in adj[u]:
            frontier.add(ei)
    selected = list(base_edges)
    extra = 0.0
    while True:
        cov = W[covered].sum() / total
        if cov >= target or not frontier:
            break
        best = -1.0; best_ei = None
        for ei in sorted(frontier):
            s, l = get_edge(ei)
            if len(s) == 0:
                continue
            new = ~covered[s]
            if not new.any():
                continue
            ben = float(W[s[new]].sum())
            if ben <= 0:
                continue
            score = ben / (l + 1e-12)
            if score > best:
                best = score; best_ei = ei
        if best_ei is None:
            break
        u, v = cand[best_ei]
        s, l = get_edge(best_ei)
        newnode = None
        if not active[u]:
            active[u] = True; newnode = u
        elif not active[v]:
            active[v] = True; newnode = v
        frontier.discard(best_ei)
        covered[s] = True
        selected.append((int(u), int(v)))
        extra += l
        if newnode is not None:
            for w, ei2 in adj[newnode]:
                if ei2 != best_ei:
                    frontier.add(ei2)
    return allnodes, selected, base_n, len(nodes)


def prune_coverage(people, allnodes, links, base_n, target=COVER_TARGET):
    P = np.array(people, float)
    W = P[:, 2]
    total = W.sum()
    tree = cKDTree(P[:, :2])
    links = [(int(a), int(b)) for a, b in links]
    e_sets = []
    counts = np.zeros(len(P), int)
    for a, b in links:
        p = allnodes[a]; q = allnodes[b]
        l = float(np.linalg.norm(q - p))
        m = max(2, int(l / SAMPLE) + 1)
        pts = p + (q - p) * np.linspace(0, 1, m)[:, None]
        found = set()
        for pt in pts:
            for ii in tree.query_ball_point(pt, 1.0001):
                found.add(int(ii))
        s = np.array(sorted(found), dtype=np.int32)
        e_sets.append(s)
        counts[s] += 1
    adjacent = [set() for _ in range(len(allnodes))]
    active = [True] * len(links)
    for ei, (a, b) in enumerate(links):
        adjacent[a].add(ei); adjacent[b].add(ei)
    changed = True
    while changed:
        changed = False
        for u in range(base_n, len(allnodes)):
            if len(adjacent[u]) != 1:
                continue
            ei = next(iter(adjacent[u]))
            if not active[ei]:
                continue
            a, b = links[ei]
            v = b if a == u else a
            s = e_sets[ei]
            uniq = s[counts[s] == 1]
            cur = W[counts > 0].sum() / total
            slack = cur - target
            loss = W[uniq].sum() / total if len(uniq) else 0.0
            if slack >= 0.0005 and loss <= slack - 0.0002:
                active[ei] = False
                counts[s] -= 1
                adjacent[u].discard(ei); adjacent[v].discard(ei)
                changed = True
    return [(a, b) for (a, b), ok in zip(links, active) if ok]


def main(in_path, out_path):
    city = json.load(open(in_path))
    people = np.asarray(city['people'], float)
    peaks = np.asarray(city['peaks'], float)
    target = coverage_target(city['people'])
    E, _ = backbone(peaks, DET_TARGET)
    allnodes, links, base_n, base_nodes = grow_coverage(city['people'], peaks.tolist(), [[int(a), int(b)] for a, b in E], target)
    links = prune_coverage(city['people'], allnodes, links, base_nodes, target)
    net = {'nodes': [[float(p[0]), float(p[1])] for p in allnodes],
           'links': [[int(a), int(b)] for a, b in links],
           'peaks': list(range(len(peaks)))}
    with open(out_path, 'w') as f:
        json.dump(net, f)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
