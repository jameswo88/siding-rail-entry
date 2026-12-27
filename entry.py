"""Siding. Short, fault-tolerant tracks grown from inhabited grid cells.

Run with python entry.py city.json network.json. No city names, reference
lines, cached answers or training files are used by this program.
"""

import os

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
import math
import sys
from itertools import pairwise

import numpy as np
from numba import njit
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


@njit
def _exposed(degree, adj, km, budget):
    """Measure the kilometres that could disconnect a peak after a single break."""
    n = len(degree)
    exposed = 0.0
    for i in range(n):
        if degree[i] < 1:
            return 1.0e10
    parent = np.full(n, -1, dtype=np.int64)
    pos = np.zeros(n, dtype=np.int64)
    stamp = np.zeros(n, dtype=np.int64)
    low = np.zeros(n, dtype=np.int64)
    now = 1
    v = 0
    stamp[0] = low[0] = 1
    while v != -1:
        if pos[v] == degree[v]:
            w = parent[v]
            if w != -1:
                if low[v] > stamp[w]:
                    exposed += km[v, w]
                    if exposed > budget:
                        return 1.0e10
                low[w] = min(low[w], low[v])
            v = w
        else:
            w = adj[v, pos[v]]
            pos[v] += 1
            if w == parent[v]:
                continue
            if stamp[w] == 0:
                now += 1
                low[w] = stamp[w] = now
                parent[w] = v
                v = w
            else:
                low[v] = min(low[v], stamp[w])
    return exposed if now == n else 1.0e10


@njit
def _merit(edges, ends, lengths, flat, bounds, pop, weights, scale, target, price, state):
    deg, adj, matrix, served, distances, margin = state
    deg[:] = 0
    length = 0.0
    for a in edges:
        v, w = ends[a]
        adj[v, deg[v]] = w
        adj[w, deg[w]] = v
        deg[v] += 1
        deg[w] += 1
        length += lengths[a]
    exposure = _exposed(deg, adj, distances, length * margin)
    if exposure > 1.0e8:
        return 1.0e10
    n = len(deg)
    matrix[:] = 1.0e9
    for i in range(n):
        matrix[i, i] = 0.0
    served[:] = False
    coverage = 0.0
    for a in edges:
        i, j = ends[a]
        matrix[i, j] = matrix[j, i] = lengths[a]
        for h in range(bounds[a], bounds[a + 1]):
            z = flat[h]
            if not served[z]:
                coverage += pop[z]
                served[z] = True
    for k in range(n):
        for i in range(n):
            via = matrix[i, k]
            if i == k or via > 1.0e8:
                continue
            for j in range(n):
                matrix[i, j] = min(matrix[i, j], via + matrix[k, j])
    detour = 0.0
    for i in range(n):
        for j in range(i):
            detour += weights[i, j] * matrix[i, j]
    # Price travel time and walk-in service alongside physical length.
    cost = 0.18 * detour + 2.9 * max(detour - target, 0.0) + 0.56 * max(detour - target + 0.018, 0.0)
    return length + scale * (cost - price * coverage) + 0.035 * exposure


@njit
def _explore(
    seed,
    steps,
    init,
    near,
    edge_id,
    ends,
    lengths,
    flat,
    bounds,
    pop,
    weights,
    scale,
    target,
    price,
    distances,
    margin,
):
    np.random.seed(seed)
    n = len(near)
    state = (
        np.zeros(n, np.int64),
        np.empty((n, n), np.int64),
        np.empty((n, n)),
        np.empty(len(pop), np.bool_),
        distances,
        margin,
    )
    selected = np.zeros(len(ends), np.bool_)
    selected[init] = True
    best = cur = _merit(init, ends, lengths, flat, bounds, pop, weights, scale, target, price, state)
    opt = init.copy()
    kept = init.copy()
    heat = scale / n
    for s in range(steps):
        q = s / steps
        k = len(kept)
        # Try one-hop relocation, endpoint-preserving two-opt and chord changes.
        i = np.random.randint(k)
        first = kept[i]
        u, v = ends[first]
        if np.random.randint(2) == 1:
            u, v = v, u
        move = np.random.random()
        remove1, remove2, put1, put2 = -1, -1, -1, -1
        if move < 0.19:
            remove1 = first
        elif move < 0.34:
            j = np.random.randint(n)
            h = int(np.random.random() ** 1.7 * near.shape[1])
            put1 = edge_id[j, near[j, h]]
        elif move < 0.69:
            # Relocate one end near the far end or near its old position.
            h = int(np.random.random() ** 1.5 * near.shape[1])
            w = near[v if move < 0.55 else u, h]
            if w == u:
                continue
            remove1 = first
            put1 = edge_id[u, w]
        else:
            second = kept[np.random.randint(k)]
            w, z = ends[second]
            if u == w or u == z or v == w or v == z:
                continue
            remove1, remove2 = first, second
            put1, put2 = edge_id[u, w], edge_id[v, z]
        if (put1 >= 0 and selected[put1]) or (put2 >= 0 and selected[put2]):
            continue
        temp = heat * (0.25 * (1.0 - q) ** 3 + 0.018 * (1.0 - q) + 0.0002)
        if remove1 >= 0:
            selected[remove1] = False
        if remove2 >= 0:
            selected[remove2] = False
        if put1 >= 0:
            selected[put1] = True
        if put2 >= 0:
            selected[put2] = True
        trial = np.nonzero(selected)[0]
        val = _merit(trial, ends, lengths, flat, bounds, pop, weights, scale, target, price, state)
        if val <= cur or (val < 1.0e9 and np.random.random() < math.exp((cur - val) / temp)):
            kept = trial
            cur = val
            if val < best:
                opt = kept.copy()
                best = val
        else:
            if remove1 >= 0:
                selected[remove1] = True
            if remove2 >= 0:
                selected[remove2] = True
            if put1 >= 0:
                selected[put1] = False
            if put2 >= 0:
                selected[put2] = False
    return best, opt


def _cycle(p, dist, idmap):
    # Cheapest insertion gives a connected starting ring with no bridge.
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    ring = [int(i), int(j)]
    rem = [i for i in range(len(p)) if i not in ring]
    while rem:
        after = ring[1:] + ring[:1]
        cost = dist[np.ix_(ring, rem)] + dist[np.ix_(after, rem)] - dist[ring, after, None]
        r, k = np.unravel_index(np.argmin(cost), cost.shape)
        ring.insert(r + 1, rem.pop(k))
    return np.sort(idmap[ring, ring[1:] + ring[:1]])


def _backbone(p, xy, pop, runs=2, steps=35000, target=1.35, price=0.65, margin=0.0):
    n = len(p)
    dist = cdist(p, p)
    scale = float(minimum_spanning_tree(dist).sum())
    i, j = np.triu_indices(n, 1)
    ends = np.ascontiguousarray(np.column_stack((i, j)), dtype=np.int64)
    lengths = dist[i, j]
    ids = np.full((n, n), -1, dtype=np.int64)
    ids[i, j] = ids[j, i] = np.arange(len(i))
    nbr = np.ascontiguousarray(np.argsort(dist, axis=1, kind="stable")[:, 1:11], dtype=np.int64)
    # Most peaks count, with a little extra weight on central, well-inhabited pairs.
    homes = cKDTree(xy)
    local = np.array([pop[q].sum() for q in homes.query_ball_point(p, 2.6)])
    wt = 0.58 + 0.42 * np.sqrt(local / (local.mean() + 1.0e-8))
    weights = wt[:, None] * wt[None, :]
    weights /= weights[i, j].sum()
    weights /= np.maximum(dist, 0.001)
    bounds = [0]
    flat = []
    mids = (p[i] + p[j]) * 0.5
    candidates = homes.query_ball_point(mids, 0.5 * lengths + 1.01)
    for k, (a, b) in enumerate(ends):
        near = np.asarray(candidates[k], dtype=np.int64)
        u = p[b] - p[a]
        q = xy[near] - p[a]
        h = np.clip(q @ u / (u @ u), 0, 1)
        good = ((q - h[:, None] * u) ** 2).sum(axis=1) <= 0.99925**2
        flat.append(near[good])
        bounds.append(bounds[-1] + len(flat[-1]))
    flat = np.concatenate(flat)
    bounds = np.asarray(bounds, dtype=np.int64)
    initial = _cycle(p, dist, ids)
    best = math.inf
    for r in range(runs):
        cost, idx = _explore(
            85007 + 7927 * r,
            steps,
            initial,
            nbr,
            ids,
            ends,
            lengths,
            flat,
            bounds,
            pop,
            weights,
            scale,
            target,
            price,
            dist,
            margin,
        )
        if cost < best:
            best, chosen = cost, idx
    return ends[chosen]


# Stop locations come from the intersections of passengers' walking circles.
# A small buffer keeps a walk shorter than 1 km between track samples.
WALK = 0.998


def _terminals(xy, pop):
    keep = np.flatnonzero(pop > 0.000012)
    if not len(keep):
        keep = np.arange(len(xy))
    a = xy[keep]
    tree = cKDTree(a)
    pairs = tree.query_pairs(2 * WALK, output_type="ndarray")
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    i, j = pairs.T
    d = a[j] - a[i]
    mid = (a[i] + a[j]) * 0.5
    length2 = (d * d).sum(axis=1)
    rise = np.sqrt(np.maximum(WALK**2 / np.maximum(length2, 1.0e-12) - 0.25, 0))
    delta = np.column_stack((-d[:, 1], d[:, 0])) * rise[:, None]
    h = np.vstack((mid + delta, mid - delta, a))
    return np.ascontiguousarray(h[np.max(np.abs(h), axis=1) <= 30.48])


@njit
def _nearest(q, seg, gap, foot, parent, i):
    x0, y0, x1, y1 = seg[i]
    dx, dy = x1 - x0, y1 - y0
    dd = max(dx * dx + dy * dy, 1.0e-15)
    for j in range(len(q)):
        x, y = q[j]
        frac = min(1.0, max(0.0, ((x - x0) * dx + (y - y0) * dy) / dd))
        px, py = x0 + frac * dx, y0 + frac * dy
        length2 = (x - px) ** 2 + (y - py) ** 2
        if length2 < gap[j]:
            gap[j] = length2
            foot[j, 0], foot[j, 1] = px, py
            parent[j] = i


@njit
def _spurs(xy, pop, sol, tipcounts, tips, tgt, back, stops, ind, cap, fixed_cost):
    # Compare actual additional passengers, considering the entire new
    # segment rather than just people at its end. Reuse projections.
    n0 = len(back)
    seg = np.empty((n0 + cap, 4))
    seg[:n0] = back
    parents = np.full(n0 + cap, -1, np.int64)
    gap = np.full(len(stops), 1.0e8)
    foot = np.zeros_like(stops)
    owner = np.zeros(len(stops), np.int64)
    for i in range(n0):
        _nearest(stops, seg, gap, foot, owner, i)
    rates = np.full(len(stops), 1.0e12)
    reached = 0.0
    for j in range(len(pop)):
        if sol[j]:
            reached += pop[j]
    t = n0
    while reached < tgt and t < n0 + cap:
        high = 0.0
        add = -1
        for j in range(len(stops)):
            # On an unchanged projection, extra coverage can only decrease.
            if owner[j] != t - 1 and rates[j] <= high:
                continue
            rates[j] = 0.0
            d2 = gap[j]
            if d2 < 0.14**2 or d2 > 4.95**2:
                continue
            # New termini must bring service to somebody close to the stop.
            if not any_unserved(sol, tipcounts, tips, j):
                continue
            px, py = foot[j]
            dx = stops[j, 0] - px
            dy = stops[j, 1] - py
            gain = 0.0
            for u in range(ind[0][j], ind[0][j + 1]):
                v = ind[1][u]
                if sol[v]:
                    continue
                a = xy[v, 0] - px
                b = xy[v, 1] - py
                f = min(1.0, max(0.0, (a * dx + b * dy) / d2))
                if (a - f * dx) ** 2 + (b - f * dy) ** 2 <= 0.9990**2:
                    gain += pop[v]
            rate = gain / (math.sqrt(d2) + fixed_cost)
            rates[j] = rate
            if rate > high:
                high = rate
                add = j
        if add == -1:
            break
        gap[add] = 0.0
        seg[t, :2] = foot[add]
        seg[t, 2:] = stops[add]
        parents[t] = owner[add]
        _nearest(stops, seg, gap, foot, owner, t)
        px, py, qx, qy = seg[t]
        dx, dy = qx - px, qy - py
        l2 = dx * dx + dy * dy
        for v in range(len(pop)):
            if sol[v]:
                continue
            a = xy[v, 0] - px
            b = xy[v, 1] - py
            f = min(1.0, max(0.0, (a * dx + b * dy) / l2))
            if (a - f * dx) ** 2 + (b - f * dy) ** 2 <= 0.9990**2:
                sol[v] = True
                reached += pop[v]
        t += 1
    return seg[:t], parents[:t]


@njit
def any_unserved(sol, bounds, near, j):
    for u in range(bounds[j], bounds[j + 1]):
        if not sol[near[u]]:
            return True
    return False


def _walklist(places, people, radius):
    a = cKDTree(people).query_ball_point(places, radius, return_sorted=True)
    ptr = np.cumsum([0] + [len(lst) for lst in a], dtype=np.int64)
    return ptr, np.concatenate(a).astype(np.int64)


def _pack(p, seg, parents):
    # Split a parent track at each physical connection. Geometrically
    # crossing tracks without shared stations stay independent.
    points = p.tolist()
    lookup = {tuple(np.round(v, 9)): i for i, v in enumerate(points)}

    def point(v):
        key = tuple(np.round(v, 9))
        if key not in lookup:
            lookup[key] = len(points)
            points.append(list(map(float, v)))
        return lookup[key]

    cuts = []
    for i, a in enumerate(seg):
        u, v = point(a[:2]), point(a[2:])
        cuts.append({u, v})
        if parents[i] >= 0:
            cuts[parents[i]].add(u)
    links = set()
    for i, part in enumerate(cuts):
        seq = sorted(part, key=lambda j: (math.dist(points[j], seg[i, :2]), j))
        for u, v in pairwise(seq):
            links.add((min(u, v), max(u, v)))
    return {"nodes": points, "links": [list(e) for e in sorted(links)], "peaks": list(range(len(p)))}


def _extend(p, xy, pop, back, target, fixed_cost=0.16):
    g = np.full(len(xy), 1.0e6)
    tmp = np.empty_like(xy)
    owner = np.empty(len(xy), np.int64)
    for i in range(len(back)):
        _nearest(xy, back, g, tmp, owner, i)
    covered = g <= 0.999**2
    stops = _terminals(xy, pop)
    # Some stops are favourably situated near a single populated square.
    d = np.sqrt(g)
    use = (d > 1.0) & (d < 6.0) & (pop > 1.5e-5)
    last = xy[use] + (tmp[use] - xy[use]) * (WALK / d[use, None])
    stops = np.vstack((stops, last))
    # Endpoints and the connecting pieces both count.
    bounds, tips = _walklist(stops, xy, 0.999)
    useful = np.diff(np.r_[0, np.cumsum(~covered[tips])][bounds]) > 0
    stops = stops[useful]
    if len(stops) == 0 or covered @ pop >= target:
        return _pack(p, back, np.full(len(back), -1))
    bounds, tips = _walklist(stops, xy, 0.999)
    ind = _walklist(stops, xy, 5.96)
    seg, parents = _spurs(xy, pop, covered, bounds, tips, target, back, stops, ind, 450, fixed_cost)
    return _pack(p, seg, parents)


@njit
def _serves(points, x, y):
    for z in range(1, len(points)):
        a = x - points[z - 1, 0]
        b = y - points[z - 1, 1]
        dx = points[z, 0] - points[z - 1, 0]
        dy = points[z, 1] - points[z - 1, 1]
        t = min(1.0, max(0.0, (a * dx + b * dy) / max(dx * dx + dy * dy, 1.0e-15)))
        if (a - t * dx) ** 2 + (b - t * dy) ** 2 <= 0.999**2:
            return True
    return False


@njit
def _bend(back, xy, pop, nbr, w, extra):
    # Coordinate descent over shallow deviations. Reserve almost all of
    # the distance budget for the trunk; productive bends save later spurs.
    tracks = np.empty((len(back), 4, 2))
    use = np.zeros(len(pop), np.int64)
    for i in range(len(back)):
        tracks[i, 0] = back[i, :2]
        tracks[i, 1] = back[i, :2]
        tracks[i, 2] = back[i, 2:]
        tracks[i, 3] = back[i, 2:]
        for j in range(nbr[0][i], nbr[0][i + 1]):
            k = nbr[1][j]
            if _serves(tracks[i], xy[k, 0], xy[k, 1]):
                use[k] += 1
    pts = np.empty((4, 2))
    for pass_id in range(2):
        for loop in range(len(back)):
            i = loop if pass_id == 0 else len(back) - 1 - loop
            for j in range(nbr[0][i], nbr[0][i + 1]):
                k = nbr[1][j]
                if _serves(tracks[i], xy[k, 0], xy[k, 1]):
                    use[k] -= 1
            x, y, bx, by = back[i]
            dx, dy = bx - x, by - y
            d = math.hypot(dx, dy)
            nx, ny = -dy / d, dx / d
            pts[0, 0], pts[0, 1], pts[3, 0], pts[3, 1] = x, y, bx, by
            best = -1.0e10
            for il in range(1, 11):
                left = 0.08 * il + 0.02
                for ir in range(il, 12, 2):
                    right = 0.08 * ir + 0.02
                    for off in range(-25, 26):
                        if off == 0 and (il != 1 or ir != 1):
                            continue
                        h = 0.035 * off
                        more = (
                            math.hypot(d * left, h)
                            + (right - left) * d
                            + math.hypot(d * (1 - right), h)
                            - d
                        )
                        if more > extra * d:
                            continue
                        pts[1, 0], pts[1, 1] = x + dx * left + h * nx, y + dy * left + h * ny
                        pts[2, 0], pts[2, 1] = x + dx * right + h * nx, y + dy * right + h * ny
                        if (
                            abs(pts[1, 0]) > 30.38
                            or abs(pts[1, 1]) > 30.38
                            or abs(pts[2, 0]) > 30.38
                            or abs(pts[2, 1]) > 30.38
                        ):
                            continue
                        value = -more
                        for j in range(nbr[0][i], nbr[0][i + 1]):
                            k = nbr[1][j]
                            if use[k] == 0 and _serves(pts, xy[k, 0], xy[k, 1]):
                                value += pop[k] * w
                        if value > best:
                            best = value
                            tracks[i, :, :] = pts
                            if off == 0:
                                tracks[i, 1, :] = pts[0, :]
                                tracks[i, 2, :] = pts[3, :]
            for j in range(nbr[0][i], nbr[0][i + 1]):
                k = nbr[1][j]
                if _serves(tracks[i], xy[k, 0], xy[k, 1]):
                    use[k] += 1
    return tracks


def _align(back, xy, pop, extra=0.023):
    a, b = back[:, :2], back[:, 2:]
    nbr = _walklist((a + b) * 0.5, xy, np.linalg.norm(b - a, axis=1) * 0.5 + 1.91)
    rate = 0.22 / (pop @ pop)
    turns = _bend(back, xy, pop, nbr, rate, extra)
    pieces = np.concatenate((turns[:, :-1], turns[:, 1:]), axis=2).reshape((-1, 4))
    return pieces[np.linalg.norm(pieces[:, :2] - pieces[:, 2:], axis=1) > 1.0e-6]


def _coverage(xy, m):
    # Estimate feasible service at the scale of a short commute. Blend a
    # compactness proxy with local density, leaving a margin for transfers.
    mass = float(m.sum())
    inner = m[np.linalg.norm(xy, axis=1) <= 10.0].sum() / mass
    dense = float((m / mass) @ m)
    volume = 0.748 + 0.15 * math.log(mass / 6.0e6) + 0.17 * math.log(max(0.03, inner) / 0.43)
    density = 0.703 + 0.114 * math.log(dense / 2900.0)
    return float(np.clip(0.68 * volume + 0.32 * density, 0.515, 0.762))


def design(city):
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    if len(p) <= 2:
        return {
            "nodes": p.tolist(),
            "peaks": list(range(len(p))),
            "links": [[0, 1]] if len(p) == 2 else [],
        }
    pop = x[:, 2] / x[:, 2].sum()
    xy = np.ascontiguousarray(x[:, :2])
    # Protect dense catchments with loops. A lightly populated periphery
    # can use a limited number of terminal branches. Every peak is served.
    nearby = cKDTree(xy).query_ball_point(p, 2.0)
    tail = np.percentile([pop[hood].sum() for hood in nearby], 15)
    volume = x[:, 2].sum()
    sparse = np.clip(1.0 - tail / 0.0046, 0.0, 1.0)
    modest = np.clip((8.0e6 - volume) / 3.2e6, 0.1, 1.0)
    margin = min(0.216, 0.008 + 0.57 * sparse * (0.18 + 0.82 * modest))
    direct = 1.357 + 0.28 * margin
    goal = _coverage(xy, x[:, 2])
    # Build more than one backbone. An inexpensive trunk sometimes needs
    # too many feeder kilometres, so compare the *finished* alignments.
    length = math.inf
    for price in (0.27, 0.79, 1.31):
        edges = _backbone(p, xy, pop, 3, 125000, direct, price, margin)
        back = p[edges].reshape((-1, 4))
        net = _extend(p, xy, pop, _align(back, xy, pop), goal)
        distance = sum(math.dist(net["nodes"][a], net["nodes"][b]) for a, b in net["links"])
        if distance < length:
            best, length = net, distance
    return best


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as f:
        city_input = json.load(f)
    with open(sys.argv[2], "w", encoding="utf8") as f:
        json.dump(design(city_input), f, separators=(",", ":"))
