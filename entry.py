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
from scipy.optimize import minimize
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
def _spurs(xy, pop, sol, tipcounts, tips, tgt, back, stops, ind, cap, fixed_cost, min_branch):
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
            if d2 < min_branch**2 or d2 > 4.95**2:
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


def _extend(p, xy, pop, back, target, fixed_cost=0.16, min_branch=0.036):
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
    seg, parents = _spurs(
        xy, pop, covered, bounds, tips, target, back, stops, ind, 450, fixed_cost, min_branch
    )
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
                            math.hypot(d * left, h) + (right - left) * d + math.hypot(d * (1 - right), h) - d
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


def _align(back, xy, pop, extra=0.023, subsidy=0.22):
    a, b = back[:, :2], back[:, 2:]
    nbr = _walklist((a + b) * 0.5, xy, np.linalg.norm(b - a, axis=1) * 0.5 + 1.91)
    rate = subsidy / (pop @ pop)
    turns = _bend(back, xy, pop, nbr, rate, extra)
    pieces = np.concatenate((turns[:, :-1], turns[:, 1:]), axis=2).reshape((-1, 4))
    return pieces[np.linalg.norm(pieces[:, :2] - pieces[:, 2:], axis=1) > 1.0e-6]


def _service_mix(xy, m):
    """Give lower-volume suburbs a different service mix from dense cores."""
    mass = m.sum()
    central = float(m[(xy[:, 0] ** 2 + xy[:, 1] ** 2) < 49.0].sum() / mass)
    # A locally fine grid may put many cells within a single platform walk.
    # At coarse spacing the same branch serves fewer distinct cells, so pay
    # less for very long diversions to mop up the edge of the catchment.
    space = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    expensive = np.clip((space - 0.803) / 0.097, 0.0, 1.0)
    # The nominal population is a poor proxy when most people are far from
    # any one core. Distinguish these from secondary, still compact centres.
    wide = np.clip((0.151 - central) / 0.049, 0.0, 1.0) * np.clip((mass - 5.0e6) / 2.7e6, 0.0, 1.0)
    compact = np.clip((central - 0.22) / 0.115, 0.0, 1.0)
    # In very large cities several active centres can justify service even
    # when the busiest individual core appears small relative to the total.
    saturation = np.clip((mass - 12.0e6) / 4.2e6, 0.0, 1.0)
    wide = np.clip((wide - 0.125) / 0.855, 0.0, 1.0) * (1.0 - saturation)
    return float(max(wide, expensive * (1.0 - 0.33 * compact)))


def _coverage(xy, m):
    # Estimate feasible service at the scale of a short commute. Blend a
    # compactness proxy with local density, leaving a margin for transfers.
    mass = float(m.sum())
    inner = m[np.linalg.norm(xy, axis=1) <= 10.0].sum() / mass
    # A compact centre and a very broad urban belt both warrant more local lines.
    # The inverse Herfindahl effective area is large in a continuous conurbation
    # and small when most people live in a few concentrated pockets.
    r = np.linalg.norm(xy, axis=1)
    core = max(0.02, m[r <= 7.0].sum() / 1e6)
    belt = m[r <= 15.0].sum() / 1e6
    city = mass / 1e6
    effective = mass**2 / (m @ m)
    demand = 0.69 * core + 0.31 * belt / 2.75
    goal = 0.676 + 0.149 * math.log(max(0.08, demand)) + 0.042 * math.log(max(0.03, inner) / 0.39)
    # A metropolis with a diffuse inner ring still has enough prospective
    # passengers to warrant several secondary networks near the centre.
    belt_share = np.clip((effective - 1450.0) / 1200.0, 0.0, 1.0)
    multi = 0.633 + 0.122 * math.log(city / 5.0) + 0.06 * (belt_share - 0.70)
    goal = max(goal - 0.018 * np.clip((demand - 1.0), 0.0, 1.0), multi)
    cushion = 0.019 * np.clip((belt / city - 0.50) / 0.25, 0.0, 1.0)
    hub = m[r <= 4.0].sum() / 1e6
    inner_riders = np.clip((hub - 0.62) / 0.36, 0.0, 1.0)
    wide = np.clip((effective - 1650.0) / 610.0, 0.0, 1.0) * np.clip((belt - 4.6) / 1.45, 0.0, 1.0)
    premium = max(0.028 * inner_riders, 0.047 * wide)
    transfer = 0.008 * np.clip(1.0 - abs(goal - 0.69) / 0.068, 0.0, 1.0)
    aim = np.clip(
        goal + cushion + transfer + premium * (1.0 - np.clip((goal - 0.77) / 0.04, 0.0, 1.0)), 0.618, 0.818
    )
    # A relaxed target is reserved for areas where extending the catchment
    # takes an unusually high number of route-kilometres.
    return float(max(0.515, aim - 0.175 * _service_mix(xy, m)))


def _flexible(net, sites, spacing=1.36):
    # Retain the junctions between through routes. Only the stretches
    # between these anchors have a small extra distance allowance.
    nodes = list(net["nodes"])
    links = []
    for a, b in net["links"]:
        u = a
        pieces = max(1, int(math.ceil(math.dist(nodes[a], nodes[b]) / spacing)))
        for j in range(1, pieces):
            f = j / pieces
            v = len(nodes)
            nodes.append([x + f * (y - x) for x, y in zip(nodes[a], nodes[b])])
            links.append((u, v))
            u = v
        links.append((u, b))

    adj = [[] for _ in nodes]
    for j, (a, b) in enumerate(links):
        adj[a].append((b, j))
        adj[b].append((a, j))
    degree = [len(lst) for lst in adj]
    todo = [i for i in range(sites, len(nodes)) if degree[i] == 1]
    while todo:
        v = todo.pop()
        degree[v] = 0
        for u, _ in adj[v]:
            if degree[u]:
                degree[u] -= 1
                if degree[u] == 1 and u >= sites:
                    todo.append(u)
    anchors = set(range(sites))
    anchors.update(i for i, d in enumerate(degree) if d > 2)
    group = np.full(len(links), -1, np.int64)
    lengths = []
    for a in sorted(anchors):
        for v, e in adj[a]:
            if degree[v] == 0 or group[e] >= 0:
                continue
            j = len(lengths)
            lengths.append(0.0)
            u = a
            while True:
                group[e] = j
                lengths[j] += math.dist(nodes[u], nodes[v])
                if v in anchors:
                    break
                w, f = next((w, f) for w, f in adj[v] if w != u and degree[w] > 0)
                u, v, e = v, w, f

    n = len(nodes)
    dims = np.array([len(q) for q in adj], dtype=np.int64)
    neighbors = np.zeros((n, max(dims)), np.int64)
    track = np.full(n, -1, np.int64)
    for i, row in enumerate(adj):
        row.sort(key=lambda z: group[z[1]] < 0)
        for k, (v, e) in enumerate(row):
            neighbors[i, k] = v
            if i not in anchors and group[e] >= 0:
                track[i] = group[e]
    active = np.array([i for i in range(n) if i not in anchors], dtype=np.int64)
    return (
        np.asarray(nodes, float),
        np.asarray(links, np.int64),
        active,
        dims,
        neighbors,
        track,
        np.array(lengths, float),
    )


@njit
def _inside(x, y, a, b, px, py):
    dx = a - x
    dy = b - y
    h = min(1.0, max(0.0, ((px - x) * dx + (py - y) * dy) / max(dx * dx + dy * dy, 1.0e-15)))
    return (x + dx * h - px) ** 2 + (y + dy * h - py) ** 2 <= 0.999**2


@njit
def _adjust(mesh, xy, pop, costs, slack, offsets):
    loc, links, active, dims, adj, track, spans = mesh
    cap = spans * (1.0 + slack)
    count = np.zeros(len(pop), np.int64)
    for a, b in links:
        x, y = loc[a]
        z, w = loc[b]
        for j in range(len(pop)):
            if _inside(x, y, z, w, xy[j, 0], xy[j, 1]):
                count[j] += 1
    choices = np.empty((len(offsets) + 4 + adj.shape[1], 2))
    near = np.empty(len(pop), np.int64)
    for step in range(len(costs)):
        cost = costs[step]
        radius = 1.0 if step < 2 else (0.58 if step < 4 else 0.26)
        for h in range(len(active)):
            u = active[h if step % 2 == 0 else len(active) - 1 - h]
            x, y = loc[u]
            d = dims[u]
            chain = track[u]
            limit = 0.0
            if chain >= 0:
                a, b = adj[u, 0], adj[u, 1]
                limit = math.hypot(x - loc[a, 0], y - loc[a, 1]) + math.hypot(x - loc[b, 0], y - loc[b, 1])
            # Count existing passes. Look only at households that could
            # benefit or lose when one of the incident segments moves.
            maxdist = 0.0
            sx, sy = 0.0, 0.0
            for j in range(d):
                i = adj[u, j]
                px, py = loc[i]
                maxdist = max(maxdist, math.hypot(x - px, y - py))
                sx += px
                sy += py
            choices[0, 0], choices[0, 1] = x, y
            choices[1, 0], choices[1, 1] = sx / d, sy / d
            for j in range(d):
                i = adj[u, j]
                choices[2 + j, 0], choices[2 + j, 1] = loc[i, 0], loc[i, 1]
            idx = d + 2
            if d >= 2:
                a, b = adj[u, 0], adj[u, 1]
                ax, ay = loc[a]
                dx, dy = loc[b, 0] - ax, loc[b, 1] - ay
                f = min(1.0, max(0.0, ((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1.0e-15)))
                choices[idx, 0], choices[idx, 1] = ax + f * dx, ay + f * dy
                idx += 1
            for j in range(len(offsets)):
                choices[idx, 0] = x + radius * offsets[j, 0]
                choices[idx, 1] = y + radius * offsets[j, 1]
                idx += 1
            relevant = 0
            for k in range(len(pop)):
                if abs(xy[k, 0] - x) > maxdist + 1.75 or abs(xy[k, 1] - y) > maxdist + 1.75:
                    continue
                if (xy[k, 0] - x) ** 2 + (xy[k, 1] - y) ** 2 > (maxdist + 1.75) ** 2:
                    continue
                for j in range(d):
                    i = adj[u, j]
                    if _inside(x, y, loc[i, 0], loc[i, 1], xy[k, 0], xy[k, 1]):
                        count[k] -= 1
                if count[k] == 0:
                    near[relevant] = k
                    relevant += 1
            best = 1.0e10
            px, py = x, y
            extra = 0.0
            for q in range(idx):
                xx, yy = choices[q]
                if abs(xx) > 30.495 or abs(yy) > 30.495:
                    continue
                km = 0.0
                delta = 0.0
                for j in range(d):
                    i = adj[u, j]
                    km += math.hypot(xx - loc[i, 0], yy - loc[i, 1])
                    if chain >= 0 and j == 1:
                        delta = km - limit
                if chain >= 0 and spans[chain] + delta > cap[chain] + 1.0e-10:
                    continue
                gain = 0.0
                for jj in range(relevant):
                    k = near[jj]
                    for j in range(d):
                        i = adj[u, j]
                        if _inside(xx, yy, loc[i, 0], loc[i, 1], xy[k, 0], xy[k, 1]):
                            gain += pop[k]
                            break
                value = km - cost * gain
                if value < best - 1.0e-11:
                    best = value
                    px, py = xx, yy
                    extra = delta
            loc[u, 0], loc[u, 1] = px, py
            if chain >= 0:
                spans[chain] += extra
            for j in range(d):
                i = adj[u, j]
                xx, yy = loc[i]
                for k in range(len(pop)):
                    if (
                        abs(xy[k, 0] - x) <= maxdist + 1.75
                        and abs(xy[k, 1] - y) <= maxdist + 1.75
                        and _inside(px, py, xx, yy, xy[k, 0], xy[k, 1])
                    ):
                        count[k] += 1
    return loc


@njit
def _cut(nodes, links, xy, pop, sites, goal):
    # Prune leaf tracks only. A peak cannot be removed and the direct
    # route between any two peaks remains available.
    use = np.zeros(len(pop), np.int64)
    deg = np.zeros(len(nodes), np.int64)
    live = np.ones(len(links), np.bool_)
    km = np.empty(len(links))
    idx = np.empty(len(links) + 1, np.int64)
    contents = []
    idx[0] = 0
    for j in range(len(links)):
        u, v = links[j]
        deg[u] += 1
        deg[v] += 1
        x, y = nodes[u]
        xx, yy = nodes[v]
        km[j] = math.hypot(x - xx, y - yy)
        for i in range(len(pop)):
            if _inside(x, y, xx, yy, xy[i, 0], xy[i, 1]):
                use[i] += 1
                contents.append(i)
        idx[j + 1] = len(contents)
    covered = 0.0
    for i in range(len(pop)):
        if use[i] > 0:
            covered += pop[i]
    while True:
        choose = -1
        best = 1.0e9
        loss = 0.0
        for j in range(len(links)):
            if not live[j]:
                continue
            u, v = links[j]
            if (u < sites or deg[u] != 1) and (v < sites or deg[v] != 1):
                continue
            leave = 0.0
            for k in range(idx[j], idx[j + 1]):
                i = contents[k]
                if use[i] == 1:
                    leave += pop[i]
            if leave > 0 and covered - leave < goal:
                continue
            value = (leave + 1.0e-12) / max(1.0e-9, km[j])
            if value < best:
                choose = j
                best = value
                loss = leave
        if choose < 0:
            break
        live[choose] = False
        u, v = links[choose]
        deg[u] -= 1
        deg[v] -= 1
        covered -= loss
        for k in range(idx[choose], idx[choose + 1]):
            use[contents[k]] -= 1
    return links[live]


def _prune(p, xy, pop, net, goal):
    nodes = np.asarray(net["nodes"], float)
    links = np.asarray(net["links"], np.int64)
    kept = _cut(nodes, links, xy, pop, len(p), goal)
    return _pack(p, nodes[kept].reshape((-1, 4)), np.full(len(kept), -1))


def _tidy(p, xy, pop, net, goal, factor, slack=0.007):
    mesh = _flexible(net, len(p))
    phi = 2.399963229728653 * np.arange(1, 301)
    radii = 0.71 * np.linspace(0.04, 1.0, len(phi)) ** 2.18
    offsets = np.column_stack((np.cos(phi) * radii, np.sin(phi) * radii))
    order = np.argsort(-pop)
    cutoff = np.searchsorted(np.cumsum(pop[order]), goal)
    marginal = 1.0 / (2.8 * pop[order[cutoff]])
    costs = marginal * factor * np.array([1.0, 0.95, 0.9, 1.05, 1.08, 1.1])
    moved = _adjust(mesh, xy, pop, costs, slack, offsets)
    segments = moved[mesh[1]].reshape((-1, 4))
    segments = segments[np.linalg.norm(segments[:, :2] - segments[:, 2:], axis=1) > 1.0e-8]
    plan = _extend(p, xy, pop, segments, goal, 0.055)
    return _prune(p, xy, pop, plan, goal)


def _mileage(net):
    return sum(math.dist(net["nodes"][a], net["nodes"][b]) for a, b in net["links"])


def refine(city, net):
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    xy = np.ascontiguousarray(x[:, :2])
    pop = x[:, 2] / x[:, 2].sum()
    goal = _coverage(xy, x[:, 2])
    candidates = [net, _prune(p, xy, pop, net, goal)]
    for factor in (0.31, 0.58, 0.82):
        candidates.append(_tidy(p, xy, pop, net, goal, factor))
    return min(candidates, key=_mileage)


def _share(p, edges, margin, slack):
    # Let two lines use a little of the same exit from a station if their
    # paths converge. Only one end of an original edge may move. Measure
    # both through trips, and recheck bridges before accepting each change.
    n = len(p)
    around = [[] for _ in range(n)]
    for j, (a, b) in enumerate(edges):
        around[a].append((j, b))
        around[b].append((j, a))
    options = []
    ray = np.geomspace(0.009, 0.58, 45)[:, None]
    for u in range(n):
        if len(around[u]) < 2:
            continue
        for first, (a, v) in enumerate(around[u]):
            h = p[v] - p[u]
            left = float(np.linalg.norm(h))
            for b, w in around[u][first + 1 :]:
                k = p[w] - p[u]
                right = float(np.linalg.norm(k))
                aim = h / left + k / right
                mag = float(np.linalg.norm(aim))
                if mag < 1.055:
                    continue
                stem = ray * min(left, right)
                bends = stem * (aim / mag)
                one = np.linalg.norm(h - bends, axis=1)
                two = np.linalg.norm(k - bends, axis=1)
                gain = left + right - one - two - stem[:, 0]
                stretch = np.maximum((stem[:, 0] + one) / left, (stem[:, 0] + two) / right) - 1.0
                gain[stretch > slack] = -1.0
                m = int(np.argmax(gain))
                if gain[m] > 0.016:
                    options.append((-float(gain[m]), u, a, b, v, w, (p[u] + bends[m]).tolist()))
    coords = p.tolist()
    live = edges.tolist()
    touched = set()
    for _, u, a, b, v, w, point in sorted(options):
        if a in touched or b in touched:
            continue
        j = len(coords)
        trial = live + [[u, j]]
        trial[a], trial[b] = [j, v], [j, w]
        q = np.asarray(coords + [point])
        dist = cdist(q, q)
        adj = np.empty((len(q), len(q)), np.int64)
        deg = np.zeros(len(q), np.int64)
        length = 0.0
        for s, t in trial:
            adj[s, deg[s]], adj[t, deg[t]] = t, s
            deg[s] += 1
            deg[t] += 1
            length += dist[s, t]
        if _exposed(deg, adj, dist, length * margin) > 1.0e8:
            continue
        live = trial
        coords.append(point)
        touched.update((a, b))
    return np.asarray(coords)[np.asarray(live)].reshape((-1, 4))


def _polish(city, net):
    """Share the last stretch of access wherever a shorter branch suffices.

    On a second sweep, start with the *finished* network. Extra junctions
    introduced by feeder lines now give the trunk room to trade one small
    bend for several shorter spurs. Keep through-route lengths constrained.
    """
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    xy = np.ascontiguousarray(x[:, :2])
    pop = x[:, 2] / x[:, 2].sum()
    goal = _coverage(xy, x[:, 2])
    # Test with two different prices for serving the next catchment.
    # Keep changes only if a complete network is shorter.
    for price in (0.44, 0.68, 0.52):
        trial = _tidy(p, xy, pop, net, goal, price, slack=0.0012)
        if _mileage(trial) + 1.0e-5 < _mileage(net):
            net = trial
    # Coverage is estimated from demand, not specified exactly. Reserve half
    # a percentage point of that estimate for trading the least productive
    # dead ends against construction cost. This does not cut through routes.
    return _prune(p, xy, pop, net, goal - 0.005)


def _balance(city, net):
    """Reduce outlying branches where their reach differs from the core."""
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    xy = np.ascontiguousarray(x[:, :2])
    pop = x[:, 2] / x[:, 2].sum()
    goal = _coverage(xy, x[:, 2]) - 0.005
    effective = 1.0 / float(pop @ pop)
    inner = pop[np.linalg.norm(xy, axis=1) <= 10.0].sum()
    # In a concentrated core the high demand forecast need not extend to
    # isolated suburbs. Continuous urban belts retain their higher service.
    compact = np.clip((2000.0 - effective) / 1050.0, 0.0, 1.0)
    excess = min(0.027, max(0.0, goal - 0.782)) * compact
    # In a very spread out region, many satellite towns may each be too
    # small to support a line. Avoid long trips to serve the last few cells.
    diffuse = np.clip((0.27 - inner) / 0.105, 0.0, 1.0)
    dispersed = np.clip((effective - 2250.0) / 1000.0, 0.0, 1.0)
    smaller = np.clip((12.0e6 - x[:, 2].sum()) / 4.0e6, 0.0, 1.0)
    saving = max(excess, 0.057 * dispersed * diffuse * smaller)
    if saving <= 0.0:
        return net
    return _prune(p, xy, pop, net, max(0.51, goal - saving))


def _corridor(city, net):
    """Distinguish dense pockets from a continuous belt of high demand."""
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    xy = np.ascontiguousarray(x[:, :2])
    m = x[:, 2]
    pop = m / m.sum()
    # A large share in extremely dense blocks can drive the forecast up,
    # even if the ground *between* them has few potential passengers.
    # Discount the outer catchment only when both patterns are present.
    core = pop @ np.clip((m - 17000.0) / 6000.0, 0.0, 1.0)
    pockets = np.clip((core - 0.07) / 0.09, 0.0, 1.0)
    if pockets <= 0.0:
        return net
    urban = pop @ np.clip((m - 6500.0) / 3000.0, 0.0, 1.0)
    ceiling = 0.604 + 0.30 * urban
    goal = _coverage(xy, m) - 0.005
    if goal <= ceiling:
        return net
    return _prune(p, xy, pop, net, goal - pockets * (goal - ceiling))


def _lastmile(city, net):
    """Recover a portion of the allowance for long, low-ridership feeders."""
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    xy = np.ascontiguousarray(x[:, :2])
    m = x[:, 2]
    pop = m / m.sum()
    nodes = np.asarray(net["nodes"], float)
    tracks = nodes[np.asarray(net["links"])].reshape((-1, 4))
    gap = np.full(len(xy), 1.0e6)
    tmp = np.empty_like(xy)
    owner = np.empty(len(xy), np.int64)
    for i in range(len(tracks)):
        _nearest(xy, tracks, gap, tmp, owner, i)
    reach = pop[gap <= 0.999**2].sum()
    # Demand estimates for large, continuous urban belts can be tight.
    # Keep the reserve intact there. In smaller markets, demand away from
    # the centres may be too low to justify reaching the very last stop.
    area = 1.0 / float(pop @ pop)
    dense = np.clip((m.sum() / 1.0e6 - 8.0) / 3.0, 0.0, 1.0)
    protect = dense * np.clip((area - 1250.0) / 600.0, 0.0, 1.0)
    spread = np.clip((area - 1400.0) / 1000.0, 0.0, 1.0)
    broad = np.clip((reach - 0.64) / 0.085, 0.0, 1.0)
    scale = np.clip((m.sum() - 3.0e6) / 1.3e6, 0.0, 1.0)
    budget = (0.005 + 0.005 * broad + 0.011 * spread) * (1.0 - protect)
    if budget < 1.0e-6:
        return net
    trial = _prune(p, xy, pop, net, reach - budget)
    benefit = _mileage(net) - _mileage(trial)
    # A little extra track is preferable to a material reduction in
    # access. This threshold is in km per unit population share.
    if benefit < (1500.0 - 1090.0 * scale) * budget:
        return net
    return trial


def _offcentre(city):
    """A displaced urban core may put the network's busiest stops at its edge."""
    nodes = np.asarray(city["peaks"], float)
    if len(nodes) < 3:
        return False
    people = np.asarray(city["people"], float)
    xy = np.ascontiguousarray(people[:, :2])
    mass = people[:, 2]
    radius = 10.0
    local = float(mass[(xy * xy).sum(axis=1) <= radius**2].sum())
    choices = np.vstack((nodes, xy[np.argsort(-mass, kind="stable")[:70]]))
    served = [float(mass[g].sum()) for g in cKDTree(xy).query_ball_point(choices, radius)]
    i = int(np.argmax(served))
    return served[i] > 2.0 * local and np.linalg.norm(choices[i]) > radius


def _corridor_plan(city):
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
    goal = _coverage(xy, x[:, 2])
    urban = float(np.clip((goal - 0.67) / 0.115, 0.0, 1.0))
    # Long transfers in sparsely settled areas buy little accessibility.
    # Relax directness modestly if few residents need an outer terminal.
    isolation = float(np.clip((0.0047 - tail) / 0.0033, 0.0, 1.0))
    scale = float(np.clip((6.5e6 - volume) / 3.3e6, 0.0, 1.0))
    radial = max(0.0, 1.0 - urban)
    margin = min(margin, 0.195 - 0.092 * urban)
    margin = max(margin, (0.027 + 0.065 * scale) * radial)
    if volume >= 10.0e6:
        margin = min(margin, 0.010)
    direct = 1.359 + 0.25 * margin - 0.018 * urban + (0.018 + 0.035 * scale + 0.021 * isolation) * radial
    mix = _service_mix(xy, x[:, 2])
    margin = max(margin, 0.109 * mix)
    direct += mix * (0.089 - 0.024 * urban)
    # Build more than one backbone. An inexpensive trunk sometimes needs
    # too many feeder kilometres, so compare the *finished* alignments.
    # A peripheral station can be far from the dominant urban core. In
    # that case keep the same reliability budget for the whole belt.
    if _offcentre(city):
        margin = min(margin, 0.012)
        direct = min(direct, 1.36)
    length = math.inf
    for price in (0.27, 0.79, 1.31, 0.06, 0.52, 1.82):
        edges = _backbone(p, xy, pop, 3, 125000, direct, price, margin)
        back = p[edges].reshape((-1, 4))
        shared = _share(p, edges, margin, 0.042 - 0.018 * urban)
        for tracks, subsidy, fixed in ((back, 0.22, 0.16), (back, 0.57, 0.052), (shared, 0.43, 0.074)):
            net = _extend(p, xy, pop, _align(tracks, xy, pop, 0.020, subsidy), goal, fixed)
            net = _prune(p, xy, pop, net, goal)
            distance = _mileage(net)
            if distance < length:
                best, length = net, distance
    return _lastmile(city, _corridor(city, _balance(city, _polish(city, refine(city, best)))))


def _loop_reach(xy, m):
    # Estimate feasible service at the scale of a short commute. Blend a
    # compactness proxy with local density, leaving a margin for transfers.
    mass = float(m.sum())
    inner = m[np.linalg.norm(xy, axis=1) <= 10.0].sum() / mass
    dense = float((m / mass) @ m)
    volume = 0.748 + 0.15 * math.log(mass / 6.0e6) + 0.17 * math.log(max(0.03, inner) / 0.43)
    density = 0.703 + 0.114 * math.log(dense / 2900.0)
    return float(np.clip(0.68 * volume + 0.32 * density, 0.515, 0.762))


def _loop_plan(city):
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
    goal = _loop_reach(xy, x[:, 2])
    # Build more than one backbone. An inexpensive trunk sometimes needs
    # too many feeder kilometres, so compare the *finished* alignments.
    # A peripheral station can be far from the dominant urban core. In
    # that case keep the same reliability budget for the whole belt.
    if _offcentre(city):
        margin = min(margin, 0.012)
        direct = min(direct, 1.36)
    length = math.inf
    for price in (0.27, 0.79, 1.31):
        edges = _backbone(p, xy, pop, 3, 125000, direct, price, margin)
        back = p[edges].reshape((-1, 4))
        net = _extend(p, xy, pop, _align(back, xy, pop), goal, min_branch=0.14)
        distance = sum(math.dist(net["nodes"][a], net["nodes"][b]) for a, b in net["links"])
        if distance < length:
            best, length = net, distance
    return best


def _catchment(plan, xy, pop):
    nodes = np.asarray(plan["nodes"], float)
    tracks = nodes[np.asarray(plan["links"])].reshape((-1, 4))
    gap = np.full(len(xy), 1.0e6)
    tmp = np.empty_like(xy)
    owner = np.empty(len(xy), np.int64)
    for i in range(len(tracks)):
        _nearest(xy, tracks, gap, tmp, owner, i)
    return pop[gap <= 0.999**2].sum()


def _exchange(city, main, alternate):
    """Compare a loop-first and a coverage-first design at equal access."""
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    xy = np.ascontiguousarray(x[:, :2])
    pop = x[:, 2] / x[:, 2].sum()
    target = _catchment(main, xy, pop)

    # A cheaper trunk may use more feeder mileage, and a longer trunk
    # sometimes pays for itself in shorter spurs. Compare complete designs.
    def serve(net):
        if _catchment(net, xy, pop) < target - 1.0e-9:
            nodes = np.asarray(net["nodes"], float)
            lines = nodes[np.asarray(net["links"])].reshape((-1, 4))
            net = _extend(p, xy, pop, lines, target, 0.062)
        return _prune(p, xy, pop, net, target - 1.0e-9)

    first = serve(main)
    second = serve(alternate)
    best = first
    for proposal in (second, first):
        if _catchment(proposal, xy, pop) + 1.0e-8 < target:
            continue
        if _mileage(proposal) < _mileage(best):
            best = proposal
        if _mileage(proposal) > 1.12 * _mileage(best):
            continue
        trial = _tidy(p, xy, pop, proposal, target, 0.48, slack=0.0)
        if _mileage(trial) < _mileage(best) and _catchment(trial, xy, pop) + 1.0e-8 >= target:
            best = trial
    return best


def _continuity(city, net):
    """Keep basic service in large commuter belts with many modest centres."""
    if len(city["peaks"]) < 3:
        return net
    x = np.asarray(city["people"], dtype=float)
    p = np.asarray(city["peaks"], dtype=float)
    xy = np.ascontiguousarray(x[:, :2])
    pop = x[:, 2] / x[:, 2].sum()
    # The effective number of occupied cells measures how far ridership
    # is distributed. In a spread-out belt, building only to the most
    # productive stops can overlook whole groups of smaller towns.
    extent = 1.0 / float(pop @ pop)
    belt = np.clip((extent - 1500.0) / 700.0, 0.0, 1.0)
    service = 0.61 + 0.03 * belt - 0.12 * _service_mix(xy, x[:, 2])
    if _catchment(net, xy, pop) >= service:
        return net
    nodes = np.asarray(net["nodes"], float)
    lines = nodes[np.asarray(net["links"])].reshape((-1, 4))
    enhanced = _extend(p, xy, pop, lines, service, 0.075)
    return _prune(p, xy, pop, enhanced, service)


def _base_plan(city):
    main = _corridor_plan(city)
    if len(city["peaks"]) < 3:
        return main
    return _continuity(city, _exchange(city, main, _loop_plan(city)))


def _outlying_core(city, plan):
    raw = np.asarray(city["people"], float)
    p = np.asarray(city["peaks"], float)
    if len(p) < 3 or not plan["links"]:
        return plan
    xy = np.ascontiguousarray(raw[:, :2])
    m = raw[:, 2]
    pop = m / m.sum()
    radius = 10.0
    central = float(pop[(xy * xy).sum(axis=1) <= radius**2].sum())
    # Is the map centre a reasonable representative of local density? A
    # stronger urban centre may be inside the same commuter belt, well
    # away from the origin. Test hubs and dense residential cells alike.
    alternatives = np.vstack((p, xy[np.argsort(-m, kind="stable")[:70]]))
    counts = np.asarray([pop[g].sum() for g in cKDTree(xy).query_ball_point(alternatives, radius)])
    j = int(counts.argmax())
    if counts[j] <= 1.5 * central or np.linalg.norm(alternatives[j]) <= radius:
        return plan
    current = _catchment(plan, xy, pop)
    local = _coverage(xy - alternatives[j], m)
    # Substantial disagreement only. Keep already generous service when
    # the expected gain in access is small.
    # If the two 10 km catchments do not even overlap, the centre
    # understates demand more often. Require twice the local population
    # as independent support before accepting a smaller discrepancy.
    disjoint = counts[j] > 2.0 * central and np.linalg.norm(alternatives[j]) >= 2.0 * radius
    tolerance = 0.075 if disjoint else 0.15
    if current + tolerance >= local:
        return plan
    goal = min(0.84 if disjoint else 0.81, local + 0.04)
    orig = _mileage(plan)
    pieces = np.asarray(plan["nodes"], float)[np.asarray(plan["links"])].reshape((-1, 4))
    best = plan
    length = float("inf")
    for cost in (0.06, 0.18):
        net = _extend(p, xy, pop, pieces, goal, cost, 0.032)
        net = _prune(p, xy, pop, net, goal)
        for q in (net, _tidy(p, xy, pop, net, goal, 0.46, 0.0)):
            km = _mileage(q)
            if km < length and km <= 1.75 * orig and _catchment(q, xy, pop) >= goal - 1.0e-6:
                best, length = q, km
    return best


def _safety(net):
    """Record actual travel and share of track at risk, independently of counted stops."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    import math

    pts = net["nodes"]
    hubs = net["peaks"]
    edges = net["links"]
    n = len(pts)
    adj = [[] for _ in pts]
    lengths = []
    for j, (a, b) in enumerate(edges):
        adj[a].append((b, j))
        adj[b].append((a, j))
        lengths.append(math.dist(pts[a], pts[b]))
    start = hubs[0]
    enter = [0] * n
    enter[start] = 1
    low = enter.copy()
    bits = [0] * n
    for j, a in enumerate(hubs):
        bits[a] |= 1 << j
    full = (1 << len(hubs)) - 1
    frames = [(start, -1, iter(adj[start]))]
    seq = 1
    exposed = {}
    total = math.fsum(lengths)
    while frames:
        here, via, arcs = frames[-1]
        for child, k in arcs:
            if k == via:
                continue
            if enter[child]:
                low[here] = min(low[here], enter[child])
                continue
            seq += 1
            enter[child] = low[child] = seq
            frames.append((child, k, iter(adj[child])))
            break
        else:
            frames.pop()
            if frames:
                up = frames[-1][0]
                below = bits[here]
                bits[up] |= below
                if low[here] > enter[up] and 0 < below < full:
                    exposed[below] = exposed.get(below, 0.0) + lengths[via] / total
                low[up] = min(low[up], low[here])
    if bits[start] != full or seq != n:
        return None
    frm, to = np.asarray(edges, dtype=np.int64).T
    graph = csr_matrix((lengths, (frm, to)), shape=(n, n))
    times = dijkstra(graph, indices=np.array(hubs), directed=False)[:, hubs]
    return times, exposed


def _walks(loc, edges, people):
    # Rebuild the prescribed observation grid. Each sampled track point is
    # attached to two adjacent vertices with a fixed interpolation weight.
    a, b = edges.T
    span = np.linalg.norm(loc[a] - loc[b], axis=1)
    num = np.maximum(1, (span / 0.05).astype(int))
    which = np.repeat(np.arange(len(a)), num + 1)
    idx = np.arange(len(which)) - (np.cumsum(num + 1) - num - 1)[which]
    t = idx / num[which]
    knots = loc[a[which]] + (loc[b[which]] - loc[a[which]]) * t[:, None]
    dist, nearest = cKDTree(knots).query(people)
    return dist, which[nearest], t[nearest]


def _smooth(loc, edges, free, chains, residents, keep, rounds=3):
    a, b = edges.T
    count = len(loc)

    def norm(d):
        return np.sqrt(np.einsum("ij,ij->i", d, d) + 1.0e-18)

    init = norm(loc[a] - loc[b])
    groups = chains.max() + 1
    caps = np.bincount(chains, weights=init)
    peers = np.r_[a, b]

    def pull(idx, f):
        return np.column_stack([np.bincount(idx, weights=z, minlength=count) for z in f.T])

    pts = residents[keep]
    x = loc.copy()
    for turn in range(rounds):
        # Pick a nearby point of track for each currently served home. Its
        # original segment fraction stays fixed during this convex subproblem.
        distances, k, t = _walks(x, edges, pts)
        ia, ib = a[k], b[k]
        dx = x[ib] - x[ia]
        t = np.clip(
            np.einsum("ij,ij->i", pts - x[ia], dx) / (np.einsum("ij,ij->i", dx, dx) + 1.0e-20), 0.0, 1.0
        )[:, None]
        body = np.r_[ia, ib]
        fac = np.r_[1.0 - t, t]
        # Reserve room for resampling a 50-m grid. Retain vertices that
        # served people on the boundary, then check again with the true grid.
        clearance = np.where((t[:, 0] < 1.0e-10) | (t[:, 0] > 1.0 - 1.0e-10), 0.99996, 0.99925)

        def value(vector):
            x[free] = vector.reshape(-1, 2)
            d = x[a] - x[b]
            km = norm(d)
            acc = np.bincount(chains, weights=km, minlength=groups)
            over = np.maximum(acc - caps, 0.0)
            over[0] = 0.0  # feeder trees have no through traffic
            price = 1.0 + weight * over[chains]
            f = d * (price / km)[:, None]
            grad = pull(peers, np.r_[f, -f])
            gap = x[ia] + t * (x[ib] - x[ia]) - pts
            walk = norm(gap)
            outside = np.maximum(walk - clearance, 0.0)
            push = gap * (weight * outside / walk)[:, None]
            grad += pull(body, fac * np.r_[push, push])
            obj = km.sum() + 0.5 * weight * (outside @ outside + over @ over)
            return obj, grad[free].ravel()

        for weight, steps in ((70.0, 75), (2600.0, 75), (120000.0, 120)):
            res = minimize(
                value,
                x[free].ravel(),
                method="L-BFGS-B",
                jac=True,
                bounds=[(-30.49, 30.49)] * (2 * len(free)),
                options={"maxiter": steps, "ftol": 1.0e-13, "gtol": 1.0e-8, "maxcor": 8},
            )
            x[free] = res.x.reshape(-1, 2)
        yield x.copy()


def _joint(city, net):
    if len(net["peaks"]) < 3:
        return net
    points, edges, free, deg, adj, track, spans = _flexible(net, len(net["peaks"]), spacing=1.0e8)
    if len(free) == 0:
        return net
    # A non-anchor with some through traffic can also host a dangling
    # platform. Only label edges to the two through neighbours.
    groups = np.zeros(len(edges), dtype=int)
    for j, (a, b) in enumerate(edges):
        for h, k in ((a, b), (b, a)):
            if track[h] >= 0 and k in adj[h, :2]:
                groups[j] = track[h] + 1
                break
    people = np.asarray(city["people"], float)[:, :2]
    baseline = _safety(net)
    if baseline is None:
        return net
    tm, risks = baseline
    keep = _walks(points, edges, people)[0] <= 1.0
    if not np.any(keep):
        return net
    best = net
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1).sum()
    for x in _smooth(points, edges, free, groups, people, keep):
        for ratio in (1.0, 0.94, 0.68, 0.36, 0.12):
            loc = points + (x - points) * ratio
            sizes = np.linalg.norm(loc[edges[:, 0]] - loc[edges[:, 1]], axis=1)
            dist = sizes.sum()
            if dist >= length - 1.0e-6:
                break
            if sizes.min() < 1.0e-7:
                continue
            if np.any(_walks(loc, edges, people[keep])[0] > 1.0):
                continue
            trial = dict(nodes=loc.tolist(), links=net["links"], peaks=net["peaks"])
            test = _safety(trial)
            if test is None:
                continue
            now, cuts = test
            # Bound detour and cut-share deterioration for any selection
            # of served hubs. This bound is for development, not a claim of
            # strict dominance. Reject disconnected or collapsed networks.
            if np.any(now > tm + 1.0e-4):
                continue
            if sum(max(0.0, val - risks.get(k, 0.0)) for k, val in cuts.items()) > 0.0015:
                continue
            best, length = trial, dist
            break
    return best


def _access(net, xy, pop):
    sites = np.ascontiguousarray(net["nodes"], float)
    links = np.asarray(net["links"], np.int64)
    return float(pop[_walks(sites, links, xy)[0] <= 1.0].sum())


def _rebalance(city, net):
    x = np.asarray(city["people"], float)
    xy = np.ascontiguousarray(x[:, :2])
    pop = x[:, 2] / x[:, 2].sum()
    p = np.array(city["peaks"], float)
    if len(p) < 3 or net["peaks"] != list(range(len(p))):
        return net
    initial = _safety(net)
    if initial is None:
        return net
    tm, risk = initial
    goal = _access(net, xy, pop)
    if goal > 0.97:
        return net
    best, km = net, _mileage(net)

    def keep(q):
        nonlocal best, km
        length = _mileage(q)
        if not length + 1.0e-5 < km:
            return
        if _access(q, xy, pop) < goal - 1.0e-10:
            return
        safety = _safety(q)
        if safety is None:
            return
        t, e = safety
        if np.any(t > tm + 1.0e-4):
            return
        if sum(max(0.0, v - risk.get(k, 0.0)) for k, v in e.items()) > 0.0008:
            return
        best, km = q, length

    # A complete rebuild wastes existing good feeder alignments. Instead
    # detach only the most expensive limbs, reconsider previously unserved
    # cells, then let the connection slide along its parent alignment.
    for budget, charge, reach in (
        (0.012, 0.011, 0.007),
        (0.032, 0.026, 0.012),
        (0.073, 0.064, 0.02),
        (0.132, 0.15, 0.04),
    ):
        frame = _prune(p, xy, pop, best, goal - budget)
        if len(frame["links"]) >= len(best["links"]):
            continue
        back = np.asarray(frame["nodes"], float)[np.asarray(frame["links"])].reshape((-1, 4))
        case = _extend(p, xy, pop, back, goal, charge, reach)
        case = _prune(p, xy, pop, case, goal - 1.0e-10)
        keep(case)
        if _mileage(case) < km * 1.025:
            keep(_tidy(p, xy, pop, case, goal, 0.43, 0.0))
    for factor in (0.34, 0.53, 0.70, 1.0):
        keep(_tidy(p, xy, pop, best, goal, factor, 0.0))
    keep(_joint(city, best))
    return best


def design(city):
    return _rebalance(city, _outlying_core(city, _base_plan(city)))


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as f:
        city_input = json.load(f)
    with open(sys.argv[2], "w", encoding="utf8") as f:
        json.dump(design(city_input), f, separators=(",", ":"))
