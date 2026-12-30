"""Exact count check of the sector-independence step for non-abelian G (S3) and Z4.

Variables: a label in G on every half edge of an N x N vertex patch.  Vertex rule a*b = c*d
(a left, b bottom, c top, d right).  A set M of lattice edges is forced to agree, the boundary
edges in mu must disagree, and the product of the outer labels along each arc of the boundary
is prescribed (w).  Also: with labels fixed at one vertex away from the free edge.  Claim: if some non-boundary lattice edge away from the centre vertex is
free, the count does not depend on w, nor on the labels fixed at the centre vertex.
"""
import itertools
import random
import numpy as np


def s3():
    els = list(itertools.permutations(range(3)))
    idx = {p: i for i, p in enumerate(els)}
    mul = [[idx[tuple(p[q[k]] for k in range(3))] for q in els] for p in els]
    return mul


def zn(n):
    return [[(i + j) % n for j in range(n)] for i in range(n)]


def contract(tensors):
    """Greedy contraction of a list of (array, labels); every label occurs once or twice."""
    ts = []
    for arr, lab in tensors:
        ts.append((arr, list(lab)))
    count = {}
    for _, lab in ts:
        for l in lab:
            count[l] = count.get(l, 0) + 1
    assert max(count.values()) <= 2
    out = []
    for arr, lab in ts:
        drop = [i for i, l in enumerate(lab) if count[l] == 1]
        if drop:
            arr = arr.sum(axis=tuple(drop))
            lab = [l for i, l in enumerate(lab) if i not in drop]
        out.append((arr, lab))
    ts = out
    while len(ts) > 1:
        best = None
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                shared = set(ts[i][1]) & set(ts[j][1])
                if not shared:
                    continue
                size = len(set(ts[i][1]) ^ set(ts[j][1]))
                if best is None or size < best[0]:
                    best = (size, i, j)
        if best is None:
            i, j = 0, 1
        else:
            _, i, j = best
        (a, la), (b, lb) = ts[i], ts[j]
        shared = [l for l in la if l in lb]
        res = np.tensordot(a, b, axes=([la.index(l) for l in shared], [lb.index(l) for l in shared]))
        lab = [l for l in la if l not in shared] + [l for l in lb if l not in shared]
        assert res.size < 3e7, "too large"
        ts = [t for k, t in enumerate(ts) if k not in (i, j)] + [(res, lab)]
    return float(ts[0][0])


def lattice(N):
    edges = []
    for i in range(N):
        for j in range(N):
            if i + 1 < N:
                edges.append(((i, j, "d"), (i + 1, j, "a")))
            if j + 1 < N:
                edges.append(((i, j, "c"), (i, j + 1, "b")))
    return edges


def is_boundary(e, N):
    (i, j, s), (k, l, _) = e
    if s == "d":
        return j in (0, N - 1)
    return i in (0, N - 1)


def boundary_cycle(N):
    """Outer half edges in cyclic order, with sign (+1 outgoing)."""
    out = []
    for i in range(N):
        out.append(((i, 0, "b"), -1))
    for j in range(N):
        out.append(((N - 1, j, "d"), 1))
    for i in reversed(range(N)):
        out.append(((i, N - 1, "c"), 1))
    for j in reversed(range(N)):
        out.append(((0, j, "a"), -1))
    return out


def arcs_of(N, mu):
    """Split the outer half edges into the arcs left after removing the boundary edges in mu."""
    cyc = boundary_cycle(N)
    broken = {frozenset([(e[0][0], e[0][1]), (e[1][0], e[1][1])]) for e in mu}
    cuts = [k for k in range(len(cyc))
            if frozenset([cyc[k][0][:2], cyc[(k + 1) % len(cyc)][0][:2]]) in broken]
    if not cuts:
        return [cyc]
    arcs = []
    for t, c in enumerate(cuts):
        nxt = cuts[(t + 1) % len(cuts)]
        length = (nxt - c) % len(cyc) or len(cyc)
        arcs.append([cyc[(c + 1 + s) % len(cyc)] for s in range(length)])
    return arcs


def count(mul, N, M, mu, w, fixed, F=()):
    n = len(mul)
    e_id = next(g for g in range(n) if all(mul[g][h] == h for h in range(n)))
    inv = [next(h for h in range(n) if mul[g][h] == e_id) for g in range(n)]
    V = np.zeros((n, n, n, n))
    for a, b, c, d in itertools.product(range(n), repeat=4):
        if mul[a][b] == mul[c][d]:
            V[a, b, c, d] = 1
    name = {}
    for k, (x, y) in enumerate(M):
        name[x] = name[y] = ("m", k)
    lab = lambda h: name.get(h, ("h",) + h)
    tensors = []
    for i in range(N):
        for j in range(N):
            tensors.append((V, [lab((i, j, s)) for s in "abcd"]))
    for k, (x, y) in enumerate(mu):
        tensors.append((1 - np.eye(n), [lab(x), lab(y)]))
    for x, y in F:
        tensors.append((1 - np.eye(n), [lab(x), lab(y)]))
    arcs = arcs_of(N, mu)
    for r, arc in enumerate(arcs):
        start = np.zeros(n)
        start[e_id] = 1
        tensors.append((start, [("p", r, 0)]))
        for s, (h, sign) in enumerate(arc):
            T = np.zeros((n, n, n))
            for p in range(n):
                for x in range(n):
                    T[p, x, mul[p][x if sign > 0 else inv[x]]] = 1
            tensors.append((T, [("p", r, s), ("h",) + h, ("p", r, s + 1)]))
        end = np.zeros(n)
        end[w[r]] = 1
        tensors.append((end, [("p", r, len(arc))]))
    for h, val in fixed.items():
        l = lab(h)
        new = []
        for arr, labs in tensors:
            labs = list(labs)
            while l in labs:
                k = labs.index(l)
                arr = np.take(arr, val, axis=k)
                labs.pop(k)
            new.append((arr, labs))
        tensors = new
    return contract(tensors)


def main():
    rng = random.Random(7)
    N = 4
    edges = lattice(N)
    for name, mul, trials in (("Z4", zn(4), 12), ("S3", s3(), 12)):
        n = len(mul)
        boundary = [e for e in edges if is_boundary(e, N)]
        inner = [e for e in edges if not is_boundary(e, N)]
        worst = 0.0
        for t in range(trials):
            mu = rng.sample(boundary, rng.choice([0, 1, 2, 3]))
            free = rng.choice(inner)
            M = [e for e in edges if e not in mu and e != free and rng.random() < 0.9]
            m = len(arcs_of(N, mu))
            base = None
            vals = []
            for _ in range(6):
                w = [rng.randrange(n) for _ in range(m)]
                vals.append(count(mul, N, M, mu, w, {}))
            # inclusion-exclusion prediction
            nvars = 4 * N * N
            pred = 0.0
            for r in range(len(mu) + 1):
                for R in itertools.combinations(mu, r):
                    pred += (-1) ** r * float(n) ** (nvars - len(M) - r - N * N - m)
            worst = max(worst, max(abs(v - pred) / pred for v in vals))
        print(name, "free inner edge: worst relative gap to the w-independent prediction", worst)
        # labels fixed at the vertex (1,1): the count must not depend on them
        others = [e for e in inner if all(end[:2] != (1, 1) for end in e)]
        spread = 0.0
        for t in range(trials):
            mu = rng.sample(boundary, rng.choice([0, 1, 2]))
            free = rng.choice(others)
            M = [e for e in edges if e not in mu and e != free and rng.random() < 0.9]
            m = len(arcs_of(N, mu))
            w = [rng.randrange(n) for _ in range(m)]
            vals = []
            while len(vals) < 5:
                a, b, c, d = (rng.randrange(n) for _ in range(4))
                if mul[a][b] != mul[c][d]:
                    continue
                fixed = {(1, 1, "a"): a, (1, 1, "b"): b, (1, 1, "c"): c, (1, 1, "d"): d}
                vals.append(count(mul, N, M, mu, w, fixed))
            spread = max(spread, (max(vals) - min(vals)) / max(vals))
        print(name, "labels fixed at (1,1), free edge elsewhere: worst relative spread", spread)
        # control: every non-boundary edge forced, so the count must depend on w
        M = [e for e in edges]
        vals = sorted({count(mul, N, M, [], [g], {}) for g in range(n)})
        print(name, "control, all edges forced, mu empty: distinct values over w =", vals)

    broken_inner_edges()


def broken_inner_edges():
    """The same independence when the edges of a set F are forced to disagree (negative edge weight)."""
    rng = random.Random(11)
    N = 4
    edges = lattice(N)
    for name, mul, trials in (("Z2", zn(2), 20), ("Z4", zn(4), 4), ("S3", s3(), 3)):
        n = len(mul)
        boundary = [e for e in edges if is_boundary(e, N)]
        inner = [e for e in edges if not is_boundary(e, N)]
        others = [e for e in inner if all(end[:2] != (1, 1) for end in e)]
        worst = spread = 0.0
        nonzero = compared = 0
        for t in range(trials):
            mu = rng.sample(boundary, rng.choice([0, 1, 2, 3]))
            free = rng.choice(inner)
            kind = {e: rng.choice("mmmmffo") for e in edges if e not in mu and e != free}
            M = [e for e, k in kind.items() if k == "m"]
            F = [e for e, k in kind.items() if k == "f"]
            m = len(arcs_of(N, mu))
            vals = [count(mul, N, M, mu, [rng.randrange(n) for _ in range(m)], {}, F) for _ in range(8)]
            nonzero += max(vals) > 0
            worst = max(worst, (max(vals) - min(vals)) / max(max(vals), 1))
        for t in range(trials):
            mu = rng.sample(boundary, rng.choice([0, 1, 2]))
            free = rng.choice(others)
            kind = {e: rng.choice("mmmmffo") for e in edges if e not in mu and e != free
                    and all(end[:2] != (1, 1) for end in e)}
            M = [e for e, k in kind.items() if k == "m"]
            F = [e for e, k in kind.items() if k == "f"]
            w = [rng.randrange(n) for _ in range(len(arcs_of(N, mu)))]
            vals = []
            while len(vals) < 5:
                a, b, c, d = (rng.randrange(n) for _ in range(4))
                if mul[a][b] != mul[c][d]:
                    continue
                fixed = {(1, 1, "a"): a, (1, 1, "b"): b, (1, 1, "c"): c, (1, 1, "d"): d}
                vals.append(count(mul, N, M, mu, w, fixed, F))
            if max(vals) > 0:
                compared += 1
                spread = max(spread, (max(vals) - min(vals)) / max(vals))
        print(name, "broken set F, free inner edge: worst relative spread over w", worst, "nonzero cases", nonzero)
        print(name, "broken set F, labels fixed at (1,1): worst spread", spread, "nonzero cases", compared)
        F = [e for i, e in enumerate(edges) if i % 3 == 0]
        M = [e for e in edges if e not in F]
        vals = sorted({count(mul, N, M, [], [g], {}, F) for g in range(n)})
        print(name, "control, every edge constrained: distinct values over w =", vals[:6])


main()
