"""Checks of Section 8 for the Fibonacci category and its square.

1. The count of Lemma 8.1 on a sphere with g holes: the dimension of
   Hom(1, I(R^k1) x ... x I(R^kg)) in the Drinfeld centre Fib x Fib,
   computed from the fusion rules, against sum_chi f_chi^(g-2) r_chi^k.
2. Lemma 8.3 on the 4 x 4 torus: the law of the plaquette variables is
   reflection positive for reflections through plaquette centres.
"""
import functools
import itertools
import numpy as np

PHI = (1 + 5 ** 0.5) / 2
CHARS = [PHI, -1 / PHI]                      # value of the character on tau
F = [1 + c * c for c in CHARS]               # f_chi
Rv = [1 + c for c in CHARS]                  # r_chi = chi(1 + tau)

N = {0: np.array([[1, 0], [0, 1]]), 1: np.array([[0, 1], [1, 1]])}


def power_of_R(k):
    v = np.array([1, 0])
    for _ in range(k):
        v = (N[0] + N[1]) @ v
    return v


def induced(k):
    """multiplicities of the anyons (a, b) in I(R^k)"""
    v = power_of_R(k)
    return {(a, b): int(N[a][:, b] @ v) for a in (0, 1) for b in (0, 1)}


def centre_dim(ks):
    total = {(0, 0): 1}
    for k in ks:
        new = {}
        for (a, b), m in total.items():
            for (c, d), n in induced(k).items():
                for x in (0, 1):
                    for y in (0, 1):
                        w = m * n * N[a][x, c] * N[b][y, d]
                        if w:
                            new[(x, y)] = new.get((x, y), 0) + int(w)
        total = new
    return total.get((0, 0), 0)


def formula(ks):
    g, k = len(ks), sum(ks)
    return sum(f ** (g - 2) * r ** k for f, r in zip(F, Rv))


worst = 0.0
cases = 0
for g in (1, 2, 3, 4):
    for ks in itertools.product(range(4), repeat=g):
        d, p = centre_dim(ks), formula(ks)
        worst = max(worst, abs(d - p) / max(1, d))
        cases += 1
print("sphere with holes: %d cases, largest relative error %.1e" % (cases, worst))

L = 4
VERT = [(x, y) for x in range(L) for y in range(L)]


def edges_of(p):
    x, y = p
    a, b = (x, y), ((x + 1) % L, y)
    c, d = (x, (y + 1) % L), ((x + 1) % L, (y + 1) % L)
    return [frozenset((a, b, "h")), frozenset((c, d, "h")),
            frozenset((a, c, "v")), frozenset((b, d, "v"))]


PEDGES = [edges_of((x, y)) for x in range(L) for y in range(L)]


@functools.lru_cache(maxsize=None)
def components(mask):
    """size of tau and (V, E, T) for each component of its graph"""
    par = {v: v for v in VERT}

    def find(v):
        while par[v] != v:
            par[v] = par[par[v]]
            v = par[v]
        return v

    E = set()
    T = [i for i in range(L * L) if mask >> i & 1]
    for i in T:
        E.update(PEDGES[i])
    for e in E:
        u, v = [z for z in e if z != "h" and z != "v"]
        par[find(u)] = find(v)
    comp = {}
    for v in VERT:
        c = comp.setdefault(find(v), [0, 0, 0])
        c[0] += 1
    for e in E:
        u = [z for z in e if z != "h" and z != "v"][0]
        comp[find(u)][1] += 1
    for i in T:
        x, y = divmod(i, L)
        comp[find((x, y))][2] += 1
    return len(T), tuple(tuple(c) for c in comp.values())


def weight(mask, s, f, r):
    """sum over sigma of Theta(tau, sigma); tau is a bit mask"""
    size, comps = components(mask)
    out = np.exp(s * size)
    for V, Ec, Tc in comps:
        out *= sum(fi ** (Ec - V - Tc) * ri ** (4 * V - 2 * Ec) for fi, ri in zip(f, r))
    return out


def rp_min_eigen(s, f, r):
    W = np.array([weight(m, s, f, r) for m in range(1 << (L * L))])
    bit = lambda x, y: 1 << (x * L + y)
    fixed = [(x, y) for x in (0, 2) for y in range(L)]
    lowest = 1.0
    for fm in range(1 << len(fixed)):
        base = sum(bit(*fixed[j]) for j in range(len(fixed)) if fm >> j & 1)
        M = np.empty((16, 16))
        for a in range(16):
            ma = sum(bit(1, y) for y in range(L) if a >> y & 1)
            for b in range(16):
                mb = sum(bit(3, y) for y in range(L) if b >> y & 1)
                M[a, b] = W[base | ma | mb]
        assert np.allclose(M, M.T)
        ev = np.linalg.eigvalsh(M)
        lowest = min(lowest, ev[0] / ev[-1])
    return lowest


for copies, f, r in ((1, F, Rv),
                     (2, [a * b for a in F for b in F], [a * b for a in Rv for b in Rv])):
    for s in (-1.0, 1.5, 4.0):
        print("torus 4x4, %d copies, s=%.1f: smallest eigenvalue / largest = %.2e"
              % (copies, s, rp_min_eigen(s, f, r)))
