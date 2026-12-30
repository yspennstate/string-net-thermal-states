"""Computes and draws ten of the figures of "Thermal states of string-net models".

    python make_figures.py            all figures
    python make_figures.py plane q0   the named ones

Writes fig_*.tex next to this file and records the numbers in figdata.json. Exact formulas,
a transfer matrix (scipy) and heat bath Monte Carlo with fixed seeds (numpy).
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
SQ = 3 + 2 * math.sqrt(2)
JC = 0.5 * math.log(1 + math.sqrt(2))
DATA = {}


# ---------------------------------------------------------------- the model

def qjh(n, K, beta):
    q = 1 + (n - 1) * math.exp(-beta * K)
    return q, 0.25 * math.log(q), 0.5 * math.log(math.expm1(beta) / (n * q * q))


def kstar(n):
    return math.log((n - 1) / (2 + 2 * math.sqrt(2))) / math.log(1 + SQ ** 2 * n)


def line_point(n, q):
    """(K, beta, m, jump of the energy) at the point of the transition line with this q"""
    K = math.log((n - 1) / (q - 1)) / math.log(1 + n * q * q)
    beta = math.log(1 + n * q * q)
    m = max(0.0, 1 - 16 * q * q / (q - 1) ** 4) ** 0.125
    return K, beta, m, m * (1 + 1 / (n * q * q) + 2 * K * (1 - 1 / q))


def onsager_pressure(J):
    """limit of ln Z per spin of the isotropic Ising model without field"""
    kappa = 2 * math.sinh(2 * J) / math.cosh(2 * J) ** 2
    M = 200000
    phi = (np.arange(M) + 0.5) * math.pi / M
    integrand = np.log((1 + np.sqrt(1 - (kappa * np.sin(phi)) ** 2)) / 2)
    return math.log(2 * math.cosh(2 * J)) + 0.5 * float(integrand.mean())


# ---------------------------------------------------------------- drawing

class Plot:
    def __init__(self, x0, y0, w, h, xlim, ylim, xlog=False, ylog=False):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog
        self.out = []

    @staticmethod
    def frac(v, lim, log):
        a, b = lim
        return math.log(v / a) / math.log(b / a) if log else (v - a) / (b - a)

    def X(self, x):
        return self.x0 + self.w * self.frac(x, self.xlim, self.xlog)

    def Y(self, y):
        return self.y0 + self.h * self.frac(y, self.ylim, self.ylog)

    def axes(self, xticks, yticks, xlabel, ylabel, gap=1.0):
        o = self.out
        o.append(r"\draw (%.3f,%.3f) rectangle (%.3f,%.3f);" % (self.x0, self.y0, self.x0 + self.w, self.y0 + self.h))
        for v, lab in xticks:
            o.append(r"\draw (%.3f,%.3f) -- ++(0,-0.07) node[below,font=\scriptsize] {%s};" % (self.X(v), self.y0, lab))
        for v, lab in yticks:
            o.append(r"\draw (%.3f,%.3f) -- ++(-0.07,0) node[left,font=\scriptsize] {%s};" % (self.x0, self.Y(v), lab))
        o.append(r"\node[font=\small] at (%.3f,%.3f) {%s};" % (self.x0 + self.w / 2, self.y0 - 0.72, xlabel))
        o.append(r"\node[font=\small,rotate=90] at (%.3f,%.3f) {%s};" % (self.x0 - gap, self.y0 + self.h / 2, ylabel))

    def inside(self, x, y):
        fx, fy = self.frac(x, self.xlim, self.xlog), self.frac(y, self.ylim, self.ylog)
        return -1e-9 <= fx <= 1 + 1e-9 and -1e-9 <= fy <= 1 + 1e-9

    def curve(self, points, style="thick"):
        runs, run = [], []
        for x, y in points:
            if (not self.xlog or x > 0) and (not self.ylog or y > 0) and self.inside(x, y):
                run.append("(%.3f,%.3f)" % (self.X(x), self.Y(y)))
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
        for r in runs:
            if len(r) > 1:
                self.out.append(r"\draw[%s] plot coordinates {%s};" % (style, " ".join(r)))

    def mark(self, x, y, style="black", r=1.7):
        self.out.append(r"\fill[%s] (%.3f,%.3f) circle (%.1fpt);" % (style, self.X(x), self.Y(y), r))

    def text(self, x, y, s, anchor="west"):
        self.out.append(r"\node[anchor=%s,font=\scriptsize] at (%.3f,%.3f) {%s};" % (anchor, self.X(x), self.Y(y), s))


def save(name, lines):
    body = "\\begin{tikzpicture}\n" + "\n".join(lines) + "\n\\end{tikzpicture}\n"
    with open(os.path.join(HERE, "fig_%s.tex" % name), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)


def num(v):
    return "$%g$" % v


# ---------------------------------------------------------------- 1. the (J, h) plane

def figure_plane():
    n = 24
    p = Plot(0, 0, 9.0, 6.2, (0.0, 1.4), (-1.5, 1.5))
    p.axes([(v, num(v)) for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4)],
           [(v, num(v)) for v in (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)], "$J$", "$h$")
    p.curve([(0, 0), (JC, 0)], "densely dashed,gray")
    p.curve([(JC, 0), (1.4, 0)], "line width=2.4pt,black!55")
    ks = kstar(n)
    styles = [(-0.1, "thick,blue!70!black", "$K=-0.1$"), (0.0, "thick,black", "$K=0$"),
              (ks, "thick,densely dashed,red!75!black", "$K=K_*$"), (0.5, "thick,densely dotted,black", "$K=0.5$"),
              (1.0, "thick,dash dot,green!40!black", "$K=1$")]
    for K, style, label in styles:
        pts = []
        for beta in np.concatenate([np.geomspace(0.002, 1, 300), np.linspace(1, 40, 4000)]):
            _, J, h = qjh(n, K, float(beta))
            pts.append((J, h))
        p.curve(pts, style)
        # label where the curve leaves the box through the top
        if K == 1.0:
            J, h = min((t for t in pts if t[1] >= -1.5), key=lambda t: t[1])
            p.text(J, -1.5, label, "south east")
        else:
            J, h = max((t for t in pts if t[1] <= 1.5), key=lambda t: t[1])
            p.text(J, 1.5, label, "south")
    p.mark(JC, 0, "black", 2.4)
    p.text(JC - 0.015, -0.04, "$J_c$", "north east")
    p.text(0.25 * math.log(n) - 0.015, -1.42, r"$J=\frac14\ln n$", "east")
    p.curve([(0.25 * math.log(n), -1.5), (0.25 * math.log(n), -1.38)], "thin")
    DATA["plane"] = {"n": n, "Kstar": ks, "Jc": JC}
    save("plane", p.out)


# ---------------------------------------------------------------- 2. K_*(n)

def figure_kstar():
    p = Plot(0, 0, 9.5, 5.2, (2, 100000), (-0.6, 1.1), xlog=True)
    ns = np.geomspace(2, 100000, 500)
    upper = " ".join("(%.3f,%.3f)" % (p.X(x), p.Y(kstar(x))) for x in ns)
    p.out.append(r"\fill[blue!12] (%.3f,%.3f) -- plot coordinates {%s} -- (%.3f,%.3f) -- cycle;"
                 % (p.X(2), p.Y(-0.5), upper, p.X(100000), p.Y(-0.5)))
    p.axes([(2, "$2$"), (10, "$10$"), (100, "$10^2$"), (1000, "$10^3$"), (10000, "$10^4$"), (100000, "$10^5$")],
           [(v, num(v)) for v in (-0.5, 0, 0.5, 1)], "order $n$ of the group", "$K$")
    p.curve([(2, 0), (100000, 0)], "densely dashed,gray")
    p.curve([(2, 1), (100000, 1)], "densely dashed,gray")
    p.curve([(2, -0.5), (100000, -0.5)], "gray")
    p.curve([(x, kstar(x)) for x in ns], "very thick")
    for n in (2, 6, 24, 60, 168):
        p.mark(n, kstar(n))
        p.text(2.15 if n == 2 else n, kstar(n) + (-0.015 if n == 2 else 0.03), "$%d$" % n,
               "north west" if n == 2 else "south east")
    p.text(90, -0.25, "a first-order transition at one temperature")
    p.text(2.2, 0.82, "one equilibrium state at every temperature")
    p.text(100000, 1.0, "$K=1$", "south east")
    DATA["kstar"] = {str(n): kstar(n) for n in (2, 3, 6, 24, 60, 168)}
    save("kstar", p.out)


# ---------------------------------------------------------------- 3. latent heat

def figure_latent():
    styles = {2: "thick,black", 6: "thick,densely dashed,blue!70!black", 24: "thick,densely dotted,black",
              168: "thick,dash dot,red!75!black"}
    a = Plot(0, 0, 5.2, 4.6, (-0.5, 0.45), (0, 1.8))
    b = Plot(7.0, 0, 5.2, 4.6, (-0.5, 0.45), (0, 15.5))
    a.axes([(v, num(v)) for v in (-0.5, -0.25, 0, 0.25)], [(v, num(v)) for v in (0, 0.5, 1, 1.5)],
           "$K$", r"jump $\Delta u$ of the energy")
    b.axes([(v, num(v)) for v in (-0.5, -0.25, 0, 0.25)], [(v, num(v)) for v in (0, 5, 10, 15)],
           "$K$", r"jump $\beta\,\Delta u$ of the entropy")
    DATA["latent"] = {}
    for n, style in styles.items():
        pu, ps = [], []
        for t in np.geomspace(1e-9, 400.0, 700):
            K, beta, m, du = line_point(n, SQ + float(t))
            pu.append((K, du))
            ps.append((K, beta * du))
        for t in np.geomspace(400.0, 1e9, 200):
            K, beta, m, du = line_point(n, SQ + float(t))
            pu.append((K, du))
            ps.append((K, beta * du))
        pu.insert(0, (kstar(n), 0.0))
        ps.insert(0, (kstar(n), 0.0))
        pu.append((-0.5, 0.0))
        limit = math.log(n * (n - 1) ** 2)
        ps.append((-0.5, limit))
        a.curve(pu, style)
        b.curve(ps, style)
        b.mark(-0.5, limit, "black", 1.4)
        DATA["latent"][str(n)] = {"limit": limit, "near_limit": ps[-2][1], "K_at_last": pu[-2][0]}
    for k, (n, style) in enumerate(styles.items()):
        a.out.append(r"\draw[%s] (%.2f,%.2f) -- ++(0.6,0) node[right,font=\scriptsize] {$n=%d$};"
                     % (style, 1.2 + 2.6 * k, 5.05, n))
    save("latent", a.out + b.out)


# ---------------------------------------------------------------- 4. correlations

def diagonal_correlation(J, N):
    """<s_00 s_NN> below the critical temperature, as a Toeplitz determinant"""
    k = math.sinh(2 * J) ** 2
    M = 1 << 15
    theta = 2 * math.pi * (np.arange(M) + 0.5) / M
    phi = np.sqrt((1 - np.exp(-1j * theta) / k) / (1 - np.exp(1j * theta) / k))
    coeff = {j: float(np.real(np.mean(phi * np.exp(-1j * j * theta)))) for j in range(-N + 1, N)}
    out = []
    for size in range(1, N + 1):
        mat = np.array([[coeff[i - j] for j in range(size)] for i in range(size)])
        out.append(float(np.linalg.det(mat)))
    return out


def figure_corr():
    n = 6
    p = Plot(0, 0, 9.5, 5.6, (1, 300), (1e-4, 1.0), xlog=True, ylog=True)
    p.axes([(v, num(v)) for v in (1, 3, 10, 30, 100, 300)],
           [(1e-4, "$10^{-4}$"), (1e-3, "$10^{-3}$"), (1e-2, "$10^{-2}$"), (1e-1, "$10^{-1}$"), (1, "$1$")],
           r"distance $|p-p'|$", r"$\omega(B_pB_{p'})-\omega(B_p)\,\omega(B_{p'})$", gap=1.2)
    # end point of the line: the critical Ising model
    beta_end = math.log(1 + n * SQ * SQ)
    factor = (math.exp(beta_end) / math.expm1(beta_end)) ** 2
    crit, c = [], 1.0
    logprod = 0.0
    for N in range(1, 201):
        # (2/pi)^N prod_{l<N} (1 - 1/(4 l^2))^(l - N)
        logc = N * math.log(2 / math.pi) - sum((N - l) * math.log1p(-1 / (4 * l * l)) for l in range(1, N))
        crit.append((N * math.sqrt(2), factor * math.exp(logc) / 4))
    for x, y in crit[:12] + crit[13::4]:
        p.mark(x, y, "black", 1.2)
    ref = crit[-1]
    p.curve([(x, ref[1] * (x / ref[0]) ** -0.25) for x in np.geomspace(1, 300, 60)], "densely dashed,gray")
    p.text(17, 0.3, r"end point of the line, $K=K_*(6)$: the slope is $-\frac14$", "south")
    # on the line: a pure phase
    beta = math.log(217)
    J = 0.25 * math.log(n)
    m = (1 - math.sinh(2 * J) ** -4) ** 0.125
    factor = (math.exp(beta) / math.expm1(beta)) ** 2
    pure = [(N * math.sqrt(2), factor * (v - m * m) / 4) for N, v in enumerate(diagonal_correlation(J, 90), start=1)]
    for x, y in pure[:12] + pure[13::3]:
        if y >= 1e-4:
            p.out.append(r"\draw[blue!70!black] (%.3f,%.3f) circle (1.3pt);" % (p.X(x), p.Y(y)))
    p.text(2.2, 0.00045, r"in the state $\omega_+$ or $\omega_-$ of $S_3$,", "west")
    p.text(2.2, 0.00022, r"$K=0$, $\beta=\ln217$ (circles)", "west")
    DATA["corr"] = {"N1_critical": crit[0][1], "N1_pure": pure[0][1], "m": m,
                    "toeplitz_last": pure[-1][1], "ratio_end": crit[-1][1] / (crit[-1][0] ** -0.25)}
    save("corr", p.out)


# ---------------------------------------------------------------- 5. finite widths

def transfer(L, J, h):
    """magnetisation and nearest neighbour correlation on the infinite cylinder of width L"""
    N = 1 << L
    spins = (((np.arange(N)[:, None] >> np.arange(L)) & 1) * 2 - 1).astype(np.int8)
    ring = (spins * np.roll(spins, -1, axis=1)).sum(axis=1).astype(float)
    mag = spins.sum(axis=1).astype(float)
    logd = J * ring + h * mag
    d = np.exp(0.5 * (logd - logd.max()))
    k = np.array([[1.0, math.exp(-2 * J)], [math.exp(-2 * J), 1.0]])

    def matvec(v):
        u = (d * np.ravel(v)).reshape((2,) * L)
        for axis in range(L):
            u = np.moveaxis(np.tensordot(k, u, axes=([1], [axis])), 0, axis)
        return d * u.ravel()

    op = LinearOperator((N, N), matvec=matvec, dtype=float)
    _, v = eigsh(op, k=1, which="LA", v0=np.ones(N), tol=1e-9)
    weight = v[:, 0] ** 2
    weight /= weight.sum()
    return float(weight @ mag) / L, float(weight @ ring) / L


def figure_curves():
    n, K = 6, 0.0
    star = math.log(217)
    a = Plot(0, 0, 5.2, 4.6, (star - 0.5, star + 0.5), (0, 1))
    b = Plot(7.0, 0, 5.2, 4.6, (star - 0.5, star + 0.5), (0, 0.85))
    ticks = [(5.0, "$5$"), (star, r"$\ln217$"), (5.8, "$5.8$")]
    a.axes(ticks, [(v, num(v)) for v in (0, 0.25, 0.5, 0.75, 1)], r"$\beta$", r"$\omega(B_p)$")
    b.axes(ticks, [(v, num(v)) for v in (0, 0.2, 0.4, 0.6, 0.8)], r"$\beta$", "probability of a broken edge")
    styles = {6: "thick,densely dotted,black", 10: "thick,densely dashed,blue!70!black", 14: "thick,black"}
    DATA["curves"] = {}
    for L, style in styles.items():
        pb, pe = [], []
        for beta in np.linspace(star - 0.5, star + 0.5, 41):
            beta = float(beta)
            q, J, h = qjh(n, K, beta)
            m, nn = transfer(L, J, h)
            pb.append((beta, math.exp(beta) / math.expm1(beta) * (1 + m) / 2))
            pe.append((beta, (1 - 1 / q) * (1 - 2 * m + nn) / 4))
        a.curve(pb, style)
        b.curve(pe, style)
        DATA["curves"][str(L)] = {"Bp_at_star_minus": pb[19][1], "Bp_mid": pb[20][1], "Bp_at_star_plus": pb[21][1]}
    # the exact values of the two states at the transition
    J = 0.25 * math.log(n)
    m = (1 - math.sinh(2 * J) ** -4) ** 0.125
    for sign in (1, -1):
        bp = (1 + 1 / 216) * (1 + sign * m) / 2
        a.mark(star, bp, "red!75!black", 2.2)
    nn = transfer_exact_nn(J)
    values = []
    for sign in (1, -1):
        e = (1 - 1 / 6) * (1 - 2 * sign * m + nn) / 4
        b.mark(star, e, "red!75!black", 2.2)
        values.append(e)
    for k, (L, style) in enumerate(styles.items()):
        a.out.append(r"\draw[%s] (%.2f,%.2f) -- ++(0.6,0) node[right,font=\scriptsize] {width $%d$};"
                     % (style, 1.4 + 3.0 * k, 5.05, L))
    DATA["curves"]["exact"] = {"m": m, "nn": nn, "broken_plus": values[0], "broken_minus": values[1],
                               "Bp_plus": (1 + 1 / 216) * (1 + m) / 2, "Bp_minus": (1 + 1 / 216) * (1 - m) / 2}
    save("curves", a.out + b.out)


def transfer_exact_nn(J):
    """nearest neighbour correlation of the infinite lattice: half the derivative of Onsager's pressure"""
    d = 1e-4
    return (onsager_pressure(J + d) - onsager_pressure(J - d)) / (2 * d) / 2


# ---------------------------------------------------------------- Monte Carlo

def cluster_samples(J, L, sign, sweeps, burn, rng, half):
    """Swendsen-Wang for the Ising model without field in an L x L square whose boundary spins are all
    equal to sign. Returns the last configuration and, per sweep, the magnetisation and the nearest
    neighbour correlation of the central (2 half) x (2 half) window."""
    N = L * L
    idx = np.arange(N).reshape(L, L)
    edge = np.concatenate([idx[0], idx[-1], idx[:, 0], idx[:, -1]])
    a = np.concatenate([idx[:-1].ravel(), idx[:, :-1].ravel(), edge])
    b = np.concatenate([idx[1:].ravel(), idx[:, 1:].ravel(), np.full(4 * L, N)])
    spins = np.full(N + 1, sign, dtype=np.int8)
    p = 1 - math.exp(-2 * J)
    window = slice(L // 2 - half, L // 2 + half)
    series = []
    for step in range(burn + sweeps):
        use = (spins[a] == spins[b]) & (rng.random(len(a)) < p)
        graph = coo_matrix((np.ones(int(use.sum()), dtype=np.int8), (a[use], b[use])), shape=(N + 1, N + 1))
        count, label = connected_components(graph, directed=False)
        new = (rng.integers(0, 2, size=count) * 2 - 1).astype(np.int8)
        new[label[N]] = sign
        spins = new[label]
        if step >= burn:
            win = spins[:N].reshape(L, L)[window, window].astype(float)
            series.append((win.mean(), 0.5 * ((win[1:] * win[:-1]).mean() + (win[:, 1:] * win[:, :-1]).mean())))
    return spins[:N].reshape(L, L), np.array(series)


def figure_samples():
    J, L = 0.25 * math.log(6), 192
    rng = np.random.default_rng(20261225)
    out, stats = [], {}
    for index, sign in enumerate((1, -1)):
        config, series = cluster_samples(J, L, sign, 2000, 200, rng, 32)
        batches = series.reshape(20, 100, 2).mean(axis=1)
        bp_b = (1 + 1 / 216) * (1 + batches[:, 0]) / 2
        br_b = (5 / 6) * (1 - 2 * batches[:, 0] + batches[:, 1]) / 4
        root = math.sqrt(len(batches))
        stats["plus" if sign > 0 else "minus"] = {
            "Bp": float(bp_b.mean()), "Bp_err": float(bp_b.std(ddof=1) / root),
            "broken": float(br_b.mean()), "broken_err": float(br_b.std(ddof=1) / root)}
        # picture of the central 20 x 20 plaquettes of the last configuration
        size = 20
        base = L // 2 - size // 2
        # one more ring of plaquettes, which decides the edges on the border of the picture
        T = config[base - 1:base + size + 1, base - 1:base + size + 1] > 0
        x0, c = index * 6.6, 0.3
        for i in range(size):
            for j in range(size):
                if T[i + 1, j + 1]:
                    out.append(r"\fill[blue!22] (%.2f,%.2f) rectangle ++(%.2f,%.2f);" % (x0 + i * c, j * c, c, c))
        closed, broken = [], []
        for horizontal in (True, False):
            for i in range(size if horizontal else size + 1):
                for j in range(size + 1 if horizontal else size):
                    if horizontal:
                        in_t = T[i + 1, j + 1] or T[i + 1, j]
                        a, b = (x0 + i * c, j * c), (x0 + (i + 1) * c, j * c)
                    else:
                        in_t = T[i + 1, j + 1] or T[i, j + 1]
                        a, b = (x0 + i * c, j * c), (x0 + i * c, (j + 1) * c)
                    is_broken = (not in_t) and rng.random() < 5 / 6
                    if is_broken:
                        u = (a[0] + 0.33 * (b[0] - a[0]), a[1] + 0.33 * (b[1] - a[1]))
                        v = (a[0] + 0.67 * (b[0] - a[0]), a[1] + 0.67 * (b[1] - a[1]))
                        broken.append("(%.3f,%.3f)--(%.3f,%.3f) (%.3f,%.3f)--(%.3f,%.3f)" % (a + u + v + b))
                    else:
                        closed.append("(%.3f,%.3f)--(%.3f,%.3f)" % (a + b))
        out.append(r"\draw[black!70,line width=0.45pt] " + " ".join(closed) + ";")
        out.append(r"\draw[red!80!black,line width=0.45pt] " + " ".join(broken) + ";")
        out.append(r"\node[font=\small] at (%.2f,-0.42) {%s};"
                   % (x0 + size * c / 2, r"a sample of $\omega_+$" if sign > 0 else r"a sample of $\omega_-$"))
    DATA["samples"] = stats
    save("samples", out)


def coupled_sweep(chains, J, field, rng):
    """one checkerboard heat bath sweep; all chains (samples, L+2, L+2) use the same random numbers"""
    L = chains[0].shape[1] - 2
    for a, b in ((0, 0), (1, 1), (0, 1), (1, 0)):
        u = rng.random((chains[0].shape[0], L // 2, L // 2), dtype=np.float32)
        with np.errstate(divide="ignore"):  # u = 0 gives -inf: the spin is set to +1 in every chain
            z = np.float32(0.5) * np.log(u / (1 - u)) - field[:, a::2, b::2]
        rows, cols = slice(1 + a, L + 1, 2), slice(1 + b, L + 1, 2)
        for s in chains:
            nb = (s[:, a:L:2, cols] + s[:, 2 + a:L + 2:2, cols] + s[:, rows, b:L:2] + s[:, rows, 2 + b:L + 2:2])
            s[:, rows, cols] = (np.float32(J) * nb > z).view(np.int8) * 2 - 1


def figure_disorder():
    n, J = 6, 0.25 * math.log(6)
    beta = math.log(217)
    plan = {8: (16, 2000), 16: (16, 2000), 32: (16, 2500), 64: (8, 4000), 96: (6, 6000)}
    sizes = tuple(plan)
    widths = (0.0, 0.1, 0.2, 0.4)
    DATA["disorder"] = {}
    results = {}
    for w in widths:
        results[w] = []
        for L in sizes:
            samples, sweeps = plan[L]
            rng = np.random.default_rng([20261225, int(1000 * w), L])
            zeta = 1 + w * (2 * rng.random((samples, L, L)) - 1)
            field = (0.5 * np.log(np.expm1(beta * zeta) / (n * 36))).astype(np.float32)
            plus = np.full((samples, L + 2, L + 2), 1, dtype=np.int8)
            minus = np.full((samples, L + 2, L + 2), -1, dtype=np.int8)
            lo, hi = L // 4, L - L // 4
            total, count = np.zeros(samples), 0
            start = time.time()
            for step in range(2 * sweeps):
                coupled_sweep((plus, minus), J, field, rng)
                if step >= sweeps and step % 10 == 0:
                    diff = plus[:, lo + 1:hi + 1, lo + 1:hi + 1] - minus[:, lo + 1:hi + 1, lo + 1:hi + 1]
                    total += diff.mean(axis=(1, 2))
                    count += 1
            per_sample = total / count
            err = float(per_sample.std(ddof=1) / math.sqrt(samples))
            results[w].append((L, float(per_sample.mean()), err))
            print("disorder", w, L, round(float(per_sample.mean()), 4), round(err, 4), int(time.time() - start),
                  flush=True)
        DATA["disorder"][str(w)] = results[w]
    draw_disorder()


def draw_disorder():
    """the picture, from the numbers recorded in DATA"""
    J = 0.25 * math.log(6)
    widths = (0.0, 0.1, 0.2, 0.4)
    results = {w: DATA["disorder"][str(w)] for w in widths}
    sizes = [row[0] for row in results[0.0]]
    p = Plot(0, 0, 9.0, 5.4, (8, 96), (0, 2.0), xlog=True)
    p.axes([(L, "$%d$" % L) for L in sizes], [(v, num(v)) for v in (0, 0.5, 1, 1.5, 2)],
           r"side $\ell$ of the square", r"$\nu^+(\sigma_p)-\nu^-(\sigma_p)$")
    m = (1 - math.sinh(2 * J) ** -4) ** 0.125
    p.curve([(8, 2 * m), (96, 2 * m)], "densely dashed,gray")
    p.text(96, 2 * m, "$2m$", "south east")
    styles = {0.0: "thick,black", 0.1: "thick,densely dashed,blue!70!black", 0.2: "thick,densely dotted,black",
              0.4: "thick,dash dot,red!75!black"}
    for k, w in enumerate(widths):
        p.curve([(L, v) for L, v, _ in results[w]], styles[w])
        for L, v, err in results[w]:
            p.mark(L, v, "black", 1.5)
            p.out.append(r"\draw[thick] (%.3f,%.3f) -- (%.3f,%.3f);"
                         % (p.X(L), p.Y(max(v - err, 0)), p.X(L), p.Y(v + err)))
        p.out.append(r"\draw[%s] (%.2f,%.2f) -- ++(0.6,0) node[right,font=\scriptsize] {$w=%g$};"
                     % (styles[w], 0.2 + 2.3 * k, 5.75, w))
    save("disorder", p.out)


# ---------------------------------------------------------------- 8. q_0

def q0_su2(k):
    return 2 / (k + 2) / math.tan(math.pi / (2 * (k + 2))) ** 2


def figure_q0():
    inv = [1, 1]
    for m in range(1, 70):
        inv.append(inv[m] + m * inv[m - 1])
    q0_sn = {n: inv[n] ** 2 / math.factorial(n) for n in range(2, 70)}
    a = Plot(0, 0, 5.2, 4.8, (1, 20000), (1, 30000), xlog=True, ylog=True)
    b = Plot(7.0, 0, 5.2, 4.8, (0, 50), (1, 30000), ylog=True)
    yt = [(1, "$1$"), (10, "$10$"), (100, "$10^2$"), (1000, "$10^3$"), (10000, "$10^4$")]
    a.axes([(1, "$1$"), (10, "$10$"), (100, "$10^2$"), (1000, "$10^3$"), (10000, "$10^4$")], yt,
           r"level $k$ of $SU(2)_k$", "$q_0$")
    b.axes([(v, num(v)) for v in (0, 10, 20, 30, 40, 50)], yt, r"$n$ for the representations of $S_n$", "$q_0$")
    for p in (a, b):
        p.curve([(p.xlim[0], 5300), (p.xlim[1], 5300)], "thick,densely dashed,red!75!black")
        p.curve([(p.xlim[0], SQ), (p.xlim[1], SQ)], "densely dotted,black")
    a.text(1.3, 5300, "$5300$", "south west")
    a.text(1500, SQ, r"$3+2\sqrt2$", "south west")
    a.curve([(float(k), q0_su2(k)) for k in np.unique(np.geomspace(1, 20000, 500).astype(int))], "very thick")
    a.mark(6537, q0_su2(6537), "black", 2)
    a.text(6537, q0_su2(6537), "$k=6537$", "south east")
    for n in range(2, 51):
        if q0_sn[n] <= 30000:
            b.mark(n, max(q0_sn[n], 1.0), "black", 1.1)
    b.mark(39, q0_sn[39], "red!75!black", 2)
    b.text(39, q0_sn[39], "$n=39$", "south east")
    DATA["q0"] = {"su2_6536": q0_su2(6536), "su2_6537": q0_su2(6537), "sn_38": q0_sn[38], "sn_39": q0_sn[39],
                  "sn_increasing": all(q0_sn[n + 1] > q0_sn[n] for n in range(2, 68)),
                  "su2_increasing": all(q0_su2(k + 1) > q0_su2(k) for k in range(1, 8000))}
    save("q0", a.out + b.out)


# ---------------------------------------------------------------- 9. the fourteen patterns

def figure_patterns():
    kinds = [
        ({(0, 0)}, "(i) one: $4$ patterns", r"$b_\xi\le q_0^{-1/2}$"),
        ({(0, 0), (1, 0)}, "(ii) two adjacent: $4$", r"$b_\xi\le|\mathcal I|^{1/(2N)}q_0^{-1/2}$"),
        ({(0, 0), (1, 1)}, "(iii) two opposite: $2$", r"$b_\xi\le|\mathcal I|^{1/N^2}q_0^{-1}$"),
        ({(0, 0), (1, 0), (0, 1)}, "(iv) three: $4$", r"$b_\xi\le|\mathcal I|^{1/N^2}q_0^{-1/2}$"),
    ]
    out = []
    c = 0.45
    for index, (block, title, bound) in enumerate(kinds):
        x0 = index * 3.55
        for i in range(6):
            for j in range(6):
                if (i % 2, j % 2) in block:
                    out.append(r"\fill[blue!25] (%.2f,%.2f) rectangle ++(%.2f,%.2f);" % (x0 + i * c, j * c, c, c))
        out.append(r"\draw[gray!70,shift={(%.2f,0)},step=%.2f] (0,0) grid (%.2f,%.2f);" % (x0, c, 6 * c, 6 * c))
        out.append(r"\draw[very thick] (%.2f,0) rectangle ++(%.2f,%.2f);" % (x0, 2 * c, 2 * c))
        out.append(r"\fill (%.2f,%.2f) circle (2pt);" % (x0 + c, c))
        out.append(r"\node[font=\scriptsize] at (%.2f,-0.32) {%s};" % (x0 + 3 * c, title))
        out.append(r"\node[font=\scriptsize] at (%.2f,-0.78) {%s};" % (x0 + 3 * c, bound))
    save("patterns", out)


# ---------------------------------------------------------------- 10. preparing a state

def figure_prepare():
    W, H = 5, 4
    T = {(1, 0), (1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2), (1, 3), (2, 3), (3, 3), (4, 0)}
    # distance of each plaquette of T to the complement, plaquettes outside the square included
    dist = {}
    frontier = [(x, y) for x in range(-1, W + 1) for y in range(-1, H + 1) if (x, y) not in T]
    seen = set(frontier)
    d = 0
    while frontier:
        d += 1
        new = []
        for x, y in frontier:
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nx, ny) in T and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    dist[(nx, ny)] = d
                    new.append((nx, ny))
        frontier = new
    rng = np.random.default_rng(3)
    edges = [((x, y), (x + 1, y), [(x, y - 1), (x, y)]) for x in range(W) for y in range(H + 1)]
    edges += [((x, y), (x, y + 1), [(x - 1, y), (x, y)]) for x in range(W + 1) for y in range(H)]
    broken = {(a, b) for a, b, faces in edges if not any(f in T for f in faces) and rng.random() < 0.8}
    out = []
    c = 0.78
    offsets = [(0, 4.7), (6.2, 4.7), (0, 0), (6.2, 0)]
    titles = ["1. sample $T$ from the Ising model", "2. draw the labels $c$",
              r"3. apply $U_p^{g}$, controlled by the ancillas", "4. clear the ancillas, farthest first"]
    for step, ((ox, oy), title) in enumerate(zip(offsets, titles)):
        for x, y in T:
            out.append(r"\fill[blue!18] (%.2f,%.2f) rectangle ++(%.2f,%.2f);" % (ox + x * c, oy + y * c, c, c))
        for a, b, _ in edges:
            p = (ox + a[0] * c, oy + a[1] * c)
            q = (ox + b[0] * c, oy + b[1] * c)
            if step >= 1 and (a, b) in broken:
                u = (p[0] + 0.35 * (q[0] - p[0]), p[1] + 0.35 * (q[1] - p[1]))
                v = (p[0] + 0.65 * (q[0] - p[0]), p[1] + 0.65 * (q[1] - p[1]))
                out.append(r"\draw[red!80!black,thick] (%.2f,%.2f)--(%.2f,%.2f) (%.2f,%.2f)--(%.2f,%.2f);"
                           % (p + u + v + q))
            else:
                out.append(r"\draw[gray!75] (%.2f,%.2f)--(%.2f,%.2f);" % (p + q))
        for x in range(W):
            for y in range(H):
                mx, my = ox + (x + 0.5) * c, oy + (y + 0.5) * c
                if step == 0:
                    out.append(r"\node[font=\scriptsize] at (%.2f,%.2f) {$%s$};" % (mx, my, "+" if (x, y) in T else "-"))
                if step == 2 and (x, y) in T:
                    out.append(r"\draw[blue!70!black,thick,->] (%.2f,%.2f) arc (0:320:%.2f);" % (mx + 0.24, my, 0.24))
                if step == 3 and (x, y) in T:
                    out.append(r"\node[font=\small] at (%.2f,%.2f) {$%d$};" % (mx, my, dist[(x, y)]))
        out.append(r"\node[font=\scriptsize] at (%.2f,%.2f) {%s};" % (ox + W * c / 2, oy - 0.35, title))
    DATA["prepare"] = {"max_distance": max(dist.values()), "T": len(T)}
    save("prepare", out)


FIGURES = {"plane": figure_plane, "kstar": figure_kstar, "latent": figure_latent, "corr": figure_corr,
           "curves": figure_curves, "samples": figure_samples, "disorder": figure_disorder, "q0": figure_q0,
           "patterns": figure_patterns, "prepare": figure_prepare}


def lower_priority():
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def main():
    lower_priority()
    names = sys.argv[1:] or list(FIGURES)
    path = os.path.join(HERE, "figdata.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            DATA.update(json.load(f))
    for name in names:
        FIGURES[name]()
        print("done", name, flush=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(DATA, f, indent=1)


if __name__ == "__main__":
    main()
