"""Street trees (London plane), tree grilles and guards, flower planters.
Writes mesh/trees.msh (static: trunks, limbs, ironwork, planters) and the looping foliage meshes tree_near.msh, tree_a.msh, tree_b.msh
(twigs and leaves in a light breeze, tree base at the origin). scenes.py places them from TREES below."""

import os, numpy as np
from meshlib import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'mesh')
KH = 0.12
# foliage mesh, x, y, yaw of the model, start time in the loop
TREES = [
    ('tree_near', 5.3, -10.0, 0, 0.0),
    ('tree_a', 28.2, -10.0, 0, 1.1),
    ('tree_b', 43.6, -10.0, 0, 2.9),
    ('tree_a', 64.0, -10.0, 130, 3.7),
    ('tree_b', 82.0, -10.0, 215, 0.6),
]
PERIOD, STEPS = 5.0, (
    20,
    0,
)  # loop length (s); frames per loop near and far (30 m away the sway is under a pixel, so those crowns are still)
SUN = np.array([-0.58, 0.27, 0.77])
UP = np.array([0, 0, 1.0])


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


# ---------- noise (numpy value noise)
def h3(i, s):
    i = i.astype(np.int64)
    h = (i[..., 0] * 374761393 + i[..., 1] * 668265263 + i[..., 2] * 1274126177 + s * 974711) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 2246822519) & 0xFFFFFFFF
    return ((h ^ (h >> 13)) & 0xFFFFFFFF) / 2**32


def noise(p, s=0, o=3):
    r = 0
    a = 0.5
    t = 0
    for _ in range(o):
        i = np.floor(p)
        f = p - i
        f = f * f * (3 - 2 * f)
        for k in range(8):
            b = np.array([k & 1, k >> 1 & 1, k >> 2])
            r = r + a * h3(i + b, s) * np.prod(np.where(b, f, 1 - f), -1)
        t += a
        a *= 0.5
        p = p * 2.03 + 7.7
    return r / t


# ---------- triangulation of flat outlines (used once per leaf template)
def earclip(P):
    P = np.asarray(P, float)
    I = list(range(len(P)))
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    T = []
    if sum(P[i][0] * P[i - 1][1] - P[i - 1][0] * P[i][1] for i in I) > 0:
        I = I[::-1]
    while len(I) > 3:
        best = None
        for k in range(len(I)):
            a, b, c = I[k - 1], I[k], I[(k + 1) % len(I)]
            ar = cr(P[a], P[b], P[c])
            if ar <= 1e-9 or any(
                cr(P[a], P[b], P[q]) >= -1e-12
                and cr(P[b], P[c], P[q]) >= -1e-12
                and cr(P[c], P[a], P[q]) >= -1e-12
                for q in I
                if q not in (a, b, c)
            ):
                continue
            q = ar / (
                np.linalg.norm(P[a] - P[c]) ** 2
                + np.linalg.norm(P[a] - P[b]) ** 2
                + np.linalg.norm(P[b] - P[c]) ** 2
            )
            if best is None or q > best[0]:
                best = (q, k)
        k = best[1]
        T.append((I[k - 1], I[k], I[(k + 1) % len(I)]))
        I.pop(k)
    T.append(tuple(I))
    return T


def plane_leaf(lod):
    """five-lobed blade, base at the origin, tip at y=1. Returns 2-D points, triangles and a vein mask; the halves have their own midrib points so the fold stays crisp."""
    if lod == 0:
        mid = [(0, 0.05), (0, 0.36), (0, 0.68)]
        tip = (0, 1.02)
        up = [
            (0.045, 0.90),
            (0.13, 0.83),
            (0.12, 0.74),
            (0.235, 0.66),
            (0.185, 0.56),
            (0.19, 0.47),
        ]  # tip -> sinus
        lat = (0.60, 0.50)
        l0 = [(0.31, 0.53), (0.37, 0.60)]
        l1 = [(0.50, 0.38), (0.53, 0.27), (0.42, 0.24)]
        bas = (0.44, -0.02)
        b0 = [(0.45, 0.12)]
        b1 = [(0.30, -0.05), (0.22, -0.13), (0.09, -0.07)]
        lv = [(0.24, 0.25)]
        bv = [(0.19, 0.02)]
    else:
        mid = [(0, 0.05), (0, 0.5)]
        tip = (0, 1.02)
        up = [(0.20, 0.70), (0.18, 0.47)]
        lat = (0.58, 0.50)
        l0 = []
        l1 = [(0.42, 0.24)]
        bas = (0.42, -0.03)
        b0 = []
        b1 = [(0.12, -0.10)]
        lv = []
        bv = []
    regs = [
        mid + [tip] + up + l0 + [lat] + lv[::-1],
        [mid[0]] + lv + [lat] + l1 + b0 + [bas] + bv[::-1],
        [mid[0]] + bv + [bas] + b1,
    ]
    pts = []
    ix = {}
    tri = []
    for g in regs:
        loc = []
        for p in g:
            if p not in ix:
                ix[p] = len(pts)
                pts.append(p)
            loc.append(ix[p])
        tri += [tuple(loc[i] for i in t) for t in earclip(g)]
    P = np.array(pts, float)
    T = np.array(tri)
    vein = np.array([p in mid or p in lv or p in bv for p in pts], float)
    n = len(P)
    return np.vstack([P, P * [-1, 1]]), np.vstack([T, T[:, ::-1] + n]), np.tile(vein, 2)


def round_leaf(k=11):
    """scalloped, nearly round pelargonium leaf"""
    a = np.linspace(-2.85, 2.85, 2 * k + 1)
    r = 0.5 * (1 + 0.07 * np.cos(np.arange(2 * k + 1) * np.pi))
    P = np.vstack([np.stack([r * np.sin(a), 0.5 + r * np.cos(a)], 1)[::-1], [0, 0.42]])
    n = 2 * k + 1
    v = np.zeros(n + 1)
    v[n] = 1
    return P, np.array([(n, (i + 1), i) for i in range(n - 1)] + [(n, 0, n - 1)])[:, ::-1], v


def heart_leaf():
    P = np.array([(0, 0.08), (0.22, -0.04), (0.42, 0.10), (0.44, 0.34), (0.24, 0.66), (0, 1.0), (0, 0.5)])
    T = np.array([(0, 1, 2), (0, 2, 6), (2, 3, 6), (3, 4, 6), (4, 5, 6)])
    n = len(P)
    return np.vstack([P, P * [-1, 1]]), np.vstack([T, T[:, ::-1] + n]), np.tile([1, 0, 0, 0, 0, 0, 1.0], 2)


def blades(tpl, s, fold, droop, curl, wave, ph):
    """local vertices (n,k,3) of n leaves: x across, y along the midrib, z up through the upper face. Folded along the midrib, arching to the tip, lobes sagging, edges wavy."""
    P = tpl[0]
    x = P[:, 0][None]
    y = P[:, 1][None]
    f = lambda a: np.asarray(a)[:, None]
    ax = np.abs(x)
    z = (
        f(fold) * ax
        - f(curl) * (ax * 1.6) ** 2
        - f(droop) * y * np.abs(y)
        + f(wave) * np.sin(7 * y + 9 * ax * np.sign(x) + f(ph)) * ax
    )
    return (
        np.stack(
            [np.broadcast_to(x, z.shape), np.broadcast_to(y, z.shape) - 0.25 * f(droop) ** 2 * y**3, z], -1
        )
        * f(s)[..., None]
    )


# ---------- tapered limbs
def ribbon(path, r, n, bump=None):
    """rings (k,n,3) and normals along a path"""
    k = len(path)
    t = unit(np.gradient(path, axis=0))
    u = np.cross([0, 0, 1.0] if abs(t[0][2]) < 0.9 else [1.0, 0, 0], t[0])
    a = np.arange(n) * 2 * np.pi / n
    co = np.cos(a)[:, None]
    si = np.sin(a)[:, None]
    N = np.empty((k, n, 3))
    for i in range(k):
        u = u - t[i] * (u @ t[i])
        u = u / np.linalg.norm(u)
        N[i] = co * u + si * np.cross(t[i], u)
    P = path[:, None] + N * np.asarray(r)[:, None, None] * (
        1 if bump is None else bump(path[:, None] + N * np.asarray(r)[:, None, None], a)[..., None]
    )
    return P, N


def ringfaces(k, n):
    i, j = np.meshgrid(np.arange(k - 1), np.arange(n), indexing='ij')
    a = i * n + j
    b = i * n + (j + 1) % n
    c = b + n
    d = a + n
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def clip(v, n, f, q, level):
    """cut triangles along q=level; returns new v,n,q, faces above, faces below"""
    v = list(v)
    n = list(n)
    q = list(q)
    hi = []
    lo = []
    cache = {}

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache:
            t = (level - q[a]) / (q[b] - q[a])
            cache[k] = len(v)
            v.append(v[a] * (1 - t) + v[b] * t)
            n.append(n[a] * (1 - t) + n[b] * t)
            q.append(level)
        return cache[k]

    for t in f:
        s = [q[i] > level for i in t]
        c = sum(s)
        if c in (0, 3):
            (hi if c else lo).append(tuple(t))
            continue
        k = s.index(True) if c == 1 else s.index(False)
        a, b, e = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        p, r = cut(a, b), cut(a, e)
        x, y = (hi, lo) if c == 1 else (lo, hi)
        x.append((a, p, r))
        y += [(p, b, e), (p, e, r)]
    return (
        np.array(v),
        np.array(n),
        np.array(q),
        np.array(hi, int).reshape(-1, 3),
        np.array(lo, int).reshape(-1, 3),
    )


def bark(m, path, r, n, flare=False, seed=0, fine=True):
    """plane-tree bark: grey-brown plates that have flaked off in rounded patches to show olive and cream underneath"""
    ph = seed * 1.7

    def bump(p, a):
        b = 1 + 0.05 * (noise(p * [5, 5, 2.2], seed, 2) - 0.5)
        if flare:
            h = np.clip(p[..., 2] - KH, 0, 9)
            b = (
                b
                + (0.34 + 0.13 * np.cos(4 * a + ph) + 0.09 * np.cos(7 * a + 2 * ph)) * np.exp(-h / 0.11)
                + 0.05 * np.cos(3 * a + ph) * np.exp(-h / 0.6)
            )
        return b

    P, N = ribbon(path, r, n, bump)
    k = len(path)
    v = P.reshape(-1, 3)
    f = ringfaces(k, n)
    nn = vnormals(v, f)
    if not fine:
        m.add(v, f, 'tr_bark', n=nn)
        return
    q = noise(v * [11, 11, 6.5], seed + 5, 3) - 0.10 * np.clip(1 - (v[:, 2] - KH) / 0.7, 0, 1)
    v, nn, q, hi, lo = clip(v, nn, f, q, 0.545)
    q2 = noise(v * [10, 10, 6] + 31, seed + 9, 2)
    v, nn, _, cream, olive = clip(v, nn, hi, q2, 0.50)
    e = v - nn * 0.0018
    g = np.vstack([v, e])
    gn = np.vstack([nn, nn])
    o = len(v)  # fresh patches lie slightly below the old plates
    fs = [(lo, 'tr_bark'), (olive + o, 'tr_barko'), (cream + o, 'tr_barkc')]
    m.add(g, np.concatenate([a for a, _ in fs]), [b for a, b in fs for _ in range(len(a))], n=gn)


# ---------- growth
def grow(rng, h, avoid=(), na=3300, step=0.13, kill=0.215, crown=2.65):
    """space colonisation: trunk and scaffold limbs first, then shoots compete for light inside a lumpy crown with open gaps"""
    pos = []
    par = []

    def put(p, q):
        pos.append(np.asarray(p, float))
        par.append(q)
        return len(pos) - 1

    th = 2.55
    w = rng.uniform(0, 6, 2)
    last = -1
    trunk = []
    z = KH - 0.06
    while z < h * 0.64:
        t = z / h
        last = put(
            [
                0.05 * np.sin(1.1 * z + w[0]) * min(1, z) + 0.05 * t * z * 0.3,
                0.05 * np.sin(0.9 * z + w[1]) * min(1, z),
                z,
            ],
            last,
        )
        trunk.append(last)
        z += step
    for k in range(8):
        a = k * 2.39996 + w[0]
        z0 = th - 0.25 + 0.30 * k + rng.uniform(-0.06, 0.06)
        j = min(range(len(trunk)), key=lambda i: abs(pos[trunk[i]][2] - z0))
        q = trunk[j]
        el = np.radians(rng.uniform(33, 46) + 3 * k)
        d = np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
        for i in range(int((1.35 - 0.10 * k) / step)):
            d = unit(d + rng.normal(size=3) * 0.09 + [0, 0, 0.035])
            q = put(pos[q] + d * step, q)
    zc = (3.15 + h) / 2
    hz = (h - 3.15) / 2
    L = []
    for k in range(21):  # leafy masses on the crown surface, with gaps between them
        u = 1 - 2 * (k + 0.5) / 21
        a = k * 2.39996 + w[1]
        s = np.sqrt(1 - u * u)
        c = np.array(
            [
                s * np.cos(a) * crown * (0.80 if u > 0 else 0.92),
                s * np.sin(a) * crown * (0.80 if u > 0 else 0.92),
                zc + u * hz * 0.80,
            ]
        ) * rng.uniform(0.9, 1.08, 3)
        if rng.uniform() < 0.86:
            L.append((c, rng.uniform(0.62, 0.98)))
    A = []
    while len(A) < na:
        c, r = L[rng.integers(len(L))]
        p = c + unit(rng.normal(size=3)) * r * rng.uniform() ** (1 / 2.6) * [1, 1, 0.8]
        if (
            p[2] > 2.95
            and p[2] > 3.5 - 0.5 * p[0] * 0
            and p[1] > -2.75
            and not any(np.hypot(*(p[:2] - np.array(b[:2]))) < b[2] and p[2] < b[3] for b in avoid)
        ):
            A.append(p)
    A = np.array(A)
    P = np.array(pos)
    d = np.linalg.norm(A[:, None] - P[None], axis=2)
    ni = d.argmin(1)
    nd = d.min(1)
    kids = np.zeros(20000, int)
    for q in par:
        if q >= 0:
            kids[q] += 1
    for it in range(170):
        if not len(A):
            break
        new = []
        for q in np.unique(ni[nd < 1.5 + 0.02 * it]):
            s = A[(ni == q) & (nd < 1.5 + 0.02 * it)] - pos[q]
            g = unit(s).sum(0) / len(s)
            pd = unit(pos[q] - pos[par[q]]) if par[q] >= 0 else UP
            if kids[q] >= 3:
                continue
            e = unit(unit(g) + pd * 0.45 + rng.normal(size=3) * 0.16 + [0, 0, 0.04])
            kids[q] += 1
            new.append(put(pos[q] + e * step, q))
        if not new:
            break
        for q in new:
            e = np.linalg.norm(A - pos[q], axis=1)
            c = e < nd
            ni[c] = q
            nd[c] = e[c]
        k = nd > kill
        A = A[k]
        ni = ni[k]
        nd = nd[k]
    P = np.array(pos)
    Q = np.array(par)
    n = len(P)
    tips = np.zeros(n)
    for i in range(n - 1, -1, -1):  # parents always precede their children
        tips[i] = tips[i] or 1
        tips[i] += 0.08
        if Q[i] >= 0:
            tips[Q[i]] += tips[i]
    main = np.full(n, -1)
    for i in range(n):
        if Q[i] >= 0 and (main[Q[i]] < 0 or tips[i] > tips[main[Q[i]]]):
            main[Q[i]] = i
    for _ in range(3):
        a = (Q >= 0) & (main >= 0)
        S = P.copy()
        S[a] = 0.5 * P[a] + 0.25 * (P[Q[a]] + P[main[a]])
        P = S
    r0, rt = 0.0024, 0.122 * (h / 8.2)
    e = np.log(rt / r0) / np.log(tips[0])
    R = r0 * tips**e
    return P, Q, main, R


def chains(Q, main):
    """every branch as a list of nodes, beginning with the node of its parent branch"""
    for i in range(len(Q)):
        if Q[i] < 0 or main[Q[i]] != i:
            c = [i] if Q[i] < 0 else [Q[i], i]
            while main[c[-1]] >= 0:
                c.append(main[c[-1]])
            yield c


def spline(P, R, k):
    if k < 2 or len(P) < 3:
        return P, R
    n = len(P)
    t = np.linspace(0, n - 1, (n - 1) * k + 1)
    i = np.minimum(t.astype(int), n - 2)
    f = (t - i)[:, None]
    g = lambda j: P[np.clip(j, 0, n - 1)]
    a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
    return 0.5 * (
        (2 * b) + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3
    ), np.interp(t, np.arange(n), R)


def inframe(p):
    """is p inside the main camera's picture (render_all.py CAM), with a margin for swaying and the simple view model"""
    q = p - [0, 0.1, 1.6]
    a = np.radians(-24)
    d = q[:, 0] * np.cos(a) + q[:, 1] * np.sin(a)
    r = q[:, 0] * np.sin(a) - q[:, 1] * np.cos(a)
    t = np.tan(np.radians(37.5))
    return (r < d * t * 1.05 + 0.25) & (q[:, 2] < d * t * 9 / 16 * 1.05 + 0.25)


class Sway:
    """light breeze from behind the camera, sinusoids with whole numbers of cycles per loop"""

    def __init__(s, n):
        s.t = np.arange(n + 1)[:, None] / max(n, 1) * 2 * np.pi
        s.t[-1] = 0

    def gust(s, p):
        x = 0.35 * p[:, 0] + 0.12 * p[:, 1]
        return 0.5 + 0.32 * np.sin(s.t - x) + 0.18 * np.sin(2 * s.t - 1.7 * x + 1.3)

    def shift(s, p, a, f):
        """p (n,3) positions, a amplitudes (m), f (n,3) phases of the twig; returns (T,n,3)"""
        g = s.gust(p)
        w = g * 1.15 + 0.30 * np.sin(3 * s.t + f[:, 0])
        c = 0.55 * np.sin(2 * s.t + f[:, 1]) * (0.4 + 0.6 * g)
        v = 0.40 * np.sin(3 * s.t + f[:, 2]) * (0.3 + 0.7 * g) - 0.25 * g
        return np.stack([w - 0.12 * c, 0.25 * w + c, v], -1) * a[None, :, None]


def leaves(f, rng, lod, sw, LP, LD, LS, LO, sh, ctr):
    """LP foot of the petiole, LD its direction, LS blade length, LO outward direction, sh (T,n,3) sway of the foot"""
    U = rng.uniform
    m = len(LP)
    T = len(sw.t)
    tpl = plane_leaf(lod)
    loc = blades(
        tpl, LS, U(0.10, 0.42, m), U(0.02, 0.34, m), U(0.05, 0.30, m), U(0.02, 0.10, m), U(0, 6.3, m)
    )
    K = loc.shape[1]
    LT = tpl[1]
    loc[..., 0] = loc[..., 0] * U(0.88, 1.12, (m, 1)) + U(-0.10, 0.10, (m, 1)) * loc[..., 1]  # no two alike
    pl = LS * U(0.28, 0.55, m)
    mid = unit(LD + np.stack([0 * pl, 0 * pl, -U(0.15, 0.95, m)], 1))
    nr = UP * 0.75 + LO * 0.45 + SUN * 0.40 + rng.normal(size=(m, 3)) * 0.34
    nr = unit(nr - mid * (nr * mid).sum(1)[:, None])
    xa = np.cross(mid, nr)
    foot = LD * pl[:, None]  # blade frame: x across, mid along, nr up
    f0, f1, f2 = U(0, 6.3, (3, m))
    fa = np.radians(U(4, 13, m))
    g = sw.gust(LP) * 0.75 + 0.25
    roll = fa * g * (np.sin(4 * sw.t + f0) + 0.45 * np.sin(5 * sw.t + f1))
    nod = fa * 0.55 * g * np.sin(3 * sw.t + f2)
    lv = loc[:, :, 0:1] * xa[:, None] + loc[:, :, 1:2] * mid[:, None] + loc[:, :, 2:3] * nr[:, None]
    lf = (np.arange(m)[:, None, None] * K + LT[None]).reshape(-1, 3)
    ln = vnormals(lv.reshape(-1, 3), lf).reshape(m, K, 3)
    VL = np.empty((T, m, K, 3), 'f4')
    NL = np.empty((T, m, K, 3), 'f4')
    ft = np.empty((T, m, 3))

    def rot(v, ax, a):
        c = np.cos(a)[..., None]
        q = np.sin(a)[..., None]
        return v * c + np.cross(ax, v) * q + ax * (ax * v).sum(-1, keepdims=True) * (1 - c)

    for t in range(T):  # rock about the petiole, nod about the twig
        A = roll[t][:, None]
        B = nod[t][:, None]
        ft[t] = rot(foot, xa, nod[t]) + LP + sh[t]
        VL[t] = rot(rot(foot[:, None] + lv, LD[:, None], A), xa[:, None], B) + (LP + sh[t])[:, None]
        NL[t] = rot(rot(ln, LD[:, None], A), xa[:, None], B)
    if lod == 0:
        pr = np.array([[np.cos(a), np.sin(a)] for a in (0, 2.1, 4.2)])
        e1 = unit(np.cross(LD, UP + 0.01))
        e2 = np.cross(LD, e1)
        ring = pr[None, :, 0:1] * e1[:, None] + pr[None, :, 1:2] * e2[:, None]
        a = (LP[None] + sh)[:, :, None] + ring * 0.0013
        b = ft[:, :, None] + ring * 0.0010
        f.add(
            np.concatenate([a, b], 2).reshape(T, -1, 3),
            (np.arange(m)[:, None, None] * 6 + ringfaces(2, 3)[None]).reshape(-1, 3),
            'tr_petiole',
            n=np.concatenate([ring, ring], 1).reshape(-1, 3),
        )
    out = np.clip(((LP - ctr) * LO).sum(1) / 2.6, 0, 1)
    tone = np.clip(rng.normal(0.36, 0.15, m) + 0.16 * out, 0.03, 0.8)
    uv = np.stack(
        [
            tone[:, None] + 0.20 * tpl[2][None],
            np.repeat(np.clip(rng.normal(0.42, 0.22, m), 0, 1)[:, None], K, 1),
        ],
        -1,
    )
    mt = np.array(['tr_leaf', 'tr_leafl', 'tr_leafd', 'tr_leafy'])[
        np.searchsorted([0.56, 0.78, 0.975], U(0, 1, m) + 0.10 * (out - 0.6) * (U(0, 1, m) < 0.5))
    ]
    f.add(
        VL.reshape(T, -1, 3), lf, list(np.repeat(mt, len(LT))), uv=uv.reshape(-1, 2), n=NL.reshape(T, -1, 3)
    )
    vs = np.linalg.norm(np.diff(VL, axis=0), axis=-1) * (T - 1) / PERIOD if T > 1 else np.zeros(1)
    print(
        '  lod',
        lod,
        'leaves',
        m,
        'tris',
        len(lf),
        'speed m/s: mean %.3f 99%% %.3f max %.3f' % (vs.mean(), np.quantile(vs, 0.99), vs.max()),
    )


def tree(seed, h, lod, avoid, static, yaw, at, fn=None):
    """one tree: wood thicker than a pencil goes into `static` (at every (x,y,yaw) in at), twigs and leaves into the looping mesh fn"""
    rng = np.random.default_rng(seed)
    U = rng.uniform
    P, Q, main, R = grow(rng, h, avoid)
    W = Mesh()
    thin = 0.0062
    n = len(P)
    ns = STEPS[lod]
    sw = Sway(ns)
    s = np.zeros(n)
    root = np.arange(n)
    for i in range(n):
        if R[i] < thin and Q[i] >= 0:
            s[i] = s[Q[i]] + np.linalg.norm(P[i] - P[Q[i]])
            root[i] = root[Q[i]] if s[Q[i]] > 0 else i
    phase = U(0, 2 * np.pi, (n, 3))
    amp = lambda s: 0.040 * np.minimum(s / 0.8, 1.5) ** 1.5
    V = []
    B = []
    F = []
    off = 0
    SV = []
    SA = []
    SF = []
    SN = []  # twigs: vertices, amplitude, phase

    def twig(path, r, sp, ph, sides):
        nonlocal off
        p, nn = ribbon(path, r, sides)
        k = len(path)
        SV.append(p.reshape(-1, 3))
        SN.append(nn.reshape(-1, 3))
        SA.append(np.repeat(amp(sp), sides))
        SF.append(np.repeat(ph[None], k * sides, 0))
        F.append(ringfaces(k, sides) + off)
        off += k * sides

    for ci, c in enumerate(chains(Q, main)):
        p = P[c].copy()
        r = R[c].copy()
        cut = np.nonzero(r < thin)[0]
        k = len(c)
        if ci:
            rp = R[c[0]]
            d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            r[0] = r[1]
        big = r.max()
        e = (cut[0] if len(cut) else k - 1) + 1
        if e >= 2:
            m = (4 if big > 0.05 else 3 if big > 0.02 else 2) if lod == 0 else (2 if big > 0.02 else 1)
            q, rr = spline(p[:e], r[:e], m)
            if ci:
                dd = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
                rr = np.minimum(
                    rr * (1 + 0.75 * np.exp(-np.maximum(dd - 0.8 * rp, 0) / (0.9 * rp))), 0.93 * rp
                )  # branch collar
            N = (
                (56 if big > 0.09 else 28 if big > 0.045 else 14 if big > 0.018 else 8 if big > 0.01 else 6)
                if lod == 0
                else (28 if big > 0.09 else 12 if big > 0.03 else 6 if big > 0.012 else 5)
            )
            if ci == 0:
                q2 = np.linspace(0, 1, int(len(q) * (1.6 if lod == 0 else 0.8)))
                x = np.linspace(0, 1, len(q))
                q = np.stack([np.interp(q2, x, q[:, i]) for i in range(3)], 1)
                rr = np.interp(q2, x, rr)
            bark(W, q, rr, N, flare=ci == 0, seed=seed * 50 + ci, fine=big > 0.03)
        if e < k:
            b = max(e - 1, 0)
            twig(p[b:], r[b:], s[c[b:]] * (np.arange(k - b) > 0), phase[root[c[min(b + 1, k - 1)]]], 3)
    # leafy shoots on the thin wood
    ctr = np.array([0, 0, h * 0.58])
    LP = []
    LD = []
    LS = []
    LO = []
    LA = []
    LF = []
    kids = np.zeros(n, int)
    for i in range(1, n):
        kids[Q[i]] += 1
    todo = np.nonzero(R < thin * 1.25)[0]
    for i in np.concatenate([todo, todo[kids[todo] == 0]]):  # every tip carries two shoots
        end = kids[i] == 0
        if not end and U() > 0.62:
            continue
        pd = unit(P[i] - P[Q[i]])
        o = unit(P[i] - ctr)
        side = unit(np.cross(pd, rng.normal(size=3)))
        d = unit(pd + o * 0.3 + rng.normal(size=3) * 0.3) if end else unit(pd * 0.6 + side + o * 0.3)
        ln = U(0.18, 0.44) if end else U(0.08, 0.26)
        k = max(2, int(ln / 0.045))
        p = [P[i]]
        ss = [s[i]]
        st = ln / k
        ph = phase[root[i]] if s[i] > 0 else phase[i]
        for j in range(k):
            d = unit(d + [0, 0, -0.055 * (j + 1) * st / 0.045] + rng.normal(size=3) * 0.06)
            p.append(p[-1] + d * st)
            ss.append(ss[-1] + st)
        p = np.array(p)
        j = np.unique(np.r_[0:k:2, k])
        twig(p[j], np.linspace(min(R[i], 0.0024), 0.0011, k + 1)[j], np.array(ss)[j], ph, 3)
        ax = unit(np.cross(d, UP) + rng.normal(size=3) * 0.25)
        sg = 1 if U() < 0.5 else -1
        for j in range(1, k + 1):
            dj = unit(p[j] - p[j - 1])
            sg = -sg
            pt = unit(dj * (0.6 if j < k else 1.3) + ax * sg * 0.85 + UP * 0.18 + rng.normal(size=3) * 0.2)
            LP.append(p[j])
            LD.append(pt)
            LS.append(np.clip(rng.normal(0.128, 0.026), 0.06, 0.19) * (1 - 0.45 * (j / k) ** 3))
            LO.append(o)
            LA.append(ss[j])
            LF.append(ph)
    LP, LD, LS, LO, LA, LF = map(np.array, (LP, LD, LS, LO, LA, LF))
    f = Mesh()
    tw = np.concatenate(SV)
    f.add(
        tw[None] + sw.shift(tw, np.concatenate(SA), np.concatenate(SF)),
        np.concatenate(F),
        'tr_twig',
        n=np.concatenate(SN),
    )
    fine = (lod == 0) & inframe(LP + [*TREES[0][1:3], 0])
    print(
        fn, 'nodes', n, 'leaves', len(LP), 'fine', fine.sum(), 'twig tris', sum(map(len, F))
    )  # outside the picture the simple blade is enough
    for k, g in ((0, fine), (1, ~fine)):
        if g.any():
            leaves(f, rng, k, sw, LP[g], LD[g], LS[g], LO[g], sw.shift(LP[g], amp(LA[g]), LF[g]), ctr)
    f.save(os.path.join(OUT, fn + '.msh'))
    for x, y, w in at:
        static.merge(W, rotz(w), (x, y, 0))
        iron(static, x, y, rng)


# ---------- grille and guard
def iron(W, x, y, rng):
    z = KH + 0.004
    S = 0.62
    quad(W, (x - S, y - S, z), (x + S, y - S, z), (x + S, y + S, z), (x - S, y + S, z), 'tr_soil')
    t = KH + 0.016

    def ring(r0, r1, n=48):
        a = np.arange(n) * 2 * np.pi / n
        c = np.stack([np.cos(a), np.sin(a)], 1)
        lim = S / np.maximum(np.abs(c).max(1), 1e-9)
        P = np.stack(
            [
                np.c_[c * np.minimum(q, lim)[:, None] + [x, y], np.full(n, h)]
                for q, h in ((r0, z), (r0, t), (r1, t), (r1, z))
            ]
        )
        for i in range(3):
            grid(W, P[i : i + 2], 'tr_iron', closed_v=True, smooth=False)

    for r in np.arange(0.23, 0.60, 0.052):
        ring(r, r + 0.026)
    for k in range(16):
        a = k * np.pi / 8 + 0.02
        c, s = np.cos(a), np.sin(a)
        e = 0.60 / max(abs(c), abs(s))
        box(
            W,
            (0.23, -0.011, 0),
            (min(e, 0.80), 0.011, t - z),
            'tr_iron',
            R=rotz(np.degrees(a)),
            t=(x, y, z + 0.0005),
        )
    for a in range(4):
        box(W, (-S, -S, 0), (S, -S + 0.05, t - z + 0.002), 'tr_iron', R=rotz(90 * a), t=(x, y, z))
        R = rotz(90 * a)
        for j in range(3):
            box(
                W,
                (S - 0.30 + j * 0.07, S - 0.30 + j * 0.07 - 0.0, 0),
                (S - 0.27 + j * 0.07, S - 0.02, t - z),
                'tr_iron',
                R=R,
                t=(x, y, z),
            )  # corner bars
    # guard: slim uprights that bow out at the top, tied by three hoops
    n = 12
    for k in range(n):
        a = (k + 0.5) * 2 * np.pi / n
        h = np.array([0, 0.3, 0.9, 1.35, 1.55, 1.66, 1.70])
        q = np.array([0, 0, 0, 0, 0.015, 0.055, 0.085]) + 0.215
        tube(W, np.stack([x + np.cos(a) * q, y + np.sin(a) * q, t + h], 1), 0.0065, 'tr_iron', 8)
        sphere(W, (x + np.cos(a) * 0.30, y + np.sin(a) * 0.30, t + 1.70), 0.011, 'tr_iron', 6)
    for h in (0.16, 0.85, 1.42):
        lathe(
            W,
            [(0.206, t + h), (0.209, t + h), (0.209, t + h + 0.028), (0.206, t + h + 0.028), (0.206, t + h)],
            'tr_iron',
            48,
            c=(x, y, 0),
        )
    sc = rng.normal(size=(60, 2)) * 0.16
    sc = sc[np.hypot(*sc.T) > 0.19]  # litter: a few fallen leaves on and around the grille
    m = min(len(sc), 16)
    place(
        W,
        plane_leaf(1),
        np.c_[sc[:m] * [2.3, 2.0] + [x, y], np.full(m, t + 0.006)],
        rng.uniform(0, 6.3, m),
        rng.uniform(0.07, 0.13, m),
        rng.normal(size=(m, 3)) * 0.10 + UP,
        rng,
        ['tr_leafy', 'tr_leafb'],
        flat=True,
    )


def place(W, tpl, p, az, s, nr, rng, mats, flat=False, droop=None):
    m = len(p)
    nr = unit(nr)
    d = np.stack([np.cos(az), np.sin(az), 0 * az if droop is None else -droop], 1)
    d = unit(d - nr * (d * nr).sum(1)[:, None])
    xa = np.cross(d, nr)
    U = rng.uniform
    l = blades(
        tpl,
        s,
        U(0.02, 0.12, m) if flat else U(0.08, 0.35, m),
        U(-0.1, 0.1, m) if flat else U(0.05, 0.35, m),
        U(-0.12, 0.02, m) if flat else U(0.0, 0.2, m),
        U(0.02, 0.08, m),
        U(0, 6.3, m),
    )
    K = l.shape[1]
    v = (
        p[:, None] + l[..., 0:1] * xa[:, None] + l[..., 1:2] * d[:, None] + l[..., 2:3] * nr[:, None]
    ).reshape(-1, 3)
    f = (np.arange(m)[:, None, None] * K + tpl[1][None]).reshape(-1, 3)
    uv = np.stack(
        [
            np.clip(rng.normal(0.42, 0.17, m), 0, 0.8)[:, None] + 0.18 * tpl[2][None],
            np.repeat(U(0.1, 0.8, m)[:, None], K, 1),
        ],
        -1,
    ).reshape(-1, 2)
    mm = rng.integers(len(mats), size=m)
    W.add(v, f, [mats[q] for q in np.repeat(mm, len(tpl[1]))], uv=uv, smooth=True)


# ---------- planters: pelargoniums above, ivy trailing over the edge
def planter(W, x, y, front, seed, l=1.4):
    """front: +1/-1, side (in y) that faces the footway"""
    rng = np.random.default_rng(seed)
    U = rng.uniform
    d = 0.25
    z0 = KH + 0.05
    ht = 0.44
    for k in range(4):  # boarded sides with corner posts and a capping rail
        a = z0 + k * ht / 4
        b = a + ht / 4 - 0.006
        box(W, (x + 0.02, y - d + 0.012, a), (x + l - 0.02, y + d - 0.012, b), 'tr_wood')
    for a in (x, x + l - 0.07):
        for b in (y - d, y + d - 0.07):
            box(W, (a, b, KH), (a + 0.07, b + 0.07, KH + 0.50), 'tr_wood')
    for a, b, c, e in (
        (x - 0.015, x + l + 0.015, y - d - 0.015, y - d + 0.055),
        (x - 0.015, x + l + 0.015, y + d - 0.055, y + d + 0.015),
        (x - 0.015, x + 0.055, y - d + 0.055, y + d - 0.055),
        (x + l - 0.055, x + l + 0.015, y - d + 0.055, y + d - 0.055),
    ):
        box(W, (a, c, KH + 0.495), (b, e, KH + 0.52), 'tr_wood')
    gz = KH + 0.497
    n = 24
    gx, gy = np.meshgrid(
        np.linspace(x + 0.05, x + l - 0.05, n), np.linspace(y - d + 0.05, y + d - 0.05, 9), indexing='ij'
    )
    g = np.stack([gx, gy, gz - 0.012 + 0.05 * noise(np.stack([gx * 9, gy * 9, 0 * gx], -1), seed)], -1)
    grid(W, g, 'tr_soil')
    col = ['tr_petr', 'tr_petp', 'tr_petw']
    rl = round_leaf()
    c1 = col[seed % 3]
    c2 = col[(seed + 1) % 3]
    for k in range(7):
        c = np.array(
            [x + 0.16 + (l - 0.32) * k / 6 + U(-0.04, 0.04), y + U(-0.07, 0.07) + 0.05 * (-1) ** k, gz]
        )
        m = int(U(34, 46))
        dr = unit(rng.normal(size=(m, 3)) * [1, 1, 0.55] + [0, 0, 0.5])
        dr[:, 2] = np.abs(dr[:, 2])
        p = c + [0, 0, 0.05] + dr * U(0.10, 0.21, (m, 1)) * [1, 0.95, 1.15]
        p[:, 2] = np.maximum(p[:, 2], gz + 0.03)
        for q in p[::2]:
            t = np.linspace(0, 1, 4)[:, None]
            tube(W, c * (1 - t) + q * t + [0, 0, 0.03] * np.sin(t * np.pi), 0.0018, 'tr_stem', 4, cap=False)
        s = U(0.045, 0.085, m)
        az = np.arctan2(dr[:, 1], dr[:, 0]) + rng.normal(size=m) * 0.5
        place(
            W,
            rl,
            p - np.c_[np.cos(az), np.sin(az), 0 * az] * s[:, None] * 0.4,
            az,
            s,
            UP * 0.9 + dr * 0.6 + SUN * 0.3 + rng.normal(size=(m, 3)) * 0.25,
            rng,
            ['tr_gerl', 'tr_gerl', 'tr_gerd'],
        )
        for _ in range(rng.integers(5, 8)):  # umbels: a ball of five-petalled florets on a bare stem
            a = U(0, 6.3)
            top = c + [0.13 * np.cos(a) * U(0.3, 1.2), 0.11 * np.sin(a) * U(0.3, 1.2), U(0.25, 0.36)]
            t = np.linspace(0, 1, 6)[:, None]
            tube(W, c * (1 - t) + top * t + [0, 0, 0.05] * np.sin(t * np.pi), 0.0022, 'tr_stem', 5, cap=False)
            fl = int(U(16, 26)) if U() < 0.85 else 7
            R = U(0.030, 0.042) * (1 if fl > 7 else 0.6)
            i = np.arange(fl) + 0.5
            u = 1 - 1.45 * i / fl
            e = np.stack([np.sqrt(1 - u * u) * np.cos(i * 2.4), np.sqrt(1 - u * u) * np.sin(i * 2.4), u], 1)
            fp = top + e * R + rng.normal(size=(fl, 3)) * 0.002
            for w in fp:
                tube(W, [top - [0, 0, 0.004], (top + w) / 2, w], 0.0008, 'tr_stem', 3, cap=False)
            q = (
                np.array(
                    [
                        (0, 0, 0),
                        (-0.0035, 0.006, 0.0015),
                        (-0.0050, 0.0115, 0.0010),
                        (0, 0.0135, -0.0008),
                        (0.0050, 0.0115, 0.0010),
                        (0.0035, 0.006, 0.0015),
                    ]
                )
                * 1.12
            )
            T = np.array([(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4)])
            v = []
            ff = []
            e1 = unit(np.cross(e, [0.3, 0.2, 1]))
            e2 = np.cross(e, e1)
            for j in range(5):
                b = j * 2 * np.pi / 5 + U(0, 0.3)
                X = e1 * np.cos(b) + e2 * np.sin(b)
                Y = -e1 * np.sin(b) + e2 * np.cos(b)
                v.append(
                    fp[:, None]
                    + q[None, :, 0:1] * X[:, None]
                    + q[None, :, 1:2] * Y[:, None]
                    + q[None, :, 2:3] * e[:, None]
                )
                ff.append((np.arange(fl)[:, None, None] * 6 + T[None]).reshape(-1, 3) + j * fl * 6)
            W.add(
                np.concatenate([a.reshape(-1, 3) for a in v]),
                np.concatenate(ff),
                c1 if k % 3 else c2,
                uv=np.repeat(np.repeat(U(0.35, 0.65, (5 * fl, 1)), 6, 0), 2, 1),
                smooth=True,
            )
    for k in range(15):  # ivy
        a = np.array([x + U(0.04, l - 0.04), y + front * (d - 0.04), gz + 0.02])
        L = U(0.12, 0.36)
        t = np.linspace(0, 1, 14)[:, None]
        b = np.stack(
            [
                U(-0.10, 0.10) * t[:, 0] + 0.012 * np.sin(9 * t[:, 0] + U(0, 6)),
                front * (0.075 * np.minimum(1, t[:, 0] * 5)),
                np.where(t[:, 0] < 0.2, 0.02 * np.sin(t[:, 0] * 5 * np.pi), -(t[:, 0] - 0.2) * L / 0.8),
            ],
            1,
        )
        p = a + b
        tube(W, p, 0.0014, 'tr_stem', 4, cap=False)
        q = np.repeat(p[1:], 2, 0)
        m = len(q)
        place(
            W,
            heart_leaf(),
            q + rng.normal(size=(m, 3)) * 0.006,
            U(0, 6.3, m) if front == 0 else front * np.pi / 2 + rng.normal(size=m) * 1.1,
            U(0.022, 0.045, m) * np.linspace(1.15, 0.75, m),
            np.array([0, front * 0.9, 0.55]) + rng.normal(size=(m, 3)) * 0.28,
            rng,
            ['tr_ivy', 'tr_ivyd'],
            droop=U(0.4, 1.4, m),
        )


if __name__ == '__main__':
    W = Mesh()
    at = {}
    for k, x, y, w, _ in TREES:
        at.setdefault(k, []).append((x, y, w))
    # lamps and signs that the crowns must leave free: x,y offset, radius, height
    tree(3, 8.2, 0, [(-1.0, -4.1, 1.3, 5.3)], W, 0, at['tree_near'], 'tree_near')
    tree(8, 8.5, 1, [(2.3, 0.7, 0.85, 6.4)], W, 0, at['tree_a'], 'tree_a')
    tree(5, 8.1, 1, [], W, 0, at['tree_b'], 'tree_b')
    for i, (x, y, f) in enumerate(((9.6, 1.65, -1), (15.4, 1.65, -1), (12.0, -13.7, 1), (20.0, -13.7, 1))):
        planter(W, x, y, f, i)
    W.save(os.path.join(OUT, 'trees.msh'))
