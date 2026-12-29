"""Clothed pedestrians and cyclists -> ../mesh/*.msh.  numpy only.   python3 people.py [name ...]
Anatomy: people_data.npz holds ten morphs of the CC0 (public domain) MakeHuman base mesh, its joints and skin weights.
Everything else (garments, hair, eyes, shoes, bags, bikes, gait) is generated here: garments are signed-distance fields
grown from the body on a voxel grid, polygonised with surface nets, wrinkled, cut to hems, then linear-blend skinned.
"""

import numpy as np, os, sys, time
from meshlib import Mesh, tube, lathe, disc, grid, box

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'mesh')
DATA = np.load(os.path.join(HERE, 'people_data.npz'))
BONES = [str(b) for b in DATA['bones']]
BI = {b: i for i, b in enumerate(BONES)}
NB = len(BONES)
VERB = 0
NT = 25
STRIDE = 1.4
A = lambda *x: np.array(x, float)


def nrm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def ss(a, b, x):
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def rot(ax, deg):
    a = np.radians(deg)
    x, y, z = nrm(ax)
    c, s = np.cos(a), np.sin(a)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


RX = lambda d: rot((1, 0, 0), d)
RY = lambda d: rot((0, 1, 0), d)
RZ = lambda d: rot((0, 0, 1), d)  # RY(+) pitches forward/down


def frame(d, h):
    d = nrm(d)
    h = nrm(h - d * (h @ d))
    return np.stack([d, h, np.cross(d, h)], 1)


def vn(v, f):
    """area weighted vertex normals, v (N,3) or (T,N,3)"""
    if v.ndim == 3:
        return np.stack([vn(x, f) for x in v])
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    g = np.cross(b - a, c - a)
    i = f.ravel()
    g = np.repeat(g, 3, 0)
    return nrm(np.stack([np.bincount(i, g[:, k], len(v)) for k in range(3)], 1))


# ---------------------------------------------------------------- noise
def _h(i, j, k, s):
    n = (i * 374761393 + j * 668265263 + k * 1274126177 + s * 974634777) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 16)) * 2246822519) & 0xFFFFFFFF
    return ((n ^ (n >> 13)) & 0xFFFF) / 32767.5 - 1


def noise(p, seed=0):
    """value noise in [-1,1], p (N,3)"""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                r = r + _h(i[:, 0] + a, i[:, 1] + b, i[:, 2] + c, seed) * (f[:, 0] if a else 1 - f[:, 0]) * (
                    f[:, 1] if b else 1 - f[:, 1]
                ) * (f[:, 2] if c else 1 - f[:, 2])
    return r


def ridge(p, seed=0):
    return (1 - np.abs(noise(p, seed)) * 1.6).clip(0, 1) ** 2  # rounded ridges separated by broad valleys


# ---------------------------------------------------------------- mesh utilities
def catmull(X, Q):
    """one Catmull-Clark step of features X (N,K) (first 3 = position) over quads Q"""
    n = len(X)
    F = X[Q].mean(1)
    E = np.stack([Q, np.roll(Q, -1, 1)], -1).reshape(-1, 2)
    fi = np.repeat(np.arange(len(Q)), 4)
    Es = np.sort(E, 1)
    key = Es[:, 0] * n + Es[:, 1]
    u, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    e = Es[first]
    m = len(u)
    fs = np.zeros((m, X.shape[1]))
    np.add.at(fs, inv, F[fi])
    mid = X[e].mean(1)
    inner = cnt == 2
    EP = np.where(inner[:, None], (X[e].sum(1) + fs) / 4, mid)
    val = np.bincount(e.ravel(), minlength=n).astype(float)
    R = np.zeros_like(X)
    np.add.at(R, e[:, 0], mid)
    np.add.at(R, e[:, 1], mid)
    R /= np.maximum(val, 1)[:, None]
    nf = np.bincount(Q.ravel(), minlength=n).astype(float)
    Fv = np.zeros_like(X)
    np.add.at(Fv, Q.ravel(), F[fi])
    Fv /= np.maximum(nf, 1)[:, None]
    vv = np.maximum(val, 3)[:, None]
    VP = (Fv + 2 * R + (vv - 3) * X) / vv
    be = e[~inner]
    bs = np.zeros_like(X)
    bc = np.zeros(n)
    np.add.at(bs, be[:, 0], X[be[:, 1]])
    np.add.at(bs, be[:, 1], X[be[:, 0]])
    np.add.at(bc, be.ravel(), 1)
    b = bc > 0
    VP[b] = np.where((bc[b] == 2)[:, None], 0.75 * X[b] + 0.125 * bs[b], X[b])
    ei = inv.reshape(-1, 4) + n
    c = np.arange(len(Q)) + n + m
    q = np.concatenate([np.stack([Q[:, k], ei[:, k], c, ei[:, (k - 1) % 4]], 1) for k in range(4)])
    return np.vstack([VP, EP, F]), q


def tris(Q):
    return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def compact(X, f):
    u = np.unique(f)
    r = np.full(len(X), -1)
    r[u] = np.arange(len(u))
    return X[u], r[f], u


def smooth_attr(W, f, it=4, lam=0.5):
    n = len(W)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    k = np.bincount(e[:, 0], minlength=n).astype(float)
    for _ in range(it):
        W = W + lam * (
            np.stack([np.bincount(e[:, 0], W[e[:, 1], c], n) for c in range(W.shape[1])], 1)
            / np.maximum(k, 1)[:, None]
            - W
        )
    return W


def clip(X, f, s, tag=None):
    """keep the part of triangle mesh (features X) with s>=0; returns X,f,(tag),ids of the vertices on the cut"""
    s = np.where(np.abs(s) < 1e-5, 1e-5, s)
    ins = s >= 0
    c = ins[f].sum(1)
    n = len(X)
    out = [f[c == 3]]
    tg = [tag[c == 3]] if tag is not None else None
    part = np.where((c == 1) | (c == 2))[0]
    if len(part) == 0:
        X2, f2, u = compact(X, out[0])
        return (X2, f2, tg[0] if tag is not None else None, np.zeros(0, int))
    g = f[part]
    cc = c[part]
    odd = np.where(cc[:, None] == 1, ins[g], ~ins[g])
    k = odd.argmax(1)
    r = np.arange(len(g))
    a = g[r, k]
    b = g[r, (k + 1) % 3]
    d = g[r, (k + 2) % 3]
    E = np.sort(np.concatenate([np.stack([a, b], 1), np.stack([a, d], 1)]), 1)
    u, inv = np.unique(E[:, 0] * n + E[:, 1], return_inverse=True)
    inv = inv.ravel()
    i, j = u // n, u % n
    t = (s[i] / (s[i] - s[j]))[:, None]
    N = X[i] * (1 - t) + X[j] * t
    ab = n + inv[: len(g)]
    ad = n + inv[len(g) :]
    o = cc == 1
    out += [np.stack([a, ab, ad], 1)[o], np.stack([ab, b, d], 1)[~o], np.stack([ab, d, ad], 1)[~o]]
    if tag is not None:
        tp = tag[part]
        tg += [tp[o], tp[~o], tp[~o]]
    X2, f2, uu = compact(np.vstack([X, N]), np.concatenate(out))
    return X2, f2, (np.concatenate(tg) if tag is not None else None), np.where(uu >= n)[0]


def bedges(f):
    """directed boundary edges"""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = e.max() + 1
    k = np.sort(e, 1)
    k = k[:, 0] * n + k[:, 1]
    u, inv, c = np.unique(k, return_inverse=True, return_counts=True)
    return e[c[inv.ravel()] == 1]


# ---------------------------------------------------------------- voxel fields
class Field:
    def __init__(s, lo, h, d):
        s.lo = np.asarray(lo, float)
        s.h = h
        s.d = d

    def __call__(s, p):
        q = (np.asarray(p, float) - s.lo) / s.h
        sh = np.array(s.d.shape)
        q = np.clip(q, 0, sh - 1.001)
        i = q.astype(int)
        f = q - i
        d = s.d
        r = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    r = r + d[i[..., 0] + a, i[..., 1] + b, i[..., 2] + c] * (
                        f[..., 0] if a else 1 - f[..., 0]
                    ) * (f[..., 1] if b else 1 - f[..., 1]) * (f[..., 2] if c else 1 - f[..., 2])
        return r

    def grad(s, p, e=None):
        e = e or s.h * 0.6
        return nrm(np.stack([s(p + np.eye(3)[k] * e) - s(p - np.eye(3)[k] * e) for k in range(3)], -1))

    def pts(s):
        return [
            s.lo[k] + s.h * np.arange(s.d.shape[k]).reshape([-1 if j == k else 1 for j in range(3)])
            for k in range(3)
        ]


def occupancy(v, f, lo, h, sh):
    """parity fill along z columns; returns bool grid"""
    nx, ny, nz = sh
    t = v[f]
    g = np.zeros((nx, ny, nz + 1), np.int32)
    a, b, c = (
        (t[:, k, :2] - lo[:2]) / h + 1e-4 * np.array([0.37, 0.61])
        if False
        else (
            (t[:, 0, :2] - lo[:2]) / h + 3.7e-5,
            (t[:, 1, :2] - lo[:2]) / h + 3.7e-5,
            (t[:, 2, :2] - lo[:2]) / h + 3.7e-5,
        )
    )
    ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    mn = np.ceil(np.minimum(np.minimum(a, b), c)).astype(int)
    mx = np.floor(np.maximum(np.maximum(a, b), c)).astype(int)
    w = (mx - mn + 1).clip(0)
    ok = (w[:, 0] > 0) & (w[:, 1] > 0) & (np.abs(ar) > 1e-12)
    idx = np.where(ok)[0]
    z = (t[:, :, 2] - lo[2]) / h
    W = w[idx]
    tot = W[:, 0] * W[:, 1]
    ti = np.repeat(idx, tot)
    o = np.arange(tot.sum()) - np.repeat(np.cumsum(tot) - tot, tot)
    wy = w[ti, 1]
    x = mn[ti, 0] + o // wy
    y = mn[ti, 1] + o % wy
    A_, B_, C_ = a[ti], b[ti], c[ti]
    l1 = ((x - A_[:, 0]) * (C_[:, 1] - A_[:, 1]) - (y - A_[:, 1]) * (C_[:, 0] - A_[:, 0])) / ar[ti]
    l2 = ((B_[:, 0] - A_[:, 0]) * (y - A_[:, 1]) - (B_[:, 1] - A_[:, 1]) * (x - A_[:, 0])) / ar[ti]
    k = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1) & (x >= 0) & (y >= 0) & (x < nx) & (y < ny)
    zz = z[ti, 0] * (1 - l1 - l2) + z[ti, 1] * l1 + z[ti, 2] * l2
    sg = np.where(ar[ti] > 0, -1, 1)
    zi = np.ceil(zz[k]).astype(int).clip(0, nz)
    np.add.at(g, (x[k], y[k], zi), sg[k])
    return np.cumsum(g, 2)[:, :, :nz] > 0


def edt(occ, h, R=14):
    """signed distance (inside negative) of a voxel set, exact within R voxels"""

    def one(m):
        d = np.where(m, 0, 1e6).astype(np.float32)
        for ax in range(3):
            o = d.copy()
            for k in range(1, R + 1):
                s = [slice(None)] * 3
                e = [slice(None)] * 3
                s[ax] = slice(k, None)
                e[ax] = slice(None, -k)
                s, e = tuple(s), tuple(e)
                np.minimum(o[s], d[e] + k * k, out=o[s])
                np.minimum(o[e], d[s] + k * k, out=o[e])
            d = o
        return np.sqrt(np.minimum(d, R * R))

    return (np.where(occ, 0.5 - one(~occ), one(occ) - 0.5) * h).astype(np.float32)


def blur(d, s):
    """gaussian blur, s in voxels"""
    r = int(np.ceil(s * 2.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    for ax in range(3):
        q = np.pad(d, [(r, r) if a == ax else (0, 0) for a in range(3)], mode='edge')
        n = d.shape[ax]
        o = 0
        for i, w in enumerate(k):
            o = (
                o + w * np.take(q, range(i, i + n), ax)
                if False
                else o
                + np.float32(w) * q[tuple(slice(i, i + n) if a == ax else slice(None) for a in range(3))]
            )
        d = o
    return d


def coarse(F, h):
    if h <= F.h:
        return F
    n = (np.array(F.d.shape) - 1) * F.h / h
    n = n.astype(int) + 1
    g = np.stack(np.meshgrid(*[F.lo[k] + h * np.arange(n[k]) for k in range(3)], indexing='ij'), -1).reshape(
        -1, 3
    )
    d = np.concatenate([F(g[i : i + 200000]) for i in range(0, len(g), 200000)])
    return Field(F.lo, h, d.reshape(n))


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def nets(F):
    """surface nets; returns vertices projected on the zero set and triangles (outward)"""
    d = F.d
    i = d < 0
    nx, ny, nz = d.shape
    cs = 0
    c = [(a, b, e) for a in (0, 1) for b in (0, 1) for e in (0, 1)]
    S = lambda q, t: q[t[0] : nx - 1 + t[0], t[1] : ny - 1 + t[1], t[2] : nz - 1 + t[2]]
    cnt = sum(S(i, t).astype(np.int8) for t in c)
    act = (cnt > 0) & (cnt < 8)
    I = np.argwhere(act)
    idx = np.full(act.shape, -1)
    idx[act] = np.arange(len(I))
    P = np.zeros((len(I), 3))
    n = np.zeros(len(I))
    D_ = {t: d[I[:, 0] + t[0], I[:, 1] + t[1], I[:, 2] + t[2]] for t in c}
    for t in c:
        for ax in range(3):
            if t[ax]:
                continue
            u = list(t)
            u[ax] = 1
            u = tuple(u)
            x, y = D_[t], D_[u]
            m = (x < 0) != (y < 0)
            w = x / np.where(m, x - y, 1)
            q = np.tile(np.array(t, float), (len(I), 1))
            q[:, ax] = w
            P[m] += q[m]
            n[m] += 1
    P = F.lo + F.h * (I + P / n[:, None])
    Q = []
    for ax in range(3):
        b, e = (ax + 1) % 3, (ax + 2) % 3
        s0 = [slice(None)] * 3
        s1 = [slice(None)] * 3
        s0[ax] = slice(None, -1)
        s1[ax] = slice(1, None)
        x, y = i[tuple(s0)], i[tuple(s1)]
        K = np.argwhere(x != y)
        K = K[(K[:, b] > 0) & (K[:, e] > 0) & (K[:, b] < d.shape[b] - 1) & (K[:, e] < d.shape[e] - 1)]
        up = x[K[:, 0], K[:, 1], K[:, 2]]
        g = lambda o1, o2: idx[tuple((K - np.eye(3, dtype=int)[b] * o1 - np.eye(3, dtype=int)[e] * o2).T)]
        q = np.stack([g(1, 1), g(0, 1), g(0, 0), g(1, 0)], 1)
        q[~up] = q[~up][:, ::-1]
        Q.append(q)
    Q = np.concatenate(Q)
    for _ in range(3):
        P = P - (F(P)[:, None] * F.grad(P)).clip(-F.h, F.h) * 0.8
    return P, tris(Q)


# ---------------------------------------------------------------- texture atlases
class Atlas:
    """a picture made of small tiles; UVs are kept in pixels until the size is known"""

    def __init__(s, name, W=2048):
        s.name = name
        s.W = W
        s.H = 0
        s.T = []
        s.sh = []

    def add(s, rgb):
        """rgb (nt,h,w,3) linear tiles -> pixel origins (nt,2)"""
        nt, h, w = rgb.shape[:3]
        if nt == 1:  # large pieces share shelves
            for k in s.sh:
                if h <= k[2] and w <= s.W - k[0]:
                    o = np.array([[k[0], k[1]]])
                    k[0] += w
                    s.T.append((rgb, o))
                    return o
            s.sh.append([w, s.H, int(h * 1.12)])
            o = np.array([[0, s.H]])
            s.H += int(h * 1.12)
            s.T.append((rgb, o))
            return o
        per = max(1, s.W // w)
        i = np.arange(nt)
        o = np.stack([(i % per) * w, s.H + i // per * h], 1)
        s.T.append((rgb, o))
        s.H += int(np.ceil(nt / per)) * h
        return o

    def uv(s, px):
        return np.stack([(px[:, 0] + 0.5) / s.W, 1 - (px[:, 1] + 0.5) / s.H], 1)

    def save(s):
        im = np.zeros((s.H, s.W, 3), 'u1')
        r = np.random.default_rng(0)
        for rgb, o in s.T:
            v = np.clip(rgb, 0, 1)
            v = np.where(v < 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055) * 255
            v = np.clip(v + r.random(v.shape), 0, 255).astype('u1')
            h, w = v.shape[1:3]
            per = s.W // w
            n = len(v)
            for a in range(0, n, per):
                b = v[a : a + per]
                x, y = o[a]
                im[y : y + h, x : x + w * len(b)] = b.transpose(1, 0, 2, 3).reshape(h, -1, 3)
        with open(os.path.join(OUT, s.name + '.ppm'), 'wb') as f:
            f.write(b'P6\n%d %d\n255\n' % (s.W, s.H))
            f.write(im.tobytes())


def ptex(at, X, G, fun, texel=0.0005, sizes=(4, 8, 16, 32, 48)):
    """per-quad texture. X (N,K) vertex features (first 3 = position), G (nq,m,m) vertex grids, fun(features)->rgb. Returns vertex ids, triangles, pixel uvs and the quad of each triangle"""
    m = G.shape[1]
    P = X[G][..., :3]
    c = m - 1
    L = (
        np.maximum(
            np.maximum(
                np.linalg.norm(P[:, c, 0] - P[:, 0, 0], axis=1),
                np.linalg.norm(P[:, c, c] - P[:, 0, c], axis=1),
            ),
            np.maximum(
                np.linalg.norm(P[:, 0, c] - P[:, 0, 0], axis=1),
                np.linalg.norm(P[:, c, c] - P[:, c, 0], axis=1),
            ),
        )
        / texel
    )
    k = np.searchsorted(np.array(sizes[:-1]) * 1.15, L)
    px = np.zeros((len(G), m, m, 2))
    F = []
    S = []
    for i, n in enumerate(sizes):
        q = np.where(k == i)[0]
        if len(q) == 0:
            continue
        t = np.linspace(0, c, n)
        j = np.minimum(t.astype(int), c - 1)
        B = np.zeros((n, m))
        B[np.arange(n), j] = 1 - (t - j)
        B[np.arange(n), j + 1] += t - j
        F.append(np.einsum('bj,qjik,ai->qbak', B, X[G[q]].transpose(0, 2, 1, 3), B).reshape(-1, X.shape[1]))
        S.append((q, n))
    C = np.concatenate(F)
    R = np.concatenate([fun(C[i : i + 200000]) for i in range(0, len(C), 200000)])
    e = 0
    g = np.arange(m) / c
    for q, n in S:
        o = at.add(R[e : e + len(q) * n * n].reshape(len(q), n, n, 3))
        e += len(q) * n * n
        px[q, ..., 0] = o[:, 0, None, None] + g[None, :, None] * (n - 1)
        px[q, ..., 1] = o[:, 1, None, None] + g[None, None, :] * (n - 1)
    I = np.arange(len(G) * m * m).reshape(-1, m, m)
    f = []
    own = []
    for a in range(c):
        for b in range(c):
            u = [I[:, a, b], I[:, a + 1, b], I[:, a + 1, b + 1], I[:, a, b + 1]]
            f += [np.stack([u[0], u[1], u[2]], 1), np.stack([u[0], u[2], u[3]], 1)]
            own += [np.arange(len(G))] * 2
    return G.reshape(-1), np.concatenate(f), px.reshape(-1, 2), np.concatenate(own)


def qgrid(Q):
    return np.stack([np.stack([Q[:, 0], Q[:, 3]], 1), np.stack([Q[:, 1], Q[:, 2]], 1)], 1)


def cgrid(Q, n, nx):
    """3x3 vertex grids of the quads Q after one catmull() step (n old vertices, nx new ones)"""
    m = nx - n - len(Q)
    E = np.sort(np.stack([Q, np.roll(Q, -1, 1)], -1).reshape(-1, 2), 1)
    u, inv = np.unique(E[:, 0] * n + E[:, 1], return_inverse=True)
    e = inv.reshape(-1, 4) + n
    c = np.arange(len(Q)) + n + m
    return np.stack(
        [
            np.stack([Q[:, 0], e[:, 3], Q[:, 3]], 1),
            np.stack([e[:, 0], c, e[:, 2]], 1),
            np.stack([Q[:, 1], e[:, 1], Q[:, 2]], 1),
        ],
        1,
    )


# ---------------------------------------------------------------- rig
PAR = {
    'hips': None,
    'spine1': 'hips',
    'spine2': 'spine1',
    'chest': 'spine2',
    'neck1': 'chest',
    'neck2': 'neck1',
    'head': 'neck2',
}
for s_ in 'LR':
    PAR.update(
        {
            'clav' + s_: 'chest',
            'uarm' + s_: 'clav' + s_,
            'farm' + s_: 'uarm' + s_,
            'ftwist' + s_: 'farm' + s_,
            'hand' + s_: 'farm' + s_,
            'thigh' + s_: 'hips',
            'shin' + s_: 'thigh' + s_,
            'foot' + s_: 'shin' + s_,
            'toe' + s_: 'foot' + s_,
        }
    )
    for k_ in range(1, 6):
        for j_ in range(1, 4):
            PAR[f'finger{k_}_{j_}{s_}'] = f'finger{k_}_{j_-1}{s_}' if j_ > 1 else 'hand' + s_
ORDER = list(PAR)


def ik(H, T, l1, l2, pole):
    d = T - H
    L = np.linalg.norm(d)
    m = min(L, (l1 + l2) * 0.9995)
    u = d / L
    a = (l1 * l1 - l2 * l2 + m * m) / (2 * m)
    p = nrm(pole - u * (pole @ u))
    return H + u * a + p * np.sqrt(max(l1 * l1 - a * a, 0)), H + u * m


class Rig:
    """rest joint positions; pose() returns per-bone (R,t) with x' = R x + t"""

    def __init__(s, J):
        s.J = J

    def fk(s, rl, root=A(0, 0, 0)):
        """rl: bone -> local rotation (rest world axes) or ('abs',R)"""
        R = {}
        P = {}
        for b in ORDER:
            p = PAR[b]
            q = rl.get(b)
            if p is None:
                R[b] = np.eye(3) if q is None else q
                P[b] = s.J[b] + root
                continue
            P[b] = P[p] + R[p] @ (s.J[b] - s.J[p])
            R[b] = R[p] if q is None else (q[1] if isinstance(q, tuple) else R[p] @ q)
        return R, P

    def mats(s, R, P):
        return np.stack([np.concatenate([R[b], (P[b] - R[b] @ s.J[b])[:, None]], 1) for b in BONES])

    def solve(s, pose):
        """pose: root, rl (local rotations of trunk, neck, clavicles, fingers), arm{L,R}=dict(u,f,hinge|wrist,pole ; hand,thumb), leg{L,R}=dict(ankle,foot(R),toe(deg),pole)"""
        J = s.J
        rl = dict(pose.get('rl', {}))
        root = pose.get('root', A(0, 0, 0))
        R, P = s.fk(rl, root)
        for S in 'LR':
            y = 1 if S == 'L' else -1
            a = pose.get('arm' + S)
            if a:
                sh, el, wr = J['uarm' + S], J['farm' + S], J['hand' + S]
                l1 = np.linalg.norm(el - sh)
                l2 = np.linalg.norm(wr - el)
                h0 = np.cross(el - sh, wr - el)
                if 'wrist' in a:
                    E, W = ik(
                        P['uarm' + S], np.asarray(a['wrist'], float), l1, l2, np.asarray(a['pole'], float)
                    )
                    u = E - P['uarm' + S]
                    f = W - E
                    h = np.cross(u, f)
                else:
                    u = nrm(a['u'])
                    f = nrm(a['f'])
                    h = np.asarray(a.get('hinge', np.cross(u, f)), float)
                Ru = frame(u, h) @ frame(el - sh, h0).T
                Rf = frame(f, h) @ frame(wr - el, h0).T
                kn = (J['finger2_1' + S] + J['finger3_1' + S] + J['finger4_1' + S]) / 3
                th0 = J['finger2_1' + S] - J['finger5_1' + S]
                hd = nrm(a.get('hand', f))
                Rh = frame(hd, np.asarray(a.get('thumb', (1, 0, 0)), float)) @ frame(kn - wr, th0).T
                ax = nrm(wr - el)
                rel = Rf.T @ Rh
                v = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
                w = 1 + np.trace(rel)
                tw = np.degrees(2 * np.arctan2(v @ ax, w))
                tw = (tw + 180) % 360 - 180
                rl['uarm' + S] = ('abs', Ru)
                rl['farm' + S] = ('abs', Rf @ rot(ax, tw * 0.2))
                rl['ftwist' + S] = ('abs', Rf @ rot(ax, tw * 0.65))
                rl['hand' + S] = ('abs', Rh)
            g = pose.get('leg' + S)
            if g:
                hp, kn, an = J['thigh' + S], J['shin' + S], J['foot' + S]
                l1 = np.linalg.norm(kn - hp)
                l2 = np.linalg.norm(an - kn)
                K, An = ik(
                    P['thigh' + S],
                    np.asarray(g['ankle'], float),
                    l1,
                    l2,
                    np.asarray(g.get('pole', (1, 0, 0)), float),
                )
                fw = np.asarray(g.get('pole', (1, 0, 0)), float)
                f0 = J['toe' + S] - an
                f0 = A(f0[0], f0[1], 0)
                Rf = lambda d, f: frame(d, np.cross(d, f))
                rl['thigh' + S] = ('abs', Rf(K - P['thigh' + S], fw) @ Rf(kn - hp, f0).T)
                rl['shin' + S] = ('abs', Rf(An - K, fw) @ Rf(an - kn, f0).T)
                rl['foot' + S] = ('abs', g['foot'])
                rl['toe' + S] = ('abs', g['foot'] @ RY(-g.get('toe', 0)))
        return s.fk(rl, root)


def skin(M, X, W):
    """M (B,3,4), X (N,3), W (N,B)"""
    T = np.tensordot(W, M, 1)
    return np.einsum('nij,nj->ni', T[:, :, :3], X) + T[:, :, 3]


def curl(deg, thumb=12, spread=0):
    """finger flexion about the local hand axes is resolved in Person.fingers"""
    return deg, thumb, spread


def lagged(v, w, per, w0, zeta):
    """what hangs follows its support like a damped pendulum (eigenfrequency w0 rad/s): solved exactly for the periodic motion v (T,N,3), so the loop stays seamless"""
    n = len(v) - 1
    j = np.where(w > 1e-3)[0]
    X = np.fft.rfft(v[:n, j], axis=0)
    om = 2 * np.pi * np.arange(len(X)) / per
    Hf = w0**2 / (w0**2 - om**2 + 2j * zeta * w0 * om)
    d = np.fft.irfft(X * (Hf - 1)[:, None, None], n, axis=0) * w[j][None, :, None]
    o = v.copy()
    o[:n, j] += d
    o[n] = o[0]
    return o


class Part:
    lag = None
    pre = None  # pre(ph) -> (vertices, normals or None) in the rest pose, for lids and eyes that move within the head

    def __init__(s, V, f, mat, W=None, N=None, uv=None, T=None, rm=None):
        s.rm = rm
        s.V = np.asarray(V, float)
        s.f = np.asarray(f, int).reshape(-1, 3)
        s.mat = mat
        s.W = W
        s.N = N
        s.uv = uv
        s.T = T


def m2part(m, W=None):
    """merge a meshlib.Mesh into one Part (keeps its normals)"""
    off = 0
    F = []
    V = np.concatenate(m.V)
    N = np.concatenate(m.N)
    U = np.concatenate(m.U)
    F = np.concatenate(m.F)
    M = np.concatenate(m.M)
    return Part(V, F, [m.names[i] for i in M], W, N, U)


# shortest loop period each mesh is played at (models/scenes.py): stride 1.4 m / speed, 5.34 m / 3.5 m/s for the bikes, 8 s standing
# LOOP: metres walked in one loop = strides per loop x stride length (scenes.py must play a walker at period LOOP/speed). The two who pass close by have
# two strides per loop, so that they can blink and glance; short people take shorter steps.
STRIDES = dict(ped_a=2, ped_f=2)
STEP = dict(ped_a=1.45, ped_b=1.34, ped_c=1.38, ped_d=1.40, ped_e=1.56, ped_f=1.18)
VMAX = dict(ped_a=1.4, ped_b=1.4, ped_c=1.4, ped_d=1.35, ped_e=1.5, ped_f=1.25)
LOOP = {k: round(STEP[k] * STRIDES.get(k, 1), 4) for k in STEP}
PERIOD = dict(
    {k: LOOP[k] / VMAX[k] for k in STEP}, cyc_a=5.34 / 3.5, cyc_b=5.34 / 3.5, stand_a=8.0, stand_b=8.0
)
BUILD = dict(
    ped_a=(0.017, 0, 1.0),
    ped_b=(0.008, 0, 1.01),
    ped_c=(0.012, 0, 0.98),
    ped_d=(0.006, 0.040, 0.99),
    ped_e=(0.020, 0, 1.045),
    ped_f=(0.012, 0.018, 0.985),
    cyc_a=(0.014, 0, 1.0),
    stand_a=(0.014, 0, 1.0),
)  # shoulders in (m), belly (m), scale
BASE = dict(driver_a='cyc_a', driver_b='stand_b')


class Person:
    def __init__(s, name):
        s.name = name
        s.per = PERIOD.get(name, 1.0)
        s.at = Atlas('skin_' + name)
        s.fab = {}
        base = BASE.get(name, name)
        s.V = DATA['v_' + base] / 16000.0
        s.Q = DATA['body'].astype(int)
        s.lash = DATA['lash'].astype(int)
        n = len(s.V)
        s.W = np.zeros((n, NB))
        np.put_along_axis(s.W, DATA['wi'].astype(int), DATA['wv'] / 65535.0, 1)
        jn = [str(x) for x in DATA['joints']]
        j = dict(zip(jn, DATA['j_' + base].astype(float)))
        s.er = float(DATA['j_' + base][-1, 0])
        J = {
            'hips': j['joint-pelvis'],
            'spine1': j['joint-spine-4'],
            'spine2': j['joint-spine-3'],
            'chest': j['joint-spine-2'],
            'neck1': j['joint-neck'],
            'neck2': lerp(j['joint-neck'], j['joint-head'], 0.5),
            'head': j['joint-head'],
        }
        for S in 'LR':
            k = 'joint-' + S.lower() + '-'
            J.update(
                {
                    'clav' + S: j[k + 'clavicle'],
                    'uarm' + S: j[k + 'shoulder'],
                    'farm' + S: j[k + 'elbow'],
                    'ftwist' + S: lerp(j[k + 'elbow'], j[k + 'hand'], 0.5),
                    'hand' + S: j[k + 'hand'],
                    'thigh' + S: j[k + 'upper-leg'],
                    'shin' + S: j[k + 'knee'],
                    'foot' + S: j[k + 'ankle'],
                    'toe' + S: (j[k + 'toe-1-1'] + j[k + 'toe-5-1']) / 2,
                }
            )
            for a in range(1, 6):
                for b in range(1, 4):
                    J[f'finger{a}_{b}{S}'] = j[f'{k}finger-{a}-{b}']
        bd = BUILD.get(name)
        if bd:  # shoulders narrower by sh (m) with the arms, belly, overall scale
            sh, bel, sc = bd
            zh, zs = J['hips'][2], J['uarmL'][2]

            def g(P):
                P = np.array(P, float)
                y = P[..., 1]
                up = ss(zh + 0.18, zs - 0.02, P[..., 2]) * ss(zs + 0.13, zs + 0.05, P[..., 2])
                P[..., 1] = y - np.sign(y) * sh * np.where(
                    np.abs(y) > 0.17, 1.0, ss(0.045, 0.17, np.abs(y)) * up
                )
                P[..., 0] += (
                    bel
                    * np.exp(-(((P[..., 2] - zh - 0.10) / 0.085) ** 2) - (P[..., 1] / 0.13) ** 2)
                    * ss(-0.02, 0.06, P[..., 0])
                )
                return P * sc

            s.V = g(s.V)
            J = {k: g(v) for k, v in J.items()}
            j = {k: g(v) if k != '' and np.ndim(v) == 1 and len(v) == 3 else v for k, v in j.items()}
            s.er *= sc
        s.J0 = J
        s.eye = {S: j['helper-' + S.lower() + '-eye'] for S in 'LR'}
        s.K = STRIDES.get(name, 1)
        s.stride = STEP.get(name, 1.4)
        s.nt = 1
        s.gaze = None
        s.blink = None
        s.H = s.V[np.unique(s.Q)][:, 2].max()
        s.parts = []

    def fingers(s, S, deg, thumb=10):
        """local rotations bending the fingers towards the palm; deg scalar or 4 values (index..little) of total bend per joint"""
        J = s.rig.J
        kn = J['finger3_1' + S] - J['hand' + S]
        side = J['finger2_1' + S] - J['finger5_1' + S]
        pal = np.cross(kn, side) * (1 if S == 'L' else -1)
        ax = nrm(np.cross(kn, pal))
        r = {}  # rotation about ax takes kn towards pal
        deg = np.broadcast_to(deg, 4)
        for a in range(2, 6):
            for b, w in ((1, 0.9), (2, 1.25), (3, 0.8)):
                r[f'finger{a}_{b}{S}'] = rot(ax, deg[a - 2] * w)
        m3 = nrm(J['finger3_2' + S] - J['finger3_1' + S])
        pn = nrm(pal)
        for a in (2, 4, 5):
            v = J[f'finger{a}_2{S}'] - J[f'finger{a}_1{S}']
            v = nrm(v - pn * (v @ pn))
            m = nrm(m3 - pn * (m3 @ pn))
            an = np.degrees(np.arcsin(np.clip(np.cross(v, m) @ pn, -1, 1)))
            r[f'finger{a}_1{S}'] = r[f'finger{a}_1{S}'] @ rot(pn, an * 0.75)
        tx = nrm(
            np.cross(
                J['finger1_3' + S] - J['finger1_2' + S],
                pal + 0.8 * (-side) / np.linalg.norm(side) * np.linalg.norm(pal),
            )
        )
        td = nrm(J['finger1_3' + S] - J['finger1_1' + S])
        r['finger1_1' + S] = rot(np.cross(td, nrm(kn)), 24)
        tx = r['finger1_1' + S] @ tx
        for b, w in ((1, 0.7), (2, 0.8), (3, 1.0)):
            r[f'finger1_{b}{S}'] = rot(tx, thumb * w) @ r['finger1_1' + S] if b == 1 else rot(tx, thumb * w)
        return r

    def handmarks(s):
        """per vertex: position along and across the finger nail, height above it, palm side (+1) or back (-1), nearness to a knuckle"""
        J = s.J0
        V = s.V
        N = vn(V, tris(s.Q))
        n = len(V)
        s.hm_ = np.zeros((n, 5))
        s.hm_[:, 0] = -1
        for S in 'LR':
            kn = J['finger3_1' + S] - J['hand' + S]
            side = nrm(J['finger2_1' + S] - J['finger5_1' + S])
            pal = nrm(np.cross(kn, side) * (1 if S == 'L' else -1))
            h = (
                s.W[
                    :,
                    [
                        i
                        for i, b in enumerate(BONES)
                        if (b.startswith('finger') or b == 'hand' + S) and b.endswith(S)
                    ],
                ].sum(1)
                > 0.5
            )
            s.hm_[h, 3] = N[h] @ pal
            for a in range(1, 6):
                o = J[f'finger{a}_3{S}']
                d = nrm(o - J[f'finger{a}_2{S}'])
                k = np.where(s.W[:, BI[f'finger{a}_3{S}']] > 0.55)[0]
                x = V[k] - o
                t = x @ d
                L = t.max()
                pd = (
                    pal
                    if a > 1
                    else nrm(
                        np.cross(nrm(np.cross(J['finger1_3' + S] - J['finger1_2' + S], pal - 0.8 * side)), d)
                    )
                )
                pd = nrm(pd - d * (pd @ d))
                l = np.cross(d, pd)
                s.hm_[k, 0] = t / L
                s.hm_[k, 1] = x @ l / 0.0068
                s.hm_[k, 2] = -(N[k] @ pd)
                for b in (1, 2, 3):
                    s.hm_[:, 4] = np.maximum(
                        s.hm_[:, 4],
                        np.exp(-((np.linalg.norm(V - J[f'finger{a}_{b}{S}'], axis=1) / 0.009) ** 2)) * h,
                    )

    def neutral(s, abd=27, elbow=16, legy=None):
        """re-pose from the A-pose into the pose the clothes are modelled in, and make that the new rest pose"""
        s.rig = Rig(s.J0)
        J = s.J0
        p = {'rl': {**s.fingers('L', (15, 19, 23, 26), 12), **s.fingers('R', (15, 19, 23, 26), 12)}}
        for S in 'LR':
            y = 1 if S == 'L' else -1
            a = np.radians(abd)
            e = np.radians(elbow)
            u = A(0, y * np.sin(a), -np.cos(a))
            f = A(np.sin(e), y * np.sin(a * 0.75) * np.cos(e), -np.cos(a * 0.75) * np.cos(e))
            p['arm' + S] = dict(u=u, f=f, hand=f + A(0.02, -y * 0.02, -0.1), thumb=(1, -y * 0.35, 0))
            an = J['foot' + S]
            p['leg' + S] = dict(ankle=an, foot=np.eye(3), pole=nrm(A(*(J['toe' + S] - an)[:2], 0)))
        s.handmarks()
        R, P = s.rig.solve(p)
        M = s.rig.mats(R, P)
        s.V = skin(M, s.V, s.W)
        s.J = dict(P)
        s.eye = {k: M[BI['head'], :, :3] @ v + M[BI['head'], :, 3] for k, v in s.eye.items()}
        s.rig = Rig(s.J)
        s.F = tris(s.Q)
        s.N = vn(s.V, s.F)

    def add(s, p):
        s.parts.append(p)
        return p

    def rigid(s, V, bone):
        W = np.zeros((len(V), NB))
        W[:, BI[bone]] = 1
        return W

    def weights(s, X, f=None, it=6, bones=None, k=8):
        """skin weights for garment points from the nearest body vertices"""
        ok = (
            np.array([b[:4] not in ('head', 'fing') for b in BONES])
            if bones is None
            else np.array([any(b.startswith(q) for q in bones) for b in BONES])
        )
        sel = np.where(s.W[:, ok].sum(1) > 0.5)[0]
        B = s.V[sel]
        WB = s.W[sel] * ok
        WB /= WB.sum(1, keepdims=True)
        out = np.zeros((len(X), NB))
        for i in range(0, len(X), 1500):
            x = X[i : i + 1500]
            d = (x**2).sum(1)[:, None] + (B**2).sum(1) - 2 * x @ B.T
            q = np.argpartition(d, k, 1)[:, :k]
            w = 1 / (np.take_along_axis(d, q, 1).clip(0) + 1e-4) ** 1.5
            w /= w.sum(1, keepdims=True)
            out[i : i + 1500] = np.einsum('nk,nkb->nb', w, WB[q])
        return smooth_attr(out, f, it) if f is not None else out

    def save(s, poses, extra=(), post=None, fn=None):
        """poses: list of pose dicts (len 1 or NT). extra: Parts already in world space (rigid or animated (T,N,3))"""
        Ms = [s.rig.mats(*s.rig.solve(p)) for p in poses]
        m = Mesh()
        s.Ms = Ms
        vm = (0, '')
        for q in s.parts:
            k = np.where(q.W.any(0))[0]
            B = (
                (q.W[:, k].astype('f4') @ np.stack(Ms, 1)[k].reshape(len(k), -1).astype('f4'))
                .reshape(len(q.V), len(Ms), 3, 4)
                .transpose(1, 0, 2, 3)
            )
            v = np.einsum('tnij,nj->tni', B[..., :3], q.V) + B[..., 3]
            n = None
            if q.pre and len(Ms) > 1:
                q_ = q.pre(np.arange(len(Ms)) / (len(Ms) - 1))
                v = np.einsum('tnij,tnj->tni', B[..., :3], q_[0]) + B[..., 3]
                n = nrm(np.einsum('tnij,tnj->tni', B[..., :3], q_[1])) if q_[1] is not None else None
            if q.lag and len(v) > 1:
                v = lagged(v, q.lag[0], s.per, *q.lag[1:])
            if q.T is not None:
                v = q.T(v, Ms)
            if n is not None:
                pass
            elif q.N is None:
                n = vn(v, q.f)
            else:
                n = nrm(np.einsum('tnij,nj->tni', B[..., :3], q.N))
            if len(v) > 1:
                v[-1] = v[0]
                n[-1] = n[0]
                sp = np.linalg.norm(np.diff(v, axis=0), axis=2).max() * (len(v) - 1) / s.per
                if sp > vm[0]:
                    vm = (sp, q.mat if isinstance(q.mat, str) else q.mat[0])
            if q.rm:
                i, f_, px = q.rm
                m.add(v[:, i], f_, q.mat, uv=s.at.uv(px), n=n[:, i])  # one copy of a vertex per texture tile
            else:
                m.add(v, q.f, q.mat, uv=q.uv if q.uv is None or np.ndim(q.uv) == 2 else None, n=n)
        for q in extra:
            m.add(q.V, q.f, q.mat, uv=q.uv, n=q.N if q.N is not None else vn(q.V, q.f))
        if VERB:
            for q in s.parts:
                print(
                    '   ',
                    q.mat if isinstance(q.mat, str) else q.mat[0],
                    len(q.f),
                    q.V.min(0).round(2),
                    q.V.max(0).round(2),
                )
        for q in extra:
            if np.ndim(q.V) == 3:
                vm = max(
                    vm, (np.linalg.norm(np.diff(q.V, axis=0), axis=2).max() * (len(q.V) - 1) / s.per, 'extra')
                )
        m.save(fn or os.path.join(OUT, s.name + '.msh'))
        s.at.save()
        print(
            f'   {s.name}: fastest point {vm[0]:.2f} m/s ({vm[1]}) at period {s.per:.3f} s; {os.path.getsize(os.path.join(OUT,s.name+".msh"))/1e6:.0f} MB, atlas {s.at.W}x{s.at.H}'
        )
        print('   *** TOO FAST ***' if vm[0] > 4.6 else '', end='')
        return m


def rhythm(p, blinks=(0.3,), gaze=lambda ph: (0 * ph, 0 * ph), down=(0.045, 0.11)):
    """blinks: times in the loop; gaze(ph)->(yaw,pitch) of the eyes in the head, degrees. Set before Head() is built"""
    per = p.per

    def blink(ph):
        c = 0 * ph
        for b in blinks:
            d = ((ph - b + 0.5) % 1 - 0.5) * per
            c = np.maximum(c, np.where(d < 0, ss(-down[0] * 2, 0, d), ss(down[1] * 2, 0, d)))
        return c

    p.blink = blink if blinks else None
    p.gaze = lambda ph: np.stack([np.broadcast_to(q, ph.shape) for q in gaze(ph)], 1)


# ---------------------------------------------------------------- gait
def pchip(x, y, q):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros(len(x))
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    ok = d[1:] * d[:-1] > 0
    m[1:-1] = np.where(
        ok,
        (w1 + w2)
        / np.where(ok, w1 / np.where(d[:-1] == 0, 1, d[:-1]) + w2 / np.where(d[1:] == 0, 1, d[1:]), 1),
        0,
    )
    m[0] = d[0]
    m[-1] = d[-1]
    i = np.clip(np.searchsorted(x, q, 'right') - 1, 0, len(h) - 1)
    t = (q - x[i]) / h[i]
    return (
        y[i] * (1 + 2 * t) * (1 - t) ** 2
        + h[i] * m[i] * t * (1 - t) ** 2
        + y[i + 1] * t * t * (3 - 2 * t)
        + h[i] * m[i + 1] * t * t * (t - 1)
    )


PK = np.array(
    [
        (0, -19),
        (0.045, -8),
        (0.09, 0),
        (0.28, 0),
        (0.36, 8),
        (0.44, 20),
        (0.50, 31),
        (0.56, 43),
        (0.62, 55),
        (0.68, 58),
        (0.76, 38),
        (0.84, 8),
        (0.92, -13),
        (0.97, -19),
        (1, -19),
    ],
    float,
)
TOE_OFF = 0.60


def gait(
    p,
    sole=0.026,
    look=(0, 0),
    glance=0.0,
    carry=(0, 0, 0),
    width=0.075,
    toeout=6,
    arms=(1, 1),
    abd=(8, 8),
    lean=2.5,
    elbow=(18, 18),
    bob=0.021,
    headpitch=0,
    x0=0.355,
    armpose=None,
    legcut=None,
    trunk=1.0,
    clav=6,
    sway=0.016,
    nod=1.0,
    curl=(4, 4),
    lagph=0.07,
    asym=0.0,
):
    """p.nt poses of p.K walking cycles; the stance foot is pinned to the ground which moves back p.stride per cycle.
    look: resting direction of the head (deg left, deg down), glance: amplitude of a slow turn over the loop, carry: habitual posture (stoop, side bend, shoulder raise)
    """
    STRIDE = p.stride
    NT = 24 * p.K + 1
    x0 = x0 * STRIDE / 1.4
    J = p.rig.J
    Ls = np.linalg.norm(J['shinL'] - J['thighL']) + np.linalg.norm(J['footL'] - J['shinL'])
    x0 = x0 * Ls / 0.91
    out = []
    feet = []
    fi = {}
    for S in 'LR':
        an = J['foot' + S]
        t = J['toe' + S] - an
        yr = np.degrees(np.arctan2(t[1], t[0]))
        y = 1 if S == 'L' else -1
        Y = RZ(y * toeout - yr)
        bl = Y @ t
        fi[S] = dict(
            Y=Y,
            heel=A(-0.052, 0, -an[2] - sole),
            ball=bl,
            bs=A(bl[0], bl[1], -an[2] - sole),
            tip=A(bl[0] + 0.085, bl[1], -an[2] - sole),
            az=an[2] + sole,
            y=y * width,
        )
    sole_ = {
        S: [
            (q_.V[k], q_.W[k][:, BI['toe' + S]])
            for q_ in p.parts
            if 'sole' in (q_.mat if isinstance(q_.mat, str) else q_.mat[0])
            for k in [q_.W[:, [BI['foot' + S], BI['toe' + S]]].sum(1) > 0.5]
            if k.any()
        ]
        for S in 'LR'
    }

    def ground(S, an, R, toe):
        """height of the lowest point of the shoe sole"""
        a, t = J['foot' + S], J['toe' + S]
        Rt = R @ RY(-toe)
        z = 1.0
        for V, w in sole_[S]:
            z = min(z, (an[2] + ((V - a) @ R[2]) * (1 - w) + w * ((t - a) @ R[2] + (V - t) @ Rt[2])).min())
        return z

    def foot(S, ph):
        an, R, toe, pit = foot_(S, ph)
        an = an.copy()
        g_ = ground(S, an, R, toe)
        an[2] += max(0, -g_)
        return an, R, toe, pit

    def foot_(S, ph):
        q = fi[S]
        ph %= 1
        pit = pchip(PK[:, 0], PK[:, 1], ph)

        def st(ph):
            pit = pchip(PK[:, 0], PK[:, 1], ph)
            o = A(x0 - STRIDE * ph, q['y'], q['az'])
            pv = q['heel'] if ph < 0.2 else q['ball']
            return o + pv - RY(pit) @ pv

        if ph <= TOE_OFF:
            an = st(ph)
            toe = pit if ph > 0.2 else 0
        else:
            e = 1e-3
            a, b = st(TOE_OFF), st(0.0)
            b = b + 0
            va = (st(TOE_OFF) - st(TOE_OFF - e)) / e
            vb = (st(e) - st(0)) / e
            h = 1 - TOE_OFF
            t = (ph - TOE_OFF) / h
            an = (
                a * (1 + 2 * t) * (1 - t) ** 2
                + h * va * t * (1 - t) ** 2
                + b * t * t * (3 - 2 * t)
                + h * vb * t * t * (t - 1)
            )
            an[2] = pchip(
                [TOE_OFF, 0.67, 0.75, 0.84, 0.92, 1],
                [a[2], a[2] + 0.022, a[2] - 0.015, q['az'] + 0.055, q['az'] + 0.035, b[2]],
                ph,
            )
            toe = pchip([TOE_OFF, 0.70, 0.8, 1], [55, 18, 4, 0], ph)
            low = min(
                (an + RY(pit) @ q['heel'])[2],
                (an + RY(pit) @ q['bs'])[2],
                (an + RY(pit) @ q['ball'] + RY(pit - toe) @ (q['tip'] - q['ball']))[2],
            )
            an[2] += max(0, 0.012 * np.sin(np.pi * t) - low)
        return an, RY(pit) @ q['Y'], toe, pit

    for i in range(NT):
        ph = i / 24
        lp = 2 * np.pi * i / (NT - 1)
        c = np.cos(2 * np.pi * ph)
        sn = np.sin(2 * np.pi * (ph - 0.05))
        k = trunk
        hips = RZ(-5 * c * k) @ RX(3 * sn * k) @ RY(lean * 0.4)
        rl = {
            'hips': hips,
            'spine1': RX(-1.6 * sn * k) @ RZ(3 * c * k) @ RY(lean * 0.3),
            'spine2': RX(-1.6 * sn * k) @ RZ(3.5 * c * k) @ RY(lean * 0.3),
            'chest': RX(-1 * sn * k) @ RZ(3.5 * c * k),
            'clavL': RX(-clav + carry[2]),
            'clavR': RX(clav - carry[2]),
            'neck1': RZ(-2.5 * c * k) @ RY(headpitch * 0.3 - lean * 0.3),
            'neck2': RZ(-1.5 * c * k),
            'head': RZ(-1 * c * k) @ RY(headpitch * 0.7 - lean * 0.3),
        }
        pose = dict(rl=rl, root=A(0, sway * sn, 0))
        c2 = np.cos(4 * np.pi * (ph - 0.08))
        rl['spine2'] = rl['spine2'] @ RY(-0.9 * c2 * k)
        rl['neck1'] = rl['neck1'] @ RY(0.5 * c2 * k)
        rl['head'] = (
            rl['head'] @ RY((0.4 * k - 0.9 * nod) * c2) @ RX(1.0 * sn * k)
        )  # the trunk rocks, the gaze stays level
        yw = look[0] + glance * (np.sin(lp + 0.6) + 0.25 * np.sin(2 * lp)) if p.K > 1 else look[0]
        rl['chest'] = rl['chest'] @ RY(carry[0] * 0.5) @ RX(carry[1])
        rl['spine2'] = rl['spine2'] @ RY(carry[0] * 0.5)
        rl['neck1'] = rl['neck1'] @ RY(carry[0] * 0.2) @ RX(-carry[1] * 0.5) @ RZ(yw * 0.25)
        rl['neck2'] = rl['neck2'] @ RY(-carry[0] * 0.4) @ RZ(yw * 0.3)
        rl['head'] = rl['head'] @ RY(-carry[0] * 0.8 + look[1]) @ RX(-carry[1] * 0.4) @ RZ(yw * 0.45)
        arms_ = (
            arms[0] * (1 + 0.12 * np.sin(lp + 1) * (p.K > 1)),
            arms[1] * (1 - 0.10 * np.sin(lp + 2) * (p.K > 1)),
        )  # no two swings are the same
        for S, y, o, g, ab, el in (
            ('L', 1, 0, arms_[0], abd[0], elbow[0]),
            ('R', -1, 0.5, arms_[1], abd[1], elbow[1]),
        ):
            an, R, toe, pit = foot(S, ph + o)
            pose['leg' + S] = dict(
                ankle=an,
                foot=R,
                toe=toe,
                pole=nrm(A(np.cos(np.radians(toeout * 0.8)), y * np.sin(np.radians(toeout * 0.8)), 0)),
            )
            w = -np.cos(2 * np.pi * (ph + o - 0.03))
            g = g * (1 + asym * y)
            wl = -np.cos(2 * np.pi * (ph + o - 0.03 - lagph))
            wh = -np.cos(2 * np.pi * (ph + o - 0.03 - 2 * lagph))
            rl['clav' + S] = rl['clav' + S] @ RZ(-y * 4.5 * w * g)
            rl.update(
                p.fingers(S, np.array([0.6, 1, 1.15, 1.25]) * (curl[y < 0] + 3.5 * wh * g), curl[y < 0] * 0.4)
            )
            th = np.radians((3 + 20 * w) * g)
            e = np.radians(el + (12 * wl + 3) * g)
            ab = np.radians(ab)
            u = A(np.sin(th) * np.cos(ab), y * np.sin(ab), -np.cos(th) * np.cos(ab))
            f = A(np.sin(th + e), y * np.sin(ab) * 0.35 - y * 0.028 * (1 + w) * g, -np.cos(th + e))
            pose['arm' + S] = dict(
                u=u,
                f=f,
                hand=nrm(f) + A(0.03 + 0.10 * (wl - wh) * g, -y * 0.05, -0.12),
                thumb=(1, -y * 0.45, 0.0),
                hinge=np.cross(u, A(np.sin(th + e), y * np.sin(ab), -np.cos(th + e))),
            )
        if armpose:
            armpose(pose, ph, w)
        if legcut:
            legcut(pose, ph)
        out.append(pose)
    # hip height: as high as the legs allow
    h = np.array([bob * np.cos(4 * np.pi * (i / 24 - 0.30)) for i in range(NT)])
    lim = 1e9
    for i, q in enumerate(out):
        R, P = p.rig.fk(q['rl'], q['root'])
        for S in 'LR':
            d = q['leg' + S]['ankle'] - P['thigh' + S]
            r = 0.997 * (
                np.linalg.norm(J['shin' + S] - J['thigh' + S]) + np.linalg.norm(J['foot' + S] - J['shin' + S])
            )
            lim = min(lim, d[2] + np.sqrt(max(r * r - d[0] ** 2 - d[1] ** 2, 0)) - h[i])
    for i, q in enumerate(out):
        q['root'] = q['root'] + A(0, 0, lim + h[i])
    return out


# ---------------------------------------------------------------- garments
H = 0.0085


class Body:
    """voxel fields of the neutral body split into trunk, arms and legs"""

    def __init__(s, p):
        s.p = p
        J = p.rig.J
        s.J = J
        p.bf0 = s
        b = np.array([x[:4] in ('head', 'fing') and x != 'handL' and x != 'handR' for x in BONES])
        zt = J['head'][2] + 0.02
        lo = A(-0.24, -0.62, -0.02)
        hi = A(0.36, 0.62, zt)
        s.lo = lo
        s.sh = tuple(np.ceil((hi - lo) / H).astype(int) + 1)
        o = occupancy(p.V, p.F, lo, H, s.sh)
        X, Y, Z = Field(lo, H, o).pts()
        s.X, s.Y, s.Z = X, Y, Z
        ys = J['uarmL'][1]
        zs = J['uarmL'][2]
        lim = ys + 0.010 + np.maximum(0, zs - 0.13 - Z) * 0.23
        s.ys, s.zs = ys, zs
        s.occ = o
        s.trunk = blur(edt(o & (np.abs(Y) < lim) & (Z > J['hips'][2] - 0.16), H), 1.2)
        s.arm = blur(edt(o & (np.abs(Y) > lim - 0.045), H), 0.8)
        s.leg = blur(edt(o & (Z < J['hips'][2] + 0.16) & (np.abs(Y) < 0.33), H), 1.0)
        s.all = Field(lo, H, blur(edt(o, H), 0.8))

    def drape(s, d, rate, top=None):
        d = d.copy()
        for k in range(d.shape[2] - 2, -1, -1):
            d[:, :, k] = np.minimum(d[:, :, k], d[:, :, k + 1] + rate * H)
        return d

    def limb(s, J3, radii):
        """distance to a tapered two-segment limb; radii at start, middle, end"""
        G = (s.X, s.Y, s.Z)
        out = 1e3
        for a, b, r0, r1 in ((J3[0], J3[1], radii[0], radii[1]), (J3[1], J3[2], radii[1], radii[2])):
            L = np.linalg.norm(b - a)
            u = (b - a) / L
            t = sum((G[k] - a[k]) * u[k] for k in range(3)).clip(0, L * 1.25)
            q = np.sqrt(sum((G[k] - a[k] - t * u[k]) ** 2 for k in range(3)))
            out = smin(out, q - (r0 + (r1 - r0) * t / L), 0.03)
        return out


def limbcoord(P, a, b, c):
    """(s along the limb in metres from the middle joint, local cylinder coordinates)"""
    u = nrm(b - a)
    w = nrm(c - b)
    s1 = (P - b) @ u
    s2 = (P - b) @ w
    s = np.where(s2 > 0, s2, np.minimum(s1, 0))
    ax = b + np.where((s2 > 0)[:, None], s[:, None] * w, s[:, None] * u)
    return s, P - ax


def folds(P, a, b, c, seed, amp, end, k=(0.22, 1, 0.8), wl=0.05):
    """fold displacement of a sleeve or trouser leg: base, middle-joint and end-stack weights"""
    s, r = limbcoord(P, a, b, c)
    L2 = np.linalg.norm(c - b)
    inner = 0.75 + 0.45 * np.tanh(r @ np.array([1, 0, 0]) / 0.03) * (1 if end > 0 else -1)
    q = np.stack(
        [r[:, 0] * 4.5, r[:, 1] * 4.5, s / wl + r[:, 1] * 9 * np.sin(s * 23 + seed) + r[:, 0] * 10], 1
    )
    q2 = np.stack([r[:, 0] * 6, r[:, 1] * 6, s / (wl * 0.62) - r[:, 1] * 13 + r[:, 0] * 6], 1)
    e = k[0] + k[1] * np.exp(-((s / 0.085) ** 2)) * inner + k[2] * ss(L2 - 0.17, L2 - 0.03, s)
    return 1.2 * amp * e * (ridge(q, seed) * 1.4 - 0.35 + 0.55 * ridge(q2, seed + 5))


def neckline(J, zb, zf, r):
    """keep value of a round neck opening: cut what is above a forward-tilted plane and close to the neck axis"""
    n = nrm(A(zb - zf, 0, 0.125))
    o = A(J['neck1'][0] - 0.069, 0, zb)
    a = J['neck1']
    u = nrm(J['head'] - a)

    def f(P):
        q = P - a
        t = q @ u
        d = q - t[:, None] * u
        h = (P - o) @ n
        return np.maximum(-h, np.sqrt(d[:, 0] ** 2 + (d[:, 1] * 0.97) ** 2 + 1e-9) - r - 0.6 * h.clip(0, 0.2))

    return f


class Net:
    """edge and bend constraints of a triangle mesh, solved with averaged Jacobi steps"""

    def __init__(s, f, n):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        op = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
        k = e[:, 0] * n + e[:, 1]
        o = np.argsort(k, kind='stable')
        k = k[o]
        e = e[o]
        op = op[o]
        first = np.r_[True, k[1:] != k[:-1]]
        tw = np.where(~first)[0]
        s.E = e[first]
        s.B = np.stack([op[tw - 1], op[tw]], 1)
        s.n = n
        C = np.concatenate([s.E, s.B])
        d = np.concatenate([C[:, 0], C[:, 1]])
        s.o = np.argsort(d, kind='stable')
        s.st = np.r_[0, np.cumsum(np.bincount(d, minlength=n))][:-1]
        s.cnt = np.bincount(d, minlength=n)
        s.C = C
        s.ne = len(s.E)

    def lengths(s, P):
        return np.linalg.norm(P[s.C[:, 1]] - P[s.C[:, 0]], axis=1)


def settle(P, f, coll, pin, slack, steps=48, it=7, bend=0.10, g=1.6, thick=0.0035, reach=0.035):
    """settle cloth under gravity on the body. slack(P mid, edge direction)->relative extra length; pin (n,) 1 = held; coll: distance field"""
    n = len(P)
    N = Net(f, n)
    d = P[N.C[:, 1]] - P[N.C[:, 0]]
    L0 = np.linalg.norm(d, axis=1)
    L0 = L0 * (1 + slack((P[N.C[:, 1]] + P[N.C[:, 0]]) / 2, d / L0[:, None]))
    k = np.where(np.arange(len(L0)) < N.ne, 1.0, bend).astype('f4')
    fr = (1 - pin).astype('f4')[:, None]
    x = P.astype('f4').copy()
    v = np.zeros_like(x)
    L0 = L0.astype('f4')
    dt = 1 / 60.0
    c0, c1 = N.C.T
    w = np.bincount(c0, k, n) + np.bincount(c1, k, n)
    w = (1.35 / np.maximum(w, 1e-3)).astype('f4')[:, None]
    for t in range(steps):
        v = v * (0.90 if t < steps * 0.7 else 0.7)
        v[:, 2] -= g * dt
        q = x + v * dt * fr
        for _ in range(it):
            e = q[c1] - q[c0]
            l = np.sqrt((e * e).sum(1))
            l = np.maximum(l, 1e-6)
            r = (l - L0) / l
            r = np.where((r < 0) & (k == 1.0), r * 0.8, r)
            u = e * (r * k * 0.5)[:, None]
            u = np.concatenate([u, -u])[N.o]
            a = np.add.reduceat(u, N.st, 0)
            q += a * w * fr
        dd = coll(q)
        m = dd < thick
        if m.any():
            y = q[m]
            h = coll.grad(y)
            q[m] = y + h * (thick - dd[m]).clip(0, 0.03)[:, None].astype('f4') * np.maximum(fr[m], 0.0)
            q[m] = q[m] * 0.75 + (x[m] + ((q[m] - x[m]) * h).sum(1)[:, None] * h) * 0.25
        u = q - P
        l = np.sqrt((u * u).sum(1))[:, None]
        q = (P + u * np.minimum(1, reach * np.tanh(l / reach) / np.maximum(l, 1e-6))).astype('f4')
        v = ((q - x) / dt).clip(-1.2, 1.2)
        x = q
    return x.astype(float)


def fair(P, f, it=5, keep=None, F=None, m=0.004):
    """take out crumples as small as the mesh itself, which only show as torn facets, and leave the folds (Taubin smoothing; an edge of the cloth is smoothed along itself). F: field to stay outside of"""
    n = len(P)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    b = bedges(f)
    on = np.zeros(n, bool)
    on[b.ravel()] = 1
    b = np.concatenate([b, b[:, ::-1]])
    e = np.concatenate([e[~on[e[:, 0]]], b])
    k = np.maximum(np.bincount(e[:, 0], minlength=n), 1)[:, None].astype(float)
    w = 1 if keep is None else (1 - keep)[:, None]
    for _ in range(it):
        for l in (0.55, -0.58):
            P = P + l * w * (np.stack([np.bincount(e[:, 0], P[e[:, 1], c], n) for c in range(3)], 1) / k - P)
    if F is not None:
        d = F(P)
        q = d < m
        P = P.copy()
        P[q] += F.grad(P[q]) * (m - d[q]).clip(0, 0.02)[:, None]
    return P


def evenhem(P, f, w, it=10):
    """a sewn hem is stiff: even out the cloth where w=1"""
    w = w[:, None]
    for _ in range(it):
        P = P + w * (smooth_attr(P, f, 1, 0.6) - P)
    return P


class Fabric:
    """paints cloth: weave, wear, seams, stitching. kind: plain denim wool knit jersey twill"""

    def __init__(s, rgb, kind='plain', stitch=None, stripe=None, seed=0, wear=0.5):
        s.c = A(*rgb)
        s.kind = kind
        s.st = A(*stitch) if stitch is not None else None
        s.stripe = stripe
        s.seed = seed
        s.wear = wear

    def __call__(s, u, v, fade=0.0, lines=(), stitches=()):
        """u,v in metres; lines/stitches: arrays of distances (m) to a seam or a row of stitches, with the coordinate along it"""
        sh = u.shape
        U, V = u.ravel(), v.ravel()
        z = 0 * U + s.seed * 1.7
        n = lambda a, b, k: noise(np.stack([U * a, V * b, z + k], 1), k)
        c = np.repeat(s.c[None], len(U), 0)
        big = n(7, 5, 1) * 0.6 + n(24, 17, 2) * 0.4
        if s.kind == 'denim':
            q = n(1500, 260, 3) * 0.6 + n(900, 900, 4) * 0.4 + n(300, 60, 5) * 0.18
            f = (np.ravel(fade) * np.ones(len(U)) * s.wear * 1.2 + 0.10 + 0.10 * big + 0.05 * q).clip(0, 1)
            w = lerp(s.c, A(0.36, 0.41, 0.46), 0.62)
            c = s.c * (1 - f)[:, None] + w * f[:, None]
            c = c * np.exp(0.16 * q + 0.10 * big)[:, None]
        elif s.kind == 'wool':
            c = (
                c
                * np.exp(
                    0.10 * n(420, 420, 3) + 0.09 * n(150, 190, 4) + 0.06 * n(1100, 1100, 5) + 0.05 * big
                )[:, None]
            )
        elif s.kind == 'knit':
            c = (
                c
                * (
                    np.exp(0.05 * big + 0.07 * n(500, 300, 4))
                    * (1 - 0.26 * (0.5 + 0.5 * np.cos(U * 2 * np.pi / 0.0058)) ** 2)
                    * (1 - 0.08 * (0.5 + 0.5 * np.sin(V * 2 * np.pi / 0.005)))
                )[:, None]
            )
        elif s.kind == 'jersey':
            c = c * np.exp(0.05 * n(900, 260, 3) + 0.04 * n(300, 300, 4) + 0.05 * big)[:, None]
        elif s.kind == 'twill':
            c = (
                c
                * np.exp(
                    0.07 * n(800, 220, 3)
                    + 0.05 * n(420, 420, 4)
                    + 0.06 * big
                    + 0.05 * np.ravel(fade) * s.wear
                )[:, None]
            )
        else:
            c = c * np.exp(0.04 * n(800, 800, 3) + 0.03 * n(300, 300, 4) + 0.05 * big)[:, None]
        if s.stripe:
            per, w, col = s.stripe
            m = ss(w / 2 + 0.0006, w / 2 - 0.0006, np.abs((V % per) - per / 2))
            c = c * (1 - m)[:, None] + (A(*col) * (1 + 0.05 * n(500, 300, 4))[:, None]) * m[:, None]
        for d in lines:
            d = np.abs(np.ravel(d))
            m = 0.55 * np.exp(-((d / 0.0014) ** 2)) + 0.16 * np.exp(-(((d - 0.004) / 0.0035) ** 2))
            c = c * (1 - m)[:, None]
        for d, a in stitches:
            m = np.exp(-((np.ravel(d) / 0.0009) ** 4)) * (((np.ravel(a) / 0.0042) % 1) < 0.68)
            t = s.st if s.st is not None else s.c * 0.62
            c = c * (1 - 0.8 * m)[:, None] + t * (0.8 * m)[:, None]
        return c.reshape(sh + (3,)).clip(0.002, 0.93)


TX = 0.00125


def sheet(at, x0, x1, y0, y1, fun):
    """one painted rectangle of cloth; returns a map from metres to pixels"""
    w = int(np.ceil((x1 - x0) / TX)) + 3
    h = int(np.ceil((y1 - y0) / TX)) + 3
    k = max(1.0, w / (at.W - 2.0))
    w = min(w, at.W)
    u = x0 + (np.arange(w) - 1) * TX * k
    v = y0 + (np.arange(h) - 1) * TX
    U, V = np.meshgrid(u, v)
    im = np.concatenate([fun(U[i : i + 128], V[i : i + 128]) for i in range(0, h, 128)])
    o = at.add(im[None])[0]
    return lambda a, b: np.stack([o[0] + (a - x0) / (TX * k) + 1, o[1] + (b - y0) / TX + 1], -1)


def griduv(p, P, fab, close=False, stitch=True):
    """paint a sewn-on piece given as a grid of points, with a row of stitches along its edges"""
    du = np.linalg.norm(np.diff(P, axis=0), axis=2).max(1)
    dv = np.linalg.norm(np.diff(P, axis=1), axis=2).max(0)
    u = np.r_[0, np.cumsum(du)]
    v = np.r_[0, np.cumsum(dv)]
    w, h = u[-1], v[-1]

    def fun(U, V):
        e = np.minimum(np.minimum(U, w - U), np.minimum(V, h - V)) if not close else np.minimum(U, w - U)
        al = np.where(np.minimum(U, w - U) < np.minimum(V, h - V), V, U)
        return fab(U, V, 0, (), ((e - 0.0105, al),) if stitch and min(w, h) > 0.022 else ())

    m = sheet(p.at, 0, w, 0, h, fun)
    return m(u[:, None] + 0 * v[None], v[None] + 0 * u[:, None]).reshape(-1, 2)


class Cloth:
    """a garment surface: zero set of F displaced by fold(P); place() drops arbitrary points onto it"""

    def __init__(s, p, F, fold, mat, hg=0.0148):
        s.p = p
        s.F = F
        s.fold = fold
        s.mat = mat
        P, f = nets(coarse(F, hg))
        for _ in range(3):  # tangential relaxation: even triangles before wrinkling
            L = smooth_attr(P, f, 1, 0.6) - P
            n = F.grad(P)
            P = P + L - n * (L * n).sum(1)[:, None]
            P = P - (F(P)[:, None] * F.grad(P)).clip(-0.01, 0.01) * 0.9
        n0 = F.grad(P, H * 1.2)
        s.P, s.N = s.place(P, 0, 2)
        for _ in range(20):  # iron out triangles that folded over
            g = np.cross(s.P[f[:, 1]] - s.P[f[:, 0]], s.P[f[:, 2]] - s.P[f[:, 0]])
            bad = (nrm(g) * nrm(n0[f].sum(1))).sum(1) < 0.64
            if not bad.any():
                break
            m = np.zeros(len(P))
            m[f[bad]] = 1
            m = (smooth_attr(m[:, None], f, 2, 0.7) * 2.5).clip(0, 1)
            s.P = s.P + m * (smooth_attr(s.P, f, 2, 0.7) - s.P)
        s.f = f
        s.n = len(f)

    def place(s, P, lift=0, it=8):
        sh = np.shape(P)
        P = np.reshape(P, (-1, 3)).astype(float)
        for _ in range(it):
            P = P - (s.F(P)[:, None] * s.F.grad(P)).clip(-0.03, 0.03) * 0.9
        N = s.F.grad(P, H * 1.2)
        P = P + N * (s.fold(P) + lift)[:, None]
        return P.reshape(sh), N.reshape(sh)

    def cut(
        s,
        fields,
        hem=0.0045,
        mats=None,
        drop=None,
        W=None,
        wbones=None,
        wfix=None,
        rim=None,
        sim=None,
        hang=None,
        charts=None,
        sway=None,
    ):
        """fields: list of callables P->signed keep value. Adds the garment and its hem returns as Parts"""
        X = np.hstack([s.P, s.N])
        f = s.f
        tag = np.zeros(len(f), int)
        B = []
        for g in fields:
            X, f, _, _ = clip(X, f, g(X[:, :3]))
        X, f, _ = keep_big(X, f)
        P, N = X[:, :3], X[:, 3:]
        P0 = P
        if hang:
            P = hang(P, f)
        N = vn(P, f)
        W = s.p.weights(P0, f, bones=wbones) if W is None else W(P0)
        if wfix:
            W = wfix(P0, W)
        s.p.add(Part(P, f, s.mat if mats is None else mats(P[f].mean(1), N[f].mean(1)), W))
        s.cutP, s.cutf, s.cutW = P0, f, W
        s.dP = P - P0
        if charts:
            s.p.parts[-1].rm = charts(P0, f)
        s.sm = None
        s.sway = None
        if sway:
            a_, z0, z1, w0, ze = sway
            s.lagw = a_ * ss(z0, z1, P0[:, 2]) * (np.abs(P0[:, 1]) < 0.33)
            s.sway = (w0, ze)
            s.p.parts[-1].lag = (s.lagw, w0, ze)
        if sim:
            sm = s.sm = sim(s.p, P, f)
            s.p.parts[-1].T = sm
        s.n = len(f)
        if hem:
            e = bedges(f)
            u, i = np.unique(e, return_inverse=True)
            i = i.reshape(-1, 2)
            i0 = i
            n = len(u)
            p0 = P[u]
            nn = N[u]
            tan = np.zeros((n, 3))
            d = P[e[:, 1]] - P[e[:, 0]]
            np.add.at(tan, i[:, 0], d)
            np.add.at(tan, i[:, 1], d)
            inw = nrm(np.cross(nn, nrm(tan)))
            p1 = p0 - nn * hem - inw * 0.0008
            p2 = p1 + inw * 0.02 - nn * 0.002
            V = np.concatenate([p0, p1, p2])
            F = []
            for k in range(2):
                a, b = i[:, 0] + k * n, i[:, 1] + k * n
                F += [np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)]
            s.p.add(
                Part(
                    V,
                    np.concatenate(F),
                    rim or (s.mat if isinstance(s.mat, str) else s.mat[0]),
                    np.tile(W[u], (3, 1)),
                )
            )
            hp = s.p.parts[-1]
            if charts and rim is None:
                i, f_, px = s.p.parts[-2].rm
                fi = np.zeros(len(P), int)
                fi[i] = np.arange(len(i))
                hp.rm = (np.arange(len(V)), hp.f, np.tile(px[fi[u]], (3, 1)))
            if sway:
                s.p.parts[-1].lag = (np.tile(s.lagw[u], 3), w0, ze)
            if sim:

                def hemT(
                    v, Ms
                ):  # the turned-in hem follows the cloth as it hangs in each frame, or its inner edge would poke through
                    v = v + np.tile(sm.disp[:, u], (1, 3, 1))
                    G = getattr(sm, 'posed', None)
                    if G is None or len(G) != len(v):
                        return v
                    for t in range(len(v)):
                        Q = G[t].astype(float)
                        q0 = Q[u]
                        nn = vn(Q, f)[u]
                        tan = np.zeros((n, 3))
                        d = Q[e[:, 1]] - Q[e[:, 0]]
                        np.add.at(tan, i0[:, 0], d)
                        np.add.at(tan, i0[:, 1], d)
                        inw = nrm(np.cross(nn, nrm(tan)))
                        q1 = q0 - nn * hem - inw * 0.0008
                        v[t] = np.concatenate([q0, q1, q1 + inw * 0.02 - nn * 0.002])
                    return v

                s.p.parts[-1].T = hemT
        return s


def ride(c, V):
    """indices and weights of garment vertices that carry decal points V"""
    B = c.cutP
    I = np.zeros((len(V), 4), int)
    w = np.zeros((len(V), 4))
    for i in range(0, len(V), 1500):
        x = V[i : i + 1500]
        d = (x**2).sum(1)[:, None] + (B**2).sum(1) - 2 * x @ B.T
        q = np.argpartition(d, 4, 1)[:, :4]
        k = 1 / (np.take_along_axis(d, q, 1).clip(0) + 2e-6)
        I[i : i + 1500] = q
        w[i : i + 1500] = k / k.sum(1, keepdims=True)
    return I, w


def attach(c, V, f, mat):
    I, w = ride(c, V)
    q = c.p.add(Part(V + np.einsum('nk,nkc->nc', w, c.dP[I]), f, mat, np.einsum('nk,nkb->nb', w, c.cutW[I])))
    if c.sway:
        q.lag = ((w * c.lagw[I]).sum(1), *c.sway)
    if c.sm:
        q.T = lambda v, Ms: v + np.einsum('nk,tnkc->tnc', w, c.sm.disp[:, I])
    return q


def keep_big(X, f, frac=0.04):
    """drop small disconnected islands"""
    n = len(X)
    l = np.arange(n)
    for _ in range(400):
        m = l[f].min(1)
        q = l.copy()
        np.minimum.at(q, f.ravel(), np.repeat(m, 3))
        q = q[q]
        if (q == l).all():
            break
        l = q
    c = np.bincount(l[f[:, 0]], minlength=n)
    k = c[l[f[:, 0]]] > frac * len(f)
    X, f, u = compact(X, f[k])
    return X, f, u


def patch(p, cl, P, lift, mat, W=None, edge=0.8, thick=True, wbones=None):
    """a grid of points (nu,nv,3) laid on garment cl, raised by lift with turned-down edges"""
    nu, nv = P.shape[:2]
    l = np.full((nu, nv), float(np.max(lift))) if np.ndim(lift) == 0 else np.array(lift, float)
    if thick:
        P = np.pad(P, ((1, 1), (1, 1), (0, 0)), mode='edge')
        l = np.pad(l, 1, constant_values=-0.003)
        nu += 2
        nv += 2
    Q, N = cl.place(P)
    Q = Q + N * l[..., None]
    I = np.arange(nu * nv).reshape(nu, nv)
    q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
    V = Q.reshape(-1, 3)
    f = tris(q)
    a = vn(V, f)
    if (a * N.reshape(-1, 3)).sum() < 0:
        f = f[:, ::-1]
    r = attach(cl, V, f, mat)
    if mat in p.fab:
        r.rm = (np.arange(len(V)), f, griduv(p, Q, p.fab[mat]))
    return r


def patchgrid(cl, y0, y1, z0, z1, nu, nv, x=0.3, fn=None):
    """grid in the frontal (y,z) plane, started in front (x>0) or behind"""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij')
    y, z = lerp(y0, y1, u), lerp(z0, z1, v)
    if fn:
        y, z = fn(u, v, y, z)
    return cast(cl.F, np.stack([np.full_like(y, x), y, z], -1), A(-np.sign(x), 0, 0), L=abs(x) - 0.02)


def cast(F, P, d, L=0.5):
    """march points along d until F<0"""
    sh = P.shape
    P = P.reshape(-1, 3).copy()
    d = np.broadcast_to(d, P.shape)
    on = np.ones(len(P), bool)
    t = np.zeros(len(P))
    for _ in range(120):
        v = F(P + d * t[:, None])
        on &= (v > 1e-4) & (t < L)
        t = t + np.where(on, np.clip(v * 0.8, 2e-4, 0.03), 0)
    return (P + d * t[:, None]).reshape(sh)


def tubepart(p, path, r, mat, W, n=8, cap=True):
    m = Mesh()
    tube(m, path, r, mat, n=n, cap=cap)
    q = m2part(m)
    q.W = W(q.V) if callable(W) else W
    return p.add(q)


def makecharts(p, fab, label, coord, paint):
    """label(centroids)->int per face; coord(P,lab,c)->(u (unwrapped around centroid c), v); paint(lab,U,V)"""

    def go(P, f):
        lab = label(P[f].mean(1))
        I = []
        FF = []
        X = []
        o = 0
        for l in np.unique(lab):
            g = f[lab == l]
            c = np.repeat(P[g].mean(1), 3, 0)
            u, v = coord(P[g.ravel()], l, c)
            uv = np.stack([u, v], 1)
            key = np.stack([g.ravel(), np.round(u * 500).astype(int)], 1)
            _, a, inv = np.unique(
                key[:, 0] * 100003 + key[:, 1] + 5000, return_index=True, return_inverse=True
            )
            uv = uv[a]
            lo = uv.min(0) - 0.002
            hi = uv.max(0) + 0.002
            m = sheet(p.at, lo[0], hi[0], lo[1], hi[1], lambda U, V: paint(l, U, V))
            I.append(g.ravel()[a])
            X.append(m(uv[:, 0], uv[:, 1]))
            FF.append(inv.reshape(-1, 3) + o)
            o += len(a)
        return np.concatenate(I), np.concatenate(FF), np.concatenate(X)

    return go


def wrapto(a, c):
    return c + (a - c + np.pi) % (2 * np.pi) - np.pi


def fabric(p, name, rgb, kind='plain', sheen=0.2, ty='diffuse', rough=None, **k):
    """painted cloth in the person's atlas"""
    m = mat(
        p.name + '_' + name,
        (1, 1, 1),
        'fabric',
        ty,
        T=300,
        **({'rough': rough} if rough else {}),
        img=f'mesh/{p.at.name}.ppm',
        sheen=sheen,
        relief={'denim': 0.12, 'wool': 0.25, 'knit': 0.35, 'jersey': 0.12}.get(kind, 0.08),
    )
    p.fab[m] = Fabric(rgb, kind, **k)
    return m


# ----- shoes
def shoes(p, kind, up, sole, sh=0.026, lace=None, accent=None, shaft=0, heel=0, sr=1.0, sock='cloth_dark'):
    J = p.rig.J
    sock = mat(sock, (0.02, 0.02, 0.025))
    for S in 'LR':
        y = 1 if S == 'L' else -1
        an = J['foot' + S]
        d = J['toe' + S] - an
        d = nrm(A(d[0], d[1], 0))
        l = np.cross(A(0, 0, 1), d)
        O = A(an[0], an[1], 0)
        k = p.W[:, [BI['foot' + S], BI['toe' + S]]].sum(1) > 0.6
        q = p.V[k] - O
        q = q[q[:, 2] < 0.07]
        x = q @ d
        x0, x1 = x.min() - 0.007, x.max() + 0.012
        L = x1 - x0
        w = q @ l
        hw = np.ptp(w) / 2 + 0.004
        cy = (
            lambda t: (w.max() + w.min()) / 2 * ss(0.1, 0.6, t) - y * 0.007 * ss(0.65, 1, t) * 1.5
        )  # toe apex towards the big toe
        nu, nv = 34, 18
        t = 0.5 - 0.5 * np.cos(np.linspace(0, 1, nu) * np.pi)
        t = lerp(t, np.linspace(0, 1, nu), 0.35)
        cap = np.sqrt(np.clip(1 - ((0.13 - t) / 0.13).clip(0) ** 2, 0, 1)) * np.sqrt(
            np.clip(1 - ((t - 0.80) / 0.20).clip(0) ** 2.3, 0, 1)
        )
        wd = np.interp(t, [0, 0.12, 0.40, 0.72, 1], [0.70, 0.72, 0.74, 1.0, 0.86])
        wd = np.convolve(np.pad(wd, 2, 'edge'), np.ones(5) / 5, 'valid') * hw * cap
        ankt = (0 - x0) / L
        pt = dict(sneaker=1.0, leather=0.8, boot=0.9, flat=0.7).get(kind, 1.0)
        top = np.interp(
            t,
            [0, 0.05, 0.22, ankt + 0.10, ankt + 0.24, 0.72, 0.88, 1],
            [0.070, 0.082, 0.086, 0.092, 0.078, 0.054 * (0.6 + 0.4 * pt), 0.037 * pt + 0.004, 0.025 * pt],
        )
        top = np.convolve(np.pad(top, 2, 'edge'), np.ones(5) / 5, 'valid')
        th = np.linspace(0, np.pi, nv)
        c, s_ = np.cos(th), np.sin(th)
        cs = np.sign(c) * np.abs(c) ** 0.62
        sn = np.abs(s_) ** 0.85
        nar = lerp(1, 0.62, ss(0.75, 0.05, t))[:, None]
        yy = wd[:, None] * cs * (1 - (1 - nar) * sn**2)
        zz = top[:, None] * sn * (1 - 0.25 * (1 - cap[:, None]))
        xx = (x0 + L * t)[:, None] + 0.0 * yy
        # creases over the ball, tongue ridge
        zz = (
            zz
            - 0.0022 * np.exp(-(((t[:, None] - 0.70) / 0.012) ** 2)) * sn
            - 0.0018 * np.exp(-(((t[:, None] - 0.735) / 0.010) ** 2)) * sn
        )
        P = O + xx[..., None] * d + (yy + cy(t)[:, None])[..., None] * l + zz[..., None] * A(0, 0, 1)
        ws = lambda V: (lambda b: np.eye(NB)[[BI['foot' + S]]] * (1 - b) + np.eye(NB)[[BI['toe' + S]]] * b)(
            ss(-0.025, 0.02, (V - J['toe' + S]) @ d)[:, None]
        )

        def g(P, mat, flip=False, closed=False):
            m = Mesh()
            grid(m, P, mat, closed_v=closed, flip=flip)
            q = m2part(m)
            q.N = None
            q.W = ws(q.V)
            p.add(q)

        g(P, up, flip=False)
        if accent:
            m = Mesh()
            o = P + nrm(P - (O + xx.mean(1)[:, None, None] * d)) * 0.0013
            i0, i1 = int(nu * 0.80), nu
            grid(m, o[i0:i1], accent)
            i1 = int(nu * 0.24)
            grid(m, o[:i1, :], accent)
            q = m2part(m)
            q.N = None
            q.W = ws(q.V)
            p.add(q)
            c0 = int(nu * 0.40)
            c1 = int(nu * 0.58)
            for a, b_ in ((2, 7), (nv - 7, nv - 2)):
                m = Mesh()
                grid(
                    m,
                    P[c0:c1, a:b_] + nrm(P[c0:c1, a:b_] - (O + xx.mean(1)[c0:c1, None, None] * d)) * 0.0011,
                    accent,
                )
                q = m2part(m)
                q.N = None
                q.W = ws(q.V)
                p.add(q)
        # sole: outline band + bottom, with heel block
        out = []
        hh = lambda tt: sh - heel * ss(0.31, 0.325, tt) * ss(0.60, 0.47, tt)
        ol = np.concatenate(
            [
                np.stack([t, wd + 0.0035 * cap + 0.0005], 1),
                np.stack([t[::-1], -(wd + 0.0035 * cap + 0.0005)[::-1]], 1),
            ]
        )
        xs = x0 - 0.003 + (L + 0.006) * ol[:, 0]
        for zf, gr in ((0.013, -0.0015), (0.010, 0.0005), (-0.4, 0.0005), (-1, -0.0015), (-1, -0.04)):
            zc = np.where(zf > 0, zf, zf * hh(ol[:, 0]))
            sc = (1 + gr / np.maximum(np.abs(ol[:, 1]), 0.004)).clip(0, 2)
            out.append(
                O
                + (xs * (1 if gr > -0.01 else 1))[:, None] * d
                + (ol[:, 1] * sc + cy(ol[:, 0]))[:, None] * l
                + zc[:, None] * A(0, 0, 1)
            )
        g(np.array(out), sole, flip=True, closed=True)
        if lace:
            for i, tx in enumerate(np.linspace(ankt + 0.13, 0.66, 6)):
                j = np.interp(tx, t, np.arange(nu))
                a = int(j)
                fr = j - a
                R = P[a] * (1 - fr) + P[a + 1] * fr
                m = (nv - 1) / 2
                kk = np.linspace(m - 2.6, m + 2.6, 7)
                pp = np.stack([np.interp(kk, np.arange(nv), R[:, z]) for z in range(3)], 1) + A(0, 0, 0.0022)
                pp = pp + d * (np.linspace(-0.5, 0.5, 7)[:, None] * 0.006 * (-1) ** i)
                tubepart(p, pp, 0.0021, lace, ws, n=5)
        a = J['foot' + S]
        b = J['shin' + S]
        hz = max(shaft, 0.20)
        zs = np.linspace(0.055, hz, 10 if shaft else 3)
        R = []
        for z in zs:
            f = (z - a[2]) / (b[2] - a[2])
            c0 = lerp(a, b, max(f, 0))
            r = np.array([0.050, 0.040]) * sr if shaft else np.array([0.036, 0.031])
            r = r * (1 + 0.20 * ss(0.1, 0.30, z))
            g0 = (
                0.0025 * np.sin(z * 190) * ss(0.05, 0.09, z) * (1 - ss(hz - 0.05, hz - 0.02, z))
                if shaft
                else 0
            )
            an_ = np.arange(20) * 2 * np.pi / 20
            fw = 0.012 * (1 - ss(0.06, 0.13, z))
            R.append(
                c0
                + (np.cos(an_) * (r[0] + g0) + fw)[:, None] * d
                + (np.sin(an_) * (r[1] + g0))[:, None] * l
                + A(0, 0, 0) * (z)
            )
            R[-1][:, 2] = z
        if shaft:
            q = R[-1].mean(0)
            R.append(q + (R[-1] - q) * 0.85)
            R.append(q + (R[-2] - q) * 0.82 - A(0, 0, 0.03))
        m = Mesh()
        grid(m, np.array(R), up if shaft else sock, closed_v=True, flip=True)
        q = m2part(m)
        q.N = None
        q.W = (
            np.eye(NB)[[BI['foot' + S]]] * (1 - ss(0.07, 0.16, q.V[:, 2]))[:, None]
            + np.eye(NB)[[BI['shin' + S]]] * ss(0.07, 0.16, q.V[:, 2])[:, None]
        )
        p.add(q)


# ----- trousers
def trousers(
    p,
    b,
    mat,
    ease=0.009,
    tuck=None,
    slack=0.036,
    hg=0.0125,
    stack=0.0,
    radii=(0.088, 0.070, 0.066),
    hem=0.032,
    waist=0.12,
    fold=0.0048,
    seed=0,
    k=(0.14, 1.0, 1.1),
    crease=0,
    seam=None,
    zcut=None,
):
    J = p.rig.J
    d = (
        blur(b.drape(b.leg, 0.75), 1.3)
        - ease
        + (ease - 0.002) * ss(J['hips'][2] - 0.03, J['hips'][2] + 0.06, b.Z).astype(np.float32)
    )
    for S in 'LR':
        a, kn, an = (
            J['thigh' + S] + A(0, 0, -0.03),
            J['shin' + S],
            J['foot' + S] * A(1, 1, 0.4) + A(0.004, 0, 0),
        )
        lim = b.limb((a, kn, an), radii)
        d = smin(d, np.where((b.Z < a[2] - 0.03), lim, 1.0), 0.022)
    d = blur(d, 1.0)
    F = Field(b.lo, H, d)
    top = J['hips'][2] + waist

    def fo(P):
        r = 0
        for S in 'LR':
            m = (P[:, 1] > 0) == (S == 'L')
            v = np.zeros(len(P))
            a, kn, an = J['thigh' + S], J['shin' + S], J['foot' + S]
            if m.any():
                v[m] = folds(P[m], a, kn, an, seed + (S == 'R') * 31, fold, -1, k, wl=0.055)
            r = r + v
        c = J['hips']
        zc = c[2] - 0.07
        rad = np.stack(
            [(P[:, 2] - zc) * 20 + np.abs(P[:, 1]) * 34 * np.sign(P[:, 0]), P[:, 1] * 6, P[:, 0] * 6], 1
        )
        w = np.exp(-(((P[:, 2] - zc + 0.03) / 0.09) ** 2))
        r = r * (1 - w) + w * fold * 0.95 * (ridge(rad, seed + 3) * 1.2 - 0.3)
        r = r * (1 - ss(top - 0.05, top - 0.03, P[:, 2]))
        if crease:  # pressed front crease
            for S in 'LR':
                s_, q = limbcoord(P, J['thigh' + S], J['shin' + S], J['foot' + S])
                r = r + crease * np.exp(-((q[:, 1] / 0.007) ** 2)) * (np.abs(q[:, 0]) > 0.03) * (
                    P[:, 1] * (1 if S == 'L' else -1) > 0
                )
        return r

    c = Cloth(p, F, lambda P: fo(P) * 0.55, mat, hg)
    wb = ('hips', 'spine', 'thigh', 'shin', 'chest')
    zt = zcut or top
    b.under = F
    fb = p.fab.get(mat)
    sd = lambda P: np.where(P[:, 1] > 0, 1, 2)

    def axes(l):
        S = 'L' if l == 1 else 'R'
        return J['thigh' + S], J['shin' + S], J['foot' + S], 1 if l == 1 else -1

    def hang(P, f):
        P = P - F.grad(P) * (ss(tuck, tuck + 0.03, P[:, 2]) * 0.016)[:, None] if tuck else P
        pin = np.maximum(
            ss(zt - 0.05, zt - 0.01, P[:, 2]), ss(J['hips'][2] - 0.06, J['hips'][2] + 0.0, P[:, 2]) * 0.6
        )
        pin = np.where(pin > 0.99, 1, pin * 0.5)

        def sl(m, d):
            return (
                slack
                * d[:, 2] ** 2
                * ss(J['hips'][2] - 0.10, J['hips'][2] - 0.25, m[:, 2])
                * (1 + 0.5 * ss(0.45, 0.15, m[:, 2]))
            )

        w_ = ss(hem + 0.075, hem + 0.012, P[:, 2])
        q = settle(P, f, b.all, pin, sl, bend=0.22)
        q = fair(evenhem(q, f, ss(hem + 0.09, hem + 0.03, P[:, 2])), f, 6, None, b.all, 0.004)
        q[:, 2] = lerp(q[:, 2], P[:, 2], w_)
        q[:, :2] = lerp(q[:, :2], P[:, :2], 0.6 * w_[:, None])
        return q

    def coord(P, l, c):
        a, k_, e, y = axes(l)
        s_, q = limbcoord(P, a, k_, e)
        _, qc = limbcoord(c, a, k_, e)
        t = np.arctan2(q[:, 0], q[:, 1] * y)
        return wrapto(t, np.arctan2(qc[:, 0], qc[:, 1] * y)) * 0.078, s_

    def pt(l, U, V):  # u=0 outer seam, u=+.12 front
        ph = U / 0.078
        fd = np.exp(-(((ph - np.pi / 2) / 0.75) ** 2)) * (
            np.exp(-(((V + 0.20) / 0.17) ** 2)) + 0.55 * np.exp(-(((V - 0.02) / 0.07) ** 2))
        ) + 0.35 * np.exp(-(((ph + np.pi / 2) / 0.8) ** 2)) * np.exp(-(((V + 0.38) / 0.10) ** 2))
        he = np.linalg.norm(J['footL'] - J['shinL']) + J['footL'][2] - hem
        d = he - V
        fd = fd + 0.35 * ss(0.012, 0.002, d)
        kn = fb.kind == 'denim'
        ln = [U, np.abs(U) - 0.078 * np.pi + 0.002]
        stc = [(d - 0.016, U)] + ([(U - 0.004, V)] if kn else [])
        z = -V
        if crease:
            fd = fd + 0.0
        return fb(U, V, fd, ln + [d - 0.0175], stc)

    c.cut(
        [lambda P: zt - P[:, 2], lambda P: P[:, 2] - hem],
        wbones=wb,
        hang=hang,
        charts=makecharts(p, fb, sd, coord, pt) if fb else None,
    )
    if seam:  # outer leg seams as thin raised ribbons
        for S in 'LR':
            y = 1 if S == 'L' else -1
            z = np.linspace(hem + 0.004, min(top, zcut or top) - 0.02, 46)
            ax = np.stack(
                [
                    np.interp(
                        z,
                        [J['foot' + S][2], J['shin' + S][2], J['thigh' + S][2]],
                        [J[j + S][i] for j in ('foot', 'shin', 'thigh')],
                    )
                    for i in range(2)
                ]
                + [z],
                1,
            )
            g = ax[:, None] + A(0, y * 0.25, 0) + A(1, 0, 0) * np.array([-0.003, 0, 0.003])[None, :, None]
            patch(p, c, cast(F, g, A(0, -y, 0)), 0.0012, seam, wbones=wb, thick=False)
    return c


# ----- tops
def top(
    p,
    b,
    mat,
    ease=0.012,
    drape=0.35,
    sleeve=(0.062, 0.052, 0.043),
    hem=-0.02,
    cuff=0.0,
    neck=0.0,
    fold=0.0045,
    seed=0,
    opening=None,
    k=(0.20, 1.0, 0.8),
    waistband=0,
    sl_blur=0,
    wfix=None,
    mats=None,
    hemfn=None,
    flare=0,
    body=0.0,
    hemthick=0.0045,
    rim=None,
    short=None,
    neckfn=None,
    vert=0.0,
    smooth=2.0,
    belt=None,
    nr=0.082,
    sim=None,
    hg=0.0128,
    quilt=None,
    slack=0.05,
    hold=0.0,
    stiff=0.10,
    smo=7,
    seams=True,
    sway=None,
    keepfn=None,
):
    """jacket/shirt/coat. hem: height above the hip joint; cuff: metres short(-)/past(+) of the wrist; opening(z)-> half width of front gap"""
    J = p.rig.J
    T = blur(b.trunk, smooth)
    T = b.drape(T, drape) - ease - body + (0.55 * ease * ss(b.zs - 0.03, b.zs + 0.03, b.Z)).astype(np.float32)
    hz = J['hips'][2] + hem
    if belt:  # drawn-in waist
        T = T + belt[1] * np.exp(-(((b.Z - J['hips'][2] - belt[0]) / 0.05) ** 2)).astype(np.float32)
    if hem < -0.10:  # skirts of a coat continue as a loft below the hips
        zc = J['hips'][2] - 0.06
        kz = int((zc - b.lo[2]) / H)
        base = T[:, :, kz : kz + 1]
        far = blur(edt(base < 0, H, 45), 1.0)
        base = np.where(np.abs(base) < 0.06, base, far)
        T = np.where(b.Z < zc, base - (zc - b.Z) * flare, T).astype(np.float32)
        T = blur(T, 1.5)
    if waistband:
        T = T + 0.014 * np.exp(-(((b.Z - hz - waistband * 0.4) / (waistband * 0.6)) ** 2)).astype(np.float32)
    Q = np.minimum(1e3, b.arm - ease * 0.8)
    for S in 'LR':
        a, e, w = J['uarm' + S], J['farm' + S], J['hand' + S]
        o = 1 if S == 'L' else -1
        R = b.limb((a, e, w + (w - e) * 0.05), sleeve)
        Q = smin(Q, np.where(o * b.Y > b.ys - 0.03, R, 1.0), 0.015)
    d = blur(smin(T, Q.astype(np.float32), 0.05), 1.0)
    F = Field(b.lo, H, d)
    cz = J['chest'][2]

    def fo(P):
        ay = np.abs(P[:, 1])
        arm = ss(-0.01, 0.05, ay - (b.ys + 0.01 + np.maximum(0, b.zs - 0.13 - P[:, 2]) * 0.23))
        r = np.zeros(len(P))
        for S in 'LR':
            m = ((P[:, 1] > 0) == (S == 'L')) & (arm > 0)
            if m.any():
                r[m] = folds(
                    P[m],
                    J['uarm' + S],
                    J['farm' + S],
                    J['hand' + S],
                    seed + (S == 'R') * 17,
                    fold,
                    1,
                    k,
                    wl=0.045,
                )
        q = np.stack(
            [P[:, 0] * 5, P[:, 1] * 5, P[:, 2] * 17 + ay * 16 * np.sign(P[:, 0] + 0.02) + 4 * P[:, 0]], 1
        )
        q2 = np.stack([P[:, 0] * 4 + 7, P[:, 1] * 7, P[:, 2] * 21 - ay * 9], 1)
        e = (
            0.55
            + 1.0 * np.exp(-(((P[:, 2] - J['spine1'][2] - 0.02) / 0.085) ** 2))
            + 0.8 * np.exp(-(((P[:, 2] - b.zs + 0.14) / 0.07) ** 2) - ((ay - b.ys + 0.02) / 0.07) ** 2)
        )
        t = 1.2 * fold * e * (ridge(q, seed + 2) * 1.35 - 0.3 + 0.55 * ridge(q2, seed + 4))
        if vert:
            th = np.arctan2(P[:, 1], P[:, 0])
            w = ss(J['hips'][2] + 0.10, J['hips'][2] - 0.25, P[:, 2])
            t = (
                t * (1 - 0.7 * w)
                + vert
                * w
                * (noise(np.stack([np.cos(th) * 2.6, np.sin(th) * 2.6, P[:, 2] * 0.7], 1), seed + 8))
                * 1.3
            )
        flat = ss(b.zs - 0.02, b.zs + 0.03, P[:, 2])
        if quilt:
            sL = np.zeros(len(P))
            for S in 'LR':
                m = (P[:, 1] > 0) == (S == 'L')
                sL[m] = limbcoord(P[m], J['uarm' + S], J['farm' + S], J['hand' + S])[0]
            z_ = np.where(arm > 0.5, sL, P[:, 2])
            r = r + 0
            ph = (z_ / quilt[0]) % 1
            e_ = quilt[1] * (1 - np.abs(2 * ph - 1) ** 4) * (1 + 0.35 * noise(P * A(22, 22, 10), 6))
            return (t * 0.7 * (1 - arm) + r * arm * 0.8) * (1 - 0.75 * flat) + e_ - quilt[1] * 0.5
        return (t * (1 - arm) + r * arm) * (1 - 0.75 * flat)

    c = Cloth(p, F, (lambda P: fo(P) * 0.55) if not quilt else fo, mat, hg)
    nb = J['neck1']
    c.nr = nr
    c.b = b
    # neck opening: plane tilted forwards through the nape and the pit of the neck
    zb, zf = nb[2] + 0.022 + neck, J['clavL'][2] + 0.012 + neck * 0.6
    np_ = nrm(A((zb - zf), 0, 0.125))
    s_n = neckfn or neckline(J, zb, zf, nr)
    fl = [s_n]

    def s_c(P):
        r = np.full(len(P), 1.0)
        for S in 'LR':
            w = nrm(J['hand' + S] - J['farm' + S])
            o = 1 if S == 'L' else -1
            m = o * P[:, 1] > b.ys + 0.03 + np.maximum(0, b.zs - 0.13 - P[:, 2]) * 0.23
            if short:
                w = nrm(J['farm' + S] - J['uarm' + S])
                r[m] = np.minimum(r[m], short - (P[m] - J['uarm' + S]) @ w)
            else:
                r[m] = np.minimum(r[m], cuff - (P[m] - J['hand' + S]) @ w)
        return r

    def s_h(P):
        ay = np.abs(P[:, 1])
        arm = ay > b.ys + 0.012 + np.maximum(0, b.zs - 0.13 - P[:, 2]) * 0.23
        return np.where(arm, 1.0, P[:, 2] - hz - (hemfn(P) if hemfn else 0))

    fl += [s_c, s_h] + ([keepfn] if keepfn else [])
    c.hz = hz
    c.np_ = np_
    c.zb = zb
    c.neck = s_n
    if opening:
        fl.append(lambda P: np.maximum(np.abs(P[:, 1]) - opening(P[:, 2]), 0.02 - P[:, 0]))
    fb = p.fab.get(mat)
    armof = lambda P: np.abs(P[:, 1]) > b.ys + 0.012 + np.maximum(0, b.zs - 0.13 - P[:, 2]) * 0.23

    def hang(P, f):
        arm = armof(P)
        we = np.zeros(len(P))
        cu = s_c(P)
        we[arm] = ss(0.030, 0.008, cu[arm])
        pin = np.maximum(ss(0.035, 0.012, s_n(P)), we * (0.0 if short else 1.0))
        pin = np.where(pin > 0.5, 1, pin * 0.4)
        if hold:
            pin = np.where((~arm) & (P[:, 2] < hz + hold), 1.0, pin)  # ribbed or fitted hem band
        if opening:
            pin = np.maximum(
                pin, (~arm) * (P[:, 0] > 0.02) * ss(0.022, 0.006, np.abs(P[:, 1]) - opening(P[:, 2])) * 0.92
            )
        ua = nrm(J['farmL'] - J['uarmL'])

        def sl(m, d):
            a = armof(m)
            u = ua * np.where(m[:, 1] > 0, 1, -1)[:, None] * A(0, 1, 0) + ua * A(1, 0, 1)
            t = (d * u).sum(1) ** 2
            r = np.linalg.norm(m - np.where((m[:, 1] > 0)[:, None], J['farmL'], J['farmR']), axis=1)
            return np.where(
                a,
                slack * 1.15 * t * (1 + np.exp(-((r / 0.10) ** 2))),
                slack
                * (d[:, 2] ** 2)
                * (0.35 + 0.9 * ss(J['chest'][2], J['hips'][2], m[:, 2]) * (1 if hold else 0.5)),
            )

        co = b.all
        if getattr(b, 'under', None) is not None:
            co = Field(
                b.lo,
                H,
                np.minimum(b.all.d, np.where(b.Z < J['hips'][2] + 0.10, b.under.d - 0.003, 9.0)).astype(
                    np.float32
                ),
            )
        q = settle(P, f, co, pin, sl, bend=stiff, thick=0.010 if opening else 0.005)
        q = fair(q, f, smo, ss(0.045, 0.018, s_n(P)), co, 0.009 if opening else 0.005)
        if hold:
            return q
        w_ = (~arm) * ss(0.05, 0.008, s_h(P))
        q = evenhem(q, f, w_)
        q[:, 2] = lerp(q[:, 2], P[:, 2], w_)
        return q

    lab = lambda c_: np.where(
        armof(c_), np.where(c_[:, 1] > 0, 1, 2), np.where(c_[:, 2] > b.zs + 0.012, 3, 0)
    )
    xc = J['hips'][0] - 0.005

    def coord(P, l, c_):
        if l == 0:
            g = lambda q: np.arctan2(q[:, 1], q[:, 0] - xc)
            return wrapto(g(P), g(c_)) * 0.165, -P[:, 2]
        if l == 3:
            return P[:, 1], -P[:, 0]
        S = 'L' if l == 1 else 'R'
        a, k_, e = J['uarm' + S], J['farm' + S], J['hand' + S]
        y = 1 if l == 1 else -1
        s_, q = limbcoord(P, a, k_, e)
        _, qc = limbcoord(c_, a, k_, e)
        return wrapto(np.arctan2(q[:, 0], q[:, 1] * y), np.arctan2(qc[:, 0], qc[:, 1] * y)) * 0.058, s_

    def pt(l, U, V):
        if l == 0:
            ln = [np.abs(U) - 0.165 * np.pi / 2]
            d = -V - hz
            st_ = []
            if hemfn is None and hz > 0.2:
                st_ = [(d - 0.020, U)]
            return fb(U, V, 0.4 * ss(0.012, 0.002, d), ln + ([d - 0.0215] if st_ else []), st_)
        if l == 3:
            return fb(
                U,
                V,
                0,
                (
                    [np.where(np.abs(V + J['uarmL'][0] - 0.02) < 9, V + J['uarmL'][0] - 0.012, 1.0)]
                    if seams
                    else ()
                ),
                (),
            )
        he = np.linalg.norm(J['handL'] - J['farmL']) + cuff
        s0 = -np.linalg.norm(J['farmL'] - J['uarmL'])
        d = he - V
        return fb(
            U,
            V,
            0.4 * ss(0.012, 0.002, d) + 0.35 * np.exp(-((V / 0.05) ** 2) - ((np.abs(U) - 0.0) / 0.05) ** 2),
            [np.abs(U) - 0.058 * np.pi + 0.002, d - 0.0215],
            [(d - 0.020, U)],
        )

    c.cut(
        fl,
        hem=hemthick,
        wfix=wfix,
        mats=mats,
        wbones=('hips', 'spine', 'chest', 'clav', 'uarm', 'farm', 'ftw', 'neck'),
        rim=rim,
        sim=sim,
        hang=hang,
        sway=(
            None
            if sim
            else (
                (0.5, J['hips'][2] + 0.14, hz - 0.02, 13.0, 0.5)
                if not (hold or waistband) and not short
                else None
            )
        ),
        charts=makecharts(p, fb, lab, coord, pt) if fb and mats is None else None,
    )
    return c


def underlayer(p, b, mat, zlo, w=0.09, neck=0.0, ease=0.006, neckfn=None, nr=0.070):
    """the part of a shirt that shows in the opening of an outer layer"""
    J = p.rig.J
    F = Field(
        b.lo,
        H,
        blur(blur(b.trunk, 1.2), 1.0)
        - ease
        + (ease - 0.0015) * ss(w * 0.55, w * 0.95, np.abs(b.Y)).astype(np.float32),
    )
    c = Cloth(
        p,
        F,
        lambda P: 0.0022
        * (ridge(np.stack([P[:, 0] * 4, P[:, 1] * 9, P[:, 2] * 14 + P[:, 1] * 20], 1), 3) - 0.3),
        mat,
    )
    nb = J['neck1']
    zb, zf = nb[2] + 0.022 + neck, J['clavL'][2] + 0.010 + neck * 0.6
    c.zb, c.nr, c.b, c.np_ = zb, nr, b, nrm(A(zb - zf, 0, 0.125))
    fb = p.fab.get(mat)
    c.cut(
        [
            neckfn or neckline(J, zb, zf, nr),
            lambda P: P[:, 2] - zlo,
            lambda P: w - np.abs(P[:, 1]),
            lambda P: P[:, 0] + 0.015,
        ],
        hem=0,
        wbones=('hips', 'spine', 'chest', 'clav', 'neck'),
        charts=(
            makecharts(
                p,
                fb,
                lambda c_: np.zeros(len(c_), int),
                lambda P, l, c_: (P[:, 1], -P[:, 2]),
                lambda l, U, V: fb(U, V),
            )
            if fb
            else None
        ),
    )
    return c


# ---------------------------------------------------------------- materials (written to materials_people.txt)
MATS = {}


def mat(name, rgb, cls='fabric', ty='diffuse', **k):
    name = 'pp_' + name  # prefix keeps the names apart from other modellers' materials
    MATS[name] = f"{name} {ty} {rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f} {cls} " + ' '.join(
        f'{a}={b}' for a, b in k.items()
    )
    return name


def cloth(name, rgb, **k):
    return mat(name, rgb, 'fabric', 'diffuse', **{'T': 300, 'sheen': 0.3, **k})


def shades(name, rgb, var=(0.7, 0.9, 1.12, 1.4), cls='hair', rough=0.58, **k):
    return [mat(f'{name}{i}', A(*rgb) * v, cls, 'coat', rough=rough, T=302, **k) for i, v in enumerate(var)]


# ---------------------------------------------------------------- head, eyes, hair
SKINS = dict(
    fair=(0.56, 0.355, 0.265),
    light=(0.50, 0.31, 0.215),
    asian=(0.49, 0.315, 0.205),
    olive=(0.40, 0.235, 0.150),
    brown=(0.20, 0.105, 0.064),
    dark=(0.105, 0.054, 0.034),
    tan=(0.36, 0.205, 0.13),
)


def turny(P, c, a):
    """turn points about the axis y through c by the angles a (positive takes the front down)"""
    v = P - c
    co, si = np.cos(a), np.sin(a)
    return np.where(
        (np.abs(a) > 1e-9)[:, None],
        c + np.stack([v[:, 0] * co + v[:, 2] * si, v[:, 1], -v[:, 0] * si + v[:, 2] * co], 1),
        P,
    )


class Head:
    def __init__(
        s,
        p,
        tone,
        hair_rgb,
        lips=0.5,
        redness=1.0,
        age=0,
        beard=None,
        iris=(0.05, 0.03, 0.018),
        browd=1.0,
        low=0.12,
        hairline=None,
        scalp=1.0,
        neckw=0.12,
        smile=0.5,
        browup=0.25,
        squint=0.25,
        frown=0.0,
        freckle=0,
        moles=5,
        gaze=(0, 0),
        seed=None,
        bald=False,
        hairrough=0.52,
        lid=(3.0, 1.0),
        brow_rgb=None,
    ):
        """builds skin, eyes, lashes and brows. beard: None or stubble density 0..1. The skin is painted texel by texel in the undeformed face, then the expression is applied"""
        s.p = p
        n = s.n = p.name
        s.seed = seed or sum(map(ord, n))
        rg = np.random.default_rng(s.seed)
        V0 = p.V.copy()
        Q, W = p.Q, p.W
        s.E = E = p.eye['L']
        hw = W[:, BI['head']]
        hv = V0[hw > 0.9]
        s.top = hv[:, 2].max()
        s.back = hv[:, 0].min()
        s.k = k = (s.top - hv[:, 2].min()) / 0.230
        s.C = A((s.back + hv[:, 0].max()) / 2 - 0.004, 0, E[2] + 0.030 * k)
        s.Q = Q
        s.W = W
        s.hr = hair_rgb
        s.hl = hairline or ()
        lipU, lipL, ear, nose = [DATA[q] / 255.0 for q in ('lipU', 'lipL', 'ear', 'nose')]
        s.ear0 = ear
        ev = V0[(ear > 0.3) & (V0[:, 1] > V0[ear > 0.6][:, 1].max() - 0.014)]
        s.ec = ev.mean(0)
        s.ear = np.where(
            ((V0[:, 0] - s.ec[0]) / (0.024 * k)) ** 2 + ((V0[:, 2] - s.ec[2]) / (0.037 * k)) ** 2 < 1, ear, 0
        )
        s.lid = lid
        s.br = A(*(brow_rgb or hair_rgb))
        s.o = dict(
            lips=lips, red=redness, age=age, beard=beard or 0, browd=browd, scalp=scalp, freckle=freckle
        )
        s.base = A(*SKINS[tone])
        s.dark = s.base.mean() < 0.15
        # moles and freckles: centres, radii, strength
        m = int(moles + freckle * 260)
        u = rg.random((m, 2))
        s.sp = np.stack([lerp(-0.060, 0.060, u[:, 0]), lerp(-0.105, 0.055, u[:, 1])], 1)
        k_ = np.arange(m) < moles
        s.sp[~k_, 1] = rg.normal(-0.022, 0.020, (~k_).sum())
        s.spr = np.where(k_, rg.uniform(0.0007, 0.0014, m), rg.uniform(0.0006, 0.0013, m))
        s.spa = np.where(k_, rg.uniform(0.4, 0.9, m), rg.uniform(0.12, 0.40, m))
        ex = dict(smile=smile, up=browup, sq=squint, frown=frown)
        j = rg.normal(0, 1, 8)
        s.p = p
        p.V = s.express(V0, ex, j)
        p.N = vn(p.V, p.F)
        u = (V0[:, 0] > E[0]) & (hw > 0.5)
        s.V0f = V0[u]
        s.dVf = (p.V - V0)[u]
        zl = p.rig.J['clavL'][2] - low
        c = V0[Q].mean(1)
        wh = W[:, [BI['head'], BI['neck1'], BI['neck2']]].sum(1)[Q].mean(1)
        keep = ((wh > 0.02) | ((c[:, 2] > zl) & (np.abs(c[:, 1]) < neckw))) & (c[:, 2] > zl)
        ie = np.zeros(len(Q), bool)
        for S in 'LR':
            e = p.eye[S]
            ie |= (np.linalg.norm(c - e, axis=1) < p.er * 1.02) & (c[:, 0] < e[0] + 0.002)
        mouth = (
            (c[:, 0] < E[0] + 0.012)
            & (np.abs(c[:, 1]) < 0.030)
            & (c[:, 2] < E[2] - 0.035 * k)
            & (c[:, 2] > E[2] - 0.10 * k)
            & (hw[Q].mean(1) > 0.9)
        )
        inner = (
            mouth
            & (c[:, 0] > s.back + 0.075)
            & (np.linalg.norm(V0[Q[:, 0]] - V0[Q[:, 2]], axis=1) < 0.02)
            & (c[:, 0] > E[0] - 0.075)
        )
        V_ = p.V
        p.V = V0
        vis = keep & ~ie & ~(inner & cavity(p, c))
        p.V = V_
        if not bald:
            vis &= ~(
                (s.hairline(V0, *s.hl)[Q].min(1) > 0.020) & (hw[Q].min(1) > 0.5) & (s.ear[Q].max(1) < 0.02)
            )  # scalp that lies deep under the hair
        X = np.hstack([p.V, W, np.stack([lipU, lipL, ear, nose, hw], 1), V0])
        x, q, _ = compact(X, Q[vis])
        n0 = len(x)
        x, qs = catmull(x, q)
        G = cgrid(q, n0, len(x))
        f = tris(qs)
        P = x[:, :3]
        N = vn(P, f)
        C = x[:, -3:]
        y = np.abs(C[:, 1])
        z = (C[:, 2] - E[2]) / k
        r = 0.0003 * noise(C * 90, 5)
        if age:
            fr = ss(0.030, 0.040, z) * ss(0.045, 0.02, y) * (C[:, 0] > E[0])
            r += (
                -age
                * 0.0011
                * fr
                * np.clip(np.sin(C[:, 2] * 950 + 6 * y / 0.03 + noise(C * 40, 1)), 0, 1) ** 4
            )
            a = np.arctan2(C[:, 2] - E[2], y - E[1])
            cr = np.exp(-(((np.hypot(C[:, 2] - E[2], y - E[1]) - 0.026) / 0.007) ** 2)) * (np.abs(a) < 0.5)
            r += -age * 0.0009 * cr * np.clip(np.sin(a * 26), 0, 1) ** 2
        nl = (
            np.exp(-(((y - (0.021 + 0.30 * (E[2] - 0.040 * k - C[:, 2]))) / 0.0026) ** 2))
            * ss(0.030 * k, 0.040 * k, E[2] - C[:, 2])
            * ss(0.080 * k, 0.064 * k, E[2] - C[:, 2])
            * (C[:, 0] > E[0])
        )
        r += -(age * 0.0012 + 0.0005 * smile) * nl
        r += -0.00055 * s.crease(C)[0]
        P = P + N * r[:, None]
        x[:, :3] = P
        N = vn(P, f)
        w = x[:, 3 : 3 + NB]
        w = w / w.sum(1, keepdims=True)
        i, ft, px, own = ptex(p.at, np.hstack([P, x[:, 3 + NB :]]), G, s.paint, texel=0.00055)
        lp = np.maximum(x[:, 3 + NB], x[:, 4 + NB])[i].reshape(-1, 9).mean(1) > 0.30
        sk = dict(sss=1.6 if s.dark else 2.2, relief=0.05, img=f'mesh/{p.at.name}.ppm', T=306)
        ms = mat(n + '_skin', (1, 1, 1), 'skin', 'coat', rough=0.53 if s.dark else 0.52, **sk)
        ml = mat(n + '_lips', (1, 1, 1), 'skin', 'coat', rough=0.36, **sk)
        q = s.p.add(Part(P, f, [(ml if v else ms) for v in lp[own]], w, N, rm=(i, ft, px)))
        s.face = (P, f)
        s.shut = {}
        for S in ('LR' if p.blink else ''):
            e = p.eye[S]
            v = P - e
            r_ = np.linalg.norm(v, axis=1)
            el = np.degrees(np.arcsin(v[:, 2] / r_))
            k_ = (v[:, 0] > 0) & (np.abs(v[:, 1]) < 0.18 * r_) & (r_ < 1.13 * p.er) & (r_ > 1.0 * p.er)
            u_, l_ = el[k_ & (el > 2)].min(), el[k_ & (el < -6)].max()
            s.shut[S] = (0.86 * (u_ - l_), 0.16 * (u_ - l_))
        if p.blink:
            wl_ = {S: s.lidw(P, S) for S in 'LR'}
            q.pre = s.blinker(P, N, {S: wl_[S][0] for S in 'LR'}, {S: wl_[S][1] for S in 'LR'})
        s.mouthplug()
        s.hairmat(hairrough)
        s.eyes(iris, gaze)
        s.lashes()
        s.brows(browd)
        k2 = (
            W[:, [BI['head'], BI['neck1'], BI['neck2'], BI['chest'], BI['clavL'], BI['clavR']]].sum(1) > 0.5
        ) & (V0[:, 2] > p.rig.J['clavL'][2] - 0.25)
        s.cP = p.V[k2]
        s.cN = p.N[k2]

    def express(s, P, x, j):
        """small asymmetric displacements of the face: P in the rest pose"""
        k = s.k
        q = s.rel(P)
        y, z = q[:, 1], q[:, 2]
        ay = np.abs(y)
        sg = np.sign(y)
        fr = ss(-0.060, -0.030, q[:, 0]) * (s.p.W[:, BI['head']] > 0.5 if len(P) == len(s.p.W) else 1)
        D = np.zeros_like(P)
        g = lambda y0, z0, ry, rz: np.exp(-(((ay - y0) / ry) ** 2) - ((z - z0) / rz) ** 2) * fr
        lr = lambda a: 1 + a * np.tanh(y / 0.008)
        m = g(0.026, -0.066, 0.011, 0.010) * lr(0.25 * np.tanh(j[0])) * x['smile']
        D += np.stack([-0.0025 * m, 0.0032 * m * sg, 0.0036 * m], 1)
        m = g(0.040, -0.036, 0.016, 0.014) * x['smile']
        D += np.stack([0.0022 * m, 0.0005 * m * sg, 0.0014 * m], 1)
        m = g(0.032, 0.022, 0.020, 0.011)
        D[:, 2] += m * (0.0024 * x['up'] * lr(0.35 * j[1]) + 0.0007 * j[2] * np.tanh(y / 0.008))
        m = g(0.012, 0.018, 0.010, 0.010) * x['frown']
        D += np.stack([0.0010 * m, -0.0020 * m * sg, -0.0022 * m], 1)
        w = ss(-0.05, -0.12, z) * fr
        D[:, 1] += (
            w * 0.0008 * j[3] + np.exp(-(((z + 0.034) / 0.016) ** 2) - (y / 0.018) ** 2) * fr * 0.0009 * j[4]
        )
        D[:, 2] += 0.0008 * j[5] * np.tanh(y / 0.03) * ss(-0.03, -0.06, z) * fr
        D += (
            np.stack([noise(P * 17 + 3.1 * i, s.seed + i) for i in range(3)], 1)
            * A(0.0009, 0.0010, 0.0010)
            * fr[:, None]
        )
        out = P + D
        for S in 'LR':  # lids turn about the eye centre
            up, lo = s.lidw(out, S)
            a = np.radians(
                up * (s.lid[0] + 7.5 * x['sq'] + (1.4 * j[6] if S == 'L' else -1.4 * j[6]))
                - lo * (s.lid[1] + 4.5 * x['sq'])
            )
            out = turny(out, s.p.eye[S], a)
        # close the lips: the corners stay, the middle of the lower lip meets the upper one
        if len(P) == len(s.p.W):
            m = np.exp(-((y / 0.020) ** 4)) * fr
            out[:, 2] += m * (0.0007 * DATA['lipL'] / 255.0 - 0.0004 * DATA['lipU'] / 255.0) * k
        return out

    def lidw(s, P, S):
        """share of the upper and lower lid movement that points take part in"""
        e = s.p.eye[S]
        v = P - e
        r = np.linalg.norm(v, axis=1)
        u = v / np.maximum(r, 1e-9)[:, None]
        near = ss(s.p.er * 1.45, s.p.er * 1.12, r) * (v[:, 0] > 0)
        return near * ss(-0.05, 0.16, u[:, 2]) * ss(0.95, 0.60, u[:, 2]), near * ss(
            -0.10, -0.28, u[:, 2]
        ) * ss(-0.95, -0.60, u[:, 2])

    def blinker(s, P, N, wu, wl):
        """wu, wl {S: weights}: lids turn about the eye centres when the person blinks"""
        p = s.p

        def pre(ph):
            c = p.blink(ph)
            k = c[:, None, None] > 1e-3
            out = np.repeat(P[None], len(ph), 0)
            nn = None if N is None else np.repeat(N[None], len(ph), 0)
            for t in np.where(c > 1e-3)[0]:
                for S in 'LR':
                    a = np.radians(c[t] * (wu[S] * s.shut[S][0] - wl[S] * s.shut[S][1]))
                    out[t] = turny(out[t], p.eye[S], a)
                    if N is not None:
                        nn[t] = turny(nn[t], 0 * p.eye[S], a)
            return out, nn

        return pre

    def inear(s, P, g=1.0):
        return ((P[:, 0] - s.ec[0]) / (0.023 * s.k * g)) ** 2 + (
            (P[:, 2] - s.ec[2]) / (0.036 * s.k * g)
        ) ** 2 < 1

    def rel(s, P):
        return (P - A(s.E[0], 0, s.E[2])) / s.k

    def crease(s, c):
        """fold of the upper lid and the lash line, points c in the undeformed face"""
        a = np.stack([c[:, 0], np.abs(c[:, 1]), c[:, 2]], 1) - s.E
        r = np.linalg.norm(a, axis=1)
        el = np.degrees(np.arcsin(np.clip(a[:, 2] / np.maximum(r, 1e-9), -1, 1)))
        y = a[:, 1] / (s.p.er)
        w = (a[:, 0] > 0) * ss(1.5, 1.25, r / s.p.er) * ss(1.0, 0.75, np.abs(y - 0.02))
        z0 = s.fold0 - 9 * y * y
        return np.exp(-(((el - z0) / 2.6) ** 2)) * w, w * ss(s.p.er * 1.12, s.p.er * 1.035, r) * (
            el > -3 - 10 * (y > 0.6)
        ) * (r > s.p.er * 0.97)

    fold0 = 27.0

    def mouthplug(s):
        """moist inner lips behind the mouth line, so that a gap between the lips never looks black"""
        k = s.k
        y = np.linspace(-0.0245, 0.0245, 17) * k
        up, lo = DATA['lipU'] > 140, DATA['lipL'] > 140
        V = s.p.V
        G = []
        for yy in y:
            n = np.abs(V[:, 1] - yy) < 0.0045 * k
            a, b_ = V[n & up], V[n & lo]
            a = a if len(a) else V[up][[np.abs(V[up][:, 1] - yy).argmin()]]
            b_ = b_ if len(b_) else V[lo][[np.abs(V[lo][:, 1] - yy).argmin()]]
            xm = max(a[:, 0].max(), b_[:, 0].max())
            a, b_ = a[a[:, 0] > xm - 0.007 * k], b_[b_[:, 0] > xm - 0.007 * k]
            z0 = [q[:, 2] for q in (a, b_) if len(q)]
            G.append(
                (
                    xm - 0.0062 * k - 0.0035 * k * ss(0.012 * k, 0.022 * k, abs(yy)),
                    yy,
                    (z0[0].min() + z0[-1].max()) / 2,
                )
            )
        G = np.array(G)
        G = np.stack(
            [
                np.convolve(np.pad(G[:, i], 2, 'edge'), np.ones(5) / 5, 'valid') if i != 1 else G[:, 1]
                for i in range(3)
            ],
            1,
        )
        z = np.linspace(-1, 1, 7)[None, :, None] * A(0, 0, 0.0045 * k)
        V = G[:, None] + z - A(0.003, 0, 0) * np.linspace(-1, 1, 7)[None, :, None] ** 2
        m = Mesh()
        grid(m, V, mat('inner_lip', (0.21, 0.075, 0.065), 'skin', 'coat', rough=0.3, T=307))
        q = m2part(m)
        if q.N[:, 0].mean() < 0:
            q.f = q.f[:, ::-1]
            q.N = -q.N
        q.W = s.p.rigid(q.V, 'head')
        s.p.add(q)

    def hairline(s, P, recess=0.0, grow=0.0):
        """signed amount (m) by which points lie inside the hair-bearing scalp"""
        q = (P - s.C) / s.k
        az = np.degrees(np.arctan2(np.abs(q[:, 1]), q[:, 0]))
        z = (P[:, 2] - s.E[2]) / s.k
        zl = np.interp(
            az,
            [0, 18, 32, 45, 58, 68, 76, 86, 100, 112, 125, 145, 180],
            [
                0.066 + recess * 0.4,
                0.066 + recess * 0.7,
                0.061 + recess * 1.5,
                0.050 + recess,
                0.026,
                -0.002,
                -0.026,
                -0.004,
                0.012,
                0.000,
                -0.026,
                -0.052,
                -0.060,
            ],
        )
        return z - zl + grow

    def browline(s, t):
        return (
            s.E[1] + (-0.0175 + 0.040 * t) * s.k,
            s.E[2] + (0.0175 + 0.0075 * np.sin(np.pi * (t * 0.80 + 0.05)) - 0.004 * ss(0.6, 1, t)) * s.k,
            (0.0028 * (1 - 0.75 * ss(0.5, 1, t))) * s.k,
        )

    def paint(s, Y):
        """linear skin colour of points; Y: position, lip/ear/nose/head masks, position in the undeformed face"""
        F, c = Y[:, 3:8], Y[:, 8:11]
        o = s.o
        q = s.rel(c)
        y = np.abs(q[:, 1])
        x, z = q[:, 0], q[:, 2]
        E1 = s.E[1] / s.k
        front = ss(-0.055, -0.035, x)
        hd = ss(0.3, 0.7, F[:, 4])
        G = lambda y0, z0, ry, rz: np.exp(-(((y - y0) / ry) ** 2) - ((z - z0) / rz) ** 2) * front
        hr = A(*s.hr)
        b = s.base
        dark = s.dark
        M = lambda a, b_, t: a + (b_ - a) * t[:, None]
        n1, n2, n3, n4 = noise(c * 32, 3), noise(c * 110, 4), noise(c * 420, 5), noise(c * 1100, 6)
        r = (
            0.10
            + 0.42 * G(0.037, -0.036, 0.018, 0.017)
            + 0.50 * ss(0.1, 0.7, F[:, 3])
            + 0.55 * F[:, 2] * s.inear(c, 1.15)
            + 0.28 * G(0, -0.093, 0.018, 0.012)
            + 0.22 * G(0.013, -0.041, 0.005, 0.005)
            + 0.16 * n1
            + 0.13 * n2
        )
        r = np.where(F[:, 4] > 0.5, r, 0.16 + 0.22 * n1 + 0.08 * n2) * o['red']
        col = M(b, b * (A(0.90, 0.62, 0.60) if not dark else A(0.90, 0.76, 0.76)), r.clip(-0.15, 1))
        col = col * (1 + 0.035 * n1 + 0.04 * n2 + 0.045 * n3 + 0.035 * n4)[:, None]
        col = col * (1 + 0.05 * (G(0, 0.050, 0.035, 0.018) - G(0.045, -0.075, 0.02, 0.02)))[:, None]
        dk = (
            0.34 * np.exp(-((np.hypot((y - E1) / 1.45, z + 0.001) / 0.0140) ** 2))
            + 0.26 * G(E1 - 0.004, -0.0155, 0.012, 0.005)
        ) * front
        col = M(col, col * (A(0.70, 0.58, 0.60) if not dark else A(0.62, 0.58, 0.62)), dk.clip(0, 1))
        d = np.linalg.norm(np.stack([c[:, 0], np.abs(c[:, 1]), c[:, 2]], 1) - s.E, axis=1)
        rim = ss(s.p.er * 1.13, s.p.er * 1.02, d) * front
        col = M(col, b * A(0.85, 0.52, 0.50), rim * 0.75)
        col = M(
            col,
            A(0.42, 0.17, 0.15) * (1 if not dark else 0.55),
            np.exp(-(((y - E1 + 0.0150) / 0.0026) ** 2) - ((z + 0.0015) / 0.0026) ** 2) * front * 0.8,
        )
        cr, la = s.crease(c)
        col = M(col, col * (A(0.62, 0.48, 0.46) if not dark else A(0.55, 0.50, 0.50)), (cr * 0.55).clip(0, 1))
        col = M(
            col, lerp(A(0.030, 0.018, 0.014), b * 0.45, 0.45 if s.o['age'] else 0.1), (la * 0.72).clip(0, 1)
        )
        if len(s.sp):
            i = np.where((front > 0.5) & (z < 0.075) & (z > -0.12))[0]
            t = np.zeros(len(i))
            qy, qz = q[i, 1], z[i]
            for (sy, sz), sr, sa in zip(s.sp, s.spr, s.spa):
                t = np.maximum(t, sa * np.exp(-(((qy - sy) ** 2 + (qz - sz) ** 2) / sr**2)))
            col[i] = M(col[i], b * A(0.42, 0.26, 0.20), t)
        if o['beard']:
            jaw = ss(-0.030, -0.042, z + 0.018 * ss(0.025, 0.055, y) - 0.060 * ss(0.056, 0.068, y)) * ss(
                -0.112, -0.098, z + 0.25 * (x + 0.03) * (x < -0.03)
            )
            mus = ss(0.031, 0.024, y) * ss(-0.042, -0.048, z) * ss(-0.066, -0.060, z)
            clr = 1 - 0.75 * np.exp(-(((y - 0.040) / 0.012) ** 2) - ((z + 0.047) / 0.010) ** 2)
            g = np.maximum(jaw * clr, mus) * ss(-0.090, -0.055, x) * hd * o['beard'] * (1 + 0.25 * n2)
            g = g.clip(0, 1)
            col = M(col, col * A(0.66, 0.72, 0.78) if not dark else col * 0.7, g * 0.75)
            hs = noise(c * 2300, 8)
            col = M(col, hr * 0.7, g * (0.12 + 0.60 * ss(-0.05, 0.50, hs + 0.25 * n3)))
        for yy in (1, -1):
            t = ((yy * c[:, 1] - s.E[1]) / s.k + 0.0175) / 0.040
            _, zc, hh = s.browline(t.clip(0, 1))
            m = (
                np.exp(-(((c[:, 2] - zc) / (hh * 1.05)) ** 4))
                * ss(-0.06, 0.06, t)
                * ss(1.05, 0.85, t)
                * front
            )
            col = M(
                col,
                s.br * 0.8 + b * 0.14,
                m
                * min(1.0, o['browd'] + 0.15)
                * (0.40 + 0.16 * n4 + 0.12 * noise(c * A(300, 900, 2600), 11)).clip(0, 1),
            )
        lp = ss(0.10, 0.42, np.maximum(F[:, 0], F[:, 1]) + 0.05 * n3) * hd
        lc = lerp(b, A(0.42, 0.13, 0.115) * min(1, b.mean() / 0.30 + 0.18), o['lips']) * (0.85 if dark else 1)
        col = M(
            col,
            lc
            * (1 + 0.10 * noise(c * A(300, 1500, 300), 7) + 0.06 * n3)[:, None]
            * (1 - 0.22 * ss(0.3, 0.9, F[:, 0])[:, None]),
            lp,
        )
        h = s.hairline(c, *s.hl)
        t = (
            ss(-0.007, 0.006, h + 0.0035 * n3 + 0.002 * n2) * o['scalp'] * (1 - F[:, 2] * s.inear(c)) * hd
        ).clip(0, 1)
        return M(col, hr * 0.6, t).clip(0.002, 0.95)

    def head_part(s, V, f, m, N=None):
        return s.p.add(Part(V, f, m, s.p.rigid(V, 'head'), N))

    def hairmat(s, rough=0.42, **k):
        """a strip of single hairs: columns are hairs of different shade, rows run from root to tip"""
        r = np.random.default_rng(3)
        W = 2048
        v = r.normal(0, 1, W)
        v = 0.20 * v + 0.17 * np.convolve(np.r_[v, v[:15]], np.ones(16) / 4, 'valid')[:W]
        t = np.linspace(0, 1, 48)[:, None]
        hu = r.normal(0, 0.10, W)
        c = (
            A(*s.hr)
            * 1.15
            * np.exp(v)[None, :, None]
            * lerp(0.62, 1.18, ss(0, 0.8, t))[..., None]
            * np.stack([1 + hu * 0.3, 1 + 0 * hu, 1 - hu], 1)[None]
        )
        s.strip = s.p.at.add(c[None])[0]
        s.hm = mat(
            s.n + '_hair', (1, 1, 1), 'hair', 'coat', rough=rough, img=f'mesh/{s.p.at.name}.ppm', T=302, **k
        )

    def hairuv(s, n, rows, rng, texels=14):
        """pixel uv of both edges of n ribbons at relative lengths rows: (n,len(rows),2,2)"""
        x = rng.uniform(0, 2040 - texels, n)
        u = np.zeros((n, len(rows), 2, 2))
        u[..., 0] = x[:, None, None] + np.array([0, texels])
        u[..., 1] = s.strip[1] + (np.asarray(rows) * 46.5)[None, :, None] + 0.2
        return u

    def eyes(s, iris, gaze):
        n = s.n
        r = s.p.er * 0.985
        m = 176
        g = np.linspace(-1, 1, m)
        Y, Z = np.meshgrid(g, -g)
        ro = np.hypot(Y, Z) * r * 1e3
        ph = np.arctan2(Z, Y)
        P = np.stack([np.cos(ph) * 2.5, np.sin(ph) * 2.5, ro * 0.35], -1).reshape(-1, 3)
        fb = (
            noise(np.stack([np.cos(ph) * 13, np.sin(ph) * 13, ro * 0.5], -1).reshape(-1, 3), 2) * 0.6
            + noise(np.stack([np.cos(ph) * 32, np.sin(ph) * 32, ro * 0.9], -1).reshape(-1, 3), 4) * 0.4
        ).reshape(m, m)
        w0 = noise(P, 5).reshape(m, m)
        rd = 6.5
        ir = A(*iris)
        sc = lerp(
            A(0.50, 0.455, 0.42), A(0.46, 0.30, 0.26), (ss(0.45, 0.95, np.abs(Y)) * 0.55)[..., None]
        ) * (0.85 if s.dark else 1)
        vein = (ridge(np.stack([Y * 5, Z * 9, 0 * Y + 1.5], -1).reshape(-1, 3), 8).reshape(m, m) ** 10) * ss(
            0.5, 0.9, np.abs(Y)
        )
        sc = lerp(sc, A(0.42, 0.14, 0.11), (vein * 0.5)[..., None])
        ic = ir * 1.25 * (1 + 0.75 * fb + 0.2 * w0)[..., None]
        ic = (
            lerp(ic, ic * A(1.5, 1.15, 0.75), (np.exp(-(((ro - 2.5) / 0.7) ** 2)) * 0.6)[..., None])
            * lerp(1, 0.20, ss(4.6, rd, ro))[..., None]
        )
        im = lerp(ic, sc, ss(rd - 0.55, rd + 0.45, ro)[..., None])
        im = lerp(A(0.003, 0.003, 0.003), im, ss(1.55, 1.95, ro)[..., None])
        o = s.p.at.add(im[None].clip(0.002, 0.9))[0]
        em = mat(
            n + '_eye', (1, 1, 1), 'skin', 'coat', rough=0.045, ior=1.38, img=f'mesh/{s.p.at.name}.ppm', T=306
        )
        for S in 'LR':
            y = 1 if S == 'L' else -1
            i0 = 0.0066 / r
            th = np.array([0, 0.12, 0.25, 0.38, i0, i0 * 1.12, i0 * 1.35, 0.80, 1.0, 1.25, 1.5])
            a = np.arange(28) * 2 * np.pi / 28
            R = r * (1 + 0.030 * np.clip(1 - (th / (i0 * 1.12)) ** 2, 0, 1))
            D = np.stack(
                [
                    np.cos(th)[:, None] + 0 * a,
                    np.sin(th)[:, None] * np.cos(a),
                    np.sin(th)[:, None] * np.sin(a),
                ],
                -1,
            )
            P = (R[:, None, None] * D) @ (RZ(y * -1.2 + gaze[0]) @ RY(2 - gaze[1])).T + s.p.eye[S]
            q = Mesh()
            grid(q, P, em, closed_v=True)
            q = m2part(q)
            if (q.N[60] @ (P[2, 4] - s.p.eye[S])) < 0:
                q.f = q.f[:, ::-1]
                q.N = -q.N
            px = np.stack(
                [o[0] + (D[..., 1].ravel() + 1) / 2 * (m - 1), o[1] + (1 - D[..., 2].ravel()) / 2 * (m - 1)],
                1,
            )
            q.W = s.p.rigid(q.V, 'head')
            q.rm = (np.arange(len(q.V)), q.f, px)
            s.p.add(q)
            if s.p.gaze:

                def pre(ph, q=q, e=s.p.eye[S]):
                    gz = s.p.gaze(ph)
                    Rm = [RZ(a) @ RY(b_) for a, b_ in gz]
                    return np.stack([(q.V - e) @ r_.T + e for r_ in Rm]), np.stack([q.N @ r_.T for r_ in Rm])

                q.pre = pre

    def lashes(s, n=150):
        rg = np.random.default_rng(5)
        L = np.unique(s.p.lash)
        V = s.p.V[L]
        for S in 'LR':
            e = s.p.eye[S]
            v = V[np.abs(V[:, 1] - e[1]) < 0.024] - e
            for up in (1, -1):
                w = v[v[:, 2] * up > 0.0004 * up if up > 0 else v[:, 2] < -0.0015]
                r = np.linalg.norm(w, axis=1)
                if len(w) < 8:
                    continue
                a = w[r < s.p.er * 1.12]
                a = a if len(a) > 4 else w[r < np.median(r)]
                o = np.argsort(a[:, 1])
                a = a[o]
                yy = np.sort(rg.uniform(a[0, 1], a[-1, 1], n if up > 0 else n // 2))
                P = np.stack(
                    [
                        np.interp(
                            yy, a[:, 1], np.convolve(np.pad(a[:, i], 1, 'edge'), [0.25, 0.5, 0.25], 'valid')
                        )
                        for i in range(3)
                    ],
                    1,
                )
                u = nrm(P)
                t = (yy - a[0, 1]) / (a[-1, 1] - a[0, 1])
                t = t if S == 'L' else 1 - t
                u = nrm(P)
                ln = (
                    (0.0052 if up > 0 else 0.0030)
                    * (0.75 if s.o['age'] else 1)
                    * (0.55 + 0.45 * np.sin(np.pi * np.clip(t * 0.85 + 0.15, 0, 1)))
                    * rg.uniform(0.75, 1.1, len(yy))
                )
                d = nrm(
                    u * A(1, 1.0, 0.3)
                    + A(0, 0, 0.10 * up)
                    + A(0, 1, 0) * ((t - 0.45) * (1.1 if S == 'L' else -1.1))[:, None]
                    + rg.normal(0, 0.07, (len(yy), 3))
                )
                m1 = P + d * ln[:, None] * 0.5
                tip = P + nrm(d + A(0, 0, 0.28 * up)) * ln[:, None]
                sd = nrm(np.cross(d, A(0, 0, 1.0))) * 0.000055
                X = np.stack([P - sd, P + sd, m1 - sd * 0.8, m1 + sd * 0.8, tip], 1) + e
                f = (
                    np.arange(len(yy))[:, None, None] * 5 + np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]])
                ).reshape(-1, 3)
                q = s.head_part(
                    X.reshape(-1, 3),
                    f,
                    (
                        mat('lash_grey', (0.075, 0.060, 0.050), 'hair', 'diffuse')
                        if s.o['age']
                        else mat('lash', (0.016, 0.011, 0.009), 'hair', 'diffuse')
                    ),
                )
                if s.p.blink:
                    z_ = np.zeros(len(q.V))
                    o_ = z_ + 1
                    q.pre = s.blinker(
                        q.V,
                        None,
                        {S: o_ if up > 0 else z_, 'LR'[S == 'L']: z_},
                        {S: z_ if up > 0 else o_, 'LR'[S == 'L']: z_},
                    )

    def onface(s, yz, lift=0):
        """project (y,z) onto the front of the face; returns points and normals"""
        P, f = s.face
        t = P[f]
        nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        k = (nn[:, 0] > 0) & (t[:, :, 0].min(1) > s.E[0] - 0.06)
        t = t[k]
        nn = nrm(nn[k])
        out = np.zeros((len(yz), 3))
        on = np.zeros((len(yz), 3))
        a, b, c = t[:, 0, 1:], t[:, 1, 1:], t[:, 2, 1:]
        ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        Nv = vn(P, f)[f[k]]
        for i, (y, z) in enumerate(yz):
            l1 = ((y - a[:, 0]) * (c[:, 1] - a[:, 1]) - (z - a[:, 1]) * (c[:, 0] - a[:, 0])) / ar
            l2 = ((b[:, 0] - a[:, 0]) * (z - a[:, 1]) - (b[:, 1] - a[:, 1]) * (y - a[:, 0])) / ar
            m = (l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6)
            if not m.any():
                out[i] = np.nan
                continue
            x = t[:, 0, 0] * (1 - l1 - l2) + t[:, 1, 0] * l1 + t[:, 2, 0] * l2
            x = np.where(m, x, -9)
            j = x.argmax()
            out[i] = (x[j], y, z)
            on[i] = nrm(Nv[j, 0] * (1 - l1[j] - l2[j]) + Nv[j, 1] * l1[j] + Nv[j, 2] * l2[j])
        return out + on * lift, on

    def brows(s, dens, n=230):
        """fine tapering hairs over the painted brow; the brow follows the expression because it is laid on the deformed face"""
        r = np.random.default_rng(s.seed + 7)
        k = s.k
        for y0 in (1, -1):
            m = int(n * (dens + 0.1) * 1.7)
            t = r.random(m) ** 0.9
            u = r.normal(0, 0.8, m).clip(-1.5, 1.5)
            yy, zc, hh = s.browline(t)
            dz = np.interp(y0 * yy, *s.browshift(y0))
            p0 = np.stack([yy, zc + dz + u * hh], 1)
            an = np.radians(lerp(68, -14, ss(0, 0.55, t)) - u * 12 + r.normal(0, 8, m))
            L = (0.0062 * k * (1 - 0.25 * t)) * r.uniform(0.7, 1.2, m)
            p1 = p0 + np.stack([np.cos(an), np.sin(an)], 1) * L[:, None]
            a, na = s.onface(p0 * A(y0, 1), 0.0001)
            b, nb = s.onface(p1 * A(y0, 1), 0.0005)
            ok = np.isfinite(a[:, 0] + b[:, 0])
            a, b, na = a[ok], b[ok], na[ok]
            d = nrm(b - a)
            w = np.cross(na, d) * 0.00015
            md = lerp(a, b, 0.55) + na * 0.0003
            V = np.stack([a - w, a + w, md - w * 0.8, md + w * 0.8, b], 1).reshape(-1, 3)
            f = (np.arange(len(a))[:, None, None] * 5 + np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]])).reshape(
                -1, 3
            )
            N = np.repeat(na, 5, 0)
            g = vn(V, f)
            f = np.where(((g[f[:, 0]] * na[f[:, 0] // 5]).sum(1) < 0)[:, None], f[:, ::-1], f)
            x = r.uniform(0, 2040, len(a))
            px = np.stack(
                [
                    np.stack([x, x + 1, x, x + 1, x], 1),
                    np.tile(s.strip[1] + A(4, 4, 20, 20, 34), (len(a), 1)),
                ],
                -1,
            ).reshape(-1, 2)
            q = s.head_part(V, f, s.hm, N)
            q.rm = (np.arange(len(V)), f, px)

    def browshift(s, y0):
        """vertical displacement of the brow by the expression, sampled along y"""
        t = np.linspace(0, 1, 9)
        yy, zc, _ = s.browline(t)
        i = [np.argmin((s.V0f[:, 1] - y * y0) ** 2 + (s.V0f[:, 2] - z) ** 2) for y, z in zip(yy, zc)]
        d = s.dVf[i, 2]
        o = np.argsort(yy * y0)
        return (yy * y0)[o], d[o]

    # ----- hair
    def surf(s, P, pts=None, nor=None):
        """distance to and normal of the nearest head/neck/shoulder point"""
        B = s.cP if pts is None else pts
        BN = s.cN if nor is None else nor
        D = np.zeros(len(P))
        N = np.zeros((len(P), 3))
        for i in range(0, len(P), 2000):
            x = P[i : i + 2000]
            d = (x**2).sum(1)[:, None] + (B**2).sum(1) - 2 * x @ B.T
            j = np.argpartition(d, 4, 1)[:, :4]
            w = 1 / (np.take_along_axis(d, j, 1).clip(0) + 2e-6)
            w /= w.sum(1, keepdims=True)
            n = nrm((BN[j] * w[..., None]).sum(1))
            q = (B[j] * w[..., None]).sum(1)
            N[i : i + 2000] = n
            D[i : i + 2000] = ((x - q) * n).sum(1)
        return D, N

    def cap(s, thick, bump=0, freq=60, comb=None, grow=0.0, recess=0.0, seed=1, contrast=0.42, dots=False):
        """the mass of hair next to the scalp: a shell whose texture is noise smeared along the combing direction"""
        P, Q = s.p.V, s.Q
        h = s.hairline(P, recess, grow)
        k = (s.W[:, BI['head']] > 0.35) & (s.ear < 0.05)
        q = Q[(h[Q].max(1) > -0.012) & k[Q].all(1)]
        x, q, _ = compact(np.hstack([P, h[:, None]]), q)
        n0 = len(x)
        x, qs = catmull(x, q)
        G = cgrid(q, n0, len(x))
        f = tris(qs)
        N = vn(x[:, :3], f)
        t = thick * ss(-0.004, 0.022, x[:, 3]) - 0.0012 * ss(
            0.002, -0.004, x[:, 3] + 0.0025 * noise(x[:, :3] * 170, 3)
        )
        V = x[:, :3] + N * (t + bump * ridge(x[:, :3] * freq, seed) * ss(0, 0.02, x[:, 3]))[:, None]
        hr = A(*s.hr)

        def fun(Y):
            p, n = Y[:, :3], nrm(Y[:, 3:6])
            a = 0
            b = 0
            if dots:
                a = noise(p * 900, 3) * 1.6
                b = noise(p * 330, 4)
            else:
                d = comb(p, n)
                d = nrm(d - n * (d * n).sum(1)[:, None])
                for j in range(-4, 5):
                    z = p + d * j * 0.0021
                    i = np.floor(z / 0.00075).astype(np.int64)
                    a = a + _h(i[:, 0], i[:, 1], i[:, 2], 7) * 0.45
                    i = np.floor(z / 0.0028).astype(np.int64)
                    b = b + _h(i[:, 0], i[:, 1], i[:, 2], 9) * 0.35
            return (hr * 0.92 * np.exp(contrast * (a * 0.8 + b * 0.5))[:, None]).clip(0.002, 0.9)

        i, ft, px, _ = ptex(s.p.at, np.hstack([V, N]), G, fun, texel=0.0007)
        q = s.head_part(V, f, s.hm)
        q.rm = (i, ft, px)

    def roots(s, n, rng, recess=0.0, grow=0.0, mask=None):
        P, Q = s.p.V, s.Q
        k = (s.W[:, BI['head']] > 0.35) & (s.ear < 0.05)
        f = tris(Q[k[Q].all(1)])
        t = P[f]
        a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        i = rng.choice(len(f), n * 4, p=a / a.sum())
        u = rng.random((n * 4, 2))
        u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
        X = t[i, 0] * (1 - u.sum(1, keepdims=True)) + t[i, 1] * u[:, :1] + t[i, 2] * u[:, 1:]
        m = s.hairline(X, recess, grow) > rng.random(len(X)) ** 2 * 0.006
        if mask is not None:
            m &= mask(s.rel(X)) > rng.random(len(X))
        return X[m][:n]

    def strands(
        s,
        X,
        length,
        comb,
        layer,
        width=0.0016,
        seg=6,
        lift=0.6,
        grav=0.0,
        wave=0.0,
        rng=None,
        taper=0.25,
        W=None,
        stiff=0.6,
        flat=0.35,
        body=None,
        clump=0.12,
        end=None,
        hug=None,
        kids=4,
        spread=0.0035,
        frizz=0.0008,
    ):
        """guide hairs grown from X along comb(P,N)->direction, each carrying kids finer locks. layer: distance kept from the skin"""
        n = len(X)
        rng = rng or np.random.default_rng(1)
        length = np.broadcast_to(length, n)
        layer = np.broadcast_to(layer, n)
        _, N0 = s.surf(X)
        p = X + N0 * 0.001
        P = [p]
        d = nrm(comb(p, N0) + N0 * lift + rng.normal(0, clump, (n, 3)))
        fz = rng.uniform(0, 6.28, n)
        NN = [N0]
        for i in range(seg):
            st = (length / seg)[:, None]
            c = comb(p, NN[-1]) + rng.normal(0, clump * 0.35, (n, 3))
            t = (i + 1) / seg
            d = nrm(d * stiff + (1 - stiff) * nrm(c) + A(0, 0, -grav) * t)
            if wave:
                d = nrm(d + wave * np.sin(fz + i * 1.7)[:, None] * np.cross(NN[-1], d))
            q = p + d * st
            D, N = s.surf(q)
            want = layer * np.minimum(1, (i + 1) / (seg * 0.35))
            k = want - D
            kk = np.where(k > 0, k, np.minimum(0, k + 0.004) * 0.5)
            if hug is not None:
                h_ = ss(hug - 0.03, hug, q[:, 2])
                kk = kk * (1 - h_) + k * h_
            q = q + N * kk[:, None]
            if body is not None:
                q = body(q)
            if end is not None:
                q = end(q, p)
            d = nrm(q - p)
            p = q
            P.append(p)
            NN.append(N)
        P = np.stack(P, 1)
        NN = np.stack(NN, 1)
        o = P.copy()
        P[:, 1:-1] = 0.25 * o[:, :-2] + 0.5 * o[:, 1:-1] + 0.25 * o[:, 2:]
        P = P + NN * ((o - P) * NN).sum(-1, keepdims=True).clip(0)  # smooth guides, not sunk into the head
        return s.locks(P, NN, width, rng, kids, spread, frizz, flat, taper, W)

    def locks(
        s, P, NN, width, rng, kids=4, spread=0.0035, frizz=0.0008, flat=0.35, taper=0.25, W=None, smoothn=0.8
    ):
        """thin tapering ribbons around guide curves P (n,k,3) with outward normals NN; adds one Part"""
        n, k, _ = P.shape
        g = np.repeat(np.arange(n), kids)
        t = np.linspace(0, 1, k)[None, :, None]
        m = len(g)
        T0 = nrm(np.gradient(P, axis=1))
        sd0 = nrm(np.cross(T0, NN))
        a = rng.uniform(-1, 1, (m, 1, 1)) * spread
        b = rng.uniform(-0.7, 0.7, (m, 1, 1)) * spread * 0.6
        cv = rng.normal(0, 1, (m, 1, 3)) * frizz
        Q = (
            P[g]
            + (sd0[g] * a + NN[g] * b * np.minimum(1, t * 3)) * (1 - 0.35 * t**2)
            + cv * t**2
            + rng.normal(0, frizz * 0.25, (m, k, 3)) * t
        )
        fly = rng.random(m) < 0.015
        Q[fly] += (
            NN[g[fly]] * rng.uniform(0.002, 0.007, (fly.sum(), 1, 1))
            + rng.normal(0, 0.0035, (fly.sum(), 1, 3))
        ) * t**1.5
        ln = 1 - rng.random((m, 1, 1)) ** 3 * 0.30
        Q = np.stack(
            [Q[:, 0]] + [Q[:, j] for j in range(1, k - 1)] + [lerp(Q[:, k - 2], Q[:, k - 1], ln[:, 0])], 1
        )
        N = NN[g]
        T = nrm(np.gradient(Q, axis=1))
        o = nrm(N + rng.normal(0, 0.16, (m, 1, 3)))
        side = nrm(np.cross(T, o))
        o = np.cross(side, T)
        tl = rng.normal(0, flat, (m, 1, 1))
        sd = side * np.cos(tl) + o * np.sin(tl)
        w = (width * rng.uniform(0.6, 1.35, m))[:, None] * (1 - (1 - taper) * np.linspace(0, 1, k) ** 2.5)
        w = w[..., None]
        nn = nrm(o * np.cos(tl) - side * np.sin(tl) + smoothn * N)
        S = np.stack([Q - sd * w / 2, Q + sd * w / 2], 2)
        Nn = np.stack([nrm(nn - sd * 0.35), nrm(nn + sd * 0.35)], 2)
        uv = s.hairuv(m, np.linspace(0, 1, k), rng, max(3, int(width / 0.00016)))
        nv = 2 * k - 1  # the tip is one vertex
        V = S.reshape(m, 2 * k, 3)[:, :nv]
        Nn = Nn.reshape(m, 2 * k, 3)[:, :nv]
        uv = uv.reshape(m, 2 * k, 2)[:, :nv]
        V = V.copy()
        V[:, -1] = Q[:, -1]
        F = []
        for j in range(k - 2):
            F += [(2 * j, 2 * j + 1, 2 * j + 3), (2 * j, 2 * j + 3, 2 * j + 2)]
        F += [(2 * k - 4, 2 * k - 3, 2 * k - 2)]
        f = (np.arange(m)[:, None, None] * nv + np.array(F)).reshape(-1, 3)
        V = V.reshape(-1, 3)
        Nn = Nn.reshape(-1, 3)
        c = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        f = np.where(((c * Nn[f[:, 0]]).sum(1) < 0)[:, None], f[:, ::-1], f)
        q = s.p.add(Part(V, f, s.hm, s.p.rigid(V, 'head') if W is None else W(V), Nn))
        q.rm = (np.arange(len(V)), f, uv.reshape(-1, 2))
        return q


def cavity(p, c):
    """faces of the mouth interior: hidden behind the lips"""
    k = (p.W[:, BI['head']] > 0.9) & (np.abs(p.V[:, 1]) < 0.04) & (p.V[:, 2] > c[:, 2].min())
    V = p.V[k]
    r = np.zeros(len(c), bool)
    E = p.eye['L']
    s = np.where(
        (np.abs(c[:, 1]) < 0.032)
        & (c[:, 2] < E[2] - 0.03)
        & (c[:, 2] > E[2] - 0.12)
        & (c[:, 0] > E[0] - 0.09)
    )[0]
    for i in s:
        d = np.abs(V[:, 1:] - c[i, 1:]).max(1) < 0.008
        r[i] = d.any() and V[d, 0].max() - c[i, 0] > 0.0095
    return r


def hands(p, tone, nails=None):
    """hand and wrist skin painted per texel: knuckles, palms, veins and nails. nails: varnish colour"""
    b = A(*SKINS[tone])
    dark = b.mean() < 0.15
    M = lambda a, b_, t: a + (b_ - a) * t[:, None]
    palm = lerp(b, A(0.42, 0.25, 0.19), 0.75 if dark else 0.25)
    nl = A(*nails) if nails else lerp(b, A(0.62, 0.40, 0.34), 0.75 if not dark else 0.55)

    def fun(Y):
        c = Y[:, 3:6]
        t, l, h, pl, kn = Y[:, 6:11].T
        n1, n2, n3, n4 = noise(c * 45, 2), noise(c * 160, 3), noise(c * 500, 4), noise(c * 1100, 5)
        bk = ss(0.2, -0.3, pl)
        r = (
            0.18
            + 0.20 * n1
            + 0.12 * n2
            + 0.55 * kn * bk
            + 0.45 * ss(0.0, 0.8, t) * (1 - 0.5 * bk)
            + 0.25 * ss(0.2, 0.6, pl)
        )
        col = M(b, palm, ss(-0.05, 0.45, pl))
        col = M(col, col * (A(0.90, 0.62, 0.58) if not dark else A(0.80, 0.70, 0.68)), r.clip(-0.1, 1))
        col = col * (1 + 0.03 * n1 + 0.04 * n2 + 0.05 * n3 + 0.035 * n4)[:, None]
        wr = kn * bk * np.clip(np.sin((c @ A(0.35, 0.2, 1.0)) * 2600 + 3 * n2), 0, 1) ** 3
        col = col * (1 - 0.18 * wr)[:, None]
        v = ridge(c * A(55, 55, 26), 9) ** 6 * bk * (t < -0.5) * (1 - kn)
        col = M(col, col * A(0.78, 0.88, 0.98), v * 0.45)
        m = ss(0.34, 0.42, t) * ss(1.02, 0.97, t) * ss(1.0, 0.82, np.abs(l)) * ss(0.25, 0.5, h)
        nc = nl * (1 + 0.05 * n2)[:, None]
        if not nails:
            nc = M(nc, A(0.62, 0.52, 0.44), ss(0.86, 0.90, t))
            nc = M(nc, A(0.62, 0.47, 0.42) * (0.7 if dark else 1), ss(0.47, 0.42, t + 0.05 * l**2))
        col = M(
            col,
            col * 0.62,
            (
                ss(0.28, 0.36, t) * ss(1.05, 1.0, t) * ss(1.16, 1.0, np.abs(l)) * ss(0.15, 0.4, h) * (1 - m)
            ).clip(0, 1)
            * 0.7,
        )
        return M(col, nc, m).clip(0.002, 0.95)

    X = np.hstack([p.V, p.V, p.hm_, p.W])
    sk = dict(img=f'mesh/{p.at.name}.ppm', T=305)
    ms = mat(p.name + '_hand', (1, 1, 1), 'skin', 'coat', rough=0.50, sss=1.8, relief=0.06, **sk)
    mn = mat(p.name + '_nail', (1, 1, 1), 'skin', 'coat', rough=0.12 if nails else 0.28, **sk)
    for S in 'LR':
        k = p.W[
            :,
            [
                i
                for i, b_ in enumerate(BONES)
                if (b_.startswith('finger') or b_[:4] in ('hand', 'ftwi')) and b_.endswith(S)
            ],
        ].sum(1)
        w = nrm(p.rig.J['hand' + S] - p.rig.J['farm' + S])
        t = (p.V - p.rig.J['hand' + S]) @ w
        q = p.Q[(k[p.Q] > 0.5).all(1) & (t[p.Q].min(1) > -0.10)]
        x, q, _ = compact(X, q)
        P = x[:, :3]
        f = tris(q)
        W = x[:, 11:]
        i, ft, px, own = ptex(p.at, x[:, :11], qgrid(q), fun, texel=0.00055)
        m = x[:, 6:11][i].reshape(-1, 4, 5).mean(1)
        nail = (m[:, 0] > 0.40) & (m[:, 0] < 1.0) & (np.abs(m[:, 1]) < 0.95) & (m[:, 2] > 0.35)
        p.add(
            Part(
                P,
                f,
                [mn if v else ms for v in nail[own]],
                W / W.sum(1, keepdims=True),
                vn(P, f),
                rm=(i, ft, px),
            )
        )


# ---------------------------------------------------------------- garment details
def skirtW(p, z0, z1, follow=0.55, split=0.10):
    J = p.rig.J

    def f(P, W):
        w = (ss(z0, z1, P[:, 2]) * (np.abs(P[:, 1]) < 0.32))[:, None]
        l = ss(-split, split, P[:, 1])[:, None]
        T = np.zeros_like(W)
        T[:, [BI['hips']]] = 1 - follow
        T[:, [BI['thighL']]] = follow * l
        T[:, [BI['thighR']]] = follow * (1 - l)
        return W * (1 - w) + T * w

    return f


def skirt_sim(rt=0.088, rk=0.066, rs=0.060, gap=0.010, z0=None):
    """keeps a hanging skirt outside the moving legs: capsule push-out alternated with smoothing"""

    def make(p, P, f):
        J = p.rig.J
        zt = J['hips'][2] + 0.07 if z0 is None else z0
        mask = (P[:, 2] < zt) & (np.abs(P[:, 1]) < 0.34)
        free = ss(zt, zt - 0.08, P[:, 2])[:, None] * mask[:, None]

        def T(v, Ms):
            D = np.zeros_like(v)
            for t, M in enumerate(Ms):
                x = v[t].copy()
                caps = []
                for S in 'LR':
                    q = lambda b, k: M[BI[b], :, :3] @ J[k] + M[BI[b], :, 3]
                    h, k_, a = (
                        q('thigh' + S, 'thigh' + S),
                        q('shin' + S, 'shin' + S),
                        q('foot' + S, 'foot' + S),
                    )
                    caps += [(h, k_, rt, rk), (k_, a, rk, rs)]
                c0 = 0.5 * (caps[0][0] + caps[2][0])
                for it in range(10):
                    d = np.zeros_like(x)
                    o0 = x - c0
                    o0[:, 2] = 0
                    for a, b, r0, r1 in caps:
                        L = np.linalg.norm(b - a)
                        u = (b - a) / L
                        q_ = (x - a) @ u
                        s = q_.clip(0, L)
                        o = x - a - s[:, None] * u
                        out = nrm(o0 - (o0 @ u)[:, None] * u)
                        rr = r0 + (r1 - r0) * s / L + gap
                        oo = (o * out).sum(1)
                        h2 = rr**2 - ((o**2).sum(1) - oo**2)
                        push = (
                            np.where(h2 > 0, -oo + np.sqrt(h2.clip(0)), 0).clip(0, 0.05)
                            * (q_ < L * 0.999)
                            * (q_ > -0.03)
                        )
                        m_ = push > (d**2).sum(1) ** 0.5
                        d[m_] = out[m_] * push[m_, None]
                    d = smooth_attr(d * free, f, 2) * free
                    x = x + d * 1.1
                e = smooth_attr(x - v[t], f, 3) * mask[:, None]
                D[t] = e
            if len(D) > 3:
                q_ = D[:-1]
                q_ = 0.25 * np.roll(q_, 1, 0) + 0.5 * q_ + 0.25 * np.roll(q_, -1, 0)
                D = np.concatenate([q_, q_[:1]])
            T.disp = D
            return v + D

        return T

    return make


def leg_profile(p, b, gap, extra=()):
    """radius of the clothed legs and hips as tables over height along the bone and angle, in the rest frame of each bone"""
    J = p.rig.J
    X = [p.V]
    if getattr(b, 'under', None) is not None:
        P, _ = nets(coarse(b.under, 0.02))
        X.append(P)
    lg = [i for i, b_ in enumerate(BONES) if b_[:4] in ('thig', 'shin')]
    X += [
        q.V[q.W[:, lg].sum(1) > 0.5] for q in p.parts[: p.parts_legs] if q.W is not None
    ]  # trousers as they really hang
    X = np.concatenate(X)
    out = []
    for S in 'LR':
        y = 1 if S == 'L' else -1
        h, k, a = J['thigh' + S], J['shin' + S], J['foot' + S]
        for bn, o, e in (('thigh' + S, h, k), ('shin' + S, k, a)):
            L = np.linalg.norm(e - o)
            u = (e - o) / L
            ex = nrm(A(1, 0, 0) - u * u[0])
            ey = np.cross(u, ex)
            q = X - o
            t = q @ u
            m = (
                (X[:, 1] * y > -0.004)
                & (t > -0.12 * (bn[0] == 't') - 0.02)
                & (t < L + 0.05)
                & (X[:, 2] < J['hips'][2] + 0.06)
            )
            r = q[m] - t[m][:, None] * u
            rh = np.hypot(r @ ex, r @ ey)
            m2 = rh < 0.17
            ns, na = 16, 20
            T = np.zeros((ns, na))
            i = ((t[m][m2] + 0.12) / (L + 0.17) * (ns - 1)).round().astype(int).clip(0, ns - 1)
            j = np.floor((np.arctan2((r @ ey)[m2], (r @ ex)[m2]) / (2 * np.pi) % 1) * na).astype(int) % na
            np.maximum.at(T, (i, j), rh[m2])
            for _ in range(4):
                T = np.where(
                    T > 0,
                    T,
                    np.maximum(
                        np.maximum(np.roll(T, 1, 1), np.roll(T, -1, 1)),
                        np.maximum(np.r_[T[:1], T[:-1]], np.r_[T[1:], T[-1:]]),
                    ),
                )
            T = np.maximum(T, (T + np.roll(T, 1, 1) + np.roll(T, -1, 1)) / 3) + gap
            out.append((BI[bn], o, u, ex, ey, L, T, -0.05 if bn[0] == 't' else -0.005))
    return out


def swing_sim(
    zt=0.05,
    gap=0.007,
    stretch=0.0,
    pull=0.012,
    bend=0.10,
    drag=0.9,
    rt=0.088,
    rk=0.066,
    rs=0.060,
    sub=4,
    it=8,
    body=True,
):
    """skirts, coat tails and shirt tails as hanging cloth: walked for one lead-in stride and then recorded over the loop, with gravity, the wind of walking, and the clothed legs in the way"""

    def make(p, P, f):
        J = p.rig.J
        z1 = J['hips'][2] + zt
        p.parts_legs = len(p.parts) - 1
        old = skirt_sim(rt, rk, rs, gap, z1 + 0.02)(p, P, f)

        def T(v, Ms):
            v0 = old(v, Ms)
            n = len(v) - 1
            if n < 4:
                return v0
            sel = np.where((P[:, 2] < z1 + 0.03) & (np.abs(P[:, 1]) < 0.34))[0]
            r = np.full(len(P), -1)
            r[sel] = np.arange(len(sel))
            ff = f[(r[f] >= 0).all(1)]
            sel = np.unique(ff)
            r[:] = -1
            r[sel] = np.arange(len(sel))
            ff = r[ff]
            N = Net(ff, len(sel))
            c0, c1 = N.C.T
            L0 = np.linalg.norm(P[sel][c1] - P[sel][c0], axis=1).astype('f4') * (1 + stretch)
            kk = np.where(np.arange(len(L0)) < N.ne, 1.0, bend).astype('f4')
            w = (
                1.35 / np.maximum(np.bincount(c0, kk, len(sel)) + np.bincount(c1, kk, len(sel)), 1e-3)
            ).astype('f4')[:, None]
            free = ss(z1, z1 - 0.07, P[sel, 2]).astype('f4')[:, None]
            prof = leg_profile(p, p.bf0, gap)
            per = p.per / n
            dt = per / sub
            tg = v0[:n, sel].astype('f4')
            x = tg[(-24) % n].copy()
            vel = (tg[(-23) % n] - tg[(-24) % n]) / per
            rec = np.zeros((n + 1, len(sel), 3), 'f4')
            Nn = ff

            def collide(q, M):
                for bn, o, u, ex, ey, L, Tb, t0_ in prof:
                    Rb = M[bn, :, :3]
                    y = (q - M[bn, :, 3]) @ Rb - o
                    t = y @ u
                    a = y @ ex
                    b_ = y @ ey
                    rh = np.sqrt(a * a + b_ * b_) + 1e-6
                    s_ = ((t + 0.12) / (L + 0.17) * (Tb.shape[0] - 1)).clip(0, Tb.shape[0] - 1.001)
                    m = (t > t0_) & (t < L + 0.02)
                    i = s_.astype(int)
                    fs = s_ - i
                    an = (np.arctan2(b_, a) / (2 * np.pi) % 1) * Tb.shape[1] - 0.5
                    j = np.floor(an).astype(int)
                    fa = an - j
                    j0, j1 = j % Tb.shape[1], (j + 1) % Tb.shape[1]
                    R_ = (Tb[i, j0] * (1 - fa) + Tb[i, j1] * fa) * (1 - fs) + (
                        Tb[i + 1, j0] * (1 - fa) + Tb[i + 1, j1] * fa
                    ) * fs
                    d = np.where(m, R_ - rh, 0).clip(0, 0.03)
                    k = d > 0
                    if k.any():
                        q[k] += (
                            ((d[k] / rh[k])[:, None] * (a[k][:, None] * ex + b_[k][:, None] * ey))
                            @ Rb.T
                            * np.minimum(1, free[k] * 3)
                        )
                    if t0_ > -0.02:  # the bent knee sticks out beyond both bones: a ball round the joint
                        c = M[bn, :, :3] @ o + M[bn, :, 3]
                        e = q - c
                        l = np.sqrt((e * e).sum(1)) + 1e-6
                        d = (np.sort(Tb[:2].ravel())[-8] + 0.004 - l).clip(0, 0.03)
                        k = d > 0
                        q[k] += (e[k] * (d[k] / l[k])[:, None] * np.minimum(1, free[k] * 3)).astype('f4')
                return q

            for t in range(-24, n + 1):
                if t >= 0:
                    rec[t] = x
                if t == n:
                    break
                a, b = tg[t % n], tg[(t + 1) % n]
                Ma, Mb = Ms[t % n], Ms[t % n + 1]
                for q_ in range(sub):
                    fr = (q_ + 1) / sub
                    goal = a + (b - a) * fr
                    vel = vel * (1 - 1.6 * dt)
                    vel[:, 2] -= 9.8 * dt * 0.55
                    vel[:, 0] -= drag * dt * (vel[:, 0] + 1.3)
                    q = x + vel * dt
                    q = q + (goal - q) * (1 - free * (1 - pull))
                    M = Ma + (Mb - Ma) * fr
                    for i_ in range(it):
                        e = q[c1] - q[c0]
                        l = np.sqrt((e * e).sum(1)).clip(1e-6)
                        u = e * ((l - L0) / l * kk * 0.5)[:, None]
                        u = np.concatenate([u, -u])[N.o]
                        q += np.add.reduceat(u, N.st, 0) * w * free
                        if i_ % 2:
                            q = collide(q, M)
                    vel = ((q - x) / dt).clip(-2.6, 2.6)
                    x = q
            gap_ = rec[n] - rec[0]
            rec = rec[:n] - gap_[None] * (np.arange(n) / n - 0.5)[:, None, None]
            rec = 0.25 * np.roll(rec, 1, 0) + 0.5 * rec + 0.25 * np.roll(rec, -1, 0)
            lg = [i for i, b_ in enumerate(BONES) if b_[:4] in ('hips', 'thig', 'shin')]
            G = []
            for q in p.parts[
                : p.parts_legs
            ]:  # the clothed legs themselves: what the tables missed at the bent knee
                k = np.where((q.W[:, lg].sum(1) > 0.6) & (q.V[:, 2] > P[sel, 2].min() - 0.12))[0]
                if len(k) > 60 and q.V[k, 2].min() < z1 - 0.05:
                    G.append((q.V[k], nrm(vn(q.V, q.f)[k]), q.W[k]))
            LV, LN, LW = [np.concatenate(a) for a in zip(*G)]
            u = np.linspace(0, len(LV) - 1, min(len(LV), 4500)).astype(int)
            LV, LN, LW = LV[u], LN[u], LW[u]
            for t in range(n):
                q = fair(rec[t].astype(float), ff, 2)
                q = collide((rec[t] + (q - rec[t]) * free).astype('f4'), Ms[t])
                T_ = np.tensordot(LW, Ms[t], 1)
                B = (np.einsum('nij,nj->ni', T_[:, :, :3], LV) + T_[:, :, 3]).astype('f4')
                Bn = np.einsum('nij,nj->ni', T_[:, :, :3], LN).astype('f4')
                b2 = (B * B).sum(1)
                for _ in range(3):
                    j = ((q * q).sum(1)[:, None] + b2 - 2 * q @ B.T).argmin(1)
                    e = q - B[j]
                    d = (e * Bn[j]).sum(1)
                    m = (d < gap) & (d > -0.045) & ((e * e).sum(1) < 0.05**2)
                    dq = np.zeros_like(q)
                    dq[m] = Bn[j[m]] * (gap + 0.001 - d[m])[:, None]
                    dq = np.where(m[:, None], dq, smooth_attr(dq, ff, 2, 0.6)).astype('f4')
                    q = q + dq * np.minimum(1, free * 4)
                rec[t] = q
            D = np.zeros_like(v)
            D[:n, sel] = rec - v[:n, sel]
            D[:n] += 0
            o = ~np.isin(np.arange(len(P)), sel)
            D[:n, o] = v0[:n, o] - v[:n, o]
            D[n] = D[0]
            T.disp = D
            if VERB:
                print(
                    '   swing: loop gap %.3f m, moves up to %.3f m'
                    % (np.linalg.norm(gap_, axis=1).max(), np.linalg.norm(np.ptp(D, axis=0), axis=1).max())
                )
            T.posed = v + D
            return T.posed

        return T

    return make


def neckring(c, th, r=None):
    """points where the garment meets the neck opening, for azimuths th (deg, 0 = front, + = left)"""
    J = c.p.rig.J
    o = A(J['neck1'][0] - 0.069, 0, c.zb)
    n = c.np_
    a = J['neck1']
    t0 = ((o - a) @ n) / (nrm(J['head'] - a) @ n)
    ax = a + nrm(J['head'] - a) * t0
    t = np.radians(th)
    d = np.stack([np.cos(t), np.sin(t), 0 * t], 1)
    d[:, 2] = -(d @ n) / n[2]
    d = nrm(d)
    tt = np.linspace(0, 0.2, 81)
    R = (c.nr if r is None else r) - 0.002
    Pt = (
        ax
        + d[None] * np.minimum(tt, R)[:, None, None]
        + (tt - R).clip(0)[:, None, None] * nrm(d + n / 0.6)[None]
    )
    s = c.F(Pt)
    k = (s > 0).argmax(0)
    k = np.where(s.max(0) > 0, k, 80)
    k = np.convolve(np.pad(k.astype(float), 4, 'reflect'), np.ones(9) / 9, 'valid')
    i = k.astype(int).clip(0, 79)
    f = (k - i)[:, None]
    j = np.arange(len(th))
    B = Pt[i, j] * (1 - f) + Pt[i + 1, j] * f
    return ax, d, B, np.linalg.norm(B - ax, axis=1)


def pushout(F, P, m):
    sh = P.shape
    P = P.reshape(-1, 3).copy()
    for _ in range(4):
        P += F.grad(P) * (m - F(P)).clip(0, 0.05)[:, None]
    return P.reshape(sh)


def gridpart(p, P, mat, W=None, close=False, wb=None, it=2):
    nu, nv = P.shape[:2]
    I = np.arange(nu * nv).reshape(nu, nv)
    if close:
        I = np.concatenate([I, I[:, :1]], 1)
    q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
    V = P.reshape(-1, 3)
    f = tris(q)
    r = (
        attach(W, V, f, mat)
        if W is not None and not callable(W) and not isinstance(W, str)
        else p.add(
            Part(
                V,
                f,
                mat,
                p.weights(V, f, it=it, bones=wb) if W is None else (W(V) if callable(W) else p.rigid(V, W)),
            )
        )
    )
    if mat in p.fab:
        px = griduv(p, np.concatenate([P, P[:, :1]], 1) if close else P, p.fab[mat], close, stitch=not close)
        if close:
            n1 = nv + 1
            J = np.arange(nu * n1).reshape(nu, n1)
            i = np.concatenate([np.arange(nu * nv).reshape(nu, nv), np.arange(nu)[:, None] * nv], 1).ravel()
            q = np.stack([J[:-1, :-1], J[1:, :-1], J[1:, 1:], J[:-1, 1:]], -1).reshape(-1, 4)
            r.rm = (i, tris(q), px)
        else:
            r.rm = (np.arange(len(V)), f, px)
    return r


NW = ('chest', 'clav', 'neck')


def collar(
    c, mat, h1=0.034, ov=0.020, tip=0.02, gap=14, r=None, roll=0.006, n=60, neck=0.010, hugk=0.75, lift=0.006
):
    """stand-and-fall collar: the stand leans in to the neck, the leaf falls back over the neck seam by ov (tip more at the points)"""
    th = np.linspace(gap, 360 - gap, n)
    ax, d, B, rr = neckring(c, th, r)
    up = nrm(c.p.rig.J['head'] - c.p.rig.J['neck1'])
    t = np.minimum(th, 360 - th) / 180.0
    fr = np.exp(-(((t - gap / 180.0) / 0.14) ** 2))
    hs = h1 * (1 - 0.30 * fr)
    T0 = B + up * hs[:, None]
    hit = cast(c.b.all, T0 + d * 0.02, -d, L=0.10)
    top_ = lerp(T0, hit + d * neck, hugk)
    top_ = top_.copy()
    k = np.ones(5) / 5
    top_ = np.stack([np.convolve(np.pad(top_[:, i], 2, 'edge'), k, 'valid') for i in range(3)], 1)
    P = [lerp(B, top_, v) - up * (0.008 * (v < 0)) for v in (-0.12, 0, 0.5, 1)]
    P = [pushout(c.b.all, q, neck * 0.6) for q in P]
    o = P[-1] + up * roll * 0.7 + d * roll * 0.5
    P += [o, o + d * roll * 0.8 - up * roll * 0.4]
    side = np.sign(np.sin(np.radians(th)))[:, None] * A(0, 1, 0)
    E = (
        B
        + d * (ov + 0.35 * tip * fr)[:, None]
        - A(0, 0, 1) * (tip * fr * 0.9)[:, None]
        + side * (tip * fr * 0.25)[:, None]
    )
    E = pushout(c.F, E - A(0, 0, 0.004), lift)
    for v in (0.35, 0.7, 1.0):
        P.append(pushout(c.F, lerp(P[5], E, v) + d * (0.004 * np.sin(np.pi * v)), lift))
    Q = np.array(P)
    Q = np.concatenate([Q, Q[8:9] - 0.0025 * c.F.grad(Q[8]), Q[7:8] - 0.004 * c.F.grad(Q[7])])
    return gridpart(c.p, Q.transpose(1, 0, 2), mat, W=c)


def band(
    c,
    mat,
    h=0.03,
    thick=0.006,
    gap=0,
    r=None,
    lean=-0.1,
    n=64,
    neck=0.004,
    below=0.024,
    open_=None,
    scrunch=0,
    taper=None,
    lap=False,
):
    """rib/stand collar: a rounded band round the neck opening (gap in degrees at the front)"""
    th = np.linspace(gap, 360 - gap, n + (gap == 0))
    ax, d, B, rr = neckring(c, th, r)
    up = nrm(c.p.rig.J['head'] - c.p.rig.J['neck1'])
    t = np.minimum(th, 360 - th) / 180.0
    hh = h * (np.ones_like(t) if taper is None else lerp(taper, 1, ss(0, 0.6, t)))
    pr = [
        (-below / h, thick * 0.4),
        (0, thick * 0.7),
        (0.4, thick),
        (0.8, thick * 0.9),
        (1, thick * 0.4),
        (1.02, -0.0),
        (0.9, -thick * 0.5),
        (0.4, -thick * 0.6),
        (-below / h, -thick * 0.6),
    ]
    P = np.array(
        [
            B
            + up * (hh * v)[:, None]
            + d * (lean * hh * v + e + scrunch * np.sin(th * 0.21 + v * 5))[:, None]
            for v, e in pr
        ]
    )
    P = pushout(c.b.all, P, neck)
    if lap:
        q = c.place(P[0])[0]
        g = c.F.grad(q)
        P = np.concatenate(
            [(q - g * 0.006)[None], (q + g * 0.0010)[None], (lerp(q, P[1], 0.12) + g * 0.0030)[None], P[1:-1]]
        )
        return gridpart(c.p, P.transpose(1, 0, 2), mat, W=c)
    return gridpart(c.p, P.transpose(1, 0, 2), mat, wb=NW)


def hood(c, mat, big=1.0, seed=0):
    th = np.linspace(3, 357, 64)
    ax, d, B, rr = neckring(c, th)
    t = np.minimum(th, 360 - th) / 180.0
    bk = ss(0.15, 0.95, t)
    a = np.arange(18) * 2 * np.pi / 18
    up = A(0, 0, 1.0)
    P = []
    for i in range(len(th)):
        rw = lerp(0.010, 0.050, bk[i]) * big
        rh = lerp(0.017, 0.034, bk[i]) * big
        cc = B[i] + d[i] * (rw * 0.45 - 0.010) + up * (rh * 0.45 + 0.004 * bk[i])
        tilt = -0.75 * bk[i] - 0.15
        x = np.cos(a) * rw
        z = np.sin(a) * rh * (1 + 0.35 * np.cos(a) * bk[i])
        q = 1 + 0.07 * np.sin(3 * a + th[i] * 0.09) + 0.05 * np.sin(5 * a - th[i] * 0.13)
        P.append(
            cc
            + ((x * np.cos(tilt) - z * np.sin(tilt)) * q)[:, None] * d[i]
            + ((x * np.sin(tilt) + z * np.cos(tilt)) * q)[:, None] * up
        )
    P = np.array(P)
    sh = P.shape
    P = pushout(c.b.all, P, 0.005)
    P = P + (noise(P.reshape(-1, 3) * A(26, 26, 12), seed) * 0.004).reshape(sh[:2] + (1,)) * nrm(
        P - P.mean(1, keepdims=True)
    )
    return gridpart(c.p, P, mat, close=True, wb=NW, it=4)


def button(c, y, z, r, mat, x=0.3, lift=0.002):
    q = cast(c.F, A(x, y, z)[None], A(-np.sign(x), 0, 0))
    P, N = c.place(q)
    n = N[0]
    o = P[0] + n * lift
    M = frame(n, (0, 1, 0.01))
    a = np.arange(12) * 2 * np.pi / 12
    V = [
        o + n * (h) + M[:, 1] * np.cos(a)[:, None] * rr + M[:, 2] * np.sin(a)[:, None] * rr
        for h, rr in ((-0.002, r), (0.0012, r), (0.002, r * 0.85), (0.0014, r * 0.55), (0.0014, 0.0001))
    ]
    return gridpart(c.p, np.array(V), mat, W=c, close=True)


def placket(c, mat, z0, z1, w=0.016, lift=0.0022, y0=0, nv=30, x=0.3):
    return patch(
        c.p,
        c,
        patchgrid(c, -w, w, z0, z1, 3, nv, x, lambda u, v, Y, Z: (Y + (y0(Z) if callable(y0) else y0), Z)),
        lift,
        mat,
    )


def pocket(c, mat, y, z, w, h, lift=0.003, slant=0, x=0.3, flap=0):
    f = lambda u, v, Y, Z: (Y, Z + slant * (u - 0.5) * w)
    patch(c.p, c, patchgrid(c, y - w / 2, y + w / 2, z, z + h, 9, 9, x, f), lift, mat)
    if flap:
        patch(
            c.p,
            c,
            patchgrid(c, y - w / 2 - 0.003, y + w / 2 + 0.003, z + h - flap, z + h + 0.006, 9, 5, x, f),
            lift + 0.004,
            mat,
        )


def lapels(c, mat, opening, zt, zb, w=0.075, notch=0.72):
    for s in (1, -1):

        def fn(u, v, Y, Z):  # u across, v up
            e = opening(Z)
            wd = (
                w
                * np.sin(np.clip(v / notch, 0, 1) * np.pi / 2) ** 0.9
                * np.where(v > notch, 1 - 0.55 * ((v - notch) / (1 - notch)), 1)
                + 0.004
            )
            return s * (e - 0.004 + wd * u), Z + 0.012 * u * (v > 0.3)

        patch(c.p, c, patchgrid(c, 0, 1, zb, zt, 9, 26, 0.3, fn), 0.005, mat)


def ribbon(c, path, w, lift, mat, axis=None, n=60, wb=None):
    """strap: a band of width w laid on the garment along a polyline of guess points"""
    p = np.asarray(path, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, L[-1], n)
    q = np.stack([pchip(L, p[:, k], t) for k in range(3)], 1)
    q = c.place(q, 0, 14)[0]
    for _ in range(3):
        q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
    q, N = c.place(q)
    T = nrm(np.gradient(q, axis=0))
    sd = nrm(np.cross(N, T))
    G = np.stack([q + sd * w * k for k in (-0.5, -0.25, 0, 0.25, 0.5)])
    Q, Nn = c.place(G)
    N = nrm(Nn + N[None])
    G = G * 0.6 + Q * 0.4
    l = lift
    P = np.concatenate([G[:1] + N[:1] * (l - 0.007), G + N * l, G[-1:] + N[-1:] * (l - 0.007)])
    return gridpart(c.p, P, mat, W=c)


def blob(c, r, e=0.35, n=(28, 40), bulge=0, seed=0, nz=0.0, freq=12):
    """superellipsoid grid"""
    v = np.linspace(-np.pi / 2, np.pi / 2, n[0])
    u = np.arange(n[1]) * 2 * np.pi / n[1]
    f = lambda x, k: np.sign(x) * np.abs(x) ** k
    P = np.stack(
        [
            f(np.cos(v), e)[:, None] * f(np.cos(u), e),
            f(np.cos(v), e)[:, None] * f(np.sin(u), e),
            np.repeat(f(np.sin(v), e)[:, None], n[1], 1),
        ],
        -1,
    )
    Q = P * A(*r)
    if nz:
        Q = Q + nrm(P) * (noise(Q.reshape(-1, 3) * freq, seed) * nz).reshape(n[0], n[1], 1)
    return Q + A(*c)


def hang(p, V, f, mat, S, grip, amp=0.35, yaw=0, lag=0.05):
    """object hanging upright from hand S; V relative to the grip point (rest coordinates given by grip)"""
    W = p.rigid(V, 'hand' + S)
    q = Part(V, f, mat, W)

    def T(v, Ms):
        g = np.array([M[BI['hand' + S], :, :3] @ grip + M[BI['hand' + S], :, 3] for M in Ms])
        n = len(Ms)
        xs = g[:, 0] - g[:, 0].mean()
        sw = np.degrees(np.roll(xs[:-1], 2)) * amp if n > 1 else np.zeros(1)
        sw = np.r_[sw, sw[:1]] if n > 1 else sw
        return np.stack([V @ (RY(-float(sw[i])) @ RZ(yaw)).T + g[i] for i in range(n)])

    q.T = T
    return p.add(q)


def write_mats(full):
    fn = os.path.join(HERE, 'materials_people.txt')
    old = {}
    if os.path.exists(fn) and not full:
        for l in open(fn):
            if l.strip() and l[0] != '#':
                old[l.split()[0]] = l.rstrip()
    old.update(MATS)
    open(fn, 'w', newline='\n').write(
        '# generated by people.py\n' + '\n'.join(old[k] for k in sorted(old)) + '\n'
    )


# ---------------------------------------------------------------- hair styles
def hair_short(
    h,
    seed=1,
    mask=None,
    n=850,
    top=0.050,
    side=0.016,
    part=1,
    recess=0.0,
    grow=0.0,
    vol=0.016,
    fringe=0.0,
    sweep=0.75,
    curl=0.0,
    width=0.0015,
    kids=5,
    lay=0.45,
):
    """cut short at the sides, longer and brushed over on top"""
    r = np.random.default_rng(seed)
    X = h.roots(n, r, recess, grow, mask)
    q = h.rel(X)
    up = ss(0.028, 0.075, q[:, 2])
    L = lerp(side, top, up) * r.uniform(0.80, 1.12, len(X))
    la = lerp(0.0038, vol, up) * r.uniform(0.35, 1.05, len(X))

    def comb(P, N):
        q = h.rel(P)
        z = q[:, 2:3]
        x = q[:, :1]
        t = ss(0.03, 0.08, z)
        f = ss(-0.03, 0.01, x)
        w = noise(P * 38, seed)[:, None] * 0.35
        return t * (
            A(-0.45, 0, 0) * (1 - f * fringe * 2) + A(0, part * sweep, 0) * f + A(0, 1, 0) * w + N * 0.16
        ) + (1 - t) * (A(-0.35, 0, -1) + A(1, 0, 0) * w)

    h.cap(0.0030, comb=comb, grow=grow, recess=recess, seed=seed)
    h.strands(
        X,
        L,
        comb,
        la,
        width=width,
        seg=4,
        stiff=0.45,
        rng=r,
        lift=lerp(0.16, lay, up)[:, None],
        wave=curl,
        kids=kids,
        clump=0.07,
        spread=0.0040,
    )


def hair_crop(h, seed=1, n=2600, L=0.008, grow=0.0, recess=0.0, bump=0.0015):
    """very short, tight hair"""
    r = np.random.default_rng(seed)
    h.cap(0.0028, bump=bump, freq=260, grow=grow, recess=recess, seed=seed, dots=True, contrast=0.5)
    X = h.roots(n, r, recess, grow)
    h.strands(
        X,
        L * r.uniform(0.6, 1.2, len(X)),
        lambda P, N: N + 0,
        0.007,
        width=0.0011,
        seg=2,
        rng=r,
        lift=1.0,
        clump=0.8,
        flat=1.0,
        kids=2,
        spread=0.002,
        frizz=0.0012,
    )


def hair_long(
    h,
    seed=1,
    n=530,
    zend=-0.17,
    side=1,
    part=0.012,
    vol=0.016,
    wave=0.0,
    grow=0.0,
    front=1.0,
    tuck=0.0,
    coll=None,
    inward=0.0,
    width=0.0026,
    kids=6,
):
    """parted hair falling to zend (relative to the eyes); coll: garment field to rest on"""
    r = np.random.default_rng(seed)
    X = h.roots(n, r, 0, grow)
    q = h.rel(X)
    yp = part * side * 1.0
    k = h.k
    lay = vol * r.uniform(0.15, 1.0, len(X)) * (1 - 0.35 * ss(0.06, 0.10, q[:, 2])) + 0.0062
    L = (
        (np.maximum(0.02, q[:, 2] - zend) + 0.035 * ss(0.03, 0.09, q[:, 2]) + 0.02 * (np.abs(q[:, 0]) < 0.05))
        * k
        * r.uniform(0.90, 1.02, len(X))
    )
    sgn = np.where(q[:, 1] > yp, 1.0, -1.0)

    def comb(P, N, sg=None):
        z = (P[:, 2:3] - h.E[2]) / k
        x = (P[:, :1] - h.E[0]) / k
        sg = np.where(P[:, 1] > yp * k, 1.0, -1.0) if sg is None else sg
        t = ss(0.05, 0.095, z)
        f = ss(-0.055, 0.0, x)
        d = (
            t * (sg[:, None] * A(0, 1.0, 0) * (0.45 + 0.55 * f) + A(-0.55, 0, 0) * (1 - 0.25 * f))
            + (1 - t) * A(-0.10, 0, -1.2)
            + f * (1 - t) * A(-0.45 - tuck, 0, 0) * ss(-0.02, 0.03, z)
            + f * ss(0.02, 0.06, z) * sg[:, None] * A(0, 0.35, 0)
        )
        return (
            nrm(d)
            + A(-inward, 0, 0) * ss(-0.10, -0.16, z)
            - inward * A(0, 1, 0) * np.sign(P[:, 1:2]) * ss(-0.10, -0.16, z)
        )

    def body(q):
        if coll is not None:
            d = coll(q)
            m = (d < 0.006 + lay * 0.5) & (q[:, 2] < h.E[2] - 0.135 * k)
            if m.any():
                q[m] += coll.grad(q[m]) * (0.006 + lay[m] * 0.5 - d[m]).clip(0, 0.03)[:, None]
        fx = h.E[0] - 0.012 * k
        m = (np.abs(q[:, 1]) < 0.062 * k) & (q[:, 2] < h.E[2] + 0.03 * k) & (q[:, 0] > fx - 0.03 * k)
        q[m, 1] = np.sign(sgn[m]) * np.maximum(
            np.abs(q[m, 1]), 0.060 * k * front + 0.004
        )  # keep the face free
        z = (q[:, 2] - h.E[2]) / k
        m = (q[:, 0] > h.E[0] - 0.055 * k) & (z < 0.075) & (z >= 0.03)
        lim = lerp(0.060, 0.004, ss(0.03, 0.072, z[m])) * k
        q[m, 1] = sgn[m] * np.maximum(q[m, 1] * sgn[m], lim + 0.0 * lim)
        return q

    h.cap(0.0032, grow=grow, comb=comb, seed=seed)
    q = h.strands(
        X,
        L,
        lambda P, N: comb(P, N, sgn),
        lay,
        width=width,
        seg=7,
        rng=r,
        lift=0.25,
        grav=0.55,
        wave=wave,
        stiff=0.55,
        body=body,
        clump=0.05,
        taper=0.5,
        W=lambda V: lweights(h, V, coll),
        flat=0.28,
        hug=h.E[2] + 0.045 * k,
        kids=kids,
        spread=0.0060,
        frizz=0.0022,
    )
    q.lag = (0.9 * ss(h.E[2] - 0.035 * k, h.E[2] - 0.17 * k, q.V[:, 2]), 8.5, 0.30)


def lweights(h, V, coll):
    """long hair follows the head, its ends increasingly the shoulders"""
    p = h.p
    w = ss(h.E[2] - 0.10 * h.k, h.E[2] - 0.24 * h.k, V[:, 2])[:, None] * 0.6
    return p.rigid(V, 'head') * (1 - w) + w * p.rigid(V, 'chest')


def hair_back(
    h, tie, seed=1, n=620, vol=0.007, grow=0.0, bun=None, tail=0, puff=0, width=0.0020, kids=4, wind=0.055
):
    """hair drawn back to the point tie (relative to eyes: x,z) and made into a bun, a tail or a natural puff"""
    r = np.random.default_rng(seed)
    X = h.roots(n, r, 0, grow)
    k = h.k
    K = A(h.E[0] + tie[0] * k, 0, h.E[2] + tie[1] * k)
    L = np.linalg.norm(X - K, axis=1) * 1.06
    comb = lambda P, N: K - P + N * 0.012 + A(0, 0, 1) * (0.02 * noise(P * 45, seed))[:, None]
    h.cap(0.0020, grow=grow, comb=comb, seed=seed)
    h.strands(
        X,
        np.maximum(L, 0.01),
        comb,
        0.0035 + vol * r.uniform(0.2, 1.0, len(X)),
        width=width,
        seg=6,
        rng=r,
        lift=0.12,
        stiff=0.25,
        clump=0.03,
        taper=0.6,
        flat=0.25,
        kids=kids,
        spread=0.004,
        frizz=0.0009,
    )
    ax = nrm(A(-0.8, 0, tie[2] if len(tie) > 2 else 0.25))
    C = K
    out = lambda P, c: nrm(P - c)
    if bun:
        m = 360
        C = K + ax * bun * 0.55
        t = r.uniform(0, 2 * np.pi, m)
        ph = r.uniform(-1.2, 1.35, m)
        R = bun * r.uniform(0.84, 1.03, m)
        M = frame(ax, (0, 1, 0))
        V0 = []
        for j in range(7):
            a = t + j * 0.19
            b = ph + 0.10 * np.sin(t * 3 + j * 0.4)
            V0.append(
                C
                + (
                    M[:, 0] * (np.sin(b) * R * 0.78)[:, None]
                    + M[:, 1] * (np.cos(b) * np.cos(a) * R)[:, None]
                    + M[:, 2] * (np.cos(b) * np.sin(a) * R)[:, None]
                )
            )
        P = np.stack(V0, 1)
        h.locks(P, out(P, C), 0.0022, r, kids=4, spread=0.004, frizz=0.001)
        ball(h, C, bun * 0.84, M, (0.78, 1, 1))
    if puff:
        C = K + ax * puff * 0.75
        m = 880
        u = nrm(r.normal(0, 1, (m, 3)))
        R = puff * r.uniform(0.80, 1.04, m) ** 1
        V0 = []
        f0 = r.uniform(0, 6.28, m)
        s1 = nrm(np.cross(u, r.normal(0, 1, (m, 3))))
        s2 = np.cross(u, s1)
        bump = 1 + 0.12 * noise(u * 3.1, 4)
        for j in range(6):
            a = f0 + j * 1.25
            V0.append(
                C
                + u * (R * bump * (0.92 + 0.025 * j))[:, None] * A(0.92, 1, 1)
                + (s1 * np.cos(a)[:, None] + s2 * np.sin(a)[:, None]) * 0.0042
            )
        P = np.stack(V0, 1)
        h.locks(P, out(P, C), 0.0016, r, kids=2, spread=0.006, frizz=0.0022, flat=0.8)
        ball(h, C, puff * 0.86, np.eye(3), (0.92, 1, 1))
    if tail:
        m = 230
        V0 = []
        a = r.uniform(0, 2 * np.pi, m)
        q = np.sqrt(r.random(m))
        z = np.linspace(0, 1, 10)
        for j, t in enumerate(z):
            R = (0.012 + 0.020 * np.sin(min(1, t * 1.7 + 0.12) * np.pi * 0.62)) * (1 - 0.55 * t**2.5)
            cc = (
                K
                + ax * (0.045 * np.sin(min(1, t * 1.6) * np.pi / 2))
                + A(-0.004, 0, -tail * max(0, t - 0.06) ** 1.15)
            )
            V0.append(
                cc
                + np.stack([np.cos(a) * q * R, np.sin(a) * q * R * 1.15, 0 * a], 1)
                + r.normal(0, 0.0012, (m, 3))
            )
        P = np.stack(V0, 1)
        cen = P.mean(0)
        qh = h.locks(P, nrm(P - cen[None] + 1e-6), 0.0026, r, kids=4, spread=0.005, frizz=0.0025)
        w_ = ss(K[2] + 0.01, K[2] - tail, qh.V[:, 2])
        qh.lag = (0.9 * w_, 6.5, 0.30)
        qh.T = (
            lambda v, Ms: v
            + (
                (w_**1.3)[None]
                * 0.022
                * np.sin(2 * np.pi * (np.arange(len(v)) / max(1, len(v) - 1))[:, None] - 1.4 * w_[None])
            )[..., None]
            * A(0, 1, 0)
            + (w_**2 * wind)[None, :, None] * A(-1, 0, 0.45)
        )
        tm = Mesh()
        a_ = np.arange(17) * 2 * np.pi / 16
        M = frame(ax, (0, 1, 0))
        tube(
            tm,
            K + ax * 0.006 + 0.0135 * (M[:, 1] * np.cos(a_)[:, None] + M[:, 2] * np.sin(a_)[:, None]),
            0.0035,
            mat('hairtie', (0.02, 0.02, 0.025)),
            n=6,
            cap=False,
        )
        q_ = m2part(tm)
        q_.W = h.p.rigid(q_.V, 'head')
        h.p.add(q_)


def ball(h, C, r, M, sc):
    m = Mesh()
    v = np.linspace(-np.pi / 2, np.pi / 2, 12)
    u = np.arange(20) * 2 * np.pi / 20
    P = (
        np.stack(
            [
                np.repeat(np.sin(v)[:, None], 20, 1),
                np.cos(v)[:, None] * np.cos(u),
                np.cos(v)[:, None] * np.sin(u),
            ],
            -1,
        )
        * r
        * A(*sc)
        @ M.T
        + C
    )
    grid(m, P, 'x', closed_v=True)
    q = m2part(m)
    if ((q.V - C) * q.N).sum() < 0:
        q.f = q.f[:, ::-1]
    o = h.head_part(q.V, q.f, h.hm)
    o.rm = (
        np.arange(len(q.V)),
        q.f,
        np.stack(
            [
                np.random.default_rng(2).uniform(0, 2000, len(q.V)) * 0 + 900 + np.arange(len(q.V)) % 20 * 3,
                np.full(len(q.V), h.strip[1] + 3.0),
            ],
            1,
        ),
    )


def beard(h, seed=2, n=900, L=0.012, mous=True):
    r = np.random.default_rng(seed)
    P, f = h.face
    t = P[f]
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    i = r.choice(len(f), n * 8, p=a / a.sum())
    u = r.random((n * 8, 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    X = t[i, 0] * (1 - u.sum(1, keepdims=True)) + t[i, 1] * u[:, :1] + t[i, 2] * u[:, 1:]
    q = h.rel(X)
    y = np.abs(q[:, 1])
    z = q[:, 2]
    x = q[:, 0]
    m = (
        ss(-0.042, -0.050, z + 0.018 * ss(0.025, 0.055, y) - 0.055 * ss(0.056, 0.068, y))
        * ss(-0.110, -0.100, z)
        * (1 - np.exp(-((y / 0.030) ** 4) - ((z + 0.066) / 0.0125) ** 4))
    )
    m = np.maximum(m, mous * ss(0.029, 0.024, y) * ss(-0.046, -0.049, z) * ss(-0.061, -0.058, z))
    m *= x > -0.075
    X = X[m > r.random(len(m))][:n]
    h.strands(
        X,
        L * r.uniform(0.6, 1.2, len(X)),
        lambda P, N: A(0, 0, -1.0) + N * 0.3 + A(0, 0.3, 0) * np.sign(P[:, 1:2]),
        0.004 * r.uniform(0.4, 1.2, len(X)),
        width=0.0011,
        seg=2,
        rng=r,
        lift=0.5,
        clump=0.2,
        flat=0.8,
        kids=4,
        spread=0.002,
        frizz=0.001,
    )


# ---------------------------------------------------------------- the people
def ped_a():
    p = Person('ped_a')
    p.neutral()
    rhythm(p, (0.62,), lambda t: (-6 * np.sin(2 * np.pi * t + 1.1), 1.5 + 0 * t))
    b = Body(p)
    h = Head(p, 'light', (0.060, 0.034, 0.018), lips=0.35, beard=0.55, iris=(0.05, 0.065, 0.06), low=0.10)
    hands(p, 'light')
    hair_short(h, 1, top=0.046, part=1, vol=0.013)
    den = fabric(p, 'denim', (0.040, 0.060, 0.100), 'denim', stitch=(0.30, 0.17, 0.06), wear=0.55)
    trousers(
        p,
        b,
        den,
        tuck=p.rig.J['hips'][2] + 0.03,
        radii=(0.086, 0.064, 0.060),
        fold=0.0062,
        seed=1,
        zcut=p.rig.J['hips'][2] + 0.06,
    )
    jk = fabric(p, 'jacket', (0.075, 0.076, 0.055), 'twill', wear=0.3)
    rib = fabric(p, 'rib', (0.042, 0.043, 0.034), 'knit')
    op = lambda z: 0.024 + 0.034 * ss(1.22, 1.50, z)
    c = top(
        p,
        b,
        jk,
        ease=0.017,
        drape=0.30,
        sleeve=(0.058, 0.056, 0.047),
        hem=0.015,
        cuff=-0.035,
        fold=0.0068,
        seed=2,
        opening=op,
        waistband=0.05,
        hold=0.055,
    )
    band(c, rib, h=0.040, thick=0.009, gap=30, neck=0.012, lap=True)
    cuffs(p, c, rib, 0.043, -0.045, 0.012)
    hemband(p, c, rib, op)
    for s in (1, -1):
        placket(c, rib, c.hz + 0.055, 1.475, w=0.006, y0=lambda z, s=s: s * (op(z) + 0.0065), lift=0.003)
        pocket(c, jk, s * 0.115, c.hz + 0.085, 0.030, 0.13, lift=0.004, slant=0)
    zipm = mat('zip_metal', (0.45, 0.45, 0.46), 'metal', 'metal', rough=0.35)
    tg = fabric(p, 'tee', (0.33, 0.33, 0.34), 'jersey')
    u = underlayer(p, b, tg, p.rig.J['hips'][2] + 0.03, w=0.10, ease=0.004)
    band(u, tg, h=0.016, thick=0.004, neck=0.002, r=0.070)
    shoes(
        p,
        'sneaker',
        cloth('sneaker_grey', (0.16, 0.17, 0.18)),
        mat('sole_white', (0.50, 0.49, 0.46), 'dark', 'coat', rough=0.5),
        accent=mat('sneaker_suede', (0.075, 0.08, 0.09)),
        lace=mat('lace_white', (0.62, 0.62, 0.6)),
    )
    p.save(
        gait(
            p,
            abd=(5, 6),
            sway=0.018,
            asym=0.10,
            arms=(1.05, 0.95),
            look=(5, 1),
            glance=5,
            carry=(3, 0, 0),
            lean=2,
        )
    )


def cuffs(p, c, m, r, at, ln):
    J = p.rig.J
    for S in 'LR':
        w = nrm(J['hand' + S] - J['farm' + S])
        o = J['hand' + S] + w * (at - 0.012)
        M = frame(w, (1, 0, 0))
        a = np.arange(24) * 2 * np.pi / 24
        R = []
        for t, q in (
            (0, 1.06),
            (0.004, 1.12),
            (0.02, 1.02),
            (0.035, 0.92),
            (0.050, 0.86),
            (0.052, 0.80),
            (0.035, 0.80),
        ):
            e = q * r
            R.append(o + w * t + M[:, 1] * np.cos(a)[:, None] * e + M[:, 2] * np.sin(a)[:, None] * e * 0.88)
        gridpart(p, np.array(R), m, close=True, wb=('farm', 'ftw', 'hand'))


def hemband(p, c, m, opening=None, h=0.05, lift=0.003, n=90):
    """ribbed band round the hem of a blouson"""
    z = c.hz
    g = np.degrees(np.arcsin(min(0.9, (opening(z) if opening else 0) / 0.14)))
    th = np.radians(np.linspace(g, 360 - g, n))
    o = A(p.rig.J['hips'][0], 0, 0)
    R = []
    for dz in np.linspace(-0.004, h, 7):
        R.append(
            cast(
                c.F,
                np.stack([o[0] + 0.24 * np.cos(th), 0.255 * np.sin(th), np.full(n, z + dz)], 1),
                -np.stack([0.24 * np.cos(th), 0.255 * np.sin(th), 0 * th], 1)
                / np.hypot(0.24 * np.cos(th), 0.255 * np.sin(th))[:, None],
                L=0.22,
            )
        )
    G = np.array(R)
    sh = G.shape
    Q = G + c.F.grad(G) * (
        np.array([-0.004, 0.003, 0.007, 0.009, 0.008, 0.004, -0.003])[:, None, None] + lift
    )
    gridpart(p, Q.transpose(1, 0, 2), m, W=c)


def scale(p):
    return p.H / 1.75


def ped_b():  # camel coat, dark trousers, long black hair, shoulder bag
    p = Person('ped_b')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(
        p,
        'asian',
        (0.016, 0.012, 0.010),
        lips=0.8,
        redness=0.8,
        iris=(0.035, 0.02, 0.012),
        browd=0.7,
        smile=0.35,
    )
    hands(p, 'asian')
    trousers(
        p,
        b,
        fabric(p, 'trouser', (0.018, 0.018, 0.021), 'twill'),
        radii=(0.075, 0.056, 0.050),
        fold=0.0045,
        seed=4,
        ease=0.006,
        hem=0.05,
        zcut=J['hips'][2] - 0.27,
    )
    co = fabric(p, 'coat', (0.29, 0.195, 0.125), 'wool', sheen=0.6)
    op = lambda z: 0.0 + 0.050 * ss(1.13, 1.40, z)
    jz = J['hips'][2]
    c = top(
        p,
        b,
        co,
        ease=0.019,
        drape=0.30,
        sleeve=(0.050, 0.049, 0.045),
        hem=-0.47,
        cuff=-0.012,
        fold=0.0050,
        seed=7,
        opening=op,
        flare=0.13,
        vert=0.007,
        wfix=skirtW(p, jz + 0.08, jz - 0.12),
        sim=swing_sim(zt=0.02, rt=0.104, rk=0.070, rs=0.062),
        smooth=2.6,
        neck=0.0,
        hemthick=0.006,
        belt=(0.11, 0.006),
    )
    lapels(c, co, op, 1.40, 1.12, w=0.078)
    collar(c, co, h1=0.036, ov=0.034, tip=0.0, gap=24, neck=0.016)
    bt = mat('button_horn', (0.045, 0.028, 0.016), 'dark', 'coat', rough=0.25)
    for z in (1.08, 0.96, 0.84):
        for s in (1, -1):
            button(c, s * 0.055, z, 0.0135, bt, lift=0.003)
    placket(c, co, c.hz + 0.01, 1.12, w=0.0045, y0=0.004, lift=0.0025)
    for s in (1, -1):
        pocket(c, co, s * 0.105, jz - 0.07, 0.120, 0.05, lift=0.006, slant=-0.12 * s)
    kc = fabric(p, 'knit', (0.52, 0.48, 0.40), 'knit')
    u = underlayer(p, b, kc, 1.05, w=0.085, ease=0.007, neck=0.008)
    band(u, kc, h=0.055, thick=0.007, neck=0.003, r=0.064, scrunch=0.0015, below=0.004)
    hair_long(h, 2, zend=-0.150, side=1, part=0.010, vol=0.017, coll=c.F, inward=0.15)
    shoes(
        p,
        'boot',
        mat('boot_black', (0.02, 0.018, 0.017), 'fabric', 'coat', rough=0.35),
        mat('sole_black', (0.02, 0.02, 0.02), 'dark', 'coat', rough=0.6),
        sh=0.026,
        heel=0.016,
        shaft=0.10,
        sr=0.80,
    )
    bag = shoulder_bag(
        p, c, mat('bag_brown', (0.105, 0.045, 0.022), 'fabric', 'coat', rough=0.4), -1, (0.075, 0.13, 0.095)
    )
    p.save(
        gait(
            p,
            sole=0.026,
            width=0.050,
            toeout=3,
            arms=(0.85, 0.35),
            abd=(5, 15),
            elbow=(16, 30),
            lean=1.0,
            x0=0.345,
            sway=0.022,
            trunk=1.15,
            asym=0.04,
            look=(-7, 4),
            carry=(-2, -1.5, 2),
        )
    )


def shoulder_bag(p, c, m, sg, r, z=None):
    """bag under the arm with its strap over the shoulder"""
    J = p.rig.J
    i0 = len(p.parts)
    zc = J['hips'][2] + 0.10 if z is None else z
    q = cast(c.F, A(J['hips'][0] + 0.005, sg * 0.5, zc)[None], A(0, -sg, 0), L=0.5)
    # avoid the arm: start just outside the trunk
    q = cast(c.F, A(J['hips'][0] + 0.005, sg * 0.27, zc)[None], A(0, -sg, 0), L=0.2)[0]
    C = q + A(0, sg * (r[0] * 0.62), 0)
    P = blob(C, (r[1], r[0] * 0.6, r[2]), e=0.32, n=(18, 28), nz=0.005, seed=5, freq=9)
    P[..., 1] += sg * 0.02 * (P[..., 2] - zc) / r[2] * -1
    W = lambda V: 0.55 * p.rigid(V, 'spine1') + 0.45 * p.rigid(V, 'hips')
    gridpart(p, P, m, W=W, close=True)
    F = P - C
    fl = P.copy()
    k = np.sign(P[..., 1] - C[1]) == sg
    # flap, buckle
    g = np.stack(np.meshgrid(np.linspace(-0.82, 0.82, 10), np.linspace(-0.15, 0.98, 9), indexing='ij'), -1)
    y = (
        C[1]
        + sg
        * r[0]
        * 0.6
        * (1 - np.abs(g[..., 1]).clip(0.6, 1) ** 6 * 0.55)
        * (1 - np.abs(g[..., 0]) ** 8 * 0.4)
        + sg * 0.004
        + sg * 0.02 * g[..., 1] * -1
    )
    gridpart(
        p, np.stack([C[0] + g[..., 0] * r[1], y, zc + g[..., 1] * r[2]], -1)[:: 1 if sg < 0 else -1], m, W=W
    )
    bk = mat('brass', (0.55, 0.38, 0.16), 'metal', 'metal', rough=0.3)
    mm = Mesh()
    box(
        mm,
        (-0.016, -0.003, -0.010),
        (0.016, 0.003, 0.010),
        bk,
        t=C + A(0, sg * (r[0] * 0.6 + 0.007), -0.012 * 0 + r[2] * -0.12),
    )
    q_ = m2part(mm)
    q_.W = W(q_.V)
    p.add(q_)
    sh = A(J['uarmL'][0] - 0.005, sg * (J['uarmL'][1] - 0.055), J['uarmL'][2] + 0.07)
    a = C + A(r[1] * 0.80, -sg * 0.012, r[2] * 0.80)
    b = C + A(-r[1] * 0.80, -sg * 0.012, r[2] * 0.80)
    for e, dx in ((a, 1), (b, -1)):
        pts = np.array(
            [
                sh,
                sh + A(dx * 0.055, sg * 0.004, -0.035),
                lerp(sh, e, 0.38) + A(dx * 0.065, -sg * 0.01, 0),
                lerp(sh, e, 0.72) + A(dx * 0.045, 0, 0),
                e,
            ]
        )
        L = np.linspace(0, 1, 34)
        k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        Q = np.stack([pchip(k, pts[:, i], L * k[-1]) for i in range(3)], 1)
        Q = pushout(c.F, Q, 0.007)
        T = nrm(np.gradient(Q, axis=0))
        N = c.F.grad(Q)
        sd = nrm(np.cross(N, T)) * 0.011
        for off in (0.0015,):
            gridpart(
                p,
                np.stack([Q - sd - N * 0.002, Q - sd + N * off, Q + sd + N * off, Q + sd - N * 0.002]),
                m,
                W=lambda V: (
                    lambda t: p.weights(V, None, bones=('chest', 'clav', 'spine', 'hips')) * (1 - t)
                    + t * W(V)
                )(ss(sh[2] - 0.12, C[2] + r[2], V[:, 2])[:, None]),
            )
    for q in p.parts[i0:]:
        q.lag = (0.75 * ss(sh[2] - 0.05, C[2] + r[2] * 0.5, q.V[:, 2]), 7.5, 0.30)


def leg_skin(p, m, z1, name=None):
    k = p.W[:, [i for i, b in enumerate(BONES) if b[:4] in ('thig', 'shin', 'foot')]].sum(1)
    q = p.Q[(k[p.Q] > 0.4).all(1) & (p.V[p.Q][:, :, 2].min(1) > 0.05) & (p.V[p.Q][:, :, 2].max(1) < z1)]
    x, q, _ = compact(np.hstack([p.V + p.N * 0.0012, p.W]), q)
    W = x[:, 3:]
    p.add(Part(x[:, :3], tris(q), m, W / W.sum(1, keepdims=True)))


def ped_c():  # knee-length dress, black tights, denim jacket, natural puff
    p = Person('ped_c')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(
        p,
        'brown',
        (0.012, 0.009, 0.008),
        lips=0.8,
        iris=(0.03, 0.016, 0.01),
        browd=0.7,
        hairrough=0.7,
        smile=0.9,
    )
    hands(p, 'brown')
    jz = J['hips'][2]
    leg_skin(p, mat('tights_black', (0.150, 0.085, 0.056), 'fabric', 'coat', rough=0.55), jz - 0.36)
    d = fabric(p, 'dress', (0.370, 0.460, 0.580), 'jersey')
    c = top(
        p,
        b,
        d,
        ease=0.007,
        drape=0.55,
        sleeve=(0.045, 0.04, 0.035),
        hem=-0.50,
        short=0.02,
        fold=0.0040,
        seed=9,
        flare=0.17,
        vert=0.012,
        wfix=skirtW(p, jz + 0.06, jz - 0.14, 0.55),
        sim=swing_sim(zt=0.04, rt=0.106, rk=0.076, rs=0.062, gap=0.008, bend=0.05),
        smooth=1.4,
        belt=(0.14, 0.016),
        neck=-0.012,
        nr=0.086,
        hemthick=0.003,
        keepfn=lambda P: np.where(P[:, 2] > jz + 0.135, 0.115 - np.abs(P[:, 1]), 1.0),
    )  # what the jacket hides is left out
    dj = fabric(p, 'denimj', (0.660, 0.625, 0.550), 'twill', stitch=(0.38, 0.31, 0.20), wear=0.3)
    op = lambda z: 0.060 + 0.018 * ss(1.15, 1.35, z)
    k = top(
        p,
        b,
        dj,
        ease=0.020,
        drape=0.25,
        sleeve=(0.054, 0.050, 0.044),
        hem=0.10,
        cuff=-0.045,
        fold=0.0062,
        seed=12,
        opening=op,
        neck=0.004,
        smooth=1.8,
    )
    collar(k, dj, h1=0.030, ov=0.026, tip=0.030, gap=36, neck=0.014)
    ds = None
    for s in (1, -1):
        placket(k, dj, k.hz + 0.004, 1.33, w=0.013, y0=lambda z, s=s: s * (op(z) + 0.014), lift=0.003)
        pocket(k, dj, s * 0.118, 1.175, 0.080, 0.085, lift=0.003, flap=0.034)
        for z in np.linspace(k.hz + 0.02, 1.30, 5):
            button(
                k,
                s * (op(z) + 0.014),
                z,
                0.0065,
                mat('stud_metal', (0.50, 0.40, 0.28), 'metal', 'metal', rough=0.35),
                lift=0.005,
            )
    hemband(p, k, dj, op, h=0.035, lift=0.000)
    hair_back(h, (-0.150, 0.062, 0.75), 3, kids=3, vol=0.004, puff=0.078)
    er = mat('gold', (0.75, 0.52, 0.22), 'metal', 'metal', rough=0.2)
    for s in (1, -1):
        e = p.V[(np.abs(p.V[:, 1] * s - (p.V[(h.ear0 > 0.5)][:, 1].max() - 0.010)) < 0.006) & (h.ear0 > 0.1)]
        e = e[e[:, 2].argmin()]
        a = np.arange(25) * 2 * np.pi / 24
        tubepart(
            p,
            e + A(0, s * 0.002, -0.012) + np.stack([np.cos(a) * 0.013, 0 * a, np.sin(a) * 0.013], 1),
            0.0011,
            er,
            lambda V: p.rigid(V, 'head'),
            n=6,
            cap=False,
        )
    shoes(
        p,
        'boot',
        mat('boot_brown', (0.085, 0.040, 0.020), 'fabric', 'coat', rough=0.4),
        mat('sole_black', (0.02, 0.02, 0.02), 'dark', 'coat', rough=0.6),
        sh=0.026,
        heel=0.018,
        shaft=0.17,
        sr=1.08,
    )
    p.save(
        gait(
            p,
            sole=0.026,
            width=0.058,
            toeout=4,
            abd=(11, 11),
            elbow=(24, 20),
            lean=1.5,
            x0=0.345,
            sway=0.024,
            trunk=1.45,
            arms=(1.1, 1.2),
            asym=-0.06,
            look=(6, -2),
            carry=(-3, 0, -2),
        )
    )


def ped_d():  # shirt and chinos, grey beard, glasses
    p = Person('ped_d')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(
        p,
        'tan',
        (0.13, 0.125, 0.12),
        lips=0.3,
        redness=1.1,
        age=0.8,
        beard=0.55,
        iris=(0.03, 0.018, 0.01),
        browd=1.1,
        hairline=(0.035,),
        smile=0.6,
        hairrough=0.6,
    )
    hands(p, 'tan')
    hair_short(h, 5, top=0.026, side=0.012, recess=0.030, vol=0.009, sweep=0.35)
    beard(h, L=0.013, n=1300)
    ch = fabric(p, 'chino', (0.27, 0.215, 0.150), 'twill')
    trousers(
        p,
        b,
        ch,
        tuck=J['hips'][2] - 0.075,
        radii=(0.092, 0.072, 0.066),
        fold=0.0050,
        ease=0.005,
        seed=6,
        crease=0.0012,
        zcut=J['hips'][2] - 0.060,
    )
    sh = fabric(p, 'shirt', (0.33, 0.40, 0.50), 'plain')
    sc = p.H / 1.75
    c = top(
        p,
        b,
        sh,
        ease=0.017,
        drape=0.13,
        sleeve=(0.056, 0.053, 0.041),
        hem=-0.085,
        wfix=skirtW(p, J['hips'][2] + 0.06, J['hips'][2] - 0.09, 0.5),
        sim=swing_sim(zt=0.05, rt=0.106, rk=0.092, rs=0.07, bend=0.05),
        cuff=0.004,
        fold=0.0068,
        seed=15,
        neck=0.004,
        hemfn=lambda P: 0.018 * ss(0.10, 0.17, np.abs(P[:, 1])) * 1.0,
        hemthick=0.0028,
        nr=0.080,
    )
    collar(c, sh, h1=0.034, ov=0.014, tip=0.042, gap=10, neck=0.007, roll=0.004, lift=0.004)
    zt = J['clavL'][2] - 0.03
    placket(c, sh, c.hz + 0.004, zt, w=0.016, lift=0.0022)
    bt = mat('button_white', (0.6, 0.59, 0.55), 'mineral', 'coat', rough=0.25)
    for z in np.arange(c.hz + 0.05, zt, 0.088):
        button(c, 0, z, 0.0056, bt, lift=0.0042)
    pocket(c, sh, 0.082, zt - 0.20, 0.105, 0.115, lift=0.0026)
    cuffs2(p, c, sh, 0.041)
    glasses(h, mat('frame_black', (0.02, 0.018, 0.016), 'dark', 'coat', rough=0.25))
    shoes(
        p,
        'leather',
        mat('leather_brown', (0.075, 0.034, 0.016), 'fabric', 'coat', rough=0.3),
        mat('sole_dark', (0.025, 0.018, 0.014), 'dark', 'coat', rough=0.55),
        sh=0.022,
        heel=0.012,
        lace=mat('lace_brown', (0.03, 0.018, 0.01)),
    )
    p.save(
        gait(
            p,
            sole=0.022,
            width=0.085,
            toeout=10,
            arms=(0.75, 0.6),
            abd=(8, 9),
            lean=0.0,
            elbow=(12, 10),
            x0=0.35,
            sway=0.026,
            trunk=0.6,
            asym=-0.12,
            lagph=0.05,
            look=(-4, 3),
            carry=(7, 1.5, 1),
        )
    )


def cuffs2(p, c, m, r):
    """buttoned shirt cuff"""
    J = p.rig.J
    for S in 'LR':
        w = nrm(J['hand' + S] - J['farm' + S])
        o = J['hand' + S] + w * -0.052
        M = frame(w, (1, 0, 0))
        a = np.arange(24) * 2 * np.pi / 24
        R = []
        for t, q in ((0, 0.98), (0.0015, 1.03), (0.030, 0.98), (0.058, 0.94), (0.0595, 0.90), (0.04, 0.90)):
            e = q * r
            R.append(o + w * t + M[:, 1] * np.cos(a)[:, None] * e + M[:, 2] * np.sin(a)[:, None] * e * 0.86)
        gridpart(p, np.array(R), m, close=True, wb=('farm', 'ftw', 'hand'))


def glasses(h, m):
    E = h.E
    k = h.k
    gl = mat('lens', (0.9, 0.9, 0.9), 'mineral', 'glass', trans=0.96)
    x = (
        max(
            h.onface(
                np.array(
                    [
                        [E[1] * s + dy, E[2] + dz]
                        for s in (1,)
                        for dy in (-0.018, 0, 0.018)
                        for dz in (-0.012, 0.012)
                    ]
                )
            )[0][:, 0]
        )
        + 0.006
    )
    Rg = lambda V: h.p.rigid(V, 'head')
    for s in (1, -1):
        a = np.arange(33) * 2 * np.pi / 32
        f = lambda v, e: np.sign(v) * np.abs(v) ** e
        ry, rz = 0.0245 * k, 0.0185 * k
        c = A(x, s * (E[1] + 0.0015), E[2] - 0.003)
        L = (
            np.stack(
                [
                    -0.010 * (np.abs(f(np.cos(a), 0.75) * ry + 0) / 0.0245) ** 2 * (np.cos(a) * s > 0),
                    f(np.cos(a), 0.75) * ry,
                    f(np.sin(a), 0.75) * rz,
                ],
                1,
            )
            + c
        )
        tubepart(h.p, L, 0.0013, m, Rg, n=6, cap=False)
        V = np.vstack([L[:-1], c])
        h.p.add(Part(V, [[32, j, (j + 1) % 32] for j in range(32)], gl, Rg(V)))
        e = h.ec * A(1, s, 1)
        ey = np.abs(h.p.V[h.ear0 > 0.5][:, 1]).max()
        T = np.array(
            [
                c + A(-0.008, s * ry * 0.98, 0.006),
                c + A(-0.018, s * (ry + 0.006), 0.007),
                [e[0] + 0.02, s * (ey - 0.012), E[2] + 0.004],
                [e[0] - 0.008, s * (ey - 0.012), E[2] + 0.000],
                [e[0] - 0.022, s * (ey - 0.012), E[2] - 0.020],
            ]
        )
        tubepart(h.p, T, 0.0013, m, Rg, n=6)
    a = np.linspace(-1, 1, 7)
    tubepart(
        h.p,
        np.stack(
            [x + 0.001 + 0 * a, a * (E[1] + 0.0015 - 0.0235 * k), E[2] + 0.002 + 0.002 * (1 - a * a)], 1
        ),
        0.0013,
        m,
        Rg,
        n=6,
    )


def ped_e():  # hoodie, backpack, dark jeans
    p = Person('ped_e')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(
        p,
        'dark',
        (0.010, 0.008, 0.007),
        lips=0.5,
        iris=(0.02, 0.012, 0.008),
        browd=0.9,
        beard=0.25,
        scalp=1.2,
        hairrough=0.85,
        smile=0.7,
    )
    hands(p, 'dark')
    hair_crop(h, 4, L=0.0036)
    trousers(
        p,
        b,
        fabric(p, 'denim', (0.430, 0.440, 0.460), 'twill', stitch=(0.30, 0.30, 0.31), wear=0.3),
        tuck=J['hips'][2] - 0.02,
        radii=(0.080, 0.060, 0.054),
        fold=0.0066,
        seed=11,
        zcut=J['hips'][2] + 0.02,
    )
    hd = fabric(p, 'hoodie', (0.540, 0.580, 0.640), 'jersey', sheen=0.5)
    rb = fabric(p, 'rib', (0.480, 0.520, 0.580), 'knit')
    c = top(
        p,
        b,
        hd,
        ease=0.021,
        drape=0.28,
        sleeve=(0.056, 0.055, 0.047),
        hem=-0.035,
        cuff=-0.040,
        fold=0.0075,
        seed=21,
        waistband=0.05,
        neck=0.004,
        nr=0.088,
    )
    hood(c, hd, seed=3)
    cuffs(p, c, rb, 0.044, -0.047, 0.012)
    hemband(p, c, rb, None, h=0.055)

    def fn(u, v, Y, Z):
        return Y * (1 - 0.30 * ss(0.35, 1, v)), Z

    patch(p, c, patchgrid(c, -0.145, 0.145, c.hz + 0.065, c.hz + 0.235, 14, 9, 0.3, fn), 0.0035, hd)
    st = mat('cord_white', (0.55, 0.55, 0.53))
    for s in (1, -1):
        z = np.linspace(J['clavL'][2] - 0.005, J['clavL'][2] - 0.17, 14)
        g = np.stack([0 * z + 0.3, s * (0.030 + 0.010 * np.sin(np.linspace(0, 2.5, 14))), z], 1)
        q = cast(c.F, g, A(-1, 0, 0))
        q = c.place(q, 0.004)[0]
        tubepart(
            p,
            q,
            0.0026,
            st,
            lambda V: np.einsum('nk,nkb->nb', *(lambda I, w: (w, c.cutW[I]))(*ride(c, V))),
            n=6,
        )
    backpack(p, c)
    shoes(
        p,
        'sneaker',
        mat('sneaker_white', (0.52, 0.52, 0.50), 'fabric', 'coat', rough=0.45),
        mat('sole_white', (0.50, 0.49, 0.46), 'dark', 'coat', rough=0.5),
        lace=mat('lace_white', (0.55, 0.55, 0.53)),
        accent=mat('sneaker_black', (0.03, 0.03, 0.033), 'fabric', 'coat', rough=0.45),
    )
    p.save(
        gait(
            p,
            abd=(6, 7),
            lean=5,
            toeout=8,
            headpitch=3,
            arms=(1.25, 1.05),
            sway=0.014,
            trunk=1.1,
            lagph=0.09,
            bob=0.028,
            elbow=(24, 18),
            look=(-5, 2),
            carry=(4, -1, 2),
        )
    )


def backpack(p, c):
    i0 = len(p.parts)
    J = p.rig.J
    m = fabric(p, 'pack', (0.300, 0.380, 0.470), 'plain', sheen=0.1)
    tr = mat('pack_trim', (0.016, 0.017, 0.020))
    zc = J['chest'][2] + 0.085
    q = cast(c.F, A(-0.45, 0, zc)[None], A(1, 0, 0), L=0.45)[0]
    W = lambda V: 0.75 * p.rigid(V, 'chest') + 0.25 * p.rigid(V, 'spine2')
    C = q + A(-0.078, 0, -0.02)
    r = A(0.085, 0.150, 0.225)
    P = blob(C, r, e=0.42, n=(26, 40), nz=0.007, seed=8, freq=8)
    z = (P[..., 2] - C[2]) / r[2]
    P[..., 0] += -0.018 * (z < 0) * np.abs(z) * (P[..., 0] < C[0]) + 0.03 * z**2 * (P[..., 0] > C[0])
    P[..., 1] *= 1 - 0.10 * ss(0.3, 1, z)
    gridpart(p, P, m, W=W, close=True)
    P2 = blob(C + A(-0.075, 0, -0.075), (0.042, 0.115, 0.115), e=0.40, n=(16, 28), nz=0.005, seed=9, freq=10)
    gridpart(p, P2, m, W=W, close=True)
    a = np.linspace(-1, 1, 20)
    tubepart(
        p,
        np.stack(
            [
                C[0] - 0.080 - 0.028 * 0 * a - 0.012 * (1 - a**4),
                C[1] + a * 0.108,
                C[2] + 0.050 - 0.06 * np.abs(a) ** 5,
            ],
            1,
        ),
        0.0035,
        tr,
        W,
        n=6,
    )
    v = np.linspace(-0.92 * np.pi / 2, 0.92 * np.pi / 2 * 0.999, 30)
    tubepart(
        p,
        np.array(
            [
                C
                + A(
                    -0.030 + 0.012 * (1 - np.abs(t) ** 3),
                    s_ * r[1] * 1.0 * np.sqrt(1 - (t * 0.93) ** 6),
                    t * r[2] * 0.90,
                )
                for s_, t in [(1, t) for t in np.linspace(-0.6, 0.95, 14)]
                + [(-1, t) for t in np.linspace(0.95, -0.6, 14)]
            ]
        )
        + A(0, 0, 0),
        0.0035,
        tr,
        W,
        n=6,
    )
    h = np.linspace(-1, 1, 12)
    tubepart(
        p,
        np.stack([C[0] + 0.045 + 0 * h, h * 0.035, C[2] + r[2] * 0.92 + 0.045 * (1 - h**2)], 1),
        0.005,
        tr,
        W,
        n=6,
    )
    for s in (1, -1):
        y = s * 0.090
        zs = J['uarmL'][2] + 0.075
        pts = [
            (C[0] + 0.05, y * 0.8, C[2] + r[2] * 0.62),
            (-0.05, y * 0.88, zs - 0.02),
            (J['uarmL'][0] + 0.005, y, zs + 0.01),
            (0.10, y * 1.06, zs - 0.075),
            (0.14, y * 1.18, zs - 0.17),
            (0.11, s * 0.155, zs - 0.275),
            (0.03, s * 0.19, zs - 0.36),
            (-0.08, s * 0.150, zs - 0.42),
        ]
        ribbon(c, pts, 0.052, 0.009, m, wb=('chest', 'spine', 'clav'))
    for q in p.parts[i0:]:
        q.lag = (0.30 * ss(C[0] + r[0] * 0.9, C[0] - r[0], q.V[:, 0]), 15.0, 0.4)


def ped_f():  # older woman, quilted jacket, scarf, grey bob, shopping bag
    p = Person('ped_f')
    p.neutral()
    rhythm(p, (0.30,), lambda t: (5 * np.sin(2 * np.pi * t + 1.1), 1.0 + 0 * t))
    b = Body(p)
    J = p.rig.J
    h = Head(
        p,
        'fair',
        (0.27, 0.255, 0.235),
        lips=0.75,
        redness=1.2,
        age=1.0,
        iris=(0.07, 0.10, 0.13),
        browd=0.6,
        brow_rgb=(0.150, 0.120, 0.095),
        smile=0.9,
    )
    hands(p, 'fair')
    jz = J['hips'][2]
    trousers(
        p,
        b,
        fabric(p, 'trouser', (0.075, 0.078, 0.088), 'twill'),
        radii=(0.084, 0.066, 0.063),
        fold=0.0050,
        seed=14,
        crease=0.0015,
        zcut=jz - 0.055,
        hem=0.035,
    )
    q = fabric(p, 'quilt', (0.060, 0.024, 0.038), 'plain')
    op = lambda z: 0 * z - 1
    c = top(
        p,
        b,
        q,
        ease=0.024,
        drape=0.22,
        sleeve=(0.058, 0.054, 0.047),
        hem=-0.13,
        cuff=-0.012,
        fold=0.0040,
        seed=18,
        flare=0.12,
        neck=0.0,
        wfix=skirtW(p, jz + 0.06, jz - 0.10, 0.5),
        sim=swing_sim(zt=0.03, rt=0.122, rk=0.095, rs=0.07, bend=0.3),
        quilt=(0.055, 0.0045),
    )
    band(c, q, h=0.045, thick=0.010, gap=0, neck=0.010, taper=0.8)
    placket(
        c,
        mat('zip_dark', (0.03, 0.028, 0.03), 'metal', 'metal', rough=0.4),
        c.hz + 0.004,
        1.25,
        w=0.0045,
        lift=0.0035,
    )
    for s in (1, -1):
        pocket(c, q, s * 0.125, jz - 0.075, 0.028, 0.13, lift=0.005)
    scarf(p, c, fabric(p, 'scarf', (0.33, 0.215, 0.085), 'wool', sheen=0.7), seed=4)
    hair_long(h, 6, zend=-0.112, side=-1, part=0.018, vol=0.015, wave=0.03, coll=c.F, inward=0.25)
    shoes(
        p,
        'flat',
        mat('shoe_navy', (0.025, 0.028, 0.045), 'fabric', 'coat', rough=0.4),
        mat('sole_dark', (0.025, 0.018, 0.014), 'dark', 'coat', rough=0.55),
        sh=0.02,
        heel=0.01,
    )
    # shopping bag in the right hand
    S = 'R'
    kn = (J['finger3_2' + S] + J['finger2_2' + S] + J['finger4_2' + S]) / 3
    grip = kn
    g = mat('bag_paper', (0.42, 0.33, 0.22), 'fabric', 'diffuse')
    V = []
    w, dp, ht, hd = 0.135, 0.055, 0.34, 0.17
    mm = Mesh()
    n = 9

    def side(a, b_, m_=g):
        u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing='ij')
        P = A(*a) + (A(*b_) - A(*a)) * u[..., None] * A(1, 1, 0) + A(0, 0, 1) * (ht * v)[..., None]
        P[..., 2] -= hd + ht
        nn = np.cross(A(*b_) - A(*a), A(0, 0, 1))
        nn = nn / np.linalg.norm(nn)
        P += (
            nn
            * (
                0.010 * np.sin(np.pi * u) * np.sin(np.pi * (1 - v) * 0.9)
                + 0.0045 * noise((P * A(16, 16, 11)).reshape(-1, 3), 7).reshape(n, n)
            )[..., None]
        )
        P[..., 1] *= 1 - 0.35 * v
        grid(mm, P, m_, flip=False)

    c4 = [(-w, -dp, 0), (w, -dp, 0), (w, dp, 0), (-w, dp, 0)]
    for i in range(4):
        side(c4[i], c4[(i + 1) % 4])
    grid(
        mm,
        np.array([[(-w, -dp, -hd - ht), (-w, dp, -hd - ht)], [(w, -dp, -hd - ht), (w, dp, -hd - ht)]]),
        g,
        flip=True,
    )
    lg = mat('bag_print', (0.06, 0.16, 0.10), 'fabric', 'diffuse')
    for y, sg in ((-dp, -1), (dp, 1)):
        a = np.linspace(0, np.pi, 15)
        tube(
            mm,
            np.stack(
                [
                    -np.cos(a) * 0.055,
                    y * 0.65 + 0 * a - (y * 0.65) * np.sin(a) ** 0.7,
                    -hd - 0.02 + (hd + 0.012) * np.sin(a) ** 0.8,
                ],
                1,
            ),
            0.0032,
            mat('bag_cord', (0.30, 0.22, 0.13)),
            n=6,
        )
        yy = lambda x, z: y * (1 - 0.35 * 0.5) + sg * 0.0135
        u = np.linspace(0, 2 * np.pi, 30)[:-1]
        o = np.stack([0.048 * np.cos(u), 0 * u, 0.048 * np.sin(u)], 1) + A(0, yy(0, 0), -hd - ht * 0.5)
        V_ = np.vstack([o, o.mean(0)])
        mm.add(V_, [[29, i, (i + 1) % 29][::-sg] for i in range(29)], lg)
    q_ = m2part(mm)
    hang(p, q_.V, q_.f, q_.mat, S, grip, amp=0.25, yaw=8)
    p.save(
        gait(
            p,
            sole=0.02,
            width=0.066,
            toeout=7,
            arms=(0.7, 0.22),
            abd=(11, 13),
            lean=3,
            elbow=(24, 3),
            x0=0.36,
            trunk=0.7,
            sway=0.028,
            bob=0.013,
            curl=(5, 22),
            look=(-3, 2),
            glance=5,
            carry=(9, -2.5, 1),
        )
    )


def scarf(p, c, m, seed=0):
    """two loose turns of a knitted scarf"""
    J = p.rig.J
    for i, (hh, rr, big) in enumerate(((0.012, 0.016, 0.024), (0.045, 0.004, 0.021))):
        th = np.linspace(0, 360, 73)[:-1] + i * 60
        ax, d, B, _ = neckring(c, th)
        a = np.arange(20) * 2 * np.pi / 20
        P = []
        for j in range(len(th)):
            f = np.cos(np.radians(th[j]))
            cc = (
                B[j]
                + d[j] * (rr + 0.010 * f)
                + A(
                    0,
                    0,
                    hh
                    + (0.012 if i == 0 else 0.008) * np.sin(np.radians(th[j] * 1 + 40))
                    - 0.018 * max(f, 0),
                )
            )
            t = th[j] * 0.05
            w = big * (1 + 0.12 * np.sin(np.radians(th[j] * 2 + i * 70)))
            x = np.cos(a) * w * 0.72
            z = np.sin(a) * w * 1.18
            q = 1 + 0.09 * np.sin(4 * a + t) + 0.06 * np.sin(7 * a - t * 1.7)
            tl = -0.45
            P.append(
                cc
                + ((x * np.cos(tl) - z * np.sin(tl)) * q)[:, None] * d[j]
                + ((x * np.sin(tl) + z * np.cos(tl)) * q)[:, None] * A(0, 0, 1)
            )
        P = np.array(P)
        P = pushout(c.b.all, P, 0.004)
        for _ in range(3):
            P = 0.5 * P + 0.125 * (
                np.roll(P, 1, 0) + np.roll(P, -1, 0) + np.roll(P, 1, 1) + np.roll(P, -1, 1)
            )
        P = np.concatenate([P, P[:1]])
        gridpart(p, P, m, close=True, wb=NW, it=4)
    for sg, x, ln in ((1, 0.052, 0.36), (-1, 0.030, 0.30)):  # the two ends hang down the front
        z0 = J['clavL'][2] + 0.035
        pts = [
            (0.30, sg * (x - 0.01), z0),
            (0.30, sg * x, z0 - 0.10),
            (0.30, sg * (x + 0.012), z0 - ln * 0.6),
            (0.30, sg * (x + 0.010), z0 - ln),
        ]
        P = np.array(pts)
        L = np.linspace(0, 1, 26)
        P = np.stack([np.interp(L, [0, 0.28, 0.6, 1], P[:, k]) for k in range(3)], 1)
        w = np.linspace(-0.062, 0.062, 9)
        G = P[None] + A(0, 1, 0) * w[:, None, None] * (1 - 0.35 * ss(0.25, 0, L))[None, :, None]
        Q = cast(c.F, G, A(-1, 0, 0))
        N = c.F.grad(Q)
        fo_ = (
            0.004 * np.cos(np.linspace(0, 1, 9) * 13 + sg)[:, None] * (1 + 0.4 * np.sin(L * 7))[None]
            + 0.012
            + 0.012 * ss(0.15, 0.5, L)[None]
        )
        for k in range(1, 26):
            dz = Q[:, k - 1, 2] - Q[:, k, 2]
            Q[:, k, 0] = np.maximum(
                Q[:, k, 0], Q[:, k - 1, 0] - 0.22 * np.abs(dz)
            )  # hangs from the chest, not tucked in under it
        for _ in range(3):
            Q[:, 1:-1] = 0.25 * Q[:, :-2] + 0.5 * Q[:, 1:-1] + 0.25 * Q[:, 2:]
        N = nrm(N * A(1, 0.35, 0.35) + A(0.3, 0, 0))
        fo_ = (
            fo_ + (0.018 * ss(0.062, 0.036, G[..., 1]) if sg > 0 else -0.006) * ss(0.10, 0.45, L)[None]
        )  # where they cross, the longer end lies on the shorter one
        top_ = Q + N * fo_[..., None] + A(0.004, 0, 0) * ss(0.22, 0, L)[None, :, None]
        bk = Q + N * (fo_ - 0.007)[..., None]
        R = np.concatenate([top_, bk[::-1]])
        q = gridpart(p, np.concatenate([R, R[:1]]), m, W='chest')
        q.lag = (1.0 * np.tile(ss(0.10, 1.0, L), 19), 6.5, 0.28)
        tie = riding(c, None, (fo_ - 0.007) * 0.85, z0 - ln - 0.12)
        q.T = tie
        for y_ in np.linspace(-0.058, 0.058, 22):
            e = [np.interp(y_, w, top_[:, -1, k]) for k in range(3)]
            f_ = tubepart(
                p,
                np.array(
                    [
                        e,
                        e + A(0.001, 0.002 * np.sin(y_ * 900), -0.022),
                        e + A(0, 0.004 * np.sin(y_ * 500), -0.045),
                    ]
                ),
                0.0016,
                'x',
                lambda V: p.weights(V, None, bones=('chest', 'spine')),
                n=4,
                cap=False,
            )
            f_.mat = mat('scarf_fringe', (0.33, 0.215, 0.085), 'fabric')
            f_.lag = (np.full(len(f_.V), 1.0), 6.5, 0.28)
            f_.T = lambda v, Ms, tie=tie, g=(y_ + 0.062) / 0.0155, o=np.argsort(np.abs(f_.V[:, 2] - e[2]))[
                :4
            ]: tie.fringe(v, g, o)


def riding(c, T0, gap, zlo):
    """scarf ends lie on the coat as it hangs in each frame: whatever comes closer to it than gap (nu,nv) is lifted, front and back together"""
    B = c.cutP
    sel = np.where(
        (B[:, 0] > 0)
        & (np.abs(B[:, 1]) < 0.24)
        & (B[:, 2] > zlo)
        & (
            c.cutW[
                :, [i for i, b in enumerate(BONES) if b[:4] in ('uarm', 'farm', 'ftwL', 'ftwR', 'hand')]
            ].sum(1)
            < 0.25
        )
    )[0]
    nu, nv = gap.shape

    def near(x, Q, N, k=4):  # distance outside the coat, and its direction, from the nearest k points
        d = (x * x).sum(1)[:, None] + (Q * Q).sum(1) - 2 * x @ Q.T
        j = np.argpartition(d, k, 1)[:, :k]
        w = 1 / (np.take_along_axis(d, j, 1).clip(0) + 1e-5)
        w /= w.sum(1, keepdims=True)
        n = nrm((N[j] * w[..., None]).sum(1))
        return (((x[:, None] - Q[j]) * N[j]).sum(-1) * w).sum(1), n

    def T(v, Ms):
        v = T0(v, Ms) if T0 else v
        G = getattr(c.sm, 'posed', None)
        if G is None or len(G) != len(v):
            return v
        T.G = [(g[sel].astype(float), vn(g.astype(float), c.cutf)[sel]) for g in G]
        n = len(v)
        a = np.zeros((n, nu, nv))
        dr = np.zeros((n, nu, nv, 3))
        for t in range(n):
            x = v[t].reshape(19, nv, 3)[nu : 2 * nu][::-1].astype(float)
            d, m = near(x.reshape(-1, 3), *T.G[t])
            h = nrm(m * A(1, 0.25, 0.25) + A(0.25, 0, 0))
            a[t] = ((gap - d.reshape(nu, nv)) / (h * m).sum(1).reshape(nu, nv).clip(0.4)).clip(0, 0.06)
            dr[t] = h.reshape(nu, nv, 3)
        T.need = a.max()
        print('   scarf lifted up to %.3f m, %.0f%% of it' % (a.max(), 100 * (a > 0).mean()))
        b = a[:-1]
        for _ in range(4):  # smooth over the cloth and in time, never below what is needed
            for ax in (1, 2):
                q = np.concatenate([b.take([0], ax), b, b.take([-1], ax)], ax)
                m_ = b.shape[ax]
                b = 0.25 * q.take(range(m_), ax) + 0.5 * b + 0.25 * q.take(range(2, m_ + 2), ax)
            b = np.maximum(0.25 * np.roll(b, 1, 0) + 0.5 * b + 0.25 * np.roll(b, -1, 0), a[:-1])
        b = np.concatenate([b, b[:1]])
        u = b[..., None] * dr
        w = v.reshape(n, 19, nv, 3).copy()
        w[:, :nu] += u
        w[:, nu : 2 * nu] += u[:, ::-1]
        w[:, 2 * nu] = w[:, 0]
        T.edge = w[:, :nu, -1]
        return w.reshape(v.shape)

    def fringe(v, g, o):  # hangs from the edge as it lies
        if not hasattr(T, 'edge') or len(T.edge) != len(v):
            return v
        i = min(int(g), nu - 2)
        e = T.edge[:, i] * (1 - g + i) + T.edge[:, i + 1] * (g - i)
        v = v + (e - v[:, o].mean(1))[:, None]
        for t in range(len(v)):
            d, m = near(v[t].astype(float), *T.G[t])
            k = (0.005 - d).clip(0, 0.05)
            v[t] += k[:, None] * m
        return v

    T.fringe = fringe
    return T


# ---------------------------------------------------------------- bicycles
BB = A(-0.06, 0, 0.285)
RA = A(-0.50, 0, 0.34)
FA = A(0.56, 0, 0.34)
CR = 0.170
WR = 0.34


def wheel(m, c, ty, rim, sp):
    uv = lambda P: np.stack([P[..., 0] - c[0], P[..., 2] - c[2]], -1)
    a = np.linspace(0, 2 * np.pi, 15)
    lathe(
        m,
        np.stack([WR - 0.017 - 0.017 * np.cos(a + np.pi) * 1.0, 0.0165 * np.sin(a)], 1)[::-1],
        ty,
        n=72,
        axis='y',
        c=c,
        uvfn=uv,
    )
    lathe(
        m,
        [
            (0.311, -0.010),
            (0.324, -0.0115),
            (0.326, -0.009),
            (0.326, 0.009),
            (0.324, 0.0115),
            (0.311, 0.010),
            (0.305, 0.005),
            (0.305, -0.005),
            (0.311, -0.010),
        ],
        rim,
        n=72,
        axis='y',
        c=c,
        uvfn=uv,
    )
    for y in (-0.013, 0.013):
        disc(m, c + A(0, y, 0), 0.307, 'y', sp, n=48, wheel=True)
    lathe(
        m,
        [
            (0, -0.048),
            (0.007, -0.048),
            (0.007, -0.030),
            (0.022, -0.028),
            (0.022, -0.022),
            (0.012, -0.018),
            (0.012, 0.018),
            (0.022, 0.022),
            (0.022, 0.028),
            (0.007, 0.030),
            (0.007, 0.048),
            (0, 0.048),
        ],
        rim,
        n=20,
        axis='y',
        c=c,
        uvfn=uv,
    )


def bike(kind, paint, saddle, bars):
    """static bike as a Mesh in mover space; the crank set is separate"""
    m = Mesh()
    fr = mat('bike_' + kind, paint, 'paint', 'coat', rough=0.10)
    ch = mat('bike_alloy', (0.55, 0.55, 0.56), 'metal', 'metal', rough=0.30)
    bk = mat('bike_black', (0.018, 0.018, 0.019), 'dark', 'coat', rough=0.45)
    rb = mat('bike_rubber', (0.022, 0.022, 0.023), 'dark', 'diffuse')
    gd = mat('bike_guard', (0.03, 0.03, 0.032), 'dark', 'coat', rough=0.25)
    ty = mat('bike_tyre', (0.020, 0.020, 0.021), 'dark', 'diffuse', wheel=1, T=300)
    rim = mat('bike_rim', (0.50, 0.50, 0.52), 'metal', 'metal', rough=0.3, wheel=1)
    sp = mat(
        'bike_spokes',
        (0.60, 0.60, 0.62),
        'metal',
        'metal',
        rough=0.3,
        tex='spokes',
        wheel=1,
        nsp=32,
        sw=0.0012,
        hub=0.022,
        rim=0.305,
    )
    wheel(m, RA, ty, rim, sp)
    wheel(m, FA, ty, rim, sp)
    u = A(-np.cos(np.radians(71)), 0, np.sin(np.radians(71)))
    HB = FA + A(-0.040, 0, -0.012) + u * 0.415
    HT = HB + u * 0.15
    sd = nrm(saddle - BB - A(0, 0, 0.05))
    ST = BB + sd * min(0.52, np.linalg.norm(saddle - BB) - 0.16)
    tt = ST - sd * 0.03 if kind == 'road' else BB + sd * 0.36
    ln = lambda a, b, r, mm=fr, n=12: tube(
        m,
        np.array([lerp(np.asarray(a, float), np.asarray(b, float), t) for t in (0, 0.02, 0.5, 0.98, 1)]),
        r,
        mm,
        n=n,
    )
    ln(BB, ST, 0.0145)
    ln(tt, HT - u * 0.03, 0.0135)
    ln(BB, HB + u * 0.03, 0.0165)
    ln(HB - u * 0.012, HT + u * 0.012, 0.0185)
    tube(m, [BB + A(0, -0.036, 0), BB + A(0, 0, 0), BB + A(0, 0.036, 0)], 0.021, fr, n=16)
    for y in (1, -1):
        tube(
            m,
            [
                BB + A(-0.01, y * 0.012, 0),
                BB + A(-0.09, y * 0.034, 0.012),
                RA + A(0.06, y * 0.056, 0),
                RA + A(0, y * 0.058, 0),
            ],
            [0.010, 0.0095, 0.008, 0.006],
            fr,
        )
        tube(
            m,
            [
                tt + A(-0.004, y * 0.012, -0.005),
                lerp(tt, RA, 0.25) + A(0, y * 0.034, 0),
                lerp(tt, RA, 0.95) + A(0, y * 0.056, 0),
                RA + A(0, y * 0.058, 0),
            ],
            [0.007, 0.0075, 0.0065, 0.006],
            fr,
        )
        tube(
            m,
            [
                HB - u * 0.016 + A(0, y * 0.028, 0),
                HB - u * 0.05 + A(0, y * 0.044, 0),
                HB - u * 0.24 + A(0, y * 0.052, 0),
                FA + u * 0.05 + A(-0.018, y * 0.055, 0),
                FA + A(0, y * 0.055, 0),
            ],
            [0.0135, 0.013, 0.011, 0.0085, 0.007],
            fr,
        )
    tube(m, [HB - u * 0.016 + A(0, -0.03, 0), HB - u * 0.016, HB - u * 0.016 + A(0, 0.03, 0)], 0.0155, fr)
    ln(ST - sd * 0.02, saddle - A(0, 0, 0.045), 0.0125, ch)
    tube(m, [ST - sd * 0.012, ST, ST + sd * 0.012], 0.0175, bk)
    # saddle
    t = np.linspace(0, 1, 22)
    x = lerp(0.150, -0.125, t)
    w = np.interp(t, [0, 0.06, 0.3, 0.55, 0.8, 0.95, 1], [0.004, 0.018, 0.024, 0.040, 0.072, 0.066, 0.02]) * (
        1.12 if kind != 'road' else 1
    )
    top_ = 0.008 * np.cos(t * np.pi * 2) * (t > 0.5) + 0.004 * (1 - t)
    a = np.linspace(0, 2 * np.pi, 21)[:-1]
    P = (
        np.stack(
            [
                np.repeat(x[:, None], 20, 1),
                w[:, None] * np.cos(a),
                top_[:, None]
                + np.where(np.sin(a) > 0, 0.012, 0.034 * (0.5 + t[:, None] * 0.4)) * np.sin(a)
                - 0.012,
            ],
            -1,
        )
        + saddle
    )
    grid(
        m,
        P,
        mat('bike_saddle', (0.022, 0.018, 0.016), 'fabric', 'coat', rough=0.4),
        closed_v=True,
        flip=False,
    )
    for y in (1, -1):
        tube(
            m,
            saddle
            + np.array(
                [
                    (0.10, y * 0.012, -0.03),
                    (0.06, y * 0.022, -0.045),
                    (-0.05, y * 0.022, -0.045),
                    (-0.10, y * 0.030, -0.03),
                ]
            ),
            0.0035,
            ch,
            n=6,
        )
    # bars: list of points for the left half; steerer and stem to its clamp
    cl = bars[0]
    tp = HT + u * max(0.03, (cl[2] - HT[2] - 0.01) / u[2])
    ln(HT, tp, 0.0125, ch)
    tube(m, [tp - u * 0.012, tp + u * 0.0, tp + u * 0.014], 0.0165, bk)
    ln(tp, cl, 0.0135, bk if kind == 'road' else ch)
    B = np.array(bars, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]
    q = np.linspace(0, L[-1], 22)
    hl = np.stack([pchip(L, B[:, i], q) for i in range(3)], 1)
    for y in (1, -1):
        P = hl * A(1, y, 1)
        tube(m, P, 0.0118, ch if kind != 'road' else bk)
        g = P[-9:]
        tube(m, g, 0.0160, rb)
        k = P[-10]
        d = nrm(P[-5] - P[-10])
        f = A(1, 0, -0.35)
        f = nrm(f - d * (f @ d))
        tube(
            m,
            [k + f * 0.010, k + f * 0.030 + d * 0.01, k + f * 0.042 + d * 0.05, k + f * 0.036 + d * 0.115],
            [0.007, 0.007, 0.005, 0.004],
            bk,
            n=8,
        )
        s0 = k + f * 0.02
        mid = HT + A(0.06, y * 0.02, 0.02)
        tube(
            m,
            [
                s0,
                s0 + A(0.045, -y * 0.03, -0.005),
                lerp(s0, mid, 0.6) + A(0.045, 0, -0.02),
                mid,
                HB + A(0.02, y * 0.012, 0.02),
            ],
            0.0024,
            rb,
            n=6,
        )
    # mudguards, stays, lights
    for c, a0, a1 in ((RA, 2, 188), (FA, 18, 205)):
        th = np.radians(np.linspace(a0, a1, 40))
        R_ = 0.366
        s_ = np.linspace(-1, 1, 7)
        G = np.stack(
            [
                c[0] + (R_ - 0.010 * s_**2) * (np.cos(th)[:, None]),
                c[1] + np.repeat(0.0265 * s_[None], 40, 0),
                c[2] + (R_ - 0.010 * s_**2) * np.sin(th)[:, None],
            ],
            -1,
        )
        grid(m, G, gd if kind != 'city' else fr)
        e = th[-1] if 1 else 0
        for y in (1, -1):
            tube(
                m,
                [
                    c + A(0, y * 0.055, 0),
                    c + A(np.cos(e - 0.25) * R_ * 0.5, y * 0.048, np.sin(e - 0.25) * R_ * 0.5),
                    c + A(np.cos(e - 0.25) * (R_ - 0.004), y * 0.026, np.sin(e - 0.25) * (R_ - 0.004)),
                ],
                0.0022,
                ch,
                n=6,
            )
    lr = mat('bike_redlens', (0.45, 0.012, 0.010), 'paint', 'coat', rough=0.12)
    wl = mat('bike_lens', (0.75, 0.75, 0.74), 'paint', 'coat', rough=0.08)
    rl = saddle - sd * 0.14 + A(-0.026, 0, 0) if kind == 'road' else RA + A(-0.352, 0, 0.155)
    box(m, rl + A(-0.012, -0.018, -0.02), rl + A(0.008, 0.018, 0.02), lr)
    hl_ = HT + u * 0.02 + A(0.05, 0, 0.01)
    lathe(m, [(0, -0.03), (0.018, -0.028), (0.026, 0.02), (0.024, 0.024)], bk, n=20, axis='x', c=hl_)
    disc(m, hl_ + A(0.0235, 0, 0), 0.0245, 'x', wl, n=20)
    # chain and rear sprocket
    y = -0.045
    lathe(
        m,
        [(0.020, -0.004), (0.036, -0.003), (0.036, 0.003), (0.020, 0.004)],
        ch,
        n=24,
        axis='y',
        c=RA + A(0, y, 0),
    )
    lathe(
        m,
        [(0.074, 0.0015), (0.090, 0.0015), (0.090, -0.0015), (0.074, -0.0015), (0.074, 0.0015)],
        ch,
        n=48,
        axis='y',
        c=BB + A(0, y, 0),
    )
    for s_ in (1, -1):
        tube(
            m,
            [BB + A(0.0, y, s_ * 0.090), lerp(BB, RA, 0.5) + A(0, y, s_ * 0.0635), RA + A(0, y, s_ * 0.037)],
            0.0042,
            mat('bike_chain', (0.12, 0.115, 0.11), 'metal', 'metal', rough=0.45),
            n=6,
        )
    a = np.linspace(-np.pi / 2, np.pi / 2, 10)
    tube(
        m,
        np.stack([BB[0] + 0.091 * np.cos(a), 0 * a + y, BB[2] + 0.091 * np.sin(a)], 1),
        0.0042,
        'pp_bike_chain',
        n=6,
    )
    tube(
        m,
        np.stack([RA[0] - 0.038 * np.cos(a), 0 * a + y, RA[2] + 0.038 * np.sin(a)], 1),
        0.0042,
        'pp_bike_chain',
        n=6,
    )
    if kind == 'city':  # chain case, rack
        n = 30
        an = np.linspace(0, 2 * np.pi, n + 1)
        rr = np.where(np.cos(an) > 0, 0.108, 0.052)
        cx = np.where(np.cos(an) > 0, BB[0], RA[0] + 0.04)
        O = np.stack(
            [
                cx + rr * np.cos(an),
                0 * an + y - 0.013,
                np.where(np.cos(an) > 0, BB[2], RA[2]) + rr * np.sin(an),
            ],
            1,
        )
        I = O + A(0, 0.024, 0)
        grid(m, np.array([O, I]), gd, flip=False)
        m.add(np.vstack([O[:-1], O[:-1].mean(0)]), [[n, j, (j + 1) % n] for j in range(n)], gd)
        zt = 0.76
        for yy in (-0.055, 0, 0.055):
            tube(m, [A(-0.30, yy, zt), A(-0.45, yy, zt), A(-0.62, yy, zt)], 0.0045, bk, n=8)
        for xx in (-0.32, -0.46, -0.61):
            tube(m, [A(xx, -0.055, zt), A(xx, 0, zt), A(xx, 0.055, zt)], 0.0045, bk, n=8)
        for y_ in (1, -1):
            tube(
                m,
                [A(-0.45, y_ * 0.055, zt), A(-0.475, y_ * 0.062, 0.56), RA + A(0, y_ * 0.062, 0.02)],
                0.0045,
                bk,
                n=8,
            )
            tube(
                m,
                [A(-0.60, y_ * 0.055, zt), A(-0.55, y_ * 0.062, 0.56), RA + A(0, y_ * 0.062, 0.02)],
                0.0045,
                bk,
                n=8,
            )
    return m


def crankset(pitch):
    """animated cranks, spider and pedals; returns Parts with (NT,N,3) vertices and the pedal centres"""
    ch = 'pp_bike_alloy'
    bk = 'pp_bike_black'
    out = []
    ped = {'L': [], 'R': []}
    fr = []
    for i in range(NT):
        m = Mesh()
        a = 2 * np.pi * i / (NT - 1)
        for S, y, o in (('L', 1, 0), ('R', -1, np.pi)):
            d = A(np.sin(a + o), 0, np.cos(a + o))
            e = BB + d * CR + A(0, y * 0.075, 0)
            tube(
                m,
                [
                    BB + A(0, y * 0.060, 0) - d * 0.012,
                    BB + A(0, y * 0.062, 0) + d * 0.05,
                    e - d * 0.0,
                    e + d * 0.010,
                ],
                [0.013, 0.011, 0.009, 0.009],
                ch,
                n=10,
            )
            pc = BB + d * CR + A(0, y * 0.128, 0)
            ped[S].append(pc)
            tube(m, [e, lerp(e, pc, 0.5), pc], 0.006, ch, n=8)
            R_ = RY(pitch(a + o))
            box(m, (-0.045, -0.044, -0.011), (0.045, 0.044, 0.011), bk, R=R_, t=pc)
        for k in range(5):
            b = a + k * 2 * np.pi / 5
            d = A(np.sin(b), 0, np.cos(b))
            tube(
                m,
                [BB + A(0, -0.047, 0), BB + A(0, -0.046, 0) + d * 0.04, BB + A(0, -0.045, 0) + d * 0.078],
                [0.010, 0.007, 0.006],
                ch,
                n=6,
            )
        fr.append(m2part(m))
    q = fr[0]
    q.V = np.stack([f.V for f in fr])
    q.N = np.stack([f.N for f in fr])
    return q, ped


def ride_poses(
    p,
    lean,
    bars,
    hand,
    thumb,
    ped,
    pitch,
    sole,
    reach=0.955,
    elbowpole=(-0.3, 0.8, -1.0),
    head=0,
    hipup=0.088,
    knee=0.03,
):
    """seated pedalling: legs by two-bone IK to the pedals"""
    J = p.rig.J
    foot = {}
    for S in 'LR':
        an = J['foot' + S]
        t = J['toe' + S] - an
        yr = np.degrees(np.arctan2(t[1], t[0]))
        Y = RZ((5 if S == 'L' else -5) - yr)
        b = Y @ t
        foot[S] = (Y, A(b[0] - 0.005, b[1], -an[2] - sole))
    ank = lambda S, i: ped[S][i] + RY(pitch(2 * np.pi * i / (NT - 1) + (0 if S == 'L' else np.pi))) @ (
        A(0, 0, 0.011) - foot[S][1]
    ) * A(1, 1, 1)
    l = np.linalg.norm(J['shinL'] - J['thighL']) + np.linalg.norm(J['footL'] - J['shinL'])
    dirv = A(-np.cos(np.radians(73.5)), 0, np.sin(np.radians(73.5)))
    L = 0.5

    def rlf(i):
        w = 2 * np.pi * i / (NT - 1)
        r = 1.6 * np.sin(w)
        b2 = 0.6 * np.cos(2 * w + 0.6)
        return {
            'hips': RX(r) @ RZ(0.9 * np.cos(w)) @ RY(lean * 0.52),
            'spine1': RY(lean * 0.20 + b2) @ RX(-r * 0.35) @ RZ(-0.6 * np.cos(w)),
            'spine2': RY(lean * 0.18) @ RX(-r * 0.35) @ RZ(-0.6 * np.cos(w)),
            'chest': RY(lean * 0.10 - b2 * 0.5) @ RX(0.35 * r),
            'neck1': RY(-lean * 0.28 + head * 0.3 - b2 * 0.3),
            'neck2': RY(-lean * 0.30 + head * 0.3) @ RX(-0.35 * r),
            'head': RY(-lean * 0.30 + head * 0.4 - b2 * 0.2) @ RX(-0.35 * r),
            'clavL': RX(-3) @ RZ(-8),
            'clavR': RX(3) @ RZ(8),
        }

    for L in np.arange(0.60, 1.1, 0.0025):
        H = BB + dirv * L
        m = 0
        for i in range(0, NT, 2):
            Rr, P = p.rig.fk(rlf(i), H - J['hips'])
            m = max(m, max(np.linalg.norm(P['thigh' + S] - ank(S, i)) for S in 'LR'))
        if m > reach * l:
            break
    out = []
    sad = H + A(-0.030, 0, -hipup)
    for i in range(NT):
        q = dict(
            rl={**rlf(i), **p.fingers('L', (38, 42, 46, 48), 22), **p.fingers('R', (38, 42, 46, 48), 22)},
            root=H - J['hips'],
        )
        for S, y in (('L', 1), ('R', -1)):
            hd = nrm(A(*hand) * A(1, y, 1))
            wr = (
                A(*bars) * A(1, y, 1)
                - hd * (np.linalg.norm((J['finger3_1' + S] - J['hand' + S])) * 0.80)
                + A(0, 0, 0.022)
            )
            q['arm' + S] = dict(
                wrist=wr, pole=A(*elbowpole) * A(1, y, 1), hand=hd, thumb=A(*thumb) * A(1, y, 1)
            )
            a = 2 * np.pi * i / (NT - 1) + (0 if S == 'L' else np.pi)
            q['leg' + S] = dict(
                ankle=ank(S, i), foot=RY(pitch(a)) @ foot[S][0], toe=0, pole=nrm(A(1, y * knee, 0.25))
            )
        out.append(q)
    return out, sad


def helmet(h, shell, liner):
    C = h.C + A(-0.002, 0, -0.006)
    k = h.k
    P = h.p.V[(h.W[:, BI['head']] > 0.9) & (h.p.V[:, 2] > h.E[2] + 0.03)]
    nu, nv = 26, 72
    v = np.linspace(0, 1, nu)
    az = np.arange(nv) * 2 * np.pi / nv
    zl = (
        np.interp(
            np.degrees(np.abs((az + np.pi) % (2 * np.pi) - np.pi)),
            [0, 40, 70, 100, 130, 180],
            [0.034, 0.026, 0.012, 0.006, -0.012, -0.024],
        )
        * k
        - 0.0
    )
    G = np.zeros((nu, nv, 3))
    T = np.zeros((nu, nv))
    a, b, c = P[:, 0].max() - C[0] + 0.020, np.abs(P[:, 1]).max() + 0.021, P[:, 2].max() - C[2] + 0.030
    a2 = C[0] - P[:, 0].min() + 0.024
    for j in range(nv):
        e0 = np.arcsin(np.clip(zl[j] / c, -0.9, 0.9))
        el = e0 + (np.pi / 2 - e0) * v
        ca, sa = np.cos(az[j]), np.sin(az[j])
        G[:, j] = np.stack([np.cos(el) * ca * (a if ca > 0 else a2), np.cos(el) * sa * b, np.sin(el) * c], 1)
    q = G / A(a, b, c)
    y = q[..., 1]
    x = q[..., 0]
    ht = q[..., 2]
    vent = np.zeros_like(y)
    for yc, w, x0, x1 in (
        (0, 0.070, -0.75, 0.55),
        (0.30, 0.065, -0.80, 0.62),
        (-0.30, 0.065, -0.80, 0.62),
        (0.60, 0.060, -0.62, 0.50),
        (-0.60, 0.060, -0.62, 0.50),
    ):
        for s0, s1 in ((x0, x0 + 0.38 * (x1 - x0)), (x0 + 0.47 * (x1 - x0), x1)):
            vent = np.maximum(
                vent,
                ss(w * 1.15, w * 0.75, np.abs(y - yc * (1 - 0.12 * x**2)))
                * ss(s0 - 0.03, s0 + 0.03, x)
                * ss(s1 + 0.03, s1 - 0.03, x)
                * (ht > 0.25),
            )
    n = nrm(G / A(a, b, c) ** 2)
    G = G + C + n * (0.004 * np.cos(y * 21) * ss(0.1, 0.5, ht) - 0.016 * vent)[..., None]
    I = np.vstack([G[:1] - n[:1] * 0.004 - A(0, 0, 0.004), G[:1] - n[:1] * 0.020 - A(0, 0, 0.001)])[::-1]
    P_ = np.concatenate([I, G])
    r = np.zeros(P_.shape[:2])
    r[2:] = vent
    r[:1] = 1
    ns = P_.shape[0]
    X = np.arange(ns * nv).reshape(ns, nv)
    X = np.concatenate([X, X[:, :1]], 1)
    Q = np.stack([X[:-1, :-1], X[:-1, 1:], X[1:, 1:], X[1:, :-1]], -1).reshape(-1, 4)
    f = tris(Q)
    V = P_.reshape(-1, 3)
    vv = r.ravel()[f].mean(1)
    h.head_part(V, f, [liner if t > 0.45 else shell for t in vv])
    st = mat('helmet_strap', (0.02, 0.02, 0.022))
    for s in (1, -1):
        e = h.ec * A(1, s, 1)
        jy = 0.060 * k
        ch = A(h.E[0] - 0.030 * k, 0, h.E[2] - 0.128 * k)
        for dx in (0.045, -0.030):
            pts = np.array(
                [
                    e + A(dx * k, -s * 0.004, 0.045 * k),
                    e + A(dx * 0.5 * k + 0.012, s * 0.000, -0.005 * k),
                    e + A(0.022 * k, -s * 0.008, -0.050 * k),
                ]
            )
            tubepart(h.p, pushout(h.p.bf.all, pts, 0.004), 0.0028, st, lambda V: h.p.rigid(V, 'head'), n=6)
        pts = np.array(
            [
                e + A(0.022 * k, -s * 0.008, -0.050 * k),
                A(h.E[0] - 0.050 * k, s * 0.030 * k, h.E[2] - 0.118 * k),
                ch,
            ]
        )
        tubepart(h.p, pushout(h.p.bf.all, pts, 0.004), 0.0028, st, lambda V: h.p.rigid(V, 'head'), n=6)


def cyc(p, kind, paint, lean, bars, hand, thumb, sole, **k):
    pitch = lambda a: 9 + 11 * np.sin(a - 0.5) + 2 * np.sin(2 * a)
    crk, ped = crankset(pitch)
    g = bars[-1] if len(bars) < 4 else lerp(A(*bars[-1]), A(*bars[-2]), 0.30)
    g = lerp(A(*bars[-1]), A(*bars[-2]), 0.35)
    poses, sad = ride_poses(p, lean, g, hand, thumb, ped, pitch, sole, **k)
    b = bike(kind, paint, sad, bars)
    q = m2part(b)
    p.save(poses, extra=(q, crk))


def cyc_a():  # commuter: helmet, blue shell jacket, dark trousers, diamond flat-bar bike
    p = Person('cyc_a')
    p.neutral()
    b = Body(p)
    p.bf = b
    J = p.rig.J
    h = Head(
        p,
        'fair',
        (0.085, 0.050, 0.027),
        lips=0.35,
        redness=1.3,
        beard=0.4,
        iris=(0.07, 0.10, 0.12),
        frown=0.6,
        squint=0.5,
    )
    hands(p, 'fair')
    hair_short(h, 8, mask=lambda q: ss(0.030, 0.018, q[:, 2]), n=700, top=0.018, side=0.013, vol=0.006)
    helmet(
        h,
        mat('helmet_white', (0.62, 0.62, 0.61), 'paint', 'coat', rough=0.15),
        mat('helmet_dark', (0.02, 0.02, 0.022), 'dark'),
    )
    trousers(
        p,
        b,
        fabric(p, 'trouser', (0.040, 0.041, 0.046), 'twill'),
        radii=(0.082, 0.060, 0.050),
        fold=0.0060,
        seed=31,
        hem=0.055,
        zcut=J['hips'][2] + 0.10,
        waist=0.12,
    )
    jk = fabric(p, 'shell', (0.030, 0.105, 0.19), 'plain', ty='coat', rough=0.72, sheen=0.1)
    c = top(
        p,
        b,
        jk,
        ease=0.015,
        drape=0.30,
        sleeve=(0.054, 0.050, 0.041),
        hem=-0.02,
        cuff=-0.005,
        fold=0.0070,
        seed=33,
        neck=0.0,
        smooth=1.8,
    )
    band(c, jk, h=0.050, thick=0.007, gap=0, neck=0.010, taper=0.75)
    placket(
        c,
        mat('zip_dark', (0.03, 0.028, 0.03), 'metal', 'metal', rough=0.4),
        c.hz + 0.004,
        J['clavL'][2] + 0.0,
        w=0.0045,
        lift=0.0035,
    )
    rf = mat('reflective', (0.60, 0.60, 0.60), 'fabric', 'coat', rough=0.5)
    patch(
        p,
        c,
        patchgrid(c, -0.13, 0.13, J['chest'][2] + 0.12, J['chest'][2] + 0.135, 16, 3, -0.35),
        0.002,
        rf,
        thick=False,
    )
    shoes(
        p,
        'sneaker',
        cloth('sneaker_grey', (0.16, 0.17, 0.18)),
        mat('sole_white', (0.50, 0.49, 0.46), 'dark', 'coat', rough=0.5),
        accent=mat('sneaker_suede', (0.075, 0.08, 0.09)),
        lace=mat('lace_white', (0.55, 0.55, 0.53)),
    )
    cyc(
        p,
        'road',
        (0.030, 0.034, 0.040),
        40,
        [(0.40, 0, 1.015), (0.405, 0.05, 1.017), (0.395, 0.20, 1.030), (0.365, 0.315, 1.030)],
        (0.90, 0.10, -0.38),
        (0.12, -1, 0.05),
        0.026,
        head=2,
        elbowpole=(-0.35, 0.75, -0.8),
    )


def cyc_b():  # no helmet, ponytail, breton-ish jumper, jeans, city bike with swept bars
    p = Person('cyc_b')
    p.neutral()
    b = Body(p)
    p.bf = b
    J = p.rig.J
    h = Head(
        p,
        'light',
        (0.20, 0.115, 0.052),
        lips=0.7,
        iris=(0.06, 0.09, 0.07),
        browd=0.6,
        freckle=0.35,
        smile=0.8,
    )
    hands(p, 'light')
    hair_back(h, (-0.165, 0.040, 0.10), 8, kids=3, n=395, vol=0.007, tail=0.21)
    trousers(
        p,
        b,
        fabric(p, 'denim', (0.050, 0.075, 0.118), 'denim', stitch=(0.32, 0.19, 0.07), wear=0.6),
        radii=(0.076, 0.056, 0.049),
        fold=0.0055,
        seed=35,
        ease=0.006,
        hem=0.075,
        zcut=J['hips'][2] + 0.10,
        waist=0.12,
    )
    na = (0.024, 0.030, 0.055)
    cr = (0.50, 0.47, 0.41)
    jm = fabric(p, 'jumper', cr, 'knit', stripe=(0.034, 0.012, na))
    rn = fabric(p, 'rib', cr, 'knit')
    c = top(
        p,
        b,
        jm,
        ease=0.014,
        drape=0.28,
        sleeve=(0.049, 0.045, 0.038),
        hem=-0.005,
        cuff=-0.005,
        fold=0.0066,
        seed=37,
        waistband=0.05,
        neck=-0.004,
        smooth=1.6,
    )
    band(c, rn, h=0.020, thick=0.006, gap=0, neck=0.004)
    cuffs(p, c, rn, 0.037, -0.020, 0.012)
    hemband(p, c, rn, None, h=0.05, lift=0.001)
    u = None
    backbag(p, c)
    shoes(
        p,
        'boot',
        mat('boot_tan', (0.19, 0.095, 0.042), 'fabric', 'coat', rough=0.45),
        mat('sole_black', (0.02, 0.02, 0.02), 'dark', 'coat', rough=0.6),
        sh=0.026,
        heel=0.014,
    )
    cyc(
        p,
        'city',
        (0.045, 0.16, 0.125),
        16,
        [
            (0.315, 0, 1.085),
            (0.350, 0.07, 1.10),
            (0.330, 0.19, 1.115),
            (0.235, 0.262, 1.100),
            (0.120, 0.285, 1.085),
        ],
        (0.93, -0.20, -0.30),
        (0.10, -0.75, 0.65),
        0.026,
        elbowpole=(-0.6, 0.55, -1.0),
        head=0,
    )


def backbag(p, c):
    pass


# ---------------------------------------------------------------- standing people
def stand_pose(
    p,
    sole,
    hip=(0, 0.03),
    wt='L',
    fl=(0.05, 0.105, 12),
    fr=(-0.02, -0.12, -16),
    rl=None,
    armL=None,
    armR=None,
    fingers=None,
):
    J = p.rig.J
    q = dict(rl=dict(rl or {}), root=A(hip[0], hip[1], 0))
    q['rl'].update(fingers or {})
    for S, (x, y, yaw) in (('L', fl), ('R', fr)):
        an = J['foot' + S]
        t = J['toe' + S] - an
        yr = np.degrees(np.arctan2(t[1], t[0]))
        a = np.radians(yaw)
        q['leg' + S] = dict(
            ankle=A(x - 0.02, y, an[2] + sole), foot=RZ(yaw - yr), toe=0, pole=A(np.cos(a), np.sin(a), 0)
        )
    R_, P = p.rig.fk(q['rl'], q['root'])
    l = np.linalg.norm(J['shinL'] - J['thighL']) + np.linalg.norm(J['footL'] - J['shinL'])
    d = q['leg' + wt]['ankle'] - P['thigh' + wt]
    q['root'] = q['root'] + A(0, 0, d[2] + np.sqrt((0.996 * l) ** 2 - d[0] ** 2 - d[1] ** 2))
    q['armL'], q['armR'] = armL, armR
    return q


def stand_a():  # young man reading his phone, grey overshirt, tee, dark chinos
    p = Person('stand_a')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(p, 'asian', (0.016, 0.012, 0.010), lips=0.45, iris=(0.03, 0.018, 0.012))
    hands(p, 'asian')
    hair_short(h, 9, top=0.042, side=0.011, vol=0.012, fringe=0.8, sweep=0.35)
    trousers(
        p,
        b,
        fabric(p, 'chino', (0.028, 0.033, 0.050), 'twill'),
        radii=(0.082, 0.062, 0.055),
        fold=0.0058,
        seed=41,
        zcut=J['hips'][2] + 0.02,
    )
    ov = fabric(p, 'overshirt', (0.135, 0.135, 0.130), 'twill')
    op = lambda z: 0.040 + 0.022 * ss(1.15, 1.42, z)
    c = top(
        p,
        b,
        ov,
        ease=0.018,
        drape=0.26,
        sleeve=(0.056, 0.052, 0.043),
        hem=-0.075,
        cuff=-0.005,
        fold=0.0070,
        seed=43,
        opening=op,
        nr=0.080,
    )
    collar(c, ov, h1=0.030, ov=0.020, tip=0.034, gap=30, neck=0.012)
    for s in (1, -1):
        placket(c, ov, c.hz + 0.004, 1.40, w=0.012, y0=lambda z, s=s: s * (op(z) + 0.013), lift=0.0025)
        pocket(c, ov, s * 0.118, J['chest'][2] + 0.04, 0.095, 0.110, lift=0.003, flap=0.035)
    te = fabric(p, 'tee', (0.52, 0.52, 0.50), 'jersey')
    u = underlayer(p, b, te, J['hips'][2] - 0.04, w=0.078, ease=0.004)
    band(u, te, h=0.015, thick=0.004, neck=0.002, r=0.070)
    shoes(
        p,
        'sneaker',
        mat('sneaker_white', (0.52, 0.52, 0.50), 'fabric', 'coat', rough=0.45),
        mat('sole_white', (0.50, 0.49, 0.46), 'dark', 'coat', rough=0.5),
        lace=mat('lace_white', (0.55, 0.55, 0.53)),
    )
    f = {**p.fingers('L', (34, 38, 42, 46), 20), **p.fingers('R', (18, 22, 26, 30), 14)}
    W = A(0.265, 0.055, 1.135)

    def pose(ph):  # slow weight shift, two breaths per loop
        s_ = np.sin(2 * np.pi * ph)
        c_ = np.sin(2 * np.pi * ph + 1.1)
        br = np.sin(4 * np.pi * ph)
        lu = ss(0.52, 0.64, ph) * ss(0.90, 0.78, ph)
        w_ = ss(0.05, 0.25, ph) * ss(0.75, 0.50, ph)
        return stand_pose(
            p,
            0.026,
            hip=(0.008 * c_, 0.036 - 0.050 * w_),
            wt='L',
            rl={
                'hips': RX(4.0 - 5.5 * w_) @ RZ(4 + 2.0 * c_),
                'spine1': RX(-2.2 + 3.0 * w_) @ RY(2 - 0.3 * br),
                'spine2': RX(-2.2 + 3.0 * w_) @ RY(3 - 0.5 * br),
                'chest': RY(4 - 0.6 * br),
                'clavL': RX(-4 + 0.9 * br),
                'clavR': RX(6 - 0.9 * br),
                'neck1': RY(9 + 0.6 * br - 6 * lu) @ RZ(-6 * lu),
                'neck2': RY(9 + 0.4 * br + 0.6 * c_ - 6 * lu) @ RZ(-8 * lu),
                'head': RY(12 + 0.3 * br + 1.0 * c_ - 11 * lu) @ RZ(3 + 1.2 * s_ - 13 * lu),
            },
            fingers=f,
            armL=dict(
                wrist=W + A(0.003 * c_, 0.004 * s_, 0.004 * br + 0.003 * c_),
                pole=(-0.35, 0.55, -1.0),
                hand=(0.62, -0.34, 0.55),
                thumb=(0.10, 0.85, 0.55),
            ),
            armR=dict(
                u=A(-0.03 + 0.012 * s_, -0.13 - 0.004 * br, -1),
                f=A(0.16 + 0.015 * c_, -0.05, -1),
                hand=(0.10, -0.02, -1),
                thumb=(1, 0.4, 0),
            ),
        )

    ps = [pose(i / 16) for i in range(17)]
    ph_ = [phone(p, q) for q in ps]
    e = ph_[0]
    e.V = np.stack([x.V for x in ph_])
    e.N = np.stack([x.N for x in ph_])
    p.save(ps, extra=(e,))


def phone(p, q):
    J = p.rig.J
    # phone lies in the left hand
    R_, P = p.rig.solve(q)
    M = p.rig.mats(R_, P)[BI['handL']]
    o = np.mean([M[:, :3] @ J[k + 'L'] + M[:, 3] for k in ('finger2_1', 'finger3_1', 'finger4_1', 'hand')], 0)
    hd = nrm(A(0.62, -0.34, 0.55))
    th = nrm(A(0.10, 0.85, 0.55) - hd * (A(0.10, 0.85, 0.55) @ hd))
    n = np.cross(hd, th)
    eye = A(0.1, 0, 1.6)
    n = n * np.sign(n @ (eye - o))
    Rm = np.stack([th, hd, np.cross(th, hd)], 1)
    m = Mesh()
    s_ = np.sign(Rm[:, 2] @ n)
    z = 0.030 * s_
    box(
        m,
        (-0.037, -0.052, min(z - 0.004, z + 0.004)),
        (0.037, 0.100, max(z - 0.004, z + 0.004)),
        mat('phone_body', (0.02, 0.02, 0.023), 'dark', 'coat', rough=0.15),
        R=Rm,
        t=o,
    )
    z2 = z + 0.0046 * s_
    c4 = [(-0.034, -0.048, z2), (0.034, -0.048, z2), (0.034, 0.096, z2), (-0.034, 0.096, z2)]
    c4 = c4 if s_ > 0 else c4[::-1]
    V = np.array(c4) @ Rm.T + o
    m.add(
        V,
        [[0, 1, 2], [0, 2, 3]],
        mat('phone_screen', (0.03, 0.035, 0.04), 'dark', 'emit', emT=6500, power='1.5e-6'),
    )
    return m2part(m)


def stand_b():  # woman waiting, navy wool jacket, jeans, tote on the shoulder
    p = Person('stand_b')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(p, 'light', (0.115, 0.058, 0.030), lips=0.8, age=0.4, iris=(0.045, 0.055, 0.04), browd=0.6)
    hands(p, 'light')
    jz = J['hips'][2]
    trousers(
        p,
        b,
        fabric(p, 'denim', (0.022, 0.033, 0.060), 'denim', stitch=(0.26, 0.15, 0.06), wear=0.35),
        tuck=jz - 0.15,
        radii=(0.082, 0.061, 0.055),
        fold=0.0055,
        seed=51,
        zcut=jz - 0.03,
        hem=0.04,
    )
    jk = fabric(p, 'wool', (0.060, 0.062, 0.068), 'wool', sheen=0.6)
    op = lambda z: 0.0 + 0.055 * ss(1.14, 1.40, z)
    c = top(
        p,
        b,
        jk,
        ease=0.018,
        drape=0.24,
        sleeve=(0.053, 0.050, 0.043),
        hem=-0.19,
        cuff=-0.010,
        fold=0.0055,
        seed=53,
        opening=op,
        flare=0.12,
        neck=0,
        wfix=skirtW(p, jz + 0.05, jz - 0.12, 0.5),
        sim=skirt_sim(0.130, 0.092, 0.07),
    )
    lapels(c, jk, op, 1.39, 1.12, w=0.066)
    collar(c, jk, h1=0.034, ov=0.030, tip=0, gap=25, neck=0.015)
    for z in (1.09, 0.985, 0.88):
        button(
            c,
            0.020,
            z,
            0.011,
            mat('button_horn', (0.045, 0.028, 0.016), 'dark', 'coat', rough=0.25),
            lift=0.003,
        )
    placket(c, jk, c.hz + 0.006, 1.12, w=0.0045, y0=0.004, lift=0.0025)
    for s in (1, -1):
        pocket(c, jk, s * 0.110, jz - 0.09, 0.120, 0.045, lift=0.005, slant=-0.06 * s)
    te = fabric(p, 'tee', (0.44, 0.40, 0.36), 'jersey', stripe=(0.016, 0.006, (0.16, 0.045, 0.04)))
    u = underlayer(p, b, te, 1.05, w=0.085, ease=0.007, nr=0.072)
    band(u, te, h=0.010, thick=0.004, neck=0.002, r=0.072, below=0.006)
    hair_long(h, 12, zend=-0.165, side=1, part=0.022, vol=0.016, wave=0.07, coll=c.F, inward=0.12)
    shoulder_bag(p, c, mat('tote_canvas', (0.36, 0.31, 0.23)), 1, (0.070, 0.165, 0.150), z=jz + 0.03)
    shoes(
        p,
        'boot',
        mat('boot_black', (0.02, 0.018, 0.017), 'fabric', 'coat', rough=0.35),
        mat('sole_black', (0.02, 0.02, 0.02), 'dark', 'coat', rough=0.6),
        sh=0.026,
        heel=0.02,
        shaft=0.10,
    )

    def pose(ph):
        s_ = np.sin(2 * np.pi * ph)
        c_ = np.sin(2 * np.pi * ph + 0.9)
        br = np.sin(4 * np.pi * ph)
        w_ = ss(0.10, 0.30, ph) * ss(0.85, 0.60, ph)
        lk = ss(0.30, 0.42, ph) * ss(0.80, 0.66, ph)
        return stand_pose(
            p,
            0.026,
            hip=(0.008 * c_, -0.038 + 0.055 * w_),
            wt='R',
            fl=(0.075, 0.125, 24),
            fr=(-0.01, -0.075, -8),
            rl={
                'hips': RX(-4.5 + 6.5 * w_) @ RZ(3 + 2.0 * c_),
                'spine1': RX(3.2 - 3.6 * w_) @ RY(-1 - 0.3 * br),
                'spine2': RX(2.2 - 3.2 * w_) @ RY(-0.5 * br),
                'chest': RX(1.0) @ RZ(4 - 0.5 * c_) @ RY(-0.6 * br),
                'clavL': RX(-3 + 0.9 * br),
                'clavR': RX(7 - 0.9 * br),
                'neck1': RZ(6 - 9 * lk) @ RY(2),
                'neck2': RZ(7 + 2.0 * c_ - 12 * lk) @ RY(0.6 * br),
                'head': RZ(9 + 3.0 * c_ - 18 * lk) @ RX(-3 + 3 * lk) @ RY(0.8 * br + 2 * lk),
            },
            fingers=p.fingers('L', (46, 50, 54, 58), 30),
            armL=dict(
                wrist=A(0.150 + 0.004 * c_, 0.150 + 0.006 * s_, 1.150 + 0.004 * br),
                pole=(-0.45, 0.45, -1.0),
                hand=(0.05, -0.12, 1.0),
                thumb=(-0.15, 1.0, 0.15),
            ),
            armR=dict(
                u=A(-0.04 + 0.012 * s_, -0.24 - 0.004 * br, -1),
                f=A(0.17, -0.12, -1),
                hand=(0.08, -0.02, -1),
                thumb=(1, 0.45, 0),
            ),
        )

    p.save([pose(i / 16) for i in range(17)])


# ---------------------------------------------------------------- seated drivers (see docs/ARCHITECTURE.md)
def drive_pose(p, recline=15.0, sole=0.026, look=(0, 0), grip=(20, 28)):
    """hips at the origin, hands on a rim of radius .182 centred (.43,0,.27) whose top leans 24 degrees forward"""
    J = p.rig.J
    q = dict(
        root=-J['hips'],
        rl={
            'hips': RY(-recline * 0.75),
            'spine1': RY(-recline * 0.35),
            'spine2': RY(recline * 0.05),
            'chest': RY(recline * 0.05),
            'neck1': RY(recline * 0.25 + 2),
            'neck2': RY(recline * 0.35),
            'head': RY(recline * 0.40 + 2) @ RZ(look[0]) @ RY(look[1]),
            'clavL': RX(-4) @ RZ(-7),
            'clavR': RX(4) @ RZ(7),
            **p.fingers('L', (42, 46, 50, 52), 24),
            **p.fingers('R', (40, 45, 49, 52), 22),
        },
    )
    R_, P = p.rig.fk(q['rl'], q['root'])
    q['root'] = q['root'] - (P['thighL'] + P['thighR']) / 2
    R_, P = p.rig.fk(q['rl'], q['root'])
    l = np.linalg.norm(J['shinL'] - J['thighL']) + np.linalg.norm(J['footL'] - J['shinL'])
    t = np.radians(24)
    up = A(np.sin(t), 0, np.cos(t))
    fw = A(np.cos(t), 0, -np.sin(t))
    for S, y, yp, ext, ft in (('L', 1, 0.135, 0.945, -14), ('R', -1, -0.045, 0.965, -24)):
        h = P['thigh' + S]
        z = -0.235
        d = ext * l
        an = A(h[0] + np.sqrt(d * d - (z - h[2]) ** 2 - (yp - h[1]) ** 2), yp, z)
        to = J['toe' + S] - J['foot' + S]
        yr = np.degrees(np.arctan2(to[1], to[0]))
        q['leg' + S] = dict(ankle=an, foot=RY(ft) @ RZ(y * 6 - yr), toe=0, pole=nrm(A(0.25, y * 0.10, 1.0)))
        a = np.radians(grip[y < 0])
        o = A(0, y * np.cos(a), 0) + up * np.sin(a)
        tg = A(0, -y * np.sin(a), 0) + up * np.cos(a)
        c = A(0.43, 0, 0.27) + 0.182 * o
        hd = nrm(fw * 0.93 + o * 0.10 - up * 0.12)
        q['arm' + S] = dict(
            wrist=c + o * 0.021 - hd * np.linalg.norm(J['finger3_1' + S] - J['hand' + S]) * 0.86,
            pole=A(-0.25, y * 0.55, -1.0),
            hand=hd,
            thumb=tg,
        )
    return q


def driver_a():  # man in a navy jumper over a shirt collar
    p = Person('driver_a')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(
        p,
        'fair',
        (0.055, 0.032, 0.018),
        lips=0.35,
        redness=1.1,
        beard=0.7,
        iris=(0.05, 0.075, 0.09),
        smile=0.3,
        squint=0.3,
        seed=71,
    )
    hands(p, 'fair')
    hair_short(h, 21, n=800, top=0.036, side=0.013, vol=0.011, sweep=0.5)
    trousers(
        p,
        b,
        fabric(p, 'chino', (0.060, 0.062, 0.070), 'twill'),
        radii=(0.084, 0.064, 0.056),
        fold=0.0055,
        seed=61,
        zcut=J['hips'][2] + 0.05,
        hg=0.016,
    )
    jm = fabric(p, 'jumper', (0.022, 0.030, 0.058), 'knit', sheen=0.6)
    c = top(
        p,
        b,
        jm,
        ease=0.014,
        drape=0.28,
        sleeve=(0.055, 0.050, 0.042),
        hem=-0.01,
        cuff=-0.004,
        fold=0.0062,
        seed=63,
        waistband=0.05,
        hold=0.05,
        neck=-0.004,
        smooth=1.7,
        hg=0.0145,
    )
    cuffs(p, c, jm, 0.041, -0.024, 0.012)
    sh = fabric(p, 'collar', (0.50, 0.54, 0.60), 'plain')
    collar(c, sh, h1=0.032, ov=0.010, tip=0.034, gap=16, neck=0.007, roll=0.004, lift=0.005)
    shoes(
        p,
        'leather',
        mat('leather_brown', (0.075, 0.034, 0.016), 'fabric', 'coat', rough=0.3),
        mat('sole_dark', (0.025, 0.018, 0.014), 'dark', 'coat', rough=0.55),
        sh=0.022,
        heel=0.012,
    )
    p.save([drive_pose(p, look=(4, 1))])


def driver_b():  # woman, shoulder-length chestnut hair, sand jacket over a white top
    p = Person('driver_b')
    p.neutral()
    b = Body(p)
    J = p.rig.J
    h = Head(
        p,
        'olive',
        (0.050, 0.026, 0.014),
        lips=0.9,
        iris=(0.045, 0.028, 0.014),
        browd=0.8,
        smile=0.8,
        squint=0.3,
        seed=83,
    )
    hands(p, 'olive', nails=(0.30, 0.03, 0.04))
    trousers(
        p,
        b,
        fabric(p, 'denim', (0.022, 0.033, 0.060), 'denim', stitch=(0.26, 0.15, 0.06), wear=0.35),
        radii=(0.080, 0.060, 0.053),
        fold=0.0050,
        seed=65,
        zcut=J['hips'][2] + 0.02,
        hg=0.016,
    )
    jk = fabric(p, 'jacket', (0.30, 0.235, 0.16), 'twill')
    op = lambda z: 0.036 + 0.020 * ss(1.12, 1.38, z)
    c = top(
        p,
        b,
        jk,
        ease=0.016,
        drape=0.24,
        sleeve=(0.051, 0.047, 0.040),
        hem=-0.03,
        cuff=-0.008,
        fold=0.0060,
        seed=67,
        opening=op,
        hg=0.0145,
    )
    collar(c, jk, h1=0.032, ov=0.024, tip=0.030, gap=28, neck=0.012)
    te = fabric(p, 'tee', (0.55, 0.54, 0.52), 'jersey')
    u = underlayer(p, b, te, J['hips'][2] + 0.02, w=0.078, ease=0.005)
    band(u, te, h=0.012, thick=0.004, neck=0.002, r=0.072)
    hair_long(h, 14, zend=-0.145, side=-1, part=0.016, vol=0.018, wave=0.05, coll=c.F, inward=0.18)
    shoes(
        p,
        'flat',
        mat('boot_black', (0.02, 0.018, 0.017), 'fabric', 'coat', rough=0.35),
        mat('sole_black', (0.02, 0.02, 0.02), 'dark', 'coat', rough=0.6),
        sh=0.022,
        heel=0.01,
    )
    p.save([drive_pose(p, look=(-3, 0), grip=(26, 16))])


ALL = dict(
    driver_a=driver_a,
    driver_b=driver_b,
    ped_a=ped_a,
    ped_b=ped_b,
    ped_c=ped_c,
    ped_d=ped_d,
    ped_e=ped_e,
    ped_f=ped_f,
    cyc_a=cyc_a,
    cyc_b=cyc_b,
    stand_a=stand_a,
    stand_b=stand_b,
)


def build(n):
    t = time.time()
    ALL[n]()
    print(n, '%.1fs' % (time.time() - t), flush=True)
    return dict(MATS)


def main(a):
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    L = a or list(ALL)
    w = min(len(L), int(os.environ.get('PEOPLE_JOBS', max(1, min(6, (os.cpu_count() or 2) - 1)))))
    if w < 2:
        for n in L:
            build(n)
    else:
        from multiprocessing import get_context

        with get_context('spawn').Pool(w, maxtasksperchild=1) as q:
            for m in q.imap_unordered(build, L, chunksize=1):
                MATS.update(m)
    print('people %.0fs' % (time.time() - t))
    write_mats(not a)


if __name__ == '__main__':
    main(sys.argv[1:])
