"""Mesh helper. Mesh coordinates in metres, z up. Movers: +x forward, y left, z=0 ground, origin at body centre.
File format is read by render.cpp. Each face has a material name (defined in materials.txt)."""

import numpy as np, struct


class Mesh:
    def __init__(s):
        s.V = []
        s.N = []
        s.U = []
        s.F = []
        s.M = []
        s.names = []
        s.nv = 0

    def mid(s, name):
        if name not in s.names:
            s.names.append(name)
        return s.names.index(name)

    def add(s, v, f, mat, uv=None, n=None, smooth=False):
        """v (nv,3) or (nT,nv,3); f (nf,3) CCW outward; mat name or list of names per face."""
        v = np.asarray(v, float)
        f = np.asarray(f, int).reshape(-1, 3)
        nv = v.shape[-2]
        if n is None:
            if smooth:
                n = vnormals(v, f)
            else:  # split to flat faces
                v = v[..., f.ravel(), :]
                uv = None if uv is None else np.asarray(uv, float)[f.ravel()]
                f = np.arange(len(f) * 3).reshape(-1, 3)
                nv = len(f) * 3
                n = vnormals(v, f)
        if uv is None:
            uv = np.zeros((nv, 2))
        s.V.append(v)
        s.N.append(np.asarray(n, float))
        s.U.append(np.asarray(uv, float))
        s.F.append(f + s.nv)
        s.nv += nv
        s.M.append(np.full(len(f), s.mid(mat)) if isinstance(mat, str) else np.array([s.mid(m) for m in mat]))
        return s

    def merge(s, o, R=None, t=(0, 0, 0), scale=1):
        for v, n, u, f, m in zip(o.V, o.N, o.U, o.F, o.M):
            pass
        off = s.nv
        R = np.eye(3) if R is None else np.asarray(R)
        for v, n, u in zip(o.V, o.N, o.U):
            s.V.append(v @ R.T * scale + np.asarray(t))
            s.N.append(n @ R.T)
            s.U.append(u)
            s.nv += len(u)
        lut = np.array([s.mid(n) for n in o.names]) if o.names else np.zeros(0, int)
        for f, m in zip(o.F, o.M):
            s.F.append(f + off)
            s.M.append(lut[m])
        return s

    def save(s, fn):
        T = max([v.shape[0] if v.ndim == 3 else 1 for v in s.V])

        def st(L):
            return np.concatenate(
                [np.broadcast_to(v if v.ndim == 3 else v[None], (T,) + v.shape[-2:]) for v in L], 1
            ).astype('<f4')

        V = st(s.V)
        N = st(s.N)
        U = np.concatenate(s.U).astype('<f4')
        F = np.concatenate(s.F).astype('<i4')
        M = np.concatenate(s.M).astype('<i4')
        assert np.isfinite(V).all() and np.isfinite(N).all() and F.max() < V.shape[1]
        with open(fn, 'wb') as o:
            o.write(b'MSH1' + struct.pack('<4i', T, V.shape[1], len(F), len(s.names)))
            for n in s.names:
                o.write(n.encode().ljust(64, b'\0'))
            for a in (V, N, U, F, M):
                o.write(a.tobytes())
        print(fn, 'T', T, 'verts', V.shape[1], 'tris', len(F))


def vnormals(v, f):
    a, b, c = v[..., f[:, 0], :], v[..., f[:, 1], :], v[..., f[:, 2], :]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    if v.ndim == 2:
        for k in range(3):
            np.add.at(n, f[:, k], fn)
    else:
        for t in range(v.shape[0]):
            for k in range(3):
                np.add.at(n[t], f[:, k], fn[t])
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def rotz(d):
    a = np.radians(d)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotx(d):
    a = np.radians(d)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(d):
    a = np.radians(d)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def quad(m, a, b, c, d, mat, uv=None):
    """a,b,c,d CCW seen from outside. uv default metres along ab and ad."""
    a, b, c, d = map(lambda q: np.asarray(q, float), (a, b, c, d))
    if uv is None:
        w = np.linalg.norm(b - a)
        h = np.linalg.norm(d - a)
        uv = [(0, 0), (w, 0), (w, h), (0, h)]
    m.add(np.array([a, b, c, d]), [[0, 1, 2], [0, 2, 3]], mat, uv=uv)


def box(m, lo, hi, mat, R=None, t=(0, 0, 0)):
    """axis aligned box; uv in metres (horizontal, vertical); optional rotate/translate after."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    R = np.eye(3) if R is None else R
    T = np.asarray(t, float)
    P = lambda *p: np.asarray(p, float) @ R.T + T
    for q, uv in (
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]),
        (
            ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)),
            [(-x1, z0), (-x0, z0), (-x0, z1), (-x1, z1)],
        ),
        (
            ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)),
            [(-y1, z0), (-y0, z0), (-y0, z1), (-y1, z1)],
        ),
        (((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), [(y0, z0), (y1, z0), (y1, z1), (y0, z1)]),
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]),
        (((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)), [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]),
    ):
        quad(m, *[P(*k) for k in q], mat, uv=uv)


def grid(m, P, mat, uv=None, closed_u=False, closed_v=False, smooth=True, flip=False):
    """P (nu,nv,3) surface patch or (T,nu,nv,3). faces oriented so normal = dP/du x dP/dv (flip reverses)."""
    P = np.asarray(P, float)
    nu, nv = P.shape[-3:-1]
    I = np.arange(nu * nv).reshape(nu, nv)
    i = np.arange(nu if closed_u else nu - 1)
    j = np.arange(nv if closed_v else nv - 1)
    i, j = np.meshgrid(i, j, indexing='ij')
    a = I[i, j]
    b = I[(i + 1) % nu, j]
    c = I[(i + 1) % nu, (j + 1) % nv]
    d = I[i, (j + 1) % nv]
    f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    if flip:
        f = f[:, ::-1]
    if uv is None:
        uv = np.stack(np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij'), -1)
    m.add(P.reshape(P.shape[:-3] + (nu * nv, 3)), f, mat, uv=np.asarray(uv).reshape(-1, 2), smooth=smooth)


def tube(m, path, r, mat, n=10, cap=True):
    """swept circle along path (k,3), r scalar or (k,)"""
    p = np.asarray(path, float)
    k = len(p)
    r = np.broadcast_to(r, (k,))
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    ref = np.array([0, 0, 1.0]) if abs(t[0][2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(ref, t[0])
    u /= np.linalg.norm(u)
    P = []
    for i in range(k):
        u = u - t[i] * (u @ t[i])
        u /= np.linalg.norm(u)
        w = np.cross(t[i], u)
        a = np.arange(n) * 2 * np.pi / n
        P.append(p[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    P = np.array(P)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    uv = np.stack([np.repeat(np.linspace(0, 1, n)[None], k, 0), np.repeat(L[:, None], n, 1)], -1)
    grid(m, P, mat, uv=uv, closed_v=True, flip=True)
    if cap:
        for e, s in ((0, 1), (k - 1, -1)):
            v = np.vstack([P[e], p[e]])
            f = [[n, (j + 1) % n, j][::s] for j in range(n)]
            m.add(v, f, mat)


def lathe(m, prof, mat, n=32, axis='z', c=(0, 0, 0), uvfn=None, crease=28):
    """revolve profile [(r,h)] about axis through c; the profile is split at corners sharper than crease degrees"""
    pr = np.asarray(prof, float)
    R = pr[:, 0].max()
    n = max(n, 96 if R > 0.15 else 48 if R > 0.04 else 16)
    a = np.arange(n) * 2 * np.pi / n
    d = np.diff(pr, axis=0)
    an = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    cuts = (
        [0]
        + [i + 1 for i in range(len(an) - 1) if abs((an[i + 1] - an[i] + 180) % 360 - 180) > crease]
        + [len(pr) - 1]
    )
    for i, j in zip(cuts, cuts[1:]):
        q = pr[i : j + 1]
        r = q[:, 0:1]
        h = np.repeat(q[:, 1:2], n, 1)
        x = r * np.cos(a)
        y = r * np.sin(a)
        P = np.stack({'z': (x, y, h), 'y': (y, h, x), 'x': (h, x, y)}[axis], -1) + np.asarray(c)
        grid(m, P, mat, closed_v=True, uv=None if uvfn is None else uvfn(P), flip=True)


def dome(r, z0, h, k=9):
    """rounded cap profile from radius r at z0 to the axis at z0+h"""
    t = np.linspace(0, np.pi / 2, k)
    return [(max(r * np.cos(q), 1e-4), z0 + h * np.sin(q)) for q in t]


def sphere(m, c, r, mat, n=24):
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    r = np.broadcast_to(r, 3)
    a = np.arange(2 * n) * np.pi / n
    P = np.stack(
        [
            np.cos(t)[:, None] * np.cos(a) * r[0],
            np.cos(t)[:, None] * np.sin(a) * r[1],
            np.repeat(np.sin(t)[:, None], 2 * n, 1) * r[2],
        ],
        -1,
    ) + np.asarray(c)
    grid(m, P, mat, closed_v=True, flip=True)


def read_pfm(fn):
    with open(fn, 'rb') as f:
        f.readline()
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), '<f4').reshape(h, w, 3)[::-1].copy()


def disc(m, c, R, axis, mat, n=48, wheel=False, flipn=False):
    """flat disc, normal along +axis ('x','y','z'); uv in [-1,1] or metres offset (dx,dz) if wheel"""
    a = np.arange(n) * 2 * np.pi / n
    co, si = np.cos(a) * R, np.sin(a) * R
    z = 0 * a
    P = {'z': np.stack([co, si, z], 1), 'y': np.stack([-co, z, si], 1), 'x': np.stack([z, co, si], 1)}[axis]
    uv = np.stack([co, si], 1) / (1 if wheel else R)
    if wheel:
        uv = np.stack([P[:, 0], P[:, 2]], 1)
    v = np.vstack([P, [0, 0, 0]]) + np.asarray(c)
    uv = np.vstack([uv, [0, 0]])
    f = np.array([[n, j, (j + 1) % n] for j in range(n)])
    if flipn:
        f = f[:, ::-1]
    m.add(v, f, mat, uv=uv)
