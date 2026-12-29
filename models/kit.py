"""Fast building blocks for the street: bevelled boxes and instanced small props, all vectorised."""

import numpy as np
from meshlib import *

LODB = [1]  # 0 = plain boxes (far away), 1 = bevelled


def _tmpl():
    """box as 24 vertices (3 per corner, one for each face) + 6 faces, 12 edge strips and 8 corner triangles.
    Each vertex keeps its face normal, so the narrow strips shade like a small rounded edge."""
    S = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    vs = []
    ax = []
    for s in S:
        for a in range(3):
            vs.append(s)
            ax.append(a)
    vs = np.array(vs)
    ax = np.array(ax)
    nr = np.zeros((24, 3))
    nr[np.arange(24), ax] = vs[np.arange(24), ax]
    inset = np.ones((24, 3))
    inset[np.arange(24), ax] = 0  # which coordinates move inwards by the bevel
    P = vs - inset * vs * 0.2
    idx = {(tuple(s), a): i * 3 + a for i, s in enumerate(S.astype(int)) for a in range(3)}

    def orient(f):
        out = []
        for t in f:
            a, b, c = P[list(t)]
            n = np.cross(b - a, c - a)
            out.append(t if n @ (a + b + c) > 0 else (t[0], t[2], t[1]))
        return out

    F = []
    for a in range(3):
        o = [k for k in range(3) if k != a]
        for s in (-1, 1):
            q = []
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c = [0, 0, 0]
                c[a] = s
                c[o[0]] = u
                c[o[1]] = v
                q.append(idx[tuple(c), a])
            F += orient([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
    E = []
    for a in range(3):  # edges running along axis a
        u, v = [k for k in range(3) if k != a]
        for su in (-1, 1):
            for sv in (-1, 1):
                c = [0, 0, 0]
                c[u] = su
                c[v] = sv
                lo = c.copy()
                lo[a] = -1
                hi = c.copy()
                hi[a] = 1
                lo = tuple(lo)
                hi = tuple(hi)
                q = (idx[lo, u], idx[hi, u], idx[hi, v], idx[lo, v])
                E += orient([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
    for s in S.astype(int):
        s = tuple(s)
        E += orient([(idx[s, 0], idx[s, 1], idx[s, 2])])
    return vs, ax, nr, inset, np.array(F), np.array(E)


_VS, _AX, _NR, _IN, _F6, _FE = _tmpl()
_FB = np.concatenate([_F6, _FE])


class K(Mesh):
    """Mesh that also collects boxes and writes them in one go."""

    def __init__(s):
        super().__init__()
        s.B = []
        s.ch = []

    def bx(s, lo, hi, mat, b=0.006, R=None, t=(0, 0, 0)):
        if not LODB[0]:
            b = 0
        s.B.append((*lo, *hi, b, mat, R, t))

    def flush(s):
        if s.B:
            L = s.B
            s.B = []
            a = np.array([q[:7] for q in L], float)
            R = None
            if any(q[8] is not None for q in L):
                R = np.array([np.eye(3) if q[8] is None else q[8] for q in L])
            boxes(
                s,
                (a[:, :3] + a[:, 3:6]) / 2,
                (a[:, 3:6] - a[:, :3]) / 2,
                [q[7] for q in L],
                b=a[:, 6],
                R=R,
                t=np.array([q[9] for q in L], float),
            )
        return s

    def merge(s, o, R=None, t=(0, 0, 0), scale=1):
        if isinstance(o, K):
            o.flush()
        return super().merge(o, R, t, scale)

    def save(s, fn):
        s.flush()
        super().save(fn)


def matids(m, mats, k):
    if isinstance(mats, str):
        return np.full(k, m.mid(mats))
    return np.array([m.mid(x) for x in mats])


def boxes(m, c, h, mats, b=0.0, R=None, t=None, rnd=None):
    """k boxes: centres c, half sizes h, one material name each. R rotates about the local origin before t is added.
    rnd: give each box its own random constant uv (tex=leaf then varies its brightness and hue)."""
    c = np.asarray(c, float).reshape(-1, 3)
    k = len(c)
    h = np.broadcast_to(np.abs(np.asarray(h, float)), (k, 3))
    b = np.broadcast_to(np.asarray(b, float), (k,))
    mi = matids(m, mats, k)
    b = np.minimum(b, h.min(1) * 0.45)
    for bev in (False, True):
        w = np.nonzero((b > 0) == bev)[0]
        if not len(w):
            continue
        C, H, B = c[w], h[w], b[w]
        v = _VS[None] * H[:, None] - _IN[None] * _VS[None] * B[:, None, None]
        p = (
            v + C[:, None]
        )  # texture coordinates: unrolled so front, top and back join up; grain runs along the long side
        lo = C - H
        hi = C + H
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        U = np.zeros(x.shape)
        W = np.zeros(x.shape)
        for i in range(24):
            a = _AX[i]
            s = _VS[i, a]
            if a == 1:
                U[:, i] = x[:, i]
                W[:, i] = z[:, i] if s < 0 else hi[:, 2] + (hi[:, 1] - lo[:, 1]) + hi[:, 2] - z[:, i]
            elif a == 2:
                U[:, i] = x[:, i]
                W[:, i] = hi[:, 2] + y[:, i] - lo[:, 1] if s > 0 else lo[:, 2] - y[:, i] + lo[:, 1]
            else:
                U[:, i] = hi[:, 0] + y[:, i] - lo[:, 1] if s > 0 else lo[:, 0] - y[:, i] + lo[:, 1]
                W[:, i] = z[:, i]
        up = H[:, 2] > 1.3 * H[:, 0]
        U[up], W[up] = W[up].copy(), U[up].copy()
        n = np.broadcast_to(_NR, (len(w), 24, 3))
        if R is not None:
            r = np.asarray(R)[w]
            p = np.einsum('kij,kvj->kvi', r, p)
            n = np.einsum('kij,kvj->kvi', r, n)
        if t is not None:
            p = p + np.asarray(t)[w][:, None]
        f = _FB if bev else _F6
        F = (np.arange(len(w))[:, None, None] * 24 + f).reshape(-1, 3)
        if rnd is not None:
            U = np.repeat(rnd.uniform(0, 1, (len(w), 1)), 24, 1)
            W = np.repeat(rnd.uniform(0, 1, (len(w), 1)), 24, 1)
        m.V.append(p.reshape(-1, 3))
        m.N.append(n.reshape(-1, 3).copy())
        m.U.append(np.stack([U, W], -1).reshape(-1, 2))
        m.F.append(F + m.nv)
        m.nv += len(w) * 24
        m.M.append(np.repeat(mi[w], len(f)))


def inst(m, proto, pos, scale, mats, R=None, uv=None):
    """copies of proto=(v,n,f[,uv]) with per-copy position, scale, material and (optionally) rotation and constant uv"""
    pos = np.asarray(pos, float).reshape(-1, 3)
    k = len(pos)
    if not k:
        return
    v, n, f = proto[:3]
    s = np.broadcast_to(
        (
            np.asarray(scale, float).reshape(-1, 1)
            if np.ndim(scale) == 1 and np.size(scale) == k and k != 3
            else np.asarray(scale, float)
        ),
        (k, 3),
    )
    p = v[None] * s[:, None]
    q = n[None] / s[:, None]
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
    if R is not None:
        R = np.broadcast_to(R, (k, 3, 3))
        p = np.einsum('kij,kvj->kvi', R, p)
        q = np.einsum('kij,kvj->kvi', R, q)
    p = p + pos[:, None]
    nv = len(v)
    if uv is None:
        uv = np.broadcast_to(proto[3], (k, nv, 2)) if len(proto) > 3 else np.zeros((k, nv, 2))
    else:
        uv = np.repeat(np.asarray(uv, float)[:, None], nv, 1)
    m.V.append(p.reshape(-1, 3))
    m.N.append(q.reshape(-1, 3))
    m.U.append(np.array(uv).reshape(-1, 2))
    m.F.append((np.arange(k)[:, None, None] * nv + f).reshape(-1, 3) + m.nv)
    m.nv += k * nv
    m.M.append(np.repeat(matids(m, mats, k), len(f)))


def rz(a):
    a = np.atleast_1d(a)
    c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], -2)


def rx(a):
    a = np.atleast_1d(a)
    c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1
    return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)


def ry(a):
    a = np.atleast_1d(a)
    c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1
    return np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)


def rrand(rng, k, tilt=0.5):
    return rz(rng.uniform(0, 2 * np.pi, k)) @ rx(rng.normal(size=k) * tilt) @ ry(rng.normal(size=k) * tilt)


def proto(build):
    """prototype arrays from a function that draws into a mesh"""
    m = K()
    build(m)
    m.flush()
    return np.concatenate(m.V), np.concatenate(m.N), np.concatenate(m.F), np.concatenate(m.U)


def ball(nu=8, nv=5):
    t = np.linspace(-np.pi / 2, np.pi / 2, nv + 1)
    a = np.arange(nu) * 2 * np.pi / nu
    P = np.stack(
        [
            np.cos(t)[:, None] * np.cos(a),
            np.cos(t)[:, None] * np.sin(a),
            np.repeat(np.sin(t)[:, None], nu, 1),
        ],
        -1,
    )

    def b(m):
        grid(m, P, 'x', closed_v=True, flip=True)

    v, n, f, u = proto(b)
    A = v[f]
    ok = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1) > 1e-6
    return v, v.copy(), f[ok], u


def turn(prof, n=10):
    """low-poly lathe prototype"""
    pr = np.asarray(prof, float)
    a = np.arange(n) * 2 * np.pi / n

    def b(m):
        d = np.diff(pr, axis=0)
        an = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        cuts = (
            [0]
            + [i + 1 for i in range(len(an) - 1) if abs((an[i + 1] - an[i] + 180) % 360 - 180) > 40]
            + [len(pr) - 1]
        )
        for i, j in zip(cuts, cuts[1:]):
            q = pr[i : j + 1]
            grid(
                m,
                np.stack([q[:, :1] * np.cos(a), q[:, :1] * np.sin(a), np.repeat(q[:, 1:], n, 1)], -1),
                'x',
                closed_v=True,
                flip=True,
            )

    return proto(b)


BALL = ball()
BALLS = ball(6, 4)


def _leaf():
    v = np.array(
        [
            (-1, 0, 0),
            (-0.2, 0.42, 0.1),
            (0.55, 0.3, 0.04),
            (1.05, 0, -0.16),
            (0.55, -0.3, 0.04),
            (-0.2, -0.42, 0.1),
            (0.2, 0, -0.02),
        ]
    )
    f = np.array([(0, 6, 1), (1, 6, 2), (2, 6, 3), (3, 6, 4), (4, 6, 5), (5, 6, 0)])[:, ::-1]
    return v, vnormals(v, f), f


LEAF = _leaf()


def leafs(m, p, size, mats, rng, tilt=0.7):
    k = len(p)
    mats = [mats] if isinstance(mats, str) else mats
    inst(
        m,
        LEAF,
        p,
        (size * rng.uniform(0.6, 1.35, k))[:, None] * [1, 1, 1],
        [mats[i] for i in rng.integers(len(mats), size=k)],
        rrand(rng, k, tilt),
        rng.uniform(0, 1, (k, 2)),
    )


def warp(m, rng, amp=0.006):
    """slow uneven settlement of a whole building: a few millimetres over metres, continuous so nothing comes apart"""
    m.flush()
    k = [(rng.uniform(0.5, 1.7, 3), rng.uniform(0, 6.3, 3), rng.uniform(0.5, 1, 3)) for _ in range(4)]

    def g(v):
        x, z = v[..., 0], v[..., 2]
        o = np.zeros(v.shape)
        for a, b, c in k:
            o[..., 0] += 0.35 * c[0] * np.sin(z * a[0] + b[0])
            o[..., 1] += c[1] * np.sin(x * a[1] + z * a[0] * 0.6 + b[1])
            o[..., 2] += 0.7 * c[2] * np.sin(x * a[2] + b[2]) * np.clip(z / 3, 0, 1)
        return v + o * amp * 0.6

    m.V = [g(v) for v in m.V]
    return m
