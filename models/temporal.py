"""Steady video: averages the noisy light of neighbouring frames, then denoises once. The camera is fixed, so no reprojection is needed.
A pixel borrows from frame j only if (a) no moving body touches it (or its neighbours) in either frame and (b) its lighting there is the same:
no moving body blocks its sun or is mirrored in it in one frame and not the other (the renderer traces this exactly), and the separately
denoised pictures agree on the surrounding brightness and colour.
Moving bodies always keep their own single-frame samples: nothing can ghost.
Input per frame (render aov=1): x.pfm denoised, x.pfm.raw noisy, .alb albedo, .nrm normal, .msk (travelling body seen directly + 2 x samples showing foliage, standard error of luminance, sun blocked by a moving body + 2 x samples in which one is mirrored).
After tone mapping, Steady blends each picture with its neighbours, only as far as they agree within the noise: brief real reflections stay. Foliage takes part in that second step only.
"""

import os, numpy as np
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from meshlib import read_pfm

Y = np.array([0.2126, 0.7152, 0.0722], np.float32)


def write_pfm(fn, x):
    with open(fn + '.part', 'wb') as f:
        f.write(b'PF\n%d %d\n-1.0\n' % (x.shape[1], x.shape[0]))
        f.write(np.ascontiguousarray(x[::-1], '<f4').tobytes())
    os.replace(fn + '.part', fn)


def shift(a, r, fn):
    """combine a with its shifts by up to r pixels along both axes (separable max/min/mean filter)"""
    for ax in (0, 1):
        n = a.shape[ax]
        p = np.pad(a, [(r, r) if k == ax else (0, 0) for k in range(a.ndim)], mode='edge')
        s = [p[(slice(None),) * ax + (slice(k, k + n),)] for k in range(2 * r + 1)]
        o = s[0].copy()
        for b in s[1:]:
            o = fn(o, b)
        a = o
    return a


def box(a, r):
    """mean over (2r+1)x(2r+1) pixels; the sums are built by doubling"""
    a = a.astype(np.float32, copy=False)
    m = 2 * r + 1
    for ax in (0, 1):
        n = a.shape[ax]
        p = np.pad(a, [(r, r) if k == ax else (0, 0) for k in range(a.ndim)], mode='edge')
        cut = lambda x, u, v: x[(slice(None),) * ax + (slice(u, v),)]
        o = None
        at = 0
        l = 1
        while l <= m:
            if m & l:
                q = cut(p, at, at + n)
                o = q.copy() if o is None else np.add(o, q, out=o)
                at += l
            l *= 2
            if l <= m:
                p = cut(p, 0, p.shape[ax] - l // 2) + cut(p, l // 2, None)
        a = o
    a /= m * m
    return a


_pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1))


def strips(fn, h, pad, n=60):
    """run fn(rows) on overlapping strips of the picture in parallel; fn returns arrays covering those rows, which are trimmed and joined"""

    def one(y):
        a, b = max(0, y - pad), min(h, y + n + pad)
        return [None if x is None else x[y - a : min(h, y + n) - a] for x in fn(slice(a, b))]

    return [None if x[0] is None else np.concatenate(x, 0) for x in zip(*_pool.map(one, range(0, h, n)))]


class Frame:
    def __init__(s, p):
        s.raw, s.alb, s.nrm, D, K = _pool.map(
            lambda e: read_pfm(p + '.pfm' + e).astype(np.float32), ('.raw', '.alb', '.nrm', '', '.msk')
        )
        s.limited = False
        names = (
            'lit',
            'dark',
            'dir',
            'sway',
            'mov',
            'mid',
            'smid',
            'wide',
            'swide',
            'up',
            'rel',
            'y',
            'level',
        )
        for n, x in zip(names, strips(lambda q: s._maps(D[q], K[q], s.nrm[q], s.raw[q]), len(D), 14)):
            setattr(s, n, x)

    @staticmethod
    def _maps(d, k, nrm, raw):
        s = SimpleNamespace()
        s.y = np.maximum(raw @ Y, 0)
        s.level = np.exp(
            box(np.log(s.y + 1e-3)[..., None], 5)[..., 0]
        )  # typical brightness nearby, which no single stray sample can move
        sway = np.floor(k[..., 0] / 2)
        mir = np.floor(k[..., 2] / 2)
        sh = k[..., 2] - 2 * mir
        s.lit = shift(sh, 2, np.maximum) == 0
        s.dark = shift(sh, 2, np.minimum) == 1  # sun certainly free of / certainly blocked by moving bodies
        s.dir = (
            shift(k[..., 0] - 2 * sway, 2, np.maximum) > 0
        )  # a travelling body is seen directly (or through glass)
        s.sway = shift(sway, 2, np.maximum) > 0
        s.mov = s.dir | s.sway | (shift(mir, 2, np.maximum) > 0) | ~(s.lit | s.dark)
        y = np.maximum(d @ Y, 0)
        o = (~s.mov)[..., None].astype(np.float32)
        d = np.concatenate([y[..., None], np.maximum(d, 0)], -1) * o
        v = (k[..., 1:2] * o) ** 2  # brightness of the surrounding street, moving bodies left out
        n = np.maximum(box(o, 3), 1e-3)
        m = box(d, 3) / n + 0.01
        s.mid = np.log(m)
        s.smid = (np.sqrt(box(v, 3) / 49) / n / m[..., :1])[
            ..., 0
        ]  # log brightness and colour, and its relative noise
        b = lambda x: box(box(x, 5), 5)
        n = np.maximum(b(o), 1e-3)
        m = b(d) / n + 0.01
        s.wide = np.log(m)
        s.swide = (np.sqrt(b(v) / 220) / n / m[..., :1])[
            ..., 0
        ]  # 220: effective number of pixels under the double box
        s.up = box(nrm[..., 2:], 2)[..., 0] > 0.6  # faces up: road, pavement, car tops
        s.rel = np.sqrt(box(k[..., 1:2] ** 2, 2)[..., 0] / 25) / (
            box(y[..., None], 2)[..., 0] + 0.01
        )  # relative noise of a 5x5 patch, moving bodies included
        return s.lit, s.dark, s.dir, s.sway, s.mov, s.mid, s.smid, s.wide, s.swide, s.up, s.rel, s.y, s.level


def limit(fr, i, K=20.0, Kt=400.0, r=12):
    """A stray sample (light that reaches the pixel by a rare path) outshines its surroundings for one frame. Its light is real on average but not its place, so what exceeds K times the surroundings is spread over the ground nearby (three box means of radius r, relative to albedo); only what exceeds Kt times is dropped.
    Pixels that were as bright in the frames before (steady highlights) stay. Only on ground-like surfaces (facing up, no foliage), where the glow of a passing car keeps frames from being averaged.
    """
    f = fr[i]
    if f.limited:
        return
    o = [fr[j].y for j in (i - 1, i - 2) if j in fr] or [fr[j].y for j in (i + 1, i + 2) if j in fr]
    if not o:
        return
    f.limited = True

    def one(q):
        p = np.max([box(y[q][..., None], 1)[..., 0] for y in o], 0)
        m = f.up[q] & ~f.dir[q] & ~f.sway[q]
        y = np.maximum(f.y[q], 1e-6)
        L = np.maximum(K * f.level[q], 3 * p)
        a = np.where(m, np.minimum(1, L / y), 1)
        b = np.where(m, np.minimum(1, np.maximum(Kt * f.level[q], L) / y), 1)
        raw = f.raw[q]
        M = m[..., None].astype(np.float32)
        A = np.maximum(f.alb[q], 0.02)
        e = raw * (b - a)[..., None].astype(np.float32) / A
        if e.any():
            n = M
            for _ in range(3):
                n = box(n, r)
            e = e / np.maximum(n, 0.05)
            for _ in range(3):
                e = box(e, r)
            e = e * M * A
        return [raw * a[..., None].astype(np.float32) + e]

    (f.raw,) = strips(one, len(f.y), 3 * r * 2 + 1, 120)


def merge(fr, i, tm=0.16, tw=0.05, k=2.5, cm=0.3, cw=0.12, kj=2.5, K=20.0, Kt=400.0, r=12):
    """fr: dict index->Frame. Returns (colour, albedo, normal, effective number of frames) for frame i. A change of light counts only beyond k standard errors, or noise itself would switch the sharing on and off; cm, cw: larger changes always count, however noisy (the glow a fast car throws on the road). Upright surfaces (shop glass) get kj times their own frame-to-frame jitter instead where that is more: there whole panes flicker together."""
    for j in sorted(fr):
        limit(fr, j, K, Kt, r)

    def one(q):
        f = fr[i]
        J = [fr[j] for j in sorted(fr) if abs(j - i) <= 4]
        v = ~f.up[q]
        mc, wc = (np.full(v.shape, c, np.float32) for c in (cm, cw))
        if v.any():
            for c, n in ((mc, 'mid'), (wc, 'wide')):
                c[v] = np.maximum(c[v], kj * jitter([getattr(h, n)[q][v] for h in J]))
        C, A, Q = f.raw[q].copy(), f.alb[q].copy(), f.nrm[q].copy()
        W = np.ones(v.shape + (1,), np.float32)
        for side in (-1, 1):
            keep = np.ones(W.shape, np.float32)
            j = i + side
            while j in fr:
                h = fr[j]
                d = np.maximum(
                    np.abs(f.mid[q] - h.mid[q]).max(-1) / np.clip(k * np.hypot(f.smid[q], h.smid[q]), tm, mc),
                    np.abs(f.wide[q] - h.wide[q]).max(-1)
                    / np.clip(k * np.hypot(f.swide[q], h.swide[q]), tw, wc),
                )  # slower changes of indirect light
                w = box(np.clip(2 - d, 0, 1), 1)
                w[f.mov[q] | h.mov[q] | (f.lit[q] != h.lit[q])] = 0
                keep = np.minimum(keep, w[..., None])
                j += side  # once refused, frames further away stay refused
                if not keep.any():
                    break
                C += keep * h.raw[q]
                A += keep * h.alb[q]
                Q += keep * h.nrm[q]
                W += keep
        return C / W, A / W, Q / W, W[..., 0]

    return strips(one, len(fr[i].y), 1)


def jitter(m):
    """Noise of a sequence of maps, from second differences (steady movement gives none): the median over the frames, for one frame."""
    if len(m) < 3:
        return 0.0
    return (
        np.median(np.stack([np.abs(2 * b - a - c).max(-1) for a, b, c in zip(m, m[1:], m[2:])]), 0)
        / 2.449
        / 0.6745
    )


class Steady:
    """Second step, on tone-mapped pictures (float, 0..255). push(i,picture,Frame) in order; it returns the finished [(index,picture)], S+1 frames late; flush() returns the rest.
    A neighbour's weight falls from 1 to 0 as its 3x3 patch differs by k to 2k times the noise. The noise is the median over 2S+1 frames of the second difference (a reflection lasting a
    frame or two does not raise it) together with the renderer's own standard error (a stray bright sample does).
    The weight also falls to 0 where the surrounding 13x13 patch, moving bodies left out, changes by wd to 2 wd display levels: that is light on the move, not noise (upright surfaces: kw times the patch's own jitter if more).
    """

    S = 4

    def __init__(
        s, r=2, k=1.0, kf=1.5, floor=0.6, wd=6.0, kw=2.0
    ):  # kf: k for foliage, whose own movement is slow
        s.kf = kf
        s.wd = wd
        s.kw = kw
        s.P, s.B, s.D, s.E, s.J, s.F, s.U, s.Z = {}, {}, {}, {}, {}, {}, {}, {}
        s.r, s.k, s.floor = r, k, floor
        s.last = None
        s.next = None

    def push(s, i, p, f):
        p = p.astype(np.float32)
        b = box((p @ Y)[..., None], 1)[..., 0]
        s.P[i], s.B[i], s.D[i], s.E[i] = p, b, f.dir, f.rel * np.maximum(b, 4) * 0.6
        s.F[i] = f.sway
        s.U[i] = f.up
        s.Z[i] = strips(lambda q: [box(p[q], 6)], len(p), 6)[0]
        s.last = i  # .6: slope of the tone curve, relative light to relative display level
        if s.next is None:
            s.next = i
        if i - 1 in s.B and i - 2 in s.B:
            s.J[i - 1] = np.abs(2 * s.B[i - 1] - s.B[i - 2] - b) / 2.449
        return s._out(i - s.S - 1)  # the noise of frame i+S needs frame i+S+1

    def flush(s):
        return s._out(s.last) if s.last is not None else []

    def _out(s, upto):
        o = []
        while s.next <= upto:
            i = s.next
            o.append((i, s._one(i)))
            s.next += 1
            for d in (s.P, s.B, s.D, s.E, s.J, s.F, s.U, s.Z):
                for j in [j for j in d if j < s.next - s.S]:
                    del d[j]
        return o

    def _one(s, i):
        J = [s.J[j] for j in s.J if abs(j - i) <= s.S]
        Z = [s.Z[j] for j in sorted(s.Z) if abs(j - i) <= s.S]
        if not J:
            return s.P[i]

        def one(q):
            P, D, E = {}, {}, {}
            for j in range(i - s.r, i + s.r + 1):
                if j in s.P:
                    P[j], D[j], E[j] = s.P[j][q], s.D[j][q], s.E[j][q]
            sg = np.median(np.stack([x[q] for x in J]), 0) / 0.6745
            v = ~s.U[i][q]
            wd = np.full(sg.shape, s.wd, np.float32)
            if v.any():
                wd[v] = np.maximum(s.wd, s.kw * jitter([z[q][v] for z in Z]))
            k = np.where(s.F[i][q], s.kf, s.k)
            C = P[i].copy()
            W = np.ones(sg.shape, np.float32)
            for side in (-1, 1):
                keep = np.ones(sg.shape, np.float32)
                bad = D[i].copy()
                for r in range(1, s.r + 1):
                    j = i + side * r
                    if j not in P:
                        break
                    bad |= D[j]
                    n = np.sqrt(2 * sg**2 + 1.125 * (E[i] ** 2 + E[j] ** 2) + s.floor**2)
                    u = P[i] - P[j]
                    w = np.clip(2 - np.abs(box(u, 1)).max(-1) / (k * n), 0, 1)
                    g = (~(D[i] | D[j]))[..., None].astype(np.float32)
                    x = np.abs(box(u * g, 6)).max(-1) / np.maximum(box(g, 6)[..., 0], 0.05)
                    w = np.minimum(w, np.clip(2 - x / wd, 0, 1))
                    w = box(w[..., None], 1)[..., 0]
                    w[bad] = 0
                    w = np.minimum(keep, w)
                    C += w[..., None] * P[j]
                    W += w
                    keep = w
            return [C / W[..., None]]

        return strips(one, len(s.P[i]), 7)[0]
