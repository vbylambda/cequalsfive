"""British shopfronts with modelled interiors. Local frame of a shop: x along the street 0..w, facade plane y=0,
the street is towards -y, the room behind runs to y=D. Everything is numpy instancing from kit.py."""

from kit import *

BK = ['bk_a', 'bk_b', 'bk_c', 'bk_d', 'bk_e', 'bk_f', 'bk_g', 'bk_h', 'bk_i']
TOY = ['pl_red', 'pl_blue', 'pl_yel', 'pl_grn', 'bk_i', 'bk_g', 'bk_e']
S3 = lambda s: np.asarray(s)[:, None] * np.ones(3)
# ---- prototypes
BOTTLE = turn(
    [(0.0001, 0), (0.036, 0.0), (0.037, 0.17), (0.030, 0.20), (0.014, 0.225), (0.013, 0.29), (0.0001, 0.291)],
    8,
)
JAR = turn(
    [
        (0.0001, 0),
        (0.045, 0),
        (0.047, 0.01),
        (0.047, 0.12),
        (0.038, 0.135),
        (0.038, 0.137),
        (0.042, 0.138),
        (0.042, 0.155),
        (0.0001, 0.156),
    ],
    10,
)
TIN = turn([(0.0001, 0), (0.085, 0), (0.085, 0.19), (0.080, 0.192), (0.080, 0.186), (0.0001, 0.186)], 14)
CUP = turn(
    [(0.0001, 0), (0.022, 0), (0.038, 0.03), (0.041, 0.07), (0.037, 0.07), (0.034, 0.035), (0.0001, 0.02)], 10
)


def _petal():
    v = np.array(
        [
            (1, 0, -0.25),
            (0.31, 0.95, -0.25),
            (-0.81, 0.59, -0.25),
            (-0.81, -0.59, -0.25),
            (0.31, -0.95, -0.25),
            (0, 0, 0.45),
        ]
    )
    f = np.array([(j, (j + 1) % 5, 5) for j in range(5)])
    return v, vnormals(v, f), f


PETAL = _petal()
BUCKET = turn(
    [
        (0.0001, 0),
        (0.105, 0),
        (0.145, 0.30),
        (0.150, 0.305),
        (0.145, 0.31),
        (0.139, 0.305),
        (0.125, 0.2),
        (0.0001, 0.2),
    ],
    14,
)
POT = turn(
    [
        (0.0001, 0),
        (0.045, 0),
        (0.058, 0.09),
        (0.064, 0.092),
        (0.064, 0.112),
        (0.056, 0.112),
        (0.054, 0.10),
        (0.0001, 0.10),
    ],
    12,
)


def _specs():
    def b(m):
        t = np.arange(9) * 2 * np.pi / 9
        for s in (-1, 1):
            p = np.stack([s * 0.034 + 0.027 * np.cos(t), 0 * t, 0.021 * np.sin(t)], 1)
            tube(m, np.vstack([p, p[:2]]), 0.0025, 'x', 3, cap=False)
        tube(m, [(-0.008, 0, 0.004), (0, -0.003, 0.007), (0.008, 0, 0.004)], 0.002, 'x', 3, cap=False)
        for s in (-1, 1):
            tube(
                m,
                [(s * 0.061, 0, 0.006), (s * 0.066, 0.02, 0.006), (s * 0.066, 0.13, 0)],
                0.002,
                'x',
                3,
                cap=False,
            )

    return proto(b)


SPECS = _specs()


def _garment(sleeve=True):
    z = np.array([0, -0.02, -0.05, -0.12, -0.35, -0.7, -1.0])
    hw = np.array([0.05, 0.12, 0.19, 0.215, 0.20, 0.21, 0.225])
    hd = np.array([0.03, 0.045, 0.055, 0.06, 0.06, 0.06, 0.055])
    t = np.arange(14) * 2 * np.pi / 14
    P = np.stack(
        [
            np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.7 * hw[:, None],
            np.sin(t) * hd[:, None] * (1 + 0.18 * np.sin(3 * t + z[:, None] * 4)),
            np.repeat(z[:, None], 14, 1),
        ],
        -1,
    )

    def b(m):
        grid(m, P, 'x', closed_v=True)
        for s in (-1, 1):
            tube(
                m,
                [
                    (s * 0.17, 0, -0.05),
                    (s * 0.235, 0, -0.18),
                    (s * 0.25, -0.01, -0.40),
                    (s * 0.245, -0.02, -0.60),
                ],
                [0.05, 0.056, 0.048, 0.04],
                'x',
                8,
            )

    return proto(b)


COAT = _garment()


def _bike():
    m = K()
    r = 0.335
    wb = 1.02
    for x in (0, wb):
        t = np.linspace(0, 2 * np.pi, 41)
        p = np.stack([x + r * np.cos(t), 0 * t, r + r * np.sin(t)], 1)
        tube(m, p, 0.017, 'rubber', 8, cap=False)
        p = np.stack([x + (r - 0.022) * np.cos(t), 0 * t, r + (r - 0.022) * np.sin(t)], 1)
        tube(m, p, 0.009, 'mt_steel', 6, cap=False)
        tube(m, [(x, -0.05, r), (x, 0, r), (x, 0.05, r)], [0.016, 0.02, 0.016], 'mt_steel', 10)
        for k in range(20):
            a = k * np.pi / 10
            s = (-1) ** k * 0.03
            tube(
                m,
                [
                    (x + 0.02 * np.cos(a), s, r + 0.02 * np.sin(a)),
                    (x + (r - 0.03) * np.cos(a + 0.12), 0, r + (r - 0.03) * np.sin(a + 0.12)),
                ],
                0.0011,
                'mt_steel',
                3,
                cap=False,
            )
        tube(
            m,
            np.stack([x + (r + 0.03) * np.cos(t[4:18]), 0 * t[4:18], r + (r + 0.03) * np.sin(t[4:18])], 1),
            0.020,
            'FRAME',
            6,
            cap=False,
        )
    bb = (0.44, 0, 0.29)
    st = (0.30, 0, 0.80)
    ht = (0.84, 0, 0.82)
    hb = (0.875, 0, 0.70)
    for a, b, q in (
        (bb, st, 0.016),
        (bb, hb, 0.018),
        (st, ht, 0.015),
        (bb, (0, 0, r), 0.010),
        (st, (0, 0, r), 0.009),
        (ht, hb, 0.021),
    ):
        tube(m, [a, tuple((np.array(a) + b) / 2), b], q, 'FRAME', 10)
    for s in (-1, 1):
        tube(
            m,
            [(0.875, 0.0, 0.70), (0.885, s * 0.045, 0.66), (0.93, s * 0.05, 0.50), (wb, s * 0.05, r)],
            [0.012, 0.013, 0.012, 0.008],
            'FRAME',
            8,
        )
    tube(m, [st, (0.275, 0, 0.88), (0.27, 0, 0.92)], 0.013, 'mt_steel', 8)
    tube(
        m,
        [(0.14, 0, 0.945), (0.24, 0, 0.94), (0.34, 0, 0.945), (0.42, 0, 0.94)],
        [0.05, 0.075, 0.035, 0.015],
        'wd_dark',
        10,
    )
    tube(m, [ht, (0.82, 0, 0.92), (0.825, 0, 0.95)], 0.014, 'mt_steel', 8)
    tube(
        m,
        [
            (0.74, -0.29, 0.98),
            (0.80, -0.2, 0.985),
            (0.835, -0.06, 0.95),
            (0.835, 0.06, 0.95),
            (0.80, 0.2, 0.985),
            (0.74, 0.29, 0.98),
        ],
        0.011,
        'mt_steel',
        8,
    )
    for s in (-1, 1):
        tube(
            m, [(0.74, s * 0.29, 0.98), (0.69, s * 0.295, 0.975), (0.65, s * 0.30, 0.97)], 0.016, 'rubber', 8
        )
    disc(m, (0.44, -0.045, 0.29), 0.095, 'y', 'mt_steel', 20, flipn=True)
    disc(m, (0.44, -0.046, 0.29), 0.07, 'y', 'pl_black', 20, flipn=True)
    for s in (-1, 1):
        tube(m, [(0.44, s * 0.06, 0.29), (0.44 + s * 0.09, s * 0.075, 0.29 - 0.13)], 0.009, 'mt_steel', 6)
        m.bx(
            (0.44 + s * 0.09 - 0.045, s * 0.12 - 0.04, 0.15),
            (0.44 + s * 0.09 + 0.045, s * 0.12 + 0.04, 0.17),
            'pl_black',
        )
    m.flush()
    return m


BIKE = _bike()


def bike(m, frame, R, t):
    b = K()
    b.V, b.N, b.U, b.F, b.M, b.nv = (
        list(BIKE.V),
        list(BIKE.N),
        list(BIKE.U),
        list(BIKE.F),
        list(BIKE.M),
        BIKE.nv,
    )
    b.names = [frame if n == 'FRAME' else n for n in BIKE.names]
    if len(set(b.names)) < len(b.names):
        u = list(dict.fromkeys(b.names))
        l = np.array([u.index(n) for n in b.names])
        b.M = [l[x] for x in b.M]
        b.names = u
    m.merge(b, R, t)


def pic(m, a, b, c, d, mat, i, cols, rows, pad=0.004):
    """picture i of an atlas on the quad a,b,c,d (lower left, lower right, upper right, upper left as seen)"""
    x, y = i % cols, i // cols
    u0, u1 = (x + pad) / cols, (x + 1 - pad) / cols
    v1, v0 = 1 - (y + pad) / rows, 1 - (y + 1 - pad) / rows
    quad(m, a, b, c, d, mat, uv=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)])


def flat(m, x, z, w, h, y, mat, i, cols, rows, rot=0.0):
    """picture facing the street (-y), centred on x,z"""
    c, s = np.cos(rot), np.sin(rot)
    q = [
        (x + c * p - s * r, y, z + s * p + c * r)
        for p, r in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))
    ]
    pic(m, *q, mat, i, cols, rows)


bill = lambda m, x, z, y, i, h=0.42, rot=0: flat(m, x, z, h * 256 / 352, h, y, 'sg_bills', i, 8, 2, rot)


def mould(m, x0, x1, prof, mat):
    """moulding along x with profile [(y,z)] listed from the bottom outwards and up; curves stay smooth, corners sharp"""
    pr = np.asarray(prof, float)
    d = np.diff(pr, axis=0)
    an = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    cuts = (
        [0]
        + [i + 1 for i in range(len(an) - 1) if abs((an[i + 1] - an[i] + 180) % 360 - 180) > 40]
        + [len(pr) - 1]
    )
    for i, j in zip(cuts, cuts[1:]):
        q = pr[i : j + 1]
        P = np.stack([np.stack([np.full(len(q), x), q[:, 0], q[:, 1]], -1) for x in (x0, x1)], 0)
        grid(m, P, mat, uv=np.stack([P[..., 0], P[..., 2]], -1))
    c = pr.mean(0)
    k = len(pr)
    v = np.vstack([pr, c])
    f = np.array([(j, j + 1, k) for j in range(k - 1)] + [(k - 1, 0, k)])
    for x, s in ((x0, 1), (x1, -1)):
        m.add(np.stack([np.full(k + 1, x), v[:, 0], v[:, 1]], 1), f[:, ::s], mat)


def ogee(y, z, out, h):
    """classic cornice profile: flat, cove, bead, fascia"""
    t = np.linspace(0, np.pi / 2, 6)
    cove = [(y - out * 0.62 * (1 - np.cos(a)), z + h * 0.12 + h * 0.42 * np.sin(a)) for a in t]
    b = [
        (y - out * 0.70 - out * 0.22 * np.sin(a), z + h * 0.62 + h * 0.10 * (1 - np.cos(a)))
        for a in np.linspace(0, np.pi, 6)[:-1]
    ]
    return (
        [(y + 0.02, z), (y, z), (y, z + h * 0.12)]
        + cove
        + [(y - out * 0.70, z + h * 0.56), (y - out * 0.70, z + h * 0.60)]
        + b
        + [(y - out, z + h * 0.84), (y - out, z + h), (y + 0.02, z + h * 1.12)]
    )


# ---- stock on a shelf: x0..x1, front edge at y, standing on z, at most hm high and d deep
def fill(m, kind, x0, x1, y, z, hm, d, r):
    L = x1 - x0
    if L < 0.05:
        return
    if kind == 'book':
        n = int(L / 0.022) + 2
        w = r.uniform(0.016, 0.044, n)
        x = x0 + np.cumsum(w + 0.0008) - w
        gap = r.uniform(size=n) < 0.03
        x += np.cumsum(gap * r.uniform(0.03, 0.14, n))
        k = x + w < x1
        x, w = x[k], w[k]
        n = len(x)
        h = np.minimum(hm * 0.95, r.uniform(0.17, 0.275, n))
        run = np.repeat(r.uniform(0.85, 1.1, n // 7 + 1), 7)[:n]
        h = np.minimum(hm * 0.95, h * run)
        e = r.uniform(0.12, 0.17, n)
        yo = r.uniform(0, 0.012, n)
        boxes(
            m,
            np.stack([x + w / 2, y + yo + e / 2, z + h / 2], 1),
            np.stack([w / 2, e / 2, h / 2], 1),
            [BK[i] for i in r.integers(len(BK), size=n)],
            rnd=r,
        )
        k = (w > 0.024) & (r.uniform(size=n) < 0.6)
        boxes(
            m,
            np.stack([x + w / 2, y + yo + 0.002, z + h * 0.72], 1)[k],
            np.stack([w * 0.3, 0 * w + 0.0025, h * 0.10], 1)[k],
            'paper',
        )
    elif kind in ('box', 'toybox'):
        x = x0 + 0.01
        C = []
        H = []
        M = []
        mats = ['pl_white', 'bk_e', 'bk_i', 'bk_b', 'bk_g', 'bk_a', 'pl_white'] if kind == 'box' else TOY
        while x < x1 - 0.04:
            w = r.uniform(0.045, 0.12) * (1 if kind == 'box' else 2.2)
            h = min(hm * 0.95, r.uniform(0.07, 0.2) * (1 if kind == 'box' else 1.5))
            q = mats[r.integers(len(mats))]
            q2 = mats[r.integers(len(mats))]
            for _ in range(r.integers(2, 5) if kind == 'box' else 1):
                if x + w > x1:
                    break
                C.append((x + w / 2, y + 0.07, z + h / 2))
                H.append((w / 2 - 0.001, 0.065, h / 2))
                M.append(q)
                C.append((x + w / 2, y + 0.004, z + h * 0.62))
                H.append((w * 0.36, 0.0015, h * 0.13))
                M.append(q2)
                x += w + 0.004
            x += r.uniform(0.004, 0.03)
        if C:
            boxes(m, C, H, M, rnd=r)
    elif kind in ('bottle', 'jar', 'cup', 'tin'):
        P, sp, mt = {
            'bottle': (BOTTLE, 0.083, ['bt_grn', 'bt_amb', 'bt_clr', 'bt_red', 'bt_grn']),
            'jar': (JAR, 0.105, ['bt_amb', 'bk_g', 'bk_c', 'bk_a', 'bk_e', 'bk_d']),
            'cup': (CUP, 0.095, ['pl_white']),
            'tin': (TIN, 0.18, ['bk_e', 'bk_b', 'bk_a', 'bk_i', 'mt_zinc']),
        }[kind]
        nx = max(1, int(L / sp))
        ny = max(1, min(2, int(d / sp)))
        gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
        p = np.stack(
            [x0 + (gx.ravel() + 0.5) * L / nx, y + sp * 0.55 + gy.ravel() * sp, 0 * gx.ravel() + z], 1
        )
        p[:, :2] += r.normal(size=(len(p), 2)) * 0.004
        p = p[r.uniform(size=len(p)) < 0.93]
        runs = np.array([mt[i] for i in r.integers(len(mt), size=nx)])
        runs = np.repeat(runs[::3], 3)[:nx] if kind == 'bottle' else runs
        ix = np.clip(((p[:, 0] - x0) / L * nx).astype(int), 0, nx - 1)
        top = {'bottle': 0.30, 'jar': 0.16, 'cup': 0.075, 'tin': 0.195}[kind]
        s = np.minimum(hm * 0.95 / top, r.uniform(0.88, 1.08, len(p)) if kind != 'tin' else np.ones(len(p)))
        inst(m, P, p, S3(s), list(runs[ix]), uv=r.uniform(0, 1, (len(p), 2)))
        if kind == 'bottle':
            inst(
                m,
                turn([(0.0375, 0.05), (0.0378, 0.05), (0.0378, 0.13), (0.0375, 0.13)], 8),
                p,
                S3(s),
                'paper',
            )
        if kind == 'tin':
            inst(
                m,
                turn([(0.0855, 0.04), (0.0858, 0.04), (0.0858, 0.15), (0.0855, 0.15)], 14),
                p,
                S3(s),
                [BK[i] for i in r.integers(len(BK), size=len(p))],
                uv=r.uniform(0, 1, (len(p), 2)),
            )
    elif kind == 'bread':
        n = max(1, int(L / 0.15))
        mt = ['br_a', 'br_b', 'br_c'][r.integers(3)]
        p = []
        s = []
        for j in range(2 if hm > 0.16 else 1):
            k = n - j
            p.append(
                np.stack(
                    [
                        x0 + (np.arange(k) + 0.5 + j * 0.5) * L / n,
                        np.full(k, y + min(d, 0.36) / 2),
                        np.full(k, z + 0.05 + j * 0.075),
                    ],
                    1,
                )
            )
            s.append(
                np.stack([np.full(k, L / n * 0.47), np.full(k, min(d, 0.36) * 0.46), np.full(k, 0.055)], 1)
            )
        p = np.concatenate(p)
        s = np.concatenate(s)
        p += r.normal(size=p.shape) * 0.006
        inst(m, BALL, p, s, mt, rz(r.normal(size=len(p)) * 0.12), uv=r.uniform(0.2, 0.8, (len(p), 2)))
        for q in (-0.3, 0, 0.3):
            boxes(m, p + np.array([0, q, 1]) * s * [1, 1, 0.93], s * [0.55, 0.06, 0.06], 'br_c', rnd=r)
    elif kind == 'bun':
        nx = max(1, int(L / 0.095))
        ny = max(1, int(d / 0.095))
        gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
        k = nx * ny
        p = np.stack(
            [x0 + (gx.ravel() + 0.5) * L / nx, y + (gy.ravel() + 0.5) * d / ny, np.full(k, z + 0.02)], 1
        )
        inst(
            m,
            BALLS,
            p,
            np.array([0.043, 0.043, 0.032]),
            ['br_a', 'br_b', 'br_c'][r.integers(3)],
            uv=r.uniform(0.2, 0.9, (k, 2)),
        )
        if r.uniform() < 0.5:
            inst(
                m,
                BALLS,
                p + [0, 0, 0.02],
                np.array([0.028, 0.028, 0.016]),
                ['br_ice', 'bk_a', 'br_ice'][r.integers(3)],
                uv=r.uniform(0, 1, (k, 2)),
            )
    elif kind == 'specs':
        n = max(1, int(L / 0.17))
        p = np.stack([x0 + (np.arange(n) + 0.5) * L / n, np.full(n, y + 0.03), np.full(n, z + 0.035)], 1)
        inst(
            m,
            SPECS,
            p,
            1.0,
            [
                ['pl_black', 'wd_dark', 'mt_brass', 'bk_b', 'bk_a', 'mt_steel'][i]
                for i in r.integers(6, size=n)
            ],
            uv=r.uniform(0, 1, (n, 2)),
        )
    elif kind == 'lp':
        n = int(L / 0.335)
        for i in range(n):
            x = x0 + (i + 0.5) * L / n
            flat(m, x, z + 0.157, 0.31, 0.31, y + 0.03, 'sg_lps', r.integers(24), 6, 4)
    elif kind == 'cover':
        n = int(L / 0.20)
        for i in range(n):
            h = min(hm * 0.9, r.uniform(0.2, 0.25))
            x = x0 + (i + 0.5) * L / n
            flat(m, x, z + h / 2, h * 0.667, h, y + 0.03, 'sg_covers', r.integers(32), 8, 4)
            m.bx((x - h * 0.333, y + 0.031, z), (x + h * 0.333, y + 0.055, z + h), 'paper', b=0)
    elif kind == 'helmet':
        n = int(L / 0.3)
        p = np.stack([x0 + (np.arange(n) + 0.5) * L / n, np.full(n, y + 0.14), np.full(n, z + 0.03)], 1)
        inst(
            m,
            turn([(0.10, 0), (0.115, 0.03), (0.10, 0.09), (0.06, 0.13), (0.0001, 0.145)], 14),
            p,
            np.array([1.0, 1.25, 1.0]),
            [TOY[i] for i in r.integers(len(TOY), size=n)],
            uv=r.uniform(0, 1, (n, 2)),
        )
    elif kind == 'toy':
        x = x0 + 0.12
        while x < x1 - 0.1:
            q = r.integers(5)
            if q == 0 and hm > 0.26:
                teddy(m, (x, y + 0.1, z), 0.75, r)
            elif q == 1:
                sphere(m, (x, y + 0.1, z + 0.08), 0.08, TOY[r.integers(4)], n=10)
            else:
                fill(m, 'toybox', x - 0.12, x + 0.12, y, z, hm, d, r)
            x += 0.27
    elif kind == 'cloth':
        n = max(1, int(L / 0.28))
        for i in range(n):
            x = x0 + (i + 0.5) * L / n
            k = r.integers(3, 8)
            h = np.arange(k) * 0.028
            boxes(
                m,
                np.stack([x + r.normal(size=k) * 0.004, np.full(k, y + 0.15), z + h + 0.014], 1),
                (0.12, 0.14, 0.013),
                [
                    ['cl_navy', 'cl_wht', 'cl_cam', 'cl_grey', 'cl_blu', 'cl_red'][j]
                    for j in r.integers(6, size=k)
                ],
                b=0.01,
            )
    elif kind == 'pot':
        n = max(1, int(L / 0.24))
        p = np.stack([x0 + (np.arange(n) + 0.5) * L / n, np.full(n, y + 0.12), np.full(n, z)], 1)
        for q in p:
            plant(m, q, r, min(1.2, hm / 0.32))


def plant(m, p, r, s=1.0, pot=None, n=34):
    p = np.asarray(p, float)
    inst(
        m,
        POT,
        p[None],
        S3([s]),
        pot or ['card', 'pl_white', 'bk_i', 'mt_zinc'][r.integers(4)],
        uv=[(0.6, 0.5)],
    )
    t = r.uniform(0, 6.3, n)
    h = r.uniform(0.08, 0.24, n) * s
    q = r.uniform(0.02, 0.12, n) * s
    leafs(
        m,
        p + [0, 0, 0.09 * s] + np.stack([np.cos(t) * q, np.sin(t) * q, h], 1),
        0.036 * s,
        ['pl_leaf', 'pl_leaf', 'pl_leafb'],
        r,
        0.8,
    )


def bunch(m, p, r, s=1.0, n=14, col=None, wrap=True):
    """flowers and foliage standing in something at p"""
    p = np.asarray(p, float)
    col = col or ['flw_r', 'flw_p', 'flw_w', 'flw_y', 'flw_v', 'flw_o'][r.integers(6)]
    t = r.uniform(0, 6.3, n)
    q = np.sqrt(r.uniform(0, 1, n)) * 0.13 * s
    h = (0.30 + 0.10 * np.sqrt(np.maximum(0, 1 - (q / 0.14 / s) ** 2)) + r.normal(size=n) * 0.02) * s
    P = p + np.stack([np.cos(t) * q, np.sin(t) * q, h], 1)
    k = 5
    a = np.arange(k) * 2 * np.pi / k  # each head: petals round a small centre
    hd = r.uniform(0.022, 0.034, n) * s
    pp = (
        P[:, None] + np.stack([np.cos(a), np.sin(a), 0 * a + 0.15], 1)[None] * hd[:, None, None] * 0.62
    ).reshape(-1, 3)
    u = np.repeat(r.uniform(0.2, 1, (n, 2)), k, 0)
    inst(m, PETAL, pp, np.repeat(hd, k)[:, None] * [0.62, 0.62, 0.6], col, uv=u)
    inst(
        m,
        PETAL,
        P + [0, 0, 0.008],
        hd[:, None] * [0.42, 0.42, 0.5],
        'flw_y' if col != 'flw_y' else 'br_b',
        uv=u[:n],
    )
    b = p + [0, 0, 0.05 * s]
    path = np.stack([np.repeat(b[None], n, 0) + (P - p) * [0.3, 0.3, 0], P], 1)
    c = (path[:, 0] + path[:, 1]) / 2
    d = path[:, 1] - path[:, 0]
    l = np.linalg.norm(d, axis=1)
    d /= l[:, None]
    x = np.cross(d, [1.0, 0, 0])
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(d, x)
    boxes(
        m,
        0 * c,
        np.stack([0 * l + 0.0025, 0 * l + 0.0025, l / 2], 1),
        'pl_leaf',
        R=np.stack([x, y, d], -1),
        t=c,
        rnd=r,
    )
    j = n * 2
    t = r.uniform(0, 6.3, j)
    q = r.uniform(0.05, 0.15, j) * s
    leafs(
        m,
        p + np.stack([np.cos(t) * q, np.sin(t) * q, r.uniform(0.16, 0.34, j) * s], 1),
        0.05 * s,
        ['pl_leaf', 'pl_leafb'],
        r,
        0.8,
    )


def teddy(m, p, s, r, mat='fur'):
    q = (
        np.array(
            [
                (0, 0, 0.11),
                (0, -0.01, 0.235),
                (-0.055, 0, 0.295),
                (0.055, 0, 0.295),
                (-0.08, -0.05, 0.14),
                (0.08, -0.05, 0.14),
                (-0.055, -0.10, 0.035),
                (0.055, -0.10, 0.035),
                (0, -0.065, 0.22),
            ]
        )
        * s
    )
    h = (
        np.array(
            [
                (0.08, 0.07, 0.105),
                (0.068, 0.062, 0.062),
                (0.025, 0.015, 0.025),
                (0.025, 0.015, 0.025),
                (0.03, 0.06, 0.03),
                (0.03, 0.06, 0.03),
                (0.034, 0.075, 0.034),
                (0.034, 0.075, 0.034),
                (0.028, 0.022, 0.022),
            ]
        )
        * s
    )
    inst(m, BALL, np.asarray(p) + q, h, [mat] * 8 + ['br_c'], uv=np.full((9, 2), 0.5))
    inst(
        m,
        BALLS,
        np.asarray(p) + np.array([(-0.025, -0.068, 0.252), (0.025, -0.068, 0.252), (0, -0.09, 0.226)]) * s,
        np.full((3, 3), 0.008 * s),
        'pl_black',
    )


def crate(m, x, y, z, kind, r, w=0.40, d=0.30, tilt=0.0, wood='wd_ply', card=None, h=0.12):
    """slatted produce crate, front at y, tipped towards the street by tilt degrees"""
    c = K()
    for a in (0, 1):
        for zz in (0, 0.062):
            c.bx((0, a * (d - 0.012), zz + 0.004), (w, a * (d - 0.012) + 0.012, zz + 0.055), wood, b=0.002)
            c.bx(
                (a * (w - 0.012), 0.012, zz + 0.004),
                (a * (w - 0.012) + 0.012, d - 0.012, zz + 0.055),
                wood,
                b=0.002,
            )
    c.bx((0.01, 0.01, 0), (w - 0.01, d - 0.01, 0.012), wood, b=0)
    if kind in ('pr_cab',):
        s = 0.075
        sc = [1, 1, 0.9]
    elif kind == 'pr_pot':
        s = 0.036
        sc = [1.35, 1, 0.9]
    elif kind == 'pr_car':
        s = 0.02
        sc = [1, 5.0, 1]
    elif kind == 'pr_aub':
        s = 0.036
        sc = [1, 2.2, 1]
    else:
        s = 0.036
        sc = [1, 1, 0.93]
    P = []
    sx, sy = s * sc[0] * 2.02, s * sc[1] * 2.02
    nx, ny = max(1, int((w - 0.03) / sx)), max(1, int((d - 0.03) / sy))
    for l in range(3):
        a, b = nx - l, ny - l if ny > 2 else ny
        if a < 1 or b < 1:
            break
        gx, gy = np.meshgrid(np.arange(a), np.arange(b), indexing='ij')
        P.append(
            np.stack(
                [
                    w / 2 + (gx.ravel() - (a - 1) / 2) * sx,
                    d / 2 + (gy.ravel() - (b - 1) / 2) * sy,
                    np.full(a * b, h * 0.72 + l * s * 1.45),
                ],
                1,
            )
        )
    P = np.concatenate(P)
    k = len(P)
    P += r.normal(size=(k, 3)) * s * 0.10
    inst(
        c,
        BALLS if s < 0.06 else BALL,
        P,
        s * np.array(sc) * r.uniform(0.9, 1.08, (k, 1)),
        kind,
        rz(r.normal(size=k) * 0.15) if sc[1] > 1 else rrand(r, k, 0.4),
        uv=r.uniform(0.15, 0.85, (k, 2)),
    )
    if kind == 'pr_car':
        leafs(
            c,
            P[:, None].repeat(2, 1).reshape(-1, 3) + [0, 0.10, 0.01] + r.normal(size=(2 * k, 3)) * 0.015,
            0.03,
            'pl_leaf',
            r,
        )
    if kind == 'pr_cab':
        leafs(
            c,
            (P[:, None] + r.normal(size=(k, 6, 3)) * 0.05).reshape(-1, 3),
            0.075,
            ['pl_leafb', 'pl_leaf'],
            r,
        )
    if card is not None:
        c.bx((w / 2 - 0.004, 0.03, 0.1), (w / 2 + 0.004, 0.036, 0.26), 'wd_ply', b=0)
        flat(c, w / 2, 0.27, 0.13, 0.09, 0.028, 'sg_price', card, 4, 3, r.normal() * 0.05)
    m.merge(c, rotx(tilt), (x, y, z))


def case(w, h, d, n, kind, wood, r, z0=0.1, top=True, lit=None):
    """open-fronted shelf unit, front at y=0; kind may be a list with one entry per shelf from the bottom"""
    m = K()
    t = 0.022
    m.bx((0, 0, 0), (t, d, h), wood, b=0.004)
    m.bx((w - t, 0, 0), (w, d, h), wood, b=0.004)
    m.bx((t, d - 0.012, z0), (w - t, d, h), wood, b=0)
    m.bx((t, 0.02, 0), (w - t, 0.05, z0), wood, b=0)
    hs = (h - z0 - t) / n
    for i in range(n + 1):
        z = z0 + i * hs
        m.bx((t, 0.004, z), (w - t, d - 0.012, z + t), wood, b=0.004)
        if i < n:
            fill(
                m,
                kind if isinstance(kind, str) else kind[i % len(kind)],
                t + 0.004,
                w - t - 0.004,
                0.02,
                z + t,
                hs - t - 0.01,
                d - 0.03,
                r,
            )
        if lit and i > 0:
            quad(
                m,
                (t + 0.02, 0.05, z - 0.004),
                (t + 0.02, 0.03, z - 0.004),
                (w - t - 0.02, 0.03, z - 0.004),
                (w - t - 0.02, 0.05, z - 0.004),
                lit,
            )
    if top:
        m.bx((-0.015, -0.02, h), (w + 0.015, d, h + 0.035), wood, b=0.008)
    return m


def put(S, sub, side, at, w, d):
    """stand a unit against the back wall ('B'), left ('L') or right ('R') wall, or free facing the street ('F', at=(x,y))"""
    if side == 'B':
        S.m.merge(sub, None, (at, S.D - d, 0.01))
    elif side == 'L':
        S.m.merge(sub, rotz(90), (S.a + d + 0.01, at, 0.01))
    elif side == 'R':
        S.m.merge(sub, rotz(-90), (S.b - d - 0.01, at + w, 0.01))
    else:
        S.m.merge(sub, rotz(at[2]) if len(at) > 2 else None, (at[0], at[1], 0.01))


def walls(S, h, d, n, kind, wood, seg=0.95, back=True, left=True, right=True, y0=1.15, lit=None):
    r = S.r
    K_ = lambda: kind if isinstance(kind, str) else list(np.roll(kind, r.integers(len(kind))))
    if back:
        k = max(1, int((S.b - S.a - 0.1) / seg))
        w = (S.b - S.a - 0.06) / k
        for i in range(k):
            put(S, case(w, h, d, n, K_(), wood, r, lit=lit), 'B', S.a + 0.03 + i * w, w, d)
    L = S.D - d - 0.05 - y0
    k = max(1, int(L / seg))
    w = L / k
    for sd, on in (('L', left), ('R', right)):
        if on:
            for i in range(k):
                put(S, case(w, h, d, n, K_(), wood, r, lit=lit), sd, y0 + i * w, w, d)


def panels(S, nx, ny, w, h, mat, y0=1.0, frame=True):
    for i in range(nx):
        for j in range(ny):
            x = S.a + (S.b - S.a) * (i + 0.5) / nx
            y = y0 + (S.D - y0) * (j + 0.5) / ny
            z = S.zt - 0.012
            quad(
                S.m,
                (x - w / 2, y + h / 2, z),
                (x - w / 2, y - h / 2, z),
                (x + w / 2, y - h / 2, z),
                (x + w / 2, y + h / 2, z),
                mat,
            )
            if frame:
                for q in (
                    ((x - w / 2 - 0.02, y - h / 2 - 0.02), (x + w / 2 + 0.02, y - h / 2)),
                    ((x - w / 2 - 0.02, y + h / 2), (x + w / 2 + 0.02, y + h / 2 + 0.02)),
                    ((x - w / 2 - 0.02, y - h / 2), (x - w / 2, y + h / 2)),
                    ((x + w / 2, y - h / 2), (x + w / 2 + 0.02, y + h / 2)),
                ):
                    S.m.bx((*q[0], z - 0.006), (*q[1], S.zt + 0.01), 'pl_white', b=0)


def globes(S, pts, z, R=0.11, cord='pl_black', shade=None):
    for x, y in pts:
        tube(S.m, [(x, y, S.zt), (x, y, (S.zt + z) / 2), (x, y, z + R)], 0.004, cord, 5, cap=False)
        if shade:
            lathe(
                S.m,
                [
                    (0.02, z + 0.16),
                    (0.05, z + 0.14),
                    (0.16, z + 0.02),
                    (0.17, z - 0.01),
                    (0.165, z - 0.01),
                    (0.155, z + 0.02),
                    (0.045, z + 0.13),
                ],
                shade,
                16,
                c=(x, y, 0),
            )
            sphere(S.m, (x, y, z + 0.03), 0.065, 'lm_globe', n=9)
        else:
            lathe(
                S.m,
                [(0.025, z + R * 0.92), (0.03, z + R * 1.0), (0.03, z + R * 1.35), (0.006, z + R * 1.45)],
                'mt_brass',
                12,
                c=(x, y, 0),
            )
            sphere(S.m, (x, y, z), R, 'lm_globe', n=11)


def stripl(S, x0, x1, y, w, mat, z=None):
    z = z or S.zt - 0.02
    quad(S.m, (x0, y + w / 2, z), (x0, y - w / 2, z), (x1, y - w / 2, z), (x1, y + w / 2, z), mat)
    S.m.bx((x0 - 0.01, y - w / 2 - 0.01, z + 0.001), (x1 + 0.01, y + w / 2 + 0.01, z + 0.03), 'pl_white', b=0)


def counter(w, h, d, front, top, r, panel=True):
    m = K()
    m.bx((0, 0.02, 0), (w, d, h - 0.04), front, b=0.005)
    m.bx((-0.03, -0.02, h - 0.04), (w + 0.03, d + 0.02, h), top, b=0.012)
    m.bx((0.03, 0.0, 0), (w - 0.03, 0.03, 0.09), front, b=0.004)
    if panel:
        n = max(1, int(w / 0.55))
        q = w / n
        for i in range(n):
            a, b = i * q + 0.05, (i + 1) * q - 0.05
            for lo, hi in (
                ((a, 0.004, 0.14), (b, 0.02, 0.18)),
                ((a, 0.004, h - 0.12), (b, 0.02, h - 0.08)),
                ((a, 0.004, 0.18), (a + 0.04, 0.02, h - 0.12)),
                ((b - 0.04, 0.004, 0.18), (b, 0.02, h - 0.12)),
            ):
                m.bx(lo, hi, front, b=0.005)
    return m


def till(m, x, y, z):
    m.bx((x - 0.16, y - 0.1, z), (x + 0.16, y + 0.2, z + 0.09), 'pl_black', b=0.01)
    m.bx(
        (-0.15, -0.012, -0.1), (0.15, 0.012, 0.1), 'pl_black', b=0.006, R=rotx(20), t=(x, y + 0.05, z + 0.25)
    )
    m.bx(
        (-0.13, -0.002, -0.085),
        (0.13, 0.0, 0.085),
        'lm_screen',
        b=0,
        R=rotx(20) @ rotz(180),
        t=(x, y + 0.066, z + 0.25),
    )
    m.bx((x - 0.02, y + 0.04, z + 0.09), (x + 0.02, y + 0.07, z + 0.18), 'pl_black', b=0)


def table(m, x, y, h=0.74, R=0.33, top='wd_oak', leg='pl_black', sq=False):
    if sq:
        m.bx((x - R, y - R, h - 0.03), (x + R, y + R, h), top, b=0.008)
    else:
        lathe(
            m,
            [
                (0.001, h - 0.028),
                (R - 0.01, h - 0.028),
                (R, h - 0.02),
                (R, h - 0.006),
                (R - 0.008, h),
                (0.001, h),
            ],
            top,
            28,
            c=(x, y, 0),
        )
    lathe(
        m, [(0.20, 0.0), (0.20, 0.012), (0.035, 0.03), (0.026, 0.06), (0.026, h - 0.03)], leg, 16, c=(x, y, 0)
    )


def chair(m, x, y, rot, mat='wd_dark', seat='wd_dark', back=True, h=0.45):
    c = K()
    s = 0.19
    for a in (-1, 1):
        c.bx((a * s - 0.015, -s - 0.015, 0), (a * s + 0.015, -s + 0.015, h), mat, b=0.004)
        c.bx((a * s - 0.015, s - 0.015, 0), (a * s + 0.015, s + 0.015, h + 0.42 if back else h), mat, b=0.004)
        c.bx((a * s - 0.008, -s, 0.2), (a * s + 0.008, s, 0.22), mat, b=0)
    c.bx((-s - 0.02, -s - 0.02, h - 0.01), (s + 0.02, s + 0.02, h + 0.02), seat, b=0.01)
    if back:
        for z in (0.16, 0.27, 0.38):
            c.bx((-s, s - 0.01, h + z - 0.03), (s, s + 0.01, h + z + 0.03), mat, b=0.005)
    m.merge(c, rotz(rot), (x, y, 0))


def stool(m, x, y, h=0.72):
    lathe(
        m,
        [(0.001, h - 0.035), (0.15, h - 0.035), (0.165, h - 0.025), (0.165, h - 0.01), (0.15, h), (0.001, h)],
        'wd_oak',
        18,
        c=(x, y, 0),
    )
    for a in (0.8, 2.37, 3.94, 5.5):
        tube(
            m,
            [
                (x + 0.17 * np.cos(a), y + 0.17 * np.sin(a), 0),
                (x + 0.10 * np.cos(a), y + 0.10 * np.sin(a), h - 0.03),
            ],
            0.011,
            'pl_black',
            6,
        )
    t = np.linspace(0, 2 * np.pi, 17)
    tube(
        m,
        np.stack([x + 0.145 * np.cos(t), y + 0.145 * np.sin(t), 0 * t + 0.25], 1),
        0.008,
        'pl_black',
        5,
        cap=False,
    )


def cable(m, a, b, sag, mat='pl_black', r=0.004, n=9):
    t = np.linspace(0, 1, n)
    a, b = np.array(a, float), np.array(b, float)
    p = a + (b - a) * t[:, None]
    p[:, 2] -= sag * 4 * t * (1 - t)
    tube(m, p, r, mat, 5, cap=False)


def frame(m, x, z, w, h, y, mat, i, cols, rows, wood='pl_black', at='sg_bills'):
    flat(m, x, z, w, h, y - 0.008, at, i, cols, rows)
    for lo, hi in (
        ((x - w / 2 - 0.03, z - h / 2 - 0.03), (x + w / 2 + 0.03, z - h / 2)),
        ((x - w / 2 - 0.03, z + h / 2), (x + w / 2 + 0.03, z + h / 2 + 0.03)),
        ((x - w / 2 - 0.03, z - h / 2), (x - w / 2, z + h / 2)),
        ((x + w / 2, z - h / 2), (x + w / 2 + 0.03, z + h / 2)),
    ):
        m.bx((lo[0], y - 0.025, lo[1]), (hi[0], y, hi[1]), wood, b=0.005)


# ---- the shops. S.wins = [(x0,x1)] window bays, S.st display deck height, S.a/S.b inner walls, S.D depth, S.zt ceiling
def books(S):
    m, r = S.m, S.r
    walls(S, 2.35, 0.30, 7, 'book', 'wd_oak')
    stripl(S, S.a + 0.3, S.b - 0.3, 4.6, 0.14, 'lm_warm')
    stripl(S, S.a + 0.3, S.b - 0.3, 2.9, 0.14, 'lm_warm')
    stripl(S, S.a + 0.3, S.b - 0.3, 1.5, 0.12, 'lm_warm')
    cx = (S.a + S.b) / 2
    for tx in ((S.a + cx) / 2 + 0.1, (S.b + cx) / 2 - 0.1):  # browsing tables
        w = 1.3
        m.bx((tx - w / 2, 1.95, 0.76), (tx + w / 2, 2.85, 0.80), 'wd_oak', b=0.012)
        for a in (-1, 1):
            for q in (2.02, 2.78):
                m.bx(
                    (tx + a * (w / 2 - 0.07) - 0.03, q - 0.03, 0),
                    (tx + a * (w / 2 - 0.07) + 0.03, q + 0.03, 0.76),
                    'wd_oak',
                )
        for i in range(6):
            for j in range(3):
                k = r.integers(2, 9)
                x = tx - w / 2 + 0.12 + i * 0.21
                y = 2.02 + j * 0.27
                c = BK[r.integers(9)]
                boxes(
                    m,
                    np.stack(
                        [
                            x + r.normal(size=k) * 0.004,
                            y + 0.1 + r.normal(size=k) * 0.004,
                            0.80 + 0.012 + np.arange(k) * 0.024,
                        ],
                        1,
                    ),
                    (0.072, 0.108, 0.0115),
                    c,
                    rnd=r,
                )
                z = 0.80 + k * 0.024 + 0.001
                i_ = r.integers(32)
                pic(
                    m,
                    (x - 0.072, y - 0.008, z),
                    (x + 0.072, y - 0.008, z),
                    (x + 0.072, y + 0.208, z),
                    (x - 0.072, y + 0.208, z),
                    'sg_covers',
                    i_,
                    8,
                    4,
                )
        for i in range(4):
            x = tx - w / 2 + 0.2 + i * 0.3
            flat(m, x, 0.80 + 0.24, 0.16, 0.24, 2.36, 'sg_covers', r.integers(32), 8, 4)
    globes(
        S,
        [(S.a + 0.9, 1.25), (cx, 1.25), (S.b - 0.9, 1.25), (cx - 0.8, 3.6), (cx + 0.8, 3.6)],
        2.2,
        shade='pl_grn',
    )
    c = counter(1.5, 0.95, 0.55, 'wd_oak', 'wd_dark', r)
    S.m.merge(c, None, (cx - 0.75, 3.9, 0.01))
    till(m, cx + 0.3, 4.1, 0.97)
    for wa, wb in S.wins:  # window: stepped plinths, face-out books, small stacks, open shelves up the side
        z = S.st
        for j, (y, h) in enumerate(((0.20, 0.02), (0.42, 0.17), (0.64, 0.34))):
            m.bx((wa + 0.05, y, z), (wb - 0.05, y + 0.21, z + h), 'wd_white', b=0.006)
            n = int((wb - wa - 0.2) / (0.24 + 0.02 * j))
            for i in range(n):
                x = wa + 0.18 + (i + 0.5) * (wb - wa - 0.36) / n + r.normal() * 0.015
                if r.uniform() < 0.8:
                    h2 = r.uniform(0.20, 0.27)
                    s = K()
                    flat(s, 0, h2 / 2, h2 * 0.667, h2, 0, 'sg_covers', r.integers(32), 8, 4)
                    s.bx((-h2 * 0.333, 0.001, 0), (h2 * 0.333, 0.028, h2), 'paper', b=0)
                    m.merge(s, rotz(r.normal() * 7) @ rotx(-12), (x, y + 0.05, z + h))
                else:
                    k = r.integers(3, 7)
                    boxes(
                        m,
                        np.stack(
                            [np.full(k, x), np.full(k, y + 0.11), z + h + 0.012 + np.arange(k) * 0.024], 1
                        ),
                        (0.08, 0.10, 0.0115),
                        [BK[q] for q in r.integers(9, size=k)],
                        rnd=r,
                    )
        for q in (wa + 0.12, wb - 0.42):
            for zz in (1.25, 1.60, 1.95):
                m.bx((q, 0.55, z + zz - 0.42), (q + 0.30, 0.80, z + zz - 0.40), 'wd_oak', b=0.004)
                fill(m, 'book', q + 0.01, q + 0.29, 0.60, z + zz - 0.40, 0.3, 0.2, r)
        cable(m, (wa + 0.2, 0.35, S.zt - 0.42), (wb - 0.2, 0.35, S.zt - 0.42), 0.10, 'paper')
        n = int((wb - wa) / 0.34)
        for i in range(n):
            t = (i + 0.6) / n
            flat(
                m,
                wa + 0.2 + t * (wb - wa - 0.4),
                S.zt - 0.42 - 0.4 * t * (1 - t) - 0.12,
                0.15,
                0.225,
                0.345,
                'sg_covers',
                r.integers(32),
                8,
                4,
                r.normal() * 0.08,
            )


def coffee(S):
    m, r = S.m, S.r
    cx = (S.a + S.b) / 2
    L = S.b - S.a
    z = 1.02
    c = counter(L * 0.68, z, 0.62, 'wd_blue', 'marble', r)
    x0 = S.a + 0.25
    m.merge(c, None, (x0, 3.35, 0.01))
    y = 3.55
    mx = x0 + 0.75
    m.bx((mx - 0.42, y - 0.1, z + 0.04), (mx + 0.42, y + 0.42, z + 0.40), 'mt_steel', b=0.03)
    m.bx((mx - 0.42, y - 0.1, z + 0.40), (mx + 0.42, y + 0.42, z + 0.47), 'pl_red', b=0.02)
    m.bx(
        (mx - 0.36, y - 0.13, z + 0.10), (mx + 0.36, y - 0.08, z + 0.22), 'pl_black', b=0.01
    )  # espresso machine
    for q in (-0.2, 0.2):
        lathe(
            m,
            [(0.045, z + 0.02), (0.045, z + 0.08), (0.02, z + 0.10)],
            'mt_steel',
            14,
            c=(mx + q, y + 0.5, 0.05),
        )
        tube(m, [(mx + q, y + 0.50, z + 0.12), (mx + q, y + 0.68, z + 0.10)], 0.014, 'wd_dark', 6)
    fill(m, 'cup', mx - 0.4, mx + 0.4, y + 0.0, z + 0.48, 0.2, 0.3, r)
    fill(m, 'cup', mx - 0.36, mx + 0.36, y + 0.04, z + 0.55, 0.2, 0.2, r)
    lathe(
        m,
        [
            (0.08, z),
            (0.08, z + 0.22),
            (0.05, z + 0.26),
            (0.05, z + 0.30),
            (0.10, z + 0.46),
            (0.105, z + 0.47),
        ],
        'pl_black',
        16,
        c=(mx + 0.68, y + 0.15, 0),
    )
    sphere(m, (mx + 0.68, y + 0.15, z + 0.42), (0.09, 0.09, 0.05), 'br_b', n=8)
    gx = x0 + L * 0.68 - 1.05  # cake cabinet
    for lo, hi in (
        ((gx, y - 0.12, z), (gx + 0.95, y + 0.33, z + 0.03)),
        ((gx, y - 0.12, z + 0.42), (gx + 0.95, y + 0.33, z + 0.45)),
        ((gx, y + 0.30, z), (gx + 0.95, y + 0.33, z + 0.45)),
    ):
        m.bx(lo, hi, 'pl_black', b=0.004)
    quad(
        m,
        (gx, y - 0.115, z + 0.03),
        (gx + 0.95, y - 0.115, z + 0.03),
        (gx + 0.95, y - 0.115, z + 0.42),
        (gx, y - 0.115, z + 0.42),
        'st_glass',
    )
    quad(
        m,
        (gx + 0.02, y + 0.2, z + 0.415),
        (gx + 0.02, y + 0.1, z + 0.415),
        (gx + 0.93, y + 0.1, z + 0.415),
        (gx + 0.93, y + 0.2, z + 0.415),
        'lm_warm',
    )
    for k in range(2):
        m.bx(
            (gx + 0.02, y - 0.08, z + 0.20 * k + 0.035),
            (gx + 0.93, y + 0.28, z + 0.20 * k + 0.045),
            'marble',
            b=0,
        )
        [
            fill(
                m,
                'bun',
                gx + 0.04 + q * 0.31,
                gx + 0.32 + q * 0.31,
                y - 0.06,
                z + 0.20 * k + 0.045,
                0.15,
                0.3,
                r,
            )
            for q in range(3)
        ]
    for k in range(2):  # back shelves
        zz = 1.45 + k * 0.42
        m.bx((S.a + 0.1, S.D - 0.28, zz), (S.a + L * 0.52, S.D, zz + 0.035), 'wd_oak', b=0.006)
        fill(m, ('cup', 'jar')[k], S.a + 0.15, S.a + L * 0.5, S.D - 0.24, zz + 0.035, 0.35, 0.2, r)
    for k in range(2):
        x = S.b - 0.55 - k * 0.84
        flat(m, x, 1.95, 0.78, 0.78, S.D - 0.04, 'sg_menu', k, 3, 1)
        m.bx((x - 0.41, S.D - 0.035, 1.54), (x + 0.41, S.D - 0.005, 2.36), 'wd_oak', b=0.006)
    globes(S, [(x0 + 0.4 + i * (L * 0.68 - 0.8) / 3, 3.5) for i in range(4)], 1.98, 0.095)
    globes(S, [(cx - 1.1, 1.75), (cx + 1.1, 1.75)], 2.0, shade='mt_copper')
    stripl(S, S.a + 0.3, S.b - 0.3, S.D - 0.55, 0.12, 'lm_warm')
    stripl(S, S.a + 0.3, S.b - 0.3, 2.2, 0.14, 'lm_warm')
    for x in (S.a + 0.75, cx + 0.1, S.b - 0.75):
        table(m, x, 2.05)
        chair(m, x - 0.02, 1.60, 180)
        chair(m, x + 0.05, 2.55, 0)
        inst(m, CUP, [(x + 0.1, 2.0, 0.74)], 1.0, 'pl_white')
        plant(m, (x - 0.08, 2.1, 0.74), r, 0.55, 'pl_white', 16)
    for wa, wb in S.wins:  # stools at a window bar
        m.bx((wa + 0.02, 0.14, 0.98), (wb - 0.02, 0.50, 1.03), 'wd_oak', b=0.01)
        n = max(2, int((wb - wa) / 0.7))
        for i in range(n):
            stool(m, wa + (i + 0.5) * (wb - wa) / n, 0.74)
        for i in range(n):
            x = wa + (i + 0.3) * (wb - wa) / n
            if i % 2 == 0:
                plant(m, (x, 0.30, 1.03), r, 1.05, n=46)
            else:
                inst(m, CUP, [(x, 0.33, 1.045)], 1.0, 'pl_white')
                inst(
                    m,
                    turn([(0.0001, 0), (0.07, 0.008), (0.075, 0.012), (0.0001, 0.004)], 16),
                    [(x, 0.33, 1.03)],
                    1.0,
                    'pl_white',
                )
                k = 2
                fill(m, 'book', x + 0.1, x + 0.16, 0.25, 1.03, 0.25, 0.2, r)
        for i in range(2):
            p = np.array([wa + 0.35 + i * (wb - wa - 0.7), 0.38, S.zt - 0.45])
            plant(m, p, r, 1.25, 'card', 60)
            cable(m, (p[0], p[1], S.zt), (p[0], p[1], p[2] + 0.1), 0)


PR = ['pr_tom', 'pr_ora', 'pr_lem', 'pr_app', 'pr_red', 'pr_aub', 'pr_pot', 'pr_cab', 'pr_car', 'pr_oni']
PC = dict(pr_tom=0, pr_app=1, pr_car=2, pr_ora=3, pr_lem=4, pr_pot=5, pr_aub=6, pr_cab=7, pr_red=8, pr_oni=10)


def stall(m, x0, x1, y, r, z0=0.0, tiers=3, step=0.21, cw=0.44, dep=0.30):
    """stepped greengrocer display, lowest tier nearest the street at y"""
    n = max(1, int((x1 - x0) / cw))
    w = (x1 - x0) / n
    kinds = []
    for t in range(tiers):
        zz = z0 + 0.30 + t * step
        yy = y + t * dep * 0.86
        m.bx((x0, yy + 0.02, zz - 0.03), (x1, yy + dep, zz), 'pl_grn', b=0.004)
        for q in np.linspace(x0 + 0.03, x1 - 0.03, max(2, int((x1 - x0) / 1.0) + 1)):
            m.bx((q - 0.02, yy + 0.05, z0), (q + 0.02, yy + 0.09, zz - 0.03), 'wd_ply', b=0.003)
        for i in range(n):
            k = PR[r.integers(10)]
            while k in kinds[-2:] or (len(kinds) >= n and k == kinds[-n]):
                k = PR[r.integers(10)]
            kinds.append(k)
            crate(
                m,
                x0 + i * w + 0.01,
                yy + 0.0,
                zz + 0.01,
                k,
                r,
                w=w - 0.02,
                d=dep,
                tilt=13,
                card=PC[k] if r.uniform() < 0.75 else None,
            )


def groc(S):
    m, r = S.m, S.r
    panels(S, 3, 2, 1.2, 0.6, 'lm_cool')
    walls(S, 2.0, 0.36, 5, ['jar', 'box', 'bottle', 'jar', 'tin'], 'wd_ply', left=False, right=False)
    for s, w in (('L', S.a), ('R', S.b)):
        q = K()
        stall(q, 0, 3.4, 0, r, tiers=4, step=0.24)
        put(S, q, s, 1.4, 3.4, 1.12)
    q = K()
    stall(q, 0, 2.2, 0, r, tiers=3)
    put(S, q, 'F', ((S.a + S.b) / 2 - 1.1, 2.1), 2.2, 0.9)
    c = counter(1.4, 0.92, 0.5, 'wd_dark', 'wd_oak', r)
    cx = (S.a + S.b) / 2
    m.merge(c, None, (cx - 0.7, 4.1, 0.01))
    till(m, cx + 0.35, 4.3, 0.93)
    m.bx((cx - 0.5, 4.2, 0.93), (cx - 0.15, 4.45, 1.02), 'pl_white', b=0.01)
    lathe(m, [(0.001, 1.06), (0.14, 1.06), (0.15, 1.08)], 'mt_steel', 20, c=(cx - 0.32, 4.32, 0))
    for wa, wb in S.wins:
        stall(m, wa + 0.05, wb - 0.05, 0.18, r, z0=S.st - 0.24, tiers=3, step=0.15, dep=0.28)
        tube(
            m,
            [(wa + 0.1, 0.45, 2.25), ((wa + wb) / 2, 0.45, 2.25), (wb - 0.1, 0.45, 2.25)],
            0.012,
            'mt_steel',
            6,
        )
        n = int((wb - wa) / 0.36)  # strings of onions, bananas on hooks
        for i in range(n):
            x = wa + 0.25 + i * (wb - wa - 0.4) / max(1, n - 1)
            k = 9
            z = 2.22 - np.arange(k) * 0.055
            if i % 2:
                inst(
                    m,
                    BALL,
                    np.stack([x + r.normal(size=k) * 0.02, 0.45 + r.normal(size=k) * 0.02, z], 1),
                    0.033,
                    'pr_oni',
                    uv=r.uniform(0.2, 0.9, (k, 2)),
                )
            else:
                for j in range(9):
                    a = (j - 4) * 0.22
                    p = np.array(
                        [
                            (x + 0.05 * np.sin(a), 0.45 - 0.03, 2.18),
                            (x + 0.10 * np.sin(a), 0.45 - 0.075, 2.09),
                            (x + 0.09 * np.sin(a), 0.45 - 0.05, 1.99),
                        ]
                    )
                    tube(m, p, [0.012, 0.018, 0.008], 'pr_lem', 6)


def groc_out(S):
    stall(S.m, *S.outx, -0.72, S.r, tiers=2, step=0.22, cw=0.46, dep=0.33)


def flor(S):
    m, r = S.m, S.r
    walls(S, 1.9, 0.34, 4, ['pot', 'jar', 'pot', 'pot'], 'wd_white', back=True, left=False, right=False)
    stripl(S, S.a + 0.3, S.b - 0.3, 4.4, 0.14, 'lm_warm')
    panels(S, 2, 2, 1.2, 0.3, 'lm_day')

    def tiers(m, x0, x1, y, nt, z0=0, s=1.0):
        for t in range(nt):
            zz = z0 + t * 0.24
            yy = y + t * 0.33
            if t:
                m.bx((x0, yy, z0), (x1, yy + 0.33, zz), 'wd_ply', b=0.005)
            n = max(1, int((x1 - x0) / 0.36))
            for i in range(n):
                p = (x0 + (i + 0.5) * (x1 - x0) / n + r.normal() * 0.02, yy + 0.165, zz)
                inst(m, BUCKET, [p], S3([s]), ['mt_zinc', 'pl_black', 'mt_zinc'][r.integers(3)])
                bunch(m, (p[0], p[1], zz + 0.13 * s), r, r.uniform(1.05, 1.35) * s, 16)

    S.tiers = tiers
    for s in ('L', 'R'):
        q = K()
        tiers(q, 0, 3.2, 0, 3)
        put(S, q, s, 1.5, 3.2, 1.0)
    c = counter(1.7, 0.95, 0.65, 'wd_white', 'wd_oak', r)
    cx = (S.a + S.b) / 2
    m.merge(c, None, (cx - 0.85, 3.4, 0.01))
    till(m, cx + 0.5, 3.7, 0.96)
    tube(m, [(cx - 0.7, 3.75, 1.06), (cx, 3.75, 1.06)], 0.06, 'card', 12)
    bunch(m, (cx - 0.2, 3.62, 0.96), r, 1.1, 18)
    for wa, wb in S.wins:
        tiers(m, wa + 0.05, wb - 0.05, 0.16, 2, S.st, 0.9)
        n = max(2, int((wb - wa) / 0.55))
        for i in range(n):  # hanging plants and dried bunches
            x = wa + 0.25 + i * (wb - wa - 0.5) / (n - 1)
            z = S.zt - r.uniform(0.45, 0.75)
            p = np.array([x, 0.42, z])
            inst(m, POT, p[None], 1.5, ['card', 'pl_white', 'mt_zinc'][i % 3], uv=[(0.6, 0.5)])
            cable(m, (x, 0.42, S.zt), (x, 0.42, z + 0.15), 0, 'paper', 0.003)
            k = 90
            t = r.uniform(0, 6.3, k)
            q = r.uniform(0.03, 0.17, k)
            leafs(
                m,
                p
                + np.stack(
                    [np.cos(t) * q, np.sin(t) * q, 0.24 - q * 1.5 - r.uniform(0, 0.30, k) * (q > 0.1)], 1
                ),
                0.045,
                ['pl_leaf', 'pl_leafb'],
                r,
            )


def flor_out(S):
    a, b = S.outx
    S.tiers(S.m, a, b, -0.70, 2, 0, 1.0)


def opt(S):
    m, r = S.m, S.r
    panels(S, 3, 3, 0.6, 0.6, 'lm_cool')
    walls(S, 2.0, 0.16, 7, 'specs', 'wd_white', seg=1.15, back=True, y0=1.3, lit=None)
    cx = (S.a + S.b) / 2
    for x in (cx - 1.2, cx + 1.0):  # dispensing desks
        m.bx((x - 0.6, 2.6, 0.70), (x + 0.6, 3.25, 0.74), 'wd_white', b=0.01)
        m.bx((x - 0.55, 2.68, 0), (x - 0.50, 3.17, 0.70), 'mt_steel')
        m.bx((x + 0.50, 2.68, 0), (x + 0.55, 3.17, 0.70), 'mt_steel')
        chair(m, x, 2.25, 180, 'mt_steel', 'cl_blu')
        chair(m, x, 3.6, 0, 'mt_steel', 'cl_blu')
        lathe(
            m, [(0.09, 0.74), (0.09, 0.75), (0.01, 0.76), (0.01, 0.95)], 'mt_steel', 14, c=(x - 0.35, 2.9, 0)
        )
        lathe(
            m,
            [(0.001, -0.004), (0.11, -0.004), (0.115, 0), (0.11, 0.004)],
            'mirror',
            24,
            axis='y',
            c=(x - 0.35, 2.9, 1.06),
        )
    m.bx((cx + 0.5, S.D - 0.2, 1.0), (cx + 1.1, S.D - 0.17, 1.95), 'wd_white')
    flat(m, cx + 0.8, 1.5, 0.5, 0.75, S.D - 0.21, 'sg_eye', 0, 1, 1)
    for wa, wb in S.wins:
        n = max(2, int((wb - wa) / 0.62))
        for i in range(n):
            x = wa + (i + 0.5) * (wb - wa) / n
            h = [0.28, 0.62, 0.42, 0.75][i % 4]
            m.bx((x - 0.17, 0.28, S.st), (x + 0.17, 0.62, S.st + h), 'wd_white', b=0.008)
            for dx in (-0.08, 0.08):
                inst(
                    m,
                    SPECS,
                    [(x + dx, 0.36, S.st + h + 0.03)],
                    1.05,
                    ['pl_black', 'wd_dark', 'mt_brass', 'bk_a'][r.integers(4)],
                    rz([r.normal() * 0.2]),
                    uv=[(0.5, 0.5)],
                )
            for j in range(3):
                m.bx(
                    (x - 0.22, 0.74, 1.32 + j * 0.25), (x + 0.22, 0.86, 1.33 + j * 0.25), 'pl_white', b=0.002
                )
                fill(m, 'specs', x - 0.2, x + 0.2, 0.75, 1.33 + j * 0.25, 0.1, 0.1, r)
            tube(m, [(x - 0.22, 0.80, S.st), (x - 0.22, 0.80, S.zt - 0.4)], 0.006, 'mt_steel', 6, cap=False)
            tube(m, [(x + 0.22, 0.80, S.st), (x + 0.22, 0.80, S.zt - 0.4)], 0.006, 'mt_steel', 6, cap=False)
        bill(m, wa + 0.42, 1.62, 0.16, 7, 0.75)
        if wb - wa > 2.4:
            flat(m, wb - 0.42, 1.62, 0.5, 0.75, 0.17, 'sg_eye', 0, 1, 1)


def bakery(S):
    m, r = S.m, S.r
    walls(S, 2.05, 0.38, 5, ['bread', 'bread', 'bun', 'bread'], 'wd_oak', left=False, right=False)
    panels(S, 2, 2, 1.2, 0.3, 'lm_day')
    stripl(S, S.a + 0.3, S.b - 0.3, S.D - 0.7, 0.12, 'lm_warm')
    cx = (S.a + S.b) / 2
    L = S.b - S.a
    c = counter(L - 1.5, 0.86, 0.7, 'wd_white', 'marble', r)
    x0 = S.a + 0.2
    m.merge(c, None, (x0, 2.9, 0.01))
    w = L - 1.5
    for lo, hi in (
        ((x0, 2.92, 1.24), (x0 + w, 3.55, 1.265)),
        ((x0, 2.92, 0.87), (x0 + 0.02, 3.55, 1.24)),
        ((x0 + w - 0.02, 2.92, 0.87), (x0 + w, 3.55, 1.24)),
    ):
        m.bx(lo, hi, 'mt_steel' if lo[2] < 1 else 'marble', b=0.004)
    quad(m, (x0, 2.91, 0.87), (x0 + w, 2.91, 0.87), (x0 + w, 2.91, 1.24), (x0, 2.91, 1.24), 'st_glass')
    n = int(w / 0.42)
    quad(
        m,
        (x0 + 0.05, 3.1, 1.235),
        (x0 + 0.05, 3.0, 1.235),
        (x0 + w - 0.05, 3.0, 1.235),
        (x0 + w - 0.05, 3.1, 1.235),
        'lm_warm',
    )
    for i in range(n):
        for k in range(2):
            x = x0 + 0.05 + i * (w - 0.1) / n
            zz = 0.88 + k * 0.18
            m.bx((x, 2.98 + k * 0.1, zz), (x + (w - 0.1) / n - 0.02, 3.42, zz + 0.012), 'mt_steel', b=0.002)
            fill(
                m,
                'bun',
                x + 0.01,
                x + (w - 0.1) / n - 0.03,
                2.99 + k * 0.1,
                zz + 0.012,
                0.12,
                0.38 - k * 0.1,
                r,
            )
    till(m, x0 + w - 0.3, 3.3, 1.265)
    globes(S, [(cx - 1.2, 3.1), (cx, 3.1), (cx + 1.2, 3.1)], 2.05, shade='pl_white')
    for k in range(2):
        x = cx - 0.5 + k * 0.9
        flat(m, x, 2.32, 0.7, 0.42, S.D - 0.42, 'sg_menu', 1, 3, 1)
    for wa, wb in S.wins:  # baskets and tiered trays
        n = max(1, int((wb - wa) / 0.52))
        q = (wb - wa) / n
        for k, (y, z, wood) in enumerate(
            ((0.18, S.st + 0.03, 'wd_oak'), (0.50, S.st + 0.24, 'wd_oak'), (0.62, S.st + 0.62, 'mt_brass'))
        ):
            for i in range(n):
                x = wa + i * q + 0.03
                t = q - 0.06
                m.bx((x, y, z), (x + t, y + 0.32, z + 0.018), wood, b=0.004)
                for lo, hi in (
                    ((x, y, z), (x + 0.012, y + 0.32, z + 0.06)),
                    ((x + t - 0.012, y, z), (x + t, y + 0.32, z + 0.06)),
                    ((x, y, z), (x + t, y + 0.012, z + 0.05)),
                ):
                    m.bx(lo, hi, wood, b=0.003)
                fill(
                    m,
                    'bread' if (i + k) % 3 else 'bun',
                    x + 0.02,
                    x + t - 0.02,
                    y + 0.02,
                    z + 0.02,
                    0.2,
                    0.28,
                    r,
                )
            if k:
                for x in np.linspace(wa + 0.04, wb - 0.04, n + 1):
                    m.bx((x - 0.01, y + 0.02, S.st), (x + 0.01, y + 0.04, z), 'wd_oak', b=0.002)
        k = int((wb - wa) / 0.12)
        x = wa + 0.06 + np.arange(k) * 0.12
        for j in range(0, k, 2):
            tube(
                m,
                [
                    (x[j], 0.72, S.st + 0.70),
                    (x[j] + 0.01, 0.73, S.st + 1.0),
                    (x[j] + 0.03, 0.72, S.st + 1.28),
                ],
                [0.022, 0.032, 0.018],
                ['br_a', 'br_c'][j % 4 // 2],
                8,
            )  # baguettes standing


def pharm(S):
    m, r = S.m, S.r
    panels(S, 3, 3, 1.2, 0.6, 'lm_cool', frame=True)
    walls(S, 2.1, 0.36, 6, ['box', 'box', 'bottle', 'box'], 'wd_white', y0=1.3)
    cx = (S.a + S.b) / 2
    for x in (cx - 1.1, cx + 0.5):
        for a in (0, 180):
            u = case(0.95, 1.35, 0.30, 4, ['box', 'box', 'jar'], 'wd_white', r)
            m.merge(
                u,
                rotz(a + 90),
                (x + 0.3 - (0 if a == 0 else -0.02), 2.0, 0.01) if a == 0 else (x + 0.32, 2.95, 0.01),
            )
    c = counter(2.6, 1.0, 0.5, 'wd_white', 'pl_grn', r)
    m.merge(c, None, (cx - 1.3, 4.2, 0.01))
    till(m, cx + 0.4, 4.4, 1.01)
    flat(m, cx, 2.45, 2.2, 0.275, S.D - 0.40, 'sign_pharm', 0, 1, 1)
    for wa, wb in S.wins:
        n = max(1, int((wb - wa) / 1.1))
        q = (wb - wa) / n
        for i in range(n):
            x = wa + (i + 0.5) * q
            m.bx((x - 0.44, 0.62, S.st), (x + 0.44, 0.66, 2.05), 'pl_white', b=0.005)
            bill(m, x - 0.21, 1.72, 0.61, [14, 6, 9, 7][i % 4], 0.56)
            bill(m, x + 0.21, 1.72, 0.61, [15, 9, 14, 10][i % 4], 0.56)
            for k, (y, h) in enumerate(((0.18, 0.10), (0.38, 0.28))):
                m.bx((x - 0.42, y, S.st), (x + 0.42, y + 0.2, S.st + h), 'pl_white', b=0.005)
                fill(m, 'box', x - 0.40, x + 0.40, y + 0.02, S.st + h, 0.24, 0.16, r)


def hard(S):
    m, r = S.m, S.r
    panels(S, 2, 3, 1.2, 0.3, 'lm_cool')
    walls(S, 2.1, 0.36, 5, ['tin', 'box', 'jar', 'toybox', 'box'], 'wd_ply', left=True)
    cx = (S.a + S.b) / 2
    u = case(1.9, 1.5, 0.35, 4, ['tin', 'tin', 'box', 'jar'], 'wd_ply', r)
    m.merge(u, None, (cx - 0.95, 2.3, 0.01))
    c = counter(1.8, 0.95, 0.55, 'wd_oak', 'wd_dark', r)
    m.merge(c, None, (cx - 0.9, 4.0, 0.01))
    till(m, cx + 0.5, 4.2, 0.96)

    def broom(x, y, z, L, col):
        tube(m, [(x, y, z + 0.12), (x + 0.02, y + 0.03, z + L)], 0.012, 'wd_ply', 7)
        m.bx((x - 0.14, y - 0.03, z + 0.09), (x + 0.14, y + 0.03, z + 0.13), 'wd_oak')
        m.bx((x - 0.135, y - 0.028, z), (x + 0.135, y + 0.028, z + 0.09), col, b=0.01)

    for wa, wb in S.wins:
        n = max(2, int((wb - wa) / 0.5))
        for i in range(n):
            x = wa + (i + 0.5) * (wb - wa) / n
            k = i % 4
            if k == 0:
                for t, c0 in ((0, 3), (1, 2), (2, 1)):
                    fill(
                        m,
                        'tin',
                        x - 0.09 * c0 - 0.02,
                        x + 0.09 * c0 + 0.02,
                        0.38,
                        S.st + t * 0.195,
                        0.22,
                        0.12,
                        r,
                    )
            elif k == 1:
                for t in range(4):
                    inst(m, BUCKET, [(x, 0.48, S.st + t * 0.07)], 1.0, 'mt_zinc')
            elif k == 2:
                broom(x - 0.06, 0.55, S.st, 1.35, 'pl_red')
                broom(x + 0.14, 0.5, S.st, 1.3, 'br_c')
            else:
                m.bx((x - 0.2, 0.3, S.st), (x + 0.2, 0.55, S.st + 0.2), 'pl_red', b=0.01)
                tube(
                    m,
                    [
                        (x - 0.12, 0.42, S.st + 0.2),
                        (x - 0.12, 0.42, S.st + 0.26),
                        (x + 0.12, 0.42, S.st + 0.26),
                        (x + 0.12, 0.42, S.st + 0.2),
                    ],
                    0.01,
                    'pl_black',
                    6,
                )
                fill(m, 'jar', x - 0.2, x + 0.2, 0.62, S.st, 0.2, 0.1, r)
        m.bx((wa + 0.06, 0.86, 1.25), (wb - 0.06, 0.88, 2.45), 'wd_ply', b=0.004)  # pegboard with tools
        k = int((wb - wa) / 0.13)
        C, H, M = [], [], []
        for i in range(k):
            x = wa + 0.14 + i * 0.13
            z = r.uniform(1.95, 2.3)
            L = r.uniform(0.12, 0.28)
            q = r.integers(4)
            C.append((x, 0.845, z - L / 2))
            H.append((0.012, 0.01, L / 2))
            M.append(['wd_oak', 'pl_red', 'pl_yel', 'pl_black'][q])
            C.append((x, 0.845, z + 0.02))
            H.append(((0.05, 0.022, 0.012, 0.06)[q], 0.012, (0.018, 0.05, 0.09, 0.02)[q]))
            M.append('mt_steel')
            C.append((x, 0.845, 1.55))
            H.append((0.03, 0.012, r.uniform(0.06, 0.16)))
            M.append(['mt_steel', 'pl_red', 'mt_zinc', 'pl_blue'][r.integers(4)])
        boxes(m, C, H, M, b=0.004)
        lx = wb - 0.32
        for s in (0, 0.34):
            tube(m, [(lx - s * 0.9, 0.30, S.st), (lx - s * 0.9 + 0.0, 0.62, 2.35)], 0.016, 'mt_steel', 6)
        for t in np.linspace(0.08, 0.92, 8):
            p = np.array([lx, 0.30 + 0.32 * t, S.st + (2.35 - S.st) * t])
            tube(m, [p, p - [0.306, 0, 0]], 0.012, 'mt_steel', 6, cap=False)


def hard_out(S):
    m, r = S.m, S.r
    a, b = S.outx
    x = a + 0.2
    for t in range(5):
        inst(m, BUCKET, [(x, -0.35, t * 0.06)], 1.15, 'mt_zinc')
    lathe(m, [(0.001, 0.0), (0.17, 0), (0.21, 0.42), (0.215, 0.43)], 'pl_black', 20, c=(x + 0.55, -0.38, 0))
    for k in range(6):
        a_ = k * 1.05
        q = np.array([x + 0.55 + 0.09 * np.cos(a_), -0.38 + 0.09 * np.sin(a_), 0.05])
        e = q + [0.13 * np.cos(a_), 0.10 * np.sin(a_) + 0.06, 1.25]
        tube(m, [q, e], 0.012, 'wd_ply', 6)
        m.bx(
            (-0.13, -0.025, -0.03),
            (0.13, 0.025, 0.06),
            ['pl_red', 'br_c', 'pl_blue'][k % 3],
            t=tuple(e),
            R=rotz(k * 37),
        )


def toy(S):
    m, r = S.m, S.r
    panels(S, 3, 2, 1.2, 0.3, 'lm_cool')
    walls(S, 2.0, 0.38, 5, ['toybox', 'toy', 'toybox', 'toy', 'toybox'], 'wd_white')
    cx = (S.a + S.b) / 2
    globes(S, [(cx - 1, 1.4), (cx, 1.4), (cx + 1, 1.4)], 2.25, shade='pl_yel')
    m.bx((cx - 0.8, 2.2, 0.55), (cx + 0.8, 3.0, 0.60), 'pl_red', b=0.012)
    for a in (-1, 1):
        for y in (2.27, 2.93):
            m.bx((cx + a * 0.74 - 0.03, y - 0.03, 0), (cx + a * 0.74 + 0.03, y + 0.03, 0.55), 'pl_red')
    fill(m, 'toy', cx - 0.75, cx + 0.75, 2.3, 0.60, 0.4, 0.3, r)
    fill(m, 'toy', cx - 0.75, cx + 0.75, 2.65, 0.60, 0.4, 0.3, r)
    c = counter(1.5, 0.9, 0.5, 'pl_blue', 'wd_white', r)
    m.merge(c, None, (cx - 0.75, 4.1, 0.01))
    till(m, cx + 0.4, 4.3, 0.91)
    for wa, wb in S.wins:
        L = wb - wa
        m.bx((wa + 0.05, 0.60, S.st), (wb - 0.05, 0.88, S.st + 0.30), 'pl_yel', b=0.008)
        n = int(L / 0.36)
        for i in range(n):
            teddy(
                m,
                (wa + 0.25 + i * (L - 0.4) / max(1, n - 1), 0.76, S.st + 0.30),
                r.uniform(1.0, 1.7),
                r,
                ['fur', 'br_c', 'cl_cam', 'bk_e'][r.integers(4)],
            )
        x = wa + 0.35  # wooden train
        for k in range(min(4, int(L / 0.3))):
            m.bx(
                (x - 0.1, 0.27, S.st + 0.05),
                (x + 0.1, 0.37, S.st + 0.15 if k else S.st + 0.12),
                TOY[k % 4],
                b=0.008,
            )
            if k == 0:
                m.bx((x + 0.02, 0.27, S.st + 0.12), (x + 0.1, 0.37, S.st + 0.23), 'pl_red', b=0.008)
                lathe(
                    m,
                    [(0.018, S.st + 0.12), (0.018, S.st + 0.19), (0.025, S.st + 0.20)],
                    'pl_black',
                    10,
                    c=(x - 0.06, 0.32, 0),
                )
            for dx in (-0.06, 0.06):
                lathe(
                    m,
                    [(0.001, -0.065), (0.033, -0.065), (0.033, 0.065), (0.001, 0.065)],
                    'pl_black',
                    14,
                    axis='y',
                    c=(x + dx, 0.32, S.st + 0.034),
                )
            x += 0.24
        bx = x + 0.1
        if bx < wb - 0.6:  # alphabet blocks
            q = np.array(
                [
                    (0, 0, 0),
                    (0.09, 0.01, 0),
                    (0.18, -0.01, 0),
                    (0.045, 0, 0.085),
                    (0.135, 0, 0.085),
                    (0.09, 0, 0.17),
                ]
            )
            boxes(
                m, q + [bx, 0.33, S.st + 0.0425], 0.042, [TOY[i] for i in (0, 1, 2, 3, 0, 1)], b=0.005, R=None
            )
            sphere(m, (bx + 0.45, 0.35, S.st + 0.11), 0.11, 'pl_red', n=14)
        # kites and a model aeroplane on threads
        for i, x in enumerate(np.linspace(wa + 0.5, wb - 0.5, max(1, int(L / 0.9)))):
            z = S.zt - 0.62 + 0.12 * (i % 2)
            s = 0.24
            v = np.array(
                [
                    (x, 0.42, z + s * 1.1),
                    (x - s * 0.75, 0.40, z + s * 0.25),
                    (x, 0.42, z - s),
                    (x + s * 0.75, 0.40, z + s * 0.25),
                ]
            )
            col = TOY[i % 4], TOY[(i + 2) % 4]
            for f, cc in (((0, 1, 3), col[0]), ((1, 2, 3), col[1])):
                m.add(v, [f, f[::-1]], cc)
            cable(m, (x, 0.42, S.zt), (x, 0.42, z + s), 0, 'paper', 0.002)
            cable(m, (x, 0.42, z - s), (x + 0.12, 0.42, z - s - 0.35), 0.05, 'pl_red', 0.005)


def rec(S):
    m, r = S.m, S.r
    cx = (S.a + S.b) / 2
    stripl(S, S.a + 0.3, S.b - 0.3, 4.6, 0.16, 'lm_warm')
    stripl(S, S.a + 0.3, S.b - 0.3, 3.0, 0.16, 'lm_warm')
    stripl(S, S.a + 0.3, S.b - 0.3, 1.5, 0.14, 'lm_warm')
    globes(S, [(cx - 1.4, 2.0), (cx + 1.4, 2.0), (cx, 3.2)], 2.15, shade='pl_red')
    for i in range(int((S.b - S.a - 0.3) / 0.36)):
        for j in range(4):
            flat(
                m,
                S.a + 0.35 + i * 0.36,
                1.05 + j * 0.36,
                0.31,
                0.31,
                S.D - 0.03,
                'sg_lps',
                r.integers(24),
                6,
                4,
            )

    def bins(n):
        q = K()
        w = n * 0.36
        q.bx((0, 0, 0.55), (w, 0.75, 0.60), 'wd_ply', b=0.004)
        q.bx((0, 0, 0.60), (w, 0.018, 0.82), 'wd_ply', b=0.004)
        q.bx((0, 0.73, 0.60), (w, 0.75, 0.90), 'wd_ply', b=0.004)
        for i in range(n + 1):
            q.bx(
                (min(i * 0.36, w - 0.015), 0.0, 0.60),
                (min(i * 0.36, w - 0.015) + 0.015, 0.75, 0.82),
                'wd_ply',
                b=0.003,
            )
        for a in (0.03, w - 0.09):
            for y in (0.04, 0.65):
                q.bx((a, y, 0), (a + 0.05, y + 0.05, 0.55), 'wd_ply')
        for i in range(n):
            k = 28
            y = 0.05 + np.arange(k) * 0.022
            boxes(
                q,
                np.zeros((k, 3)),
                (0.157, 0.0015, 0.157),
                [BK[j] for j in r.integers(9, size=k)],
                R=rx(np.full(k, -0.22)),
                t=np.stack([np.full(k, i * 0.36 + 0.187), y, np.full(k, 0.60 + 0.16)], 1),
                rnd=r,
            )
            s = K()
            flat(s, 0, 0, 0.314, 0.314, 0, 'sg_lps', r.integers(24), 6, 4)
            q.merge(s, rotx(-12.6), (i * 0.36 + 0.187, 0.044, 0.76))
        return q

    m.merge(bins(6), None, (cx - 1.08, 2.3, 0.01))
    put(S, bins(7), 'L', 1.5, 2.52, 0.75)
    put(S, bins(7), 'R', 1.5, 2.52, 0.75)
    for i in range(7):
        for j in range(2):
            y = 1.6 + i * 0.36
            z = 1.35 + j * 0.36
            k = r.integers(24)
            pic(
                m,
                (S.a + 0.03, y, z),
                (S.a + 0.03, y + 0.31, z),
                (S.a + 0.03, y + 0.31, z + 0.31),
                (S.a + 0.03, y, z + 0.31),
                'sg_lps',
                k,
                6,
                4,
            )
            k = r.integers(24)
            pic(
                m,
                (S.b - 0.03, y + 0.31, z),
                (S.b - 0.03, y, z),
                (S.b - 0.03, y, z + 0.31),
                (S.b - 0.03, y + 0.31, z + 0.31),
                'sg_lps',
                k,
                6,
                4,
            )
    c = counter(1.7, 1.0, 0.55, 'wd_dark', 'pl_black', r)
    m.merge(c, None, (cx - 0.85, 4.2, 0.01))
    till(m, cx + 0.5, 4.4, 1.01)
    for wa, wb in S.wins:
        n = int((wb - wa - 0.2) / 0.40)
        for j in range(4):
            z = 1.0 + j * 0.39
            for i in range(n):
                if r.uniform() < 0.86:
                    x = wa + 0.1 + (i + 0.5) * (wb - wa - 0.2) / n
                    flat(
                        m,
                        x,
                        z,
                        0.31,
                        0.31,
                        0.34 + 0.02 * r.uniform(),
                        'sg_lps',
                        r.integers(24),
                        6,
                        4,
                        r.normal() * 0.02,
                    )
            cable(m, (wa + 0.05, 0.36, z + 0.17), (wb - 0.05, 0.36, z + 0.17), 0.012, 'mt_steel', 0.002)
        for x in np.linspace(wa + 0.45, wb - 0.45, 2):  # turntables
            m.bx((x - 0.21, 0.25, S.st), (x + 0.21, 0.60, S.st + 0.09), 'wd_dark', b=0.01)
            lathe(
                m,
                [(0.001, S.st + 0.105), (0.148, S.st + 0.105), (0.15, S.st + 0.10), (0.15, S.st + 0.09)],
                'pl_black',
                28,
                c=(x - 0.04, 0.42, 0),
            )
            lathe(m, [(0.001, S.st + 0.107), (0.05, S.st + 0.107)], 'pl_red', 16, c=(x - 0.04, 0.42, 0))
            tube(
                m,
                [
                    (x + 0.15, 0.55, S.st + 0.13),
                    (x + 0.15, 0.40, S.st + 0.13),
                    (x + 0.08, 0.33, S.st + 0.115),
                ],
                0.005,
                'mt_steel',
                6,
            )


def clea(S):
    m, r = S.m, S.r
    panels(S, 3, 2, 1.2, 0.3, 'lm_cool')
    cx = (S.a + S.b) / 2
    c = counter(S.b - S.a - 1.6, 1.0, 0.6, 'wd_blue', 'wd_white', r)
    m.merge(c, None, (S.a + 0.2, 1.9, 0.01))
    till(m, cx, 2.1, 1.01)
    cm = ['cl_navy', 'cl_grey', 'cl_wht', 'cl_cam', 'cl_red', 'cl_blu', 'cl_wht', 'cl_pat', 'cl_grn']
    for y, z in ((3.0, 1.95), (3.9, 2.05), (4.6, 2.05)):  # rails of finished garments
        tube(m, [(S.a + 0.1, y, z + 0.07), (cx, y, z + 0.07), (S.b - 0.1, y, z + 0.07)], 0.014, 'mt_steel', 8)
        n = int((S.b - S.a - 0.5) / 0.13)
        x = S.a + 0.25 + np.arange(n) * 0.13 + r.normal(size=n) * 0.02
        inst(
            m,
            COAT,
            np.stack([x, np.full(n, y), np.full(n, z)], 1),
            np.stack([np.ones(n), np.ones(n), r.uniform(0.8, 1.25, n)], 1),
            [cm[i] for i in r.integers(9, size=n)],
            rz(np.pi / 2 + r.normal(size=n) * 0.12),
        )
    m.bx((S.b - 1.15, 4.7, 0), (S.b - 0.15, S.D - 0.02, 1.7), 'mt_steel', b=0.02)
    lathe(
        m,
        [(0.27, -0.02), (0.30, -0.04), (0.33, -0.02), (0.33, 0.0)],
        'pl_black',
        28,
        axis='y',
        c=(S.b - 0.65, 4.7, 1.0),
    )
    lathe(m, [(0.001, -0.015), (0.27, -0.015)], 'bt_clr', 28, axis='y', c=(S.b - 0.65, 4.7, 1.0), crease=80)
    for wa, wb in S.wins:
        n = max(2, int((wb - wa) / 0.62))
        tube(
            m,
            [(wa + 0.05, 0.5, 2.22), ((wa + wb) / 2, 0.5, 2.22), (wb - 0.05, 0.5, 2.22)],
            0.012,
            'mt_steel',
            6,
        )
        for i in range(n):
            x = wa + (i + 0.5) * (wb - wa) / n
            inst(
                m,
                COAT,
                [(x, 0.5, 2.12)],
                np.array([1, 1, 1.15]) if i % 2 else 1.0,
                cm[[2, 0, 7, 3, 5][i % 5]],
                rz([r.normal() * 0.25]),
            )
            t = np.linspace(-0.3, 3.4, 10)
            tube(
                m,
                np.stack([x + 0.03 * np.cos(t), 0 * t + 0.5, 2.18 + 0.03 * np.sin(t)], 1),
                0.003,
                'mt_steel',
                4,
                cap=False,
            )
            tube(m, [(x - 0.16, 0.5, 2.085), (x, 0.5, 2.145), (x + 0.16, 0.5, 2.085)], 0.005, 'wd_oak', 5)
        fill(m, 'cloth', wa + 0.1, wb - 0.1, 0.35, S.st, 0.3, 0.3, r)
        bill(m, wb - 0.35, 1.35, 0.17, 14, 0.5)


def bikes(S):
    m, r = S.m, S.r
    panels(S, 3, 2, 1.2, 0.3, 'lm_cool')
    cx = (S.a + S.b) / 2
    walls(S, 2.0, 0.36, 4, ['box', 'helmet', 'jar', 'helmet'], 'wd_ply', left=False)
    c = counter(1.8, 0.95, 0.6, 'wd_ply', 'wd_oak', r)
    m.merge(c, None, (cx - 0.9, 3.9, 0.01))
    till(m, cx + 0.5, 4.1, 0.96)
    fr = ['pl_red', 'pl_blue', 'bk_d', 'pl_yel', 'pl_black', 'bk_i']
    for i in range(3):
        bike(m, fr[i], rotz(90 if i else 78), (S.a + 0.55 + i * 0.62, 1.7, 0.01))
    for i in range(int((S.b - S.a - 1) / 0.75)):  # wheels hung from the ceiling
        c0 = np.array([S.a + 0.8 + i * 0.75, 2.5, S.zt - 0.38])
        t = np.linspace(0, 2 * np.pi, 33)
        tube(m, c0 + np.stack([0.33 * np.cos(t), 0 * t, 0.33 * np.sin(t)], 1), 0.016, 'rubber', 6, cap=False)
        tube(
            m, c0 + np.stack([0.31 * np.cos(t), 0 * t, 0.31 * np.sin(t)], 1), 0.009, 'mt_steel', 5, cap=False
        )
        [
            tube(
                m,
                [c0, c0 + [0.3 * np.cos(k * 0.5236), 0, 0.3 * np.sin(k * 0.5236)]],
                0.0014,
                'mt_steel',
                3,
                cap=False,
            )
            for k in range(12)
        ]
    for wa, wb in S.wins:
        k = max(1, int((wb - wa) / 1.75))
        for i in range(k):
            x = wa + (i + 0.5) * (wb - wa) / k
            bike(m, fr[(i + 3) % 6], rotz(r.normal() * 4), (x - 0.51, 0.42, S.st + 0.02))
            bill(m, x + 0.55, 1.75, 0.80, 8, 0.42)
        cable(m, (wa + 0.05, 0.6, 2.2), (wb - 0.05, 0.6, 2.2), 0.15, 'mt_steel', 0.003)
        n = int((wb - wa) / 0.5)
        for i in range(n):
            x = wa + 0.25 + i * 0.5
            inst(
                m,
                COAT,
                [(x, 0.7, 2.15)],
                np.array([0.85, 0.9, 0.62]),
                ['pl_yel', 'cl_red', 'cl_blu', 'flw_o'][i % 4],
                rz([r.normal() * 0.3]),
                uv=[(0.5, 0.5)],
            )


def bar(S):
    m, r = S.m, S.r
    cx = (S.a + S.b) / 2
    L = S.b - S.a
    c = counter(L * 0.7, 1.08, 0.55, 'wd_dark', 'wd_oak', r)
    x0 = S.a + 0.3
    m.merge(c, None, (x0, 3.5, 0.01))
    tube(m, [(x0, 3.42, 0.2), (x0 + L * 0.35, 3.42, 0.2), (x0 + L * 0.7, 3.42, 0.2)], 0.02, 'mt_brass', 8)
    m.bx((S.a + 0.2, S.D - 0.05, 1.0), (S.b - 0.2, S.D - 0.02, 2.45), 'mirror', b=0)
    for k in range(3):
        zz = 1.05 + k * 0.45
        m.bx((S.a + 0.2, S.D - 0.32, zz), (S.b - 0.2, S.D - 0.05, zz + 0.03), 'wd_dark', b=0.005)
        fill(m, 'bottle', S.a + 0.25, S.b - 0.25, S.D - 0.30, zz + 0.03, 0.38, 0.2, r)
        quad(
            m,
            (S.a + 0.25, S.D - 0.1, zz - 0.004),
            (S.a + 0.25, S.D - 0.14, zz - 0.004),
            (S.b - 0.25, S.D - 0.14, zz - 0.004),
            (S.b - 0.25, S.D - 0.1, zz - 0.004),
            'lm_warm',
        )
    for k in range(5):
        x = x0 + 0.8 + k * 0.14
        tube(
            m,
            [(x, 3.6, 1.08), (x, 3.6, 1.28), (x, 3.56, 1.42)],
            [0.014, 0.012, 0.018],
            'mt_brass' if k % 2 else 'wd_dark',
            8,
        )
    globes(S, [(x0 + 0.4 + i * (L * 0.7 - 0.8) / 3, 3.6) for i in range(4)], 1.98, 0.10)
    globes(S, [(cx - 1.4, 1.7), (cx + 1.4, 1.7)], 2.05, 0.12)
    stripl(S, S.a + 0.3, S.b - 0.3, 2.4, 0.12, 'lm_warm')
    for i in range(5):
        stool(m, x0 + 0.4 + i * (L * 0.7 - 0.8) / 4, 3.05)
    for x in (S.a + 0.8, cx, S.b - 0.8):
        table(m, x, 1.75, top='wd_dark')
        chair(m, x - 0.55, 1.8, 90)
        chair(m, x + 0.55, 1.7, -90)
        lathe(m, [(0.03, 0.74), (0.035, 0.75), (0.035, 0.84), (0.033, 0.84)], 'bt_red', 10, c=(x, 1.75, 0))
    for wa, wb in S.wins:  # half curtain on a brass rail, lanterns above
        z = S.st + 0.75
        tube(
            m,
            [(wa + 0.02, 0.2, z + 0.02), ((wa + wb) / 2, 0.2, z + 0.02), (wb - 0.02, 0.2, z + 0.02)],
            0.012,
            'mt_brass',
            8,
        )
        S.drape(m, wa + 0.04, wb - 0.04, S.st + 0.02, z, 0.2, 'cl_red')
        n = max(1, int((wb - wa) / 1.1))
        for i in range(n):
            x = wa + (i + 0.5) * (wb - wa) / n
            z = S.zt - 0.72
            m.bx((x - 0.085, 0.335, z), (x + 0.085, 0.505, z + 0.02), 'pl_black')
            m.bx((x - 0.085, 0.335, z + 0.26), (x + 0.085, 0.505, z + 0.28), 'pl_black')
            sphere(m, (x, 0.42, z + 0.12), 0.055, 'lm_globe', n=9)
            cable(m, (x, 0.42, S.zt), (x, 0.42, z + 0.33), 0)
            for a in (-0.075, 0.075):
                for b in (0.345, 0.495):
                    m.bx((x + a - 0.006, b - 0.006, z), (x + a + 0.006, b + 0.006, z + 0.27), 'pl_black', b=0)
            m.add(
                [
                    (x - 0.09, 0.33, z + 0.28),
                    (x + 0.09, 0.33, z + 0.28),
                    (x + 0.09, 0.51, z + 0.28),
                    (x - 0.09, 0.51, z + 0.28),
                    (x, 0.42, z + 0.36),
                ],
                [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
                'pl_black',
            )
        flat(m, wa + 0.36, 1.72, 0.5, 0.5, 0.15, 'sg_menu', 2, 3, 1)
        if wb - wa > 2:
            bill(m, wb - 0.35, 1.75, 0.15, 3, 0.55)


def hall(S):
    m, r = S.m, S.r
    panels(S, 6, 2, 1.2, 0.6, 'lm_cool')
    for x in np.arange(S.a + 1, S.b - 0.5, 3.2):
        frame(m, x, 1.6, 0.8, 1.1, S.D - 0.02, 0, r.integers(16), 8, 2)
        chair(m, x + 1, 4.8, 0)
        chair(m, x + 1.5, 4.8, 0)
    for wa, wb in S.wins:
        for x in np.arange(wa + 0.5, wb - 0.4, 1.6):
            plant(m, (x, 0.45, S.st), r, 2.2, 'pl_white', 60)
            bill(m, x + 0.75, 1.5, 0.17, r.integers(16), 0.42)


# interior style: wall, floor, function, stall-riser style, small-paned transom, outside display
KIND = dict(
    sign_books=('wl_green', 'fl_oak', books, 'panel', True, None),
    sign_coffee=('wl_cream', 'fl_oak', coffee, 'panel', False, None),
    sign_groc=('wl_cream', 'fl_grey', groc, 'tile', False, groc_out),
    sign_flor=('wl_white', 'fl_grey', flor, 'panel', True, flor_out),
    sign_opt=('wl_white', 'fl_grey', opt, 'plain', False, None),
    sign_bakery=('wl_white', 'fl_check', bakery, 'tile', True, None),
    sign_pharm=('wl_white', 'fl_grey', pharm, 'plain', False, None),
    sign_hard=('wl_yel', 'fl_dark', hard, 'panel', False, hard_out),
    sign_toy=('wl_blue', 'fl_oak', toy, 'panel', True, None),
    sign_rec=('wl_red', 'fl_dark', rec, 'plain', False, None),
    sign_clea=('wl_white', 'fl_grey', clea, 'plain', False, None),
    sign_bike=('wl_cream', 'fl_grey', bikes, 'panel', False, None),
    sign_bar=('wl_dark', 'fl_dark', bar, 'panel', True, None),
    sign_street=('wl_cream', 'fl_check', hall, 'panel', True, None),
)


class Shop:
    pass


def interior(m, S, sign):
    """room shell, fittings and stock"""
    wall, floor, fn = KIND[sign][:3]
    a, b, D, zt = S.a, S.b, S.D, S.zt
    y = 0.13
    Q = lambda *q, mat: quad(m, *q, mat)
    Q((a, D, 0), (b, D, 0), (b, D, zt), (a, D, zt), mat=wall)
    Q((a, y, 0), (a, D, 0), (a, D, zt), (a, y, zt), mat=wall)
    Q((b, D, 0), (b, y, 0), (b, y, zt), (b, D, zt), mat=wall)
    Q((a, y, zt), (a, D, zt), (b, D, zt), (b, y, zt), mat='wl_ceil')
    quad(
        m, (a, D, 0.01), (a, y, 0.01), (b, y, 0.01), (b, D, 0.01), floor, uv=[(D, a), (y, a), (y, b), (D, b)]
    )
    for lo, hi in (
        ((a, D - 0.015, 0.01), (b, D, 0.13)),
        ((a, y, 0.01), (a + 0.015, D, 0.13)),
        ((b - 0.015, y, 0.01), (b, D, 0.13)),
    ):
        m.bx(lo, hi, 'wd_white', b=0.004)
    for wa, wb in S.wins:
        stripl(
            S,
            wa + 0.1,
            wb - 0.1,
            0.62,
            0.09,
            (
                'lm_warm'
                if sign not in ('sign_pharm', 'sign_opt', 'sign_clea', 'sign_hard', 'sign_groc')
                else 'lm_cool'
            ),
        )
    fn(S)


SH = {
    "sign_books": ["book0", "book1", "book2", "book3"],
    "sign_flor": ["flor0", "flor1"],
    "sign_groc": ["veg0", "veg1", "jar0"],
    "sign_bakery": ["bread0", "bread1"],
    "sign_coffee": ["jar0", "jar1", "bread0"],
    "sign_opt": ["glas0", "glas1"],
    "sign_pharm": ["pack0", "pack1"],
    "sign_hard": ["tool0", "tool1"],
    "sign_bike": ["tool0", "tool1"],
    "sign_toy": ["pack0", "toy0"],
    "sign_bar": ["bott0", "bott1"],
    "sign_rec": ["reco0", "reco1"],
    "sign_clea": ["clot0", "clot1"],
    "sign_street": ["wall0", "wall1"],
}


def simple(m, S, sign):
    """distant shops: painted shelves and a few blocks"""
    wall, floor = KIND[sign][:2]
    a, b, D, zt, r = S.a, S.b, S.D, S.zt, S.r
    y = 0.13
    quad(m, (a, D, 0), (b, D, 0), (b, D, zt), (a, D, zt), wall)
    quad(m, (a, y, 0), (a, D, 0), (a, D, zt), (a, y, zt), wall)
    quad(m, (b, D, 0), (b, y, 0), (b, y, zt), (b, D, zt), wall)
    quad(m, (a, y, zt), (a, D, zt), (b, D, zt), (b, y, zt), 'wl_ceil')
    quad(m, (a, D, 0.01), (a, y, 0.01), (b, y, 0.01), (b, D, 0.01), floor)
    panels(S, 3, 2, 1.2, 0.6, 'lm_cool', frame=False)
    k = max(1, int((b - a) // 2.1))
    for i in range(k):
        x = a + 0.1 + i * 2.1
        quad(
            m,
            (x, D - 0.05, 0.2),
            (x + 2, D - 0.05, 0.2),
            (x + 2, D - 0.05, 2.2),
            (x, D - 0.05, 2.2),
            'shelf_' + str(r.choice(SH[sign])),
            uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
        )
    for s, q in ((a + 0.05, 1), (b - 0.05, -1)):
        A, B = ((s, 1.2, 0.2), (s, 4.8, 0.2)) if q > 0 else ((s, 4.8, 0.2), (s, 1.2, 0.2))
        up = np.array([0, 0, 2.0])
        quad(
            m,
            A,
            B,
            np.array(B) + up,
            np.array(A) + up,
            'shelf_' + str(r.choice(SH[sign])),
            uv=[(0, 0), (1.6, 0), (1.6, 1), (0, 1)],
        )
    for wa, wb in S.wins:
        n = int((wb - wa) / 0.3)
        h = r.uniform(0.1, 0.5, n)
        boxes(
            m,
            np.stack([wa + 0.15 + np.arange(n) * 0.3, r.uniform(0.3, 0.7, n), S.st + h / 2], 1),
            np.stack([r.uniform(0.06, 0.14, n), 0 * n + np.full(n, 0.08), h / 2], 1),
            [TOY[i] for i in r.integers(len(TOY), size=n)],
            rnd=r,
        )
        for x in (wa + 0.4, wb - 0.4):
            bill(m, x, 1.6, 0.15, r.integers(16), 0.5)


def shopfront(m, x0, x1, H, paint, sign, awn, r, detail, drape, no=0, doorleft=None, outlim=None):
    """whole ground floor between x0 and x1 up to the fascia top H"""
    w = x1 - x0
    fh = 0.62
    zt = H - fh - 0.12
    p = 0.24
    door = 0.95
    bx = m.bx
    riser, small, outside = KIND[sign][3:]
    st = {'tile': 0.46, 'panel': 0.50, 'plain': 0.34}[riser]
    for a in (x0, x1 - p):  # pilasters: plinth, sunk panel, necking, scrolled bracket
        c = a + p / 2
        bx((a, -0.10, 0), (a + p, 0.12, H), paint, b=0.012)
        bx((a - 0.025, -0.135, 0), (a + p + 0.025, 0.1, 0.26), paint, b=0.012)
        mould(m, a - 0.02, a + p + 0.02, ogee(-0.10, 0.26, 0.03, 0.05), paint)
        for lo, hi in (
            ((a + 0.035, 0.42), (a + 0.06, zt - 0.12)),
            ((a + p - 0.06, 0.42), (a + p - 0.035, zt - 0.12)),
            ((a + 0.06, 0.42), (a + p - 0.06, 0.445)),
            ((a + 0.06, zt - 0.145), (a + p - 0.06, zt - 0.12)),
        ):
            bx((lo[0], -0.112, lo[1]), (hi[0], -0.09, hi[1]), paint, b=0.008)
        bx((a - 0.02, -0.125, zt - 0.04), (a + p + 0.02, 0.1, zt + 0.02), paint, b=0.012)
        t = np.linspace(0, 1, 14)
        y = -0.12 - 0.20 * (t**1.6) - 0.018 * np.sin(t * np.pi * 2)
        prof = np.stack([y, zt + 0.02 + t * (H - zt - 0.10)], 1)
        prof = np.vstack([[0.0, zt + 0.02], prof, [0.0, H - 0.08]])
        mould(m, a + 0.03, a + p - 0.03, prof, paint)
        bx((a - 0.02, -0.335, H - 0.08), (a + p + 0.02, 0.1, H), paint, b=0.012)
    bx((x0 + p, -0.05, zt), (x1 - p, 0.12, H), paint, b=0.006)
    sw = min(w - 2 * p - 0.3, 5.0)
    cx = (x0 + x1) / 2
    sh = min(fh * 0.86, sw / 8)
    zc = H - fh / 2 - 0.08
    fa, fb, fz0, fz1 = x0 + p + 0.04, x1 - p - 0.04, zc - 0.255, zc + 0.255
    quad(
        m,
        (cx - sw / 2, -0.056, zc - sh / 2),
        (cx + sw / 2, -0.056, zc - sh / 2),
        (cx + sw / 2, -0.056, zc + sh / 2),
        (cx - sw / 2, -0.056, zc + sh / 2),
        sign,
        uv=[(0.001, 0.001), (0.999, 0.001), (0.999, 0.999), (0.001, 0.999)],
    )
    for lo, hi in (
        ((fa, fz0), (fb, fz0 + 0.03)),
        ((fa, fz1 - 0.03), (fb, fz1)),
        ((fa, fz0 + 0.03), (fa + 0.03, fz1 - 0.03)),
        ((fb - 0.03, fz0 + 0.03), (fb, fz1 - 0.03)),
    ):
        bx((lo[0], -0.075, lo[1]), (hi[0], -0.045, hi[1]), paint, b=0.012)
    mould(m, x0 - 0.01, x1 + 0.01, ogee(-0.05, H - 0.10, 0.20, 0.17), paint)
    m.add(
        [(x0, -0.25, H + 0.072), (x1, -0.25, H + 0.072), (x1, 0.02, H + 0.13), (x0, 0.02, H + 0.13)],
        [[0, 1, 2], [0, 2, 3]],
        'st_lead',
    )
    a, b = x0 + p, x1 - p
    S = Shop()
    S.m, S.a, S.b, S.D, S.zt, S.st, S.r, S.drape = m, a, b, 5.5, zt, st, r, drape
    if w > 12:
        da = cx - door / 2
        S.wins = [(a, da - 0.06), (da + door + 0.06, b)]
    else:
        left = r.uniform() < 0.5 if doorleft is None else doorleft
        da = a + 0.10 if left else b - door - 0.10
        S.wins = [(da + door + 0.06, b)] if left else [(a, da - 0.06)]
    left = da < cx
    S.door = (da, da + door)
    tr = zt - 0.52
    for wa, wb in S.wins:
        if riser == 'tile':  # glazed brick stall riser
            bx((wa, 0.0, 0), (wb, 0.14, st), paint, b=0.004)
            nx = max(1, int((wb - wa) / 0.152))
            X, Z = np.meshgrid(np.arange(nx), np.arange(5), indexing='ij')
            q = (wb - wa) / nx
            k = X.size
            boxes(
                m,
                np.stack(
                    [wa + (X.ravel() + 0.5) * q, np.full(k, -0.002), 0.06 + Z.ravel() * 0.078 + 0.036], 1
                ),
                (q / 2 - 0.0025, 0.007, 0.036),
                paint if paint != 'st_navy' else 'st_white',
                b=0.003,
            )
        else:
            bx((wa, 0.0, 0), (wb, 0.14, st), paint, b=0.004)
            if riser == 'panel':
                n = max(1, round((wb - wa) / 1.0))
                q = (wb - wa) / n
                for i in range(n):
                    u, v = wa + i * q + 0.07, wa + (i + 1) * q - 0.07
                    for lo, hi in (
                        ((u, 0.13), (v, 0.155)),
                        ((u, st - 0.095), (v, st - 0.07)),
                        ((u, 0.155), (u + 0.025, st - 0.095)),
                        ((v - 0.025, 0.155), (v, st - 0.095)),
                    ):
                        bx((lo[0], -0.016, lo[1]), (hi[0], 0.004, hi[1]), paint, b=0.008)
            bx((wa, -0.02, 0), (wb, 0.02, 0.09), paint, b=0.008)
        mould(
            m,
            wa,
            wb,
            [
                (0.02, st - 0.005),
                (-0.045, st - 0.005),
                (-0.06, st + 0.005),
                (-0.066, st + 0.02),
                (-0.06, st + 0.035),
                (-0.045, st + 0.045),
                (0.05, st + 0.062),
                (0.05, st + 0.0),
            ],
            paint,
        )  # sill nosing
        n = max(1, round((wb - wa) / 1.45))
        xs = np.linspace(wa, wb, n + 1)
        z0 = st + 0.05
        for i, x in enumerate(xs):
            bx((x - 0.028, 0.012, z0), (x + 0.028, 0.10, zt), paint, b=0.012)
            if 0 < i < n:
                tube(
                    m,
                    [(x, 0.006, z0), (x, 0.006, (z0 + tr) / 2), (x, 0.006, tr)],
                    0.017,
                    paint,
                    10,
                    cap=False,
                )
        bx((wa, 0.005, tr - 0.03), (wb, 0.10, tr + 0.03), paint, b=0.012)
        bx((wa, 0.012, zt - 0.05), (wb, 0.10, zt), paint, b=0.012)
        bx((wa, 0.012, z0 - 0.01), (wb, 0.10, z0 + 0.035), paint, b=0.012)
        for xa, xb in zip(xs, xs[1:]):
            t = r.uniform(-0.003, 0.003, 4)
            quad(
                m,
                (xa, 0.05 + t[0], z0),
                (xb, 0.05 + t[1], z0),
                (xb, 0.05 + t[1], tr),
                (xa, 0.05 + t[0], tr),
                'st_glass',
            )
            if small:  # little panes above the transom, each set very slightly differently
                k = max(2, round((xb - xa) / 0.24))
                e = np.linspace(xa, xb, k + 1)
                zz = [tr, (tr + zt) / 2, zt]
                for u in e[1:-1]:
                    bx((u - 0.009, 0.03, tr), (u + 0.009, 0.07, zt), paint, b=0.005)
                bx((xa, 0.03, zz[1] - 0.009), (xb, 0.07, zz[1] + 0.009), paint, b=0.005)
                for u, v in zip(e, e[1:]):
                    for z1, z2 in zip(zz, zz[1:]):
                        t = r.uniform(-0.0022, 0.0022, 4)
                        quad(
                            m,
                            (u, 0.05 + t[0], z1),
                            (v, 0.05 + t[1], z1),
                            (v, 0.05 + t[2], z2),
                            (u, 0.05 + t[3], z2),
                            'st_glass',
                        )
            else:
                quad(
                    m,
                    (xa, 0.05 + t[2], tr),
                    (xb, 0.05 + t[3], tr),
                    (xb, 0.05 + t[3], zt),
                    (xa, 0.05 + t[2], zt),
                    'st_glass',
                )
        bx((wa, 0.14, st - 0.06), (wb, 0.95, st), 'wd_oak', b=0.008)
        bx((wa, 0.90, 0), (wb, 0.95, st - 0.06), 'wd_white', b=0)
    # recessed doorway
    Y = 0.62
    hinge = da if left else da + door
    open_ = sign in ('sign_groc', 'sign_flor')
    dh = 2.10
    for x in (da - 0.06, da + door):
        bx((x, 0.0, 0), (x + 0.06, 0.70, zt), paint, b=0.012)
    bx((da, Y - 0.02, dh), (da + door, Y + 0.07, dh + 0.07), paint, b=0.01)
    bx((da, Y - 0.02, zt - 0.05), (da + door, Y + 0.07, zt), paint, b=0.008)
    quad(
        m,
        (da, Y + 0.02, dh + 0.07),
        (da + door, Y + 0.02, dh + 0.07),
        (da + door, Y + 0.02, zt - 0.05),
        (da, Y + 0.02, zt - 0.05),
        'st_glass',
    )
    flat(m, da + door / 2, dh + 0.23, 0.21, 0.14, Y + 0.012, 'sg_num', no % 32, 8, 4)
    d = K()
    g = 0.008
    W = door - 2 * g  # leaf in its own frame, hinge at x=0
    for lo, hi in (
        ((0, 0), (0.095, dh - g)),
        ((W - 0.095, 0), (W, dh - g)),
        ((0.095, 0), (W - 0.095, 0.30)),
        ((0.095, dh - g - 0.10), (W - 0.095, dh - g)),
        ((0.095, 0.92), (W - 0.095, 1.02)),
    ):
        d.bx((lo[0], 0, lo[1]), (hi[0], 0.045, hi[1]), paint, b=0.006)
    for lo, hi in (
        ((0.12, 0.32), (W - 0.12, 0.35)),
        ((0.12, 0.87), (W - 0.12, 0.90)),
        ((0.12, 0.35), (0.15, 0.87)),
        ((W - 0.15, 0.35), (W - 0.12, 0.87)),
    ):
        d.bx((lo[0], 0.002, lo[1]), (hi[0], 0.02, hi[1]), paint, b=0.007)
    d.bx((0.095, 0.018, 0.30), (W - 0.095, 0.03, 0.92), paint, b=0)
    t = r.uniform(-0.003, 0.003, 2)
    quad(
        d,
        (0.095, 0.022 + t[0], 1.02),
        (W - 0.095, 0.022 + t[1], 1.02),
        (W - 0.095, 0.022, dh - 0.11),
        (0.095, 0.022, dh - 0.11),
        'st_glass',
    )
    d.bx((W - 0.075, -0.004, 1.02), (W - 0.03, 0.001, 1.42), 'mt_brass', b=0.002)
    tube(
        d,
        [
            (W - 0.052, 0.0, 1.08),
            (W - 0.052, -0.05, 1.10),
            (W - 0.052, -0.055, 1.22),
            (W - 0.052, -0.05, 1.34),
            (W - 0.052, 0.0, 1.36),
        ],
        0.009,
        'mt_brass',
        8,
    )
    d.bx((0.02, -0.004, 0.02), (W - 0.02, 0.001, 0.18), 'mt_brass', b=0.002)  # handle, kicking plate
    d.bx((W / 2 - 0.13, -0.006, 0.95), (W / 2 + 0.13, 0.001, 1.0), 'mt_brass', b=0.002)
    d.bx((W / 2 - 0.10, -0.009, 0.965), (W / 2 + 0.10, -0.004, 0.985), 'mt_brass', b=0.002)  # letter plate
    flat(d, W / 2, 1.76, 0.24, 0.12, 0.016, 'sg_door', 0, 2, 2, r.normal() * 0.03)
    flat(d, W / 2 - 0.12, 1.28, 0.20, 0.20, 0.015, 'sg_hours', int(r.integers(2)), 2, 1)
    flat(d, W / 2 + 0.14, 1.25, 0.14, 0.07, 0.015, 'sg_door', 3, 2, 2)
    flat(d, W - 0.052, 1.50, 0.075, 0.0375, -0.002, 'sg_door', 2, 2, 2)
    cable(d, (W / 2 - 0.1, 0.01, 1.82), (W / 2 + 0.1, 0.01, 1.82), -0.07, 'pl_black', 0.0015)
    ang = (78 if open_ else 0) * (1 if left else -1)
    if not left:  # mirror the leaf so its hinge is on the other side; pictures keep their reading direction
        d.flush()
        c = K()
        for v, n, u, f, mm in zip(d.V, d.N, d.U, d.F, d.M):
            img = np.array([q.startswith('sg_') for q in d.names])[mm].all()
            if img:
                v = v.copy()
                cxm = (v[:, 0].min() + v[:, 0].max()) / 2
                v[:, 0] += W - 2 * cxm
                c.V.append(v - [W, 0, 0])
                c.N.append(n)
                c.F.append(f)
            else:
                c.V.append((v * [-1, 1, 1]))
                c.N.append(n * [-1, 1, 1])
                c.F.append(f[:, ::-1])
            c.U.append(u)
            c.M.append(mm)
            c.nv += len(v)
        c.names = d.names
        d = c
    m.merge(d, rotz(ang), (hinge + (g if left else -g), Y, 0.012))
    bx((da, -0.02, 0), (da + door, 0.70, 0.012), 'st_conc', b=0.004)
    bx((da + 0.1, 0.12, 0.012), (da + door - 0.1, 0.52, 0.024), 'rubber', b=0.005)
    sphere(m, (da + door / 2, 0.35, zt - 0.03), (0.09, 0.09, 0.045), 'lm_warm', n=9)
    quad(
        m,
        (da - 0.03, 0.0, zt),
        (da - 0.03, 0.7, zt),
        (da + door + 0.03, 0.7, zt),
        (da + door + 0.03, 0.0, zt),
        paint,
    )
    (interior if detail else simple)(m, S, sign)
    if detail:
        for wa, wb in S.wins[:1]:  # small notices stuck inside the glass near the door
            x = wb - 0.16 if not left else wa + 0.16
            for k, z in enumerate((1.18, 1.47)):
                if r.uniform() < 0.8:
                    bill(
                        m,
                        x + r.normal() * 0.01,
                        z,
                        0.062,
                        [0, 1, 2, 11, 12, 13, 15, 10][r.integers(8)],
                        0.24,
                        r.normal() * 0.04,
                    )
        if outside:
            wa, wb = S.wins[0] if len(S.wins) == 1 else max(S.wins, key=lambda q: q[1] - q[0])
            S.outx = (wa + 0.25, wb - 0.25) if outlim is None else outlim
            outside(S)
    # awning with a scalloped valance and folding arms, or little lamps over the fascia
    if awn:
        L = 1.25
        z1 = H - fh - 0.05
        n = int((b - a) / 0.25)
        bx((a, -0.14, z1 - 0.03), (b, -0.05, z1 + 0.07), paint, b=0.02)
        s = np.linspace(0, 1, 9)
        sag = lambda t, f: 0.035 * np.sin(np.pi * t) * (1 + 0.3 * np.sin(f * np.pi * 3))
        xs = np.linspace(a, b, n + 1)
        for i in range(n):
            c = awn if i % 2 else 'st_cream'
            P = np.array(
                [
                    [(x, -0.10 - (L - 0.10) * t, z1 - 0.55 * t - sag(t, (x - a) / (b - a))) for t in s]
                    for x in (xs[i], xs[i + 1])
                ]
            )
            grid(m, P, c, flip=True)
            t = np.linspace(0, np.pi, 7)
            u = xs[i] + (xs[i + 1] - xs[i]) * np.linspace(0, 1, 7)
            P = np.stack(
                [
                    np.stack(
                        [
                            u,
                            np.full(7, -L - 0.004 + 0.012 * np.sin((u - a) * 5) * q),
                            z1 - 0.55 - q * (0.15 + 0.05 * np.sin(t)),
                        ],
                        -1,
                    )
                    for q in (0, 0.5, 1)
                ],
                1,
            )
            grid(m, P, c)
        tube(m, [(a, -L, z1 - 0.555), (cx, -L, z1 - 0.56), (b, -L, z1 - 0.555)], 0.016, 'pl_white', 8)
        for x in (a + 0.03, b - 0.03):
            tube(
                m,
                [(x, -L, z1 - 0.565), (x, -L * 0.5, z1 - 0.60), (x, -0.02, z1 - 0.66)],
                0.012,
                'mt_steel',
                8,
            )
            tube(
                m,
                [(x, -L * 0.5, z1 - 0.60), (x, -L * 0.3, z1 - 0.45), (x, -0.10, z1 - 0.10)],
                0.009,
                'mt_steel',
                6,
            )
    elif sign in ('sign_books', 'sign_bar', 'sign_hard', 'sign_toy', 'sign_rec'):
        for x in np.linspace(a + 0.6, b - 0.6, max(2, int((b - a) / 1.6))):
            t = np.linspace(0, np.pi * 0.95, 10)
            p_ = np.stack([0 * t + x, -0.05 - 0.24 * (1 - np.cos(t)), H + 0.02 + 0.17 * np.sin(t)], 1)
            tube(m, p_, 0.009, 'mt_brass', 8)
            e = p_[-1]
            lathe(
                m,
                [(0.012, 0.05), (0.03, 0.045), (0.075, -0.02), (0.08, -0.03), (0.074, -0.03), (0.02, 0.02)],
                paint,
                18,
                c=tuple(e),
            )
            sphere(m, tuple(e + [0, 0, -0.012]), 0.024, 'pl_white', n=8)
    if r.uniform() < 0.5:
        z = H + 0.32
        bx(
            (x0 + 0.45, -0.11, z),
            (x0 + 0.72, 0.0, z + 0.20),
            ['pl_yel', 'pl_white', 'pl_blue'][r.integers(3)],
            b=0.015,
        )
        bx((x0 + 0.56, -0.125, z + 0.08), (x0 + 0.61, -0.10, z + 0.12), 'pl_red', b=0.004)  # alarm box
    if sign == 'sign_pharm':  # green cross on a bracket
        x, z = x0 + 1.0, H + 0.55
        bx((x - 0.02, -0.35, z - 0.02), (x + 0.02, 0.02, z + 0.02), 'pl_black')
        for s in ((0.10, 0.30), (0.30, 0.10)):
            bx((x - 0.05, -0.65 - s[0], z - s[1]), (x + 0.05, -0.65 + s[0], z + s[1]), 'pl_white', b=0.006)
            [
                quad(
                    m,
                    *(
                        [
                            (X, -0.65 + s[0] - 0.02, z - s[1] + 0.02),
                            (X, -0.65 - s[0] + 0.02, z - s[1] + 0.02),
                            (X, -0.65 - s[0] + 0.02, z + s[1] - 0.02),
                            (X, -0.65 + s[0] - 0.02, z + s[1] - 0.02),
                        ][::q]
                    ),
                    'lm_green'
                )
                for X, q in ((x - 0.052, 1), (x + 0.052, -1))
            ]
    return S
