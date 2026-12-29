"""Nothing may touch anything else. Smallest gap in plan between every two movers, and between movers and the street, at all street times the clip can show.
Bodies are cut into 0.25 m slices of height; animated ones use the pose of the moment. usage: clearance.py [first s] [last s]
"""

import os, sys, struct, numpy as np
from scipy.spatial import cKDTree

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
T0 = float(sys.argv[1]) if len(sys.argv) > 1 else -20.0
T1 = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
C = 5.0


def load(f, maxT=24):
    b = np.memmap(f, 'u1', 'r')
    T, nv, nf, nm = struct.unpack('<4i', b[4:20])
    o = 20 + 64 * nm
    V = np.frombuffer(b[o : o + T * nv * 12], '<f4').reshape(T, nv, 3)
    out = []
    for k in range(0, T, max(1, T // maxT)):
        v = V[k, ::1].astype(np.float32)
        q = np.unique(np.round(v / [0.04, 0.04, 0.25]).astype(np.int32), axis=0)
        out.append(q * np.float32([0.04, 0.04, 0.25]))
    return out


S = []
mesh = {}
street = None
for l in open(os.path.join(R, 'scene_main.txt')):
    t = l.split()
    if t[0] != 'mover' or 'tree' in t[1]:
        continue
    x, y, z, yaw, v, tau, per = map(float, t[2:9])
    n = os.path.basename(t[1])[:-4]
    if -16 <= y <= 2.5:
        if n not in mesh:
            mesh[n] = load(os.path.join(R, t[1]))
        S.append((n, x, y, z, np.radians(yaw), v, tau, per))


def pts(
    m, t
):  # a slice of street time: the body's own length is contracted by 1/gamma and its clock runs slow and is offset along its length (ignored here, under a tenth of a step)
    n, x, y, z, a, v, tau, per = m
    g = 1 / np.sqrt(1 - (v / C) ** 2)
    F = mesh[n]
    p = F[int(((tau + t / g) / per % 1) * len(F)) % len(F)] if len(F) > 1 else F[0]
    px = p[:, 0] / g
    return np.c_[
        x + np.cos(a) * (px + v * t) - np.sin(a) * p[:, 1],
        y + np.sin(a) * (px + v * t) + np.cos(a) * p[:, 1],
        (p[:, 2] + z) * 0.4,
    ]


best = {}


def test(i, j, t):
    A, B = pts(S[i], t), pts(S[j], t)
    d = cKDTree(A).query(B, distance_upper_bound=1.2)[0].min()
    k = (i, j)
    if d < best.get(k, (9,))[0]:
        best[k] = (d, t)


for i in range(len(S)):
    for j in range(i):
        a, b = S[i], S[j]
        ra = 3.0 if 'car' in a[0] else 1.1
        rb = 3.0 if 'car' in b[0] else 1.1
        if a[5] == b[5] == 0 or abs(a[2] - b[2]) > (1.2 if 'car' in a[0] else 0.9) + (
            1.2 if 'car' in b[0] else 0.9
        ):
            continue
        va, vb = a[5] * np.cos(a[4]), b[5] * np.cos(b[4])
        ts = np.arange(T0, T1, 0.1)
        dx = np.abs(a[1] - b[1] + (va - vb) * ts)
        w = ts[dx < ra + rb]
        for t in w[:: max(1, len(w) // 24)]:
            test(i, j, t)
for (i, j), (d, t) in sorted(best.items(), key=lambda q: q[1][0]):
    if d < 0.35:
        print(
            '%.2f m  %s(%g,%g) and %s(%g,%g) at %.1f s, x=%.1f'
            % (d, *S[i][:3], *S[j][:3], t, S[i][1] + S[i][5] * np.cos(S[i][4]) * t)
        )
# movers against the street: everything standing between .15 and 2 m above the ground
G = load(os.path.join(R, 'mesh/street.msh'))[0]
G = np.concatenate([G, load(os.path.join(R, 'mesh/trees.msh'))[0]])
G = G[(G[:, 2] > 0.3) & (G[:, 2] < 2) & (G[:, 1] > -14.1) & (G[:, 1] < 2.05)] * [1, 1, 0.4]
K = cKDTree(G)
for m in S:
    if m[5] == 0:
        continue
    lo = (9, 0, None)
    for t in np.arange(T0, T1, 0.35):
        P = pts(m, t)
        P = P[(P[:, 2] > 0.14) & (P[:, 2] < 0.8)]
        if P[:, 0].max() < -8 or P[:, 0].min() > 120:
            continue
        P = P[::2]
        d, i = K.query(P, distance_upper_bound=0.5)
        k = d.argmin()
        if d[k] < lo[0]:
            lo = (d[k], t, P[k])
    if lo[0] < 0.15:
        print(
            '%.2f m  %s(%g,%g) and the street at %.1f s, at %s'
            % (lo[0], *m[:3], lo[1], np.round(lo[2] / [1, 1, 0.4], 1))
        )
print(
    'done:',
    len(S),
    'movers,',
    len(best),
    'close pairs checked, smallest gap %.2f m' % min(v[0] for v in best.values()),
)
