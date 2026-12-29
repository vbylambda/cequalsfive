"""Bakes the CC0 MakeHuman base mesh + morph targets (makehuman/data) into people_data.npz. usage: bake.py <datadir> <out.npz>"""

import numpy as np, sys, json, os

D = sys.argv[1]
V = []
G = {}
g = None
vg = {}
for l in open(D + '/3dobjs/base.obj'):
    p = l.split()
    if not p:
        continue
    if p[0] == 'v':
        V.append([float(x) for x in p[1:4]])
    elif p[0] == 'g':
        g = p[1]
        G.setdefault(g, [])
    elif p[0] == 'f':
        G[g].append([int(x.split('/')[0]) - 1 for x in p[1:5]])
V = np.array(V)
G = {k: np.array(v) for k, v in G.items()}
_c = {}


def tgt(n):
    if n not in _c:
        a = np.zeros_like(V)
        f = D + '/targets/' + n + '.target'
        for l in open(f):
            p = l.split()
            if len(p) == 4 and p[0][0] != '#':
                a[int(p[0])] = [float(x) for x in p[1:]]
        _c[n] = a
    return _c[n]


def macro(gender, age, muscle, weight, height, race, prop=0.5):
    gs = {'male': gender, 'female': 1 - gender}
    o = np.clip((age - 25) / 65, 0, 1)
    ag = {'young': 1 - o, 'old': o}
    mu = {'minmuscle': max(0, 1 - 2 * muscle), 'maxmuscle': max(0, 2 * muscle - 1)}
    mu['averagemuscle'] = 1 - sum(mu.values())
    we = {'minweight': max(0, 1 - 2 * weight), 'maxweight': max(0, 2 * weight - 1)}
    we['averageweight'] = 1 - sum(we.values())
    he = {'minheight': max(0, 1 - 2 * height), 'maxheight': max(0, 2 * height - 1)}
    pr = {'uncommonproportions': max(0, 1 - 2 * prop), 'idealproportions': max(0, 2 * prop - 1)}
    r = V.copy()
    for a, x in gs.items():
        for b, y in ag.items():
            if x * y == 0:
                continue
            for c, z in race.items():
                if z:
                    r += x * y * z * tgt(f'macrodetails/{c}-{a}-{b}')
            for c, z in mu.items():
                for d, w in we.items():
                    k = x * y * z * w
                    if k == 0:
                        continue
                    r += k * tgt(f'macrodetails/universal-{a}-{b}-{c}-{d}')
                    for e, h in he.items():
                        if h:
                            r += k * h * tgt(f'macrodetails/height/{a}-{b}-{c}-{d}-{e}')
                    for e, h in pr.items():
                        if h:
                            r += k * h * tgt(f'macrodetails/proportions/{a}-{b}-{c}-{d}-{e}')
    return r


W = dict(caucasian=1)
A = dict(asian=1)
B = dict(african=1)
P = dict(
    ped_a=(
        (1, 33, 0.62, 0.50, 0.60, W, 0.7),
        1.80,
        {
            'nose/nose-hump-incr': 0.3,
            'chin/chin-width-incr': 0.3,
            'head/head-rectangular': 0.4,
            'nose/nose-scale-vert-incr': 0.2,
        },
    ),
    ped_b=(
        (0, 27, 0.45, 0.40, 0.55, A, 0.7),
        1.68,
        {'head/head-oval': 0.6, 'mouth/mouth-lowerlip-volume-incr': 0.3},
    ),
    ped_c=(
        (0, 36, 0.50, 0.60, 0.50, dict(african=0.85, caucasian=0.15), 0.6),
        1.67,
        {'cheek/*-cheek-volume-incr': 0.3, 'head/head-round': 0.3},
    ),
    ped_d=(
        (1, 57, 0.48, 0.70, 0.50, dict(caucasian=0.7, asian=0.3), 0.4),
        1.74,
        {
            'nose/nose-scale-horiz-incr': 0.4,
            'nose/nose-hump-incr': 0.5,
            'head/head-fat-incr': 0.35,
            'nose/nose-scale-depth-incr': 0.3,
        },
    ),
    ped_e=(
        (1, 22, 0.55, 0.40, 0.55, dict(african=1), 0.7),
        1.78,
        {'head/head-oval': 0.4, 'chin/chin-prominent-incr': 0.2},
    ),
    ped_f=(
        (0, 66, 0.40, 0.62, 0.40, W, 0.4),
        1.61,
        {'nose/nose-point-down': 0.3, 'head/head-square': 0.2, 'nose/nose-volume-incr': 0.3},
    ),
    cyc_a=(
        (1, 41, 0.60, 0.45, 0.60, W, 0.7),
        1.82,
        {'chin/chin-height-incr': 0.3, 'nose/nose-scale-depth-incr': 0.4, 'head/head-triangular': 0.2},
    ),
    cyc_b=(
        (0, 31, 0.52, 0.45, 0.55, dict(caucasian=0.8, asian=0.2), 0.7),
        1.70,
        {'nose/nose-point-up': 0.3, 'head/head-oval': 0.3, 'cheek/*-cheek-bones-incr': 0.3},
    ),
    stand_a=(
        (1, 29, 0.50, 0.46, 0.55, A, 0.6),
        1.75,
        {'head/head-square': 0.3, 'cheek/*-cheek-bones-incr': 0.3},
    ),
    stand_b=(
        (0, 45, 0.45, 0.55, 0.50, W, 0.5),
        1.66,
        {'head/head-diamond': 0.3, 'nose/nose-width2-incr': 0.3, 'mouth/mouth-scale-horiz-incr': 0.2},
    ),
)
# keep body + eyelashes
body = G['body']
used = np.unique(body)
nb = used.max() + 1
lash = np.concatenate([G[k] for k in G if 'eyelash' in k])
sk = json.load(open(D + '/rigs/default.mhskel'))
wj = json.load(open(D + '/rigs/default_weights.mhw'))['weights']


def mp(b):
    s = 'R' if b.endswith('.R') else 'L'
    n = b.split('.')[0]
    if n.startswith(
        ('levator', 'oculi', 'orbic', 'oris', 'risor', 'special', 'tempor', 'tongue', 'jaw', 'eye', 'head')
    ):
        return 'head'
    if n in ('neck02', 'neck03'):
        return 'neck2'
    if n == 'neck01':
        return 'neck1'
    if n in ('spine01', 'breast'):
        return 'chest'
    if n == 'spine02':
        return 'chest'
    if n == 'spine03':
        return 'spine2'
    if n == 'spine04':
        return 'spine1'
    if n in ('spine05', 'root', 'pelvis'):
        return 'hips'
    if n == 'clavicle' or n == 'shoulder01':
        return 'clav' + s
    if n == 'upperarm01' or n == 'upperarm02':
        return 'uarm' + s
    if n == 'lowerarm01':
        return 'farm' + s
    if n == 'lowerarm02':
        return 'ftwist' + s
    if n == 'wrist' or n.startswith('metac'):
        return 'hand' + s
    if n.startswith('finger'):
        return n.replace('-', '_') + s
    if n.startswith('upperleg'):
        return 'thigh' + s
    if n.startswith('lowerleg'):
        return 'shin' + s
    if n == 'foot':
        return 'foot' + s
    if n.startswith('toe'):
        return 'toe' + s
    raise Exception(b)


bones = []
for b in sk['bones']:
    if mp(b) not in bones:
        bones.append(mp(b))
bones = sorted(bones)
n19 = len(V)
WT = np.zeros((n19, len(bones)))
for b, l in wj.items():
    for i, w in l:
        WT[int(i), bones.index(mp(b))] += w
WT /= np.maximum(WT.sum(1, keepdims=True), 1e-9)
keep = np.zeros(n19, bool)
keep[np.unique(body)] = 1
keep[np.unique(lash)] = 1
ids = np.where(keep)[0]
re = np.full(n19, -1)
re[ids] = np.arange(len(ids))
joints = sorted(
    k
    for k in G
    if k.startswith('joint-')
    and 'toe-' not in k
    or k
    in (
        'joint-l-toe-2-1',
        'joint-r-toe-2-1',
        'joint-l-toe-1-1',
        'joint-r-toe-1-1',
        'joint-l-toe-5-1',
        'joint-r-toe-5-1',
        'joint-l-toe-2-4',
        'joint-r-toe-2-4',
    )
)
eyes = ['helper-l-eye', 'helper-r-eye']
out = dict(
    body=re[body].astype('i2'),
    lash=re[lash].astype('i2'),
    bones=np.array(bones),
    joints=np.array(joints + eyes),
)
w = WT[ids]
o = np.argsort(-w, 1)[:, :4]
wv = np.take_along_axis(w, o, 1)
wv /= np.maximum(wv.sum(1, keepdims=True), 1e-9)
out['wi'] = o.astype('u1')
out['wv'] = (wv * 65535).round().astype('u2')
for n, (m, h, ex) in P.items():
    v = macro(*m)
    for k, a in ex.items():
        for q in ([k.replace('*', 'l'), k.replace('*', 'r')] if '*' in k else [k]):
            v = v + a * tgt(q)
    v = v[:, [2, 0, 1]] / 10
    bb = v[used]
    H = np.ptp(bb[:, 2])
    print(n, 'raw height %.3f -> %.2f' % (H, h))
    v = v * h / H
    v[:, 2] -= v[used][:, 2].min()
    J = np.array([v[np.unique(G[j])].mean(0) for j in joints + eyes])
    v[:, :] -= 0
    er = np.linalg.norm(v[np.unique(G['helper-l-eye'])] - J[-2], axis=1).max()
    out['v_' + n] = (v[ids] * 16000).round().astype('i2')
    out['j_' + n] = np.vstack([J, [er, 0, 0]]).astype('f4')


def mask(names):
    m = np.zeros(n19)
    for q in names:
        d = np.linalg.norm(tgt(q), axis=1)
        m = np.maximum(m, d / d.max())
    return (m[ids] * 255).round().astype('u1')


out['lipU'] = mask(['mouth/mouth-upperlip-volume-incr'])
out['lipL'] = mask(['mouth/mouth-lowerlip-volume-incr'])
out['ear'] = mask(['ears/l-ear-scale-incr', 'ears/r-ear-scale-incr'])
out['nose'] = mask(['nose/nose-volume-incr'])
np.savez_compressed(sys.argv[2], **out)
print(len(ids), len(body), bones, os.path.getsize(sys.argv[2]))
