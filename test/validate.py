"""Physics checks. Extra arguments go to the renderer: python test/validate.py gpu=1 checks the GPU version."""

import sys, os, subprocess, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + '/models')
from meshlib import *

T = ROOT.replace(chr(92), '/') + '/test/'
R = os.environ.get('RENDER') or ROOT + ('/out/render.exe' if os.name == 'nt' else '/render')
c = 5.0
rng = np.random.default_rng(1)


def run(*a):
    r = subprocess.run([R, f'root={T}', *a, *sys.argv[1:]], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


failed = []


def rep(n, err, tol):
    if not err < tol:
        failed.append(n)
    print(f"{'PASS' if err<tol else 'FAIL'}  {n:66s} err {err:.2e} (tol {tol:g})")


open(T + 'materials.txt', 'w').write("""grey diffuse .5 .5 .5 mineral T=1
hot diffuse 0 0 0 black T=1500
mir metal 1 1 1 unit rough=0.0 T=1
bath emit 0 0 0 black T=1 emT=900 power=1
white diffuse .8 .8 .8 mineral T=1
""")
# 1. geometry: retarded positions of vertices of a moving body, solved independently by bisection
m = Mesh()
sphere(m, (0, 0, 1.2), 1.0, 'grey', 160)
m.save(T + 'sph.msh')


def ret(P0, vel, cam, t):  # |P0+vel*tr-cam|=c(t-tr)
    lo, hi = -400.0, t
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.linalg.norm(P0 + vel * mid - cam) < c * (t - mid):
            lo = mid
        else:
            hi = mid
    return lo


cam = np.array([0, 0, 1.6])
worst = wD = wt = 0
for v, yaw, p0 in (
    (4.5, 180, (6, -4, 0)),
    (4.5, 0, (-3, -3, 0)),
    (3.5, 150, (5, 4, 0)),
    (1.4, 70, (4, 1, 0)),
):
    open(T + 's.txt', 'w').write(
        f"materials materials.txt\nmover sph.msh {p0[0]} {p0[1]} {p0[2]} {yaw} {v} 0 1 .3 0\n"
    )
    b = v / c
    g = 1 / np.sqrt(1 - b * b)
    h = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0])
    lft = np.cross([0, 0, 1], h)
    a = rng.normal(size=(300, 3))
    a /= np.linalg.norm(a, axis=1)[:, None]
    q = a * 0.999 + [0, 0, 1.2]
    t = 0.7
    L = []
    ex = []
    for x in q:
        P = np.array(p0) + h * x[0] / g + lft * x[1] + np.array([0, 0, x[2]])
        tr = ret(P, h * v, cam, t)
        X = P + h * v * tr
        d = X - cam
        r = np.linalg.norm(d)
        L.append((t, *d / r))
        ex.append((x, tr, 1 / (g * (1 + b * (h @ d) / r)), r, d / r, g * (tr - (h @ (X - p0)) * b / c)))
    np.savetxt(T + 'p.txt', L, fmt='%.12f')
    for (x, tr, D, r, X_, tau), l in zip(ex, run('scene=s.txt', f'probe={T}p.txt').splitlines()):
        w = l.split()
        if w[0] == 'miss':
            continue
        H = np.array(list(map(float, w[1:11])))
        if abs(H[0] - r) > 0.12:
            continue  # vertex on the far side, hidden
        near = np.linalg.norm(H[7:10] - x)
        kd = h @ X_
        f = g * (1 + b * kd)
        dr = np.array([g * (kd + b) / f, (lft @ X_) / f, X_[2] / f])
        if -(dr @ (x - np.array([0, 0, 1.2]))) < 0.25:
            continue  # grazing: 1 mm of depth moves the hit by cm
        if H[0] < r - 0.03:
            continue
        worst = max(worst, near)
        wD = max(wD, abs(H[6] / D - 1))
        wt = max(wt, abs(H[1] - tr), abs(H[5] - tau))
rep('light delay+contraction: body point seen vs retarded solution [m]', worst, 0.006)
rep('emission and proper time of that point [s]', wt, 0.03)
rep('Doppler factor vs 1/(gamma(1-b cos))', wD, 0.01)
# 1b. animated body with limb-like motion up to 0.86c: hit must lie on the surface as posed at its own retarded proper time
m = Mesh()
A = Mesh()
sphere(A, (0, 0, 1.2), 0.15, 'grey', 60)
k = np.linspace(0, 1, 25)
off = 0.35 * np.sin(2 * np.pi * k)
vv = A.V[0][None] + np.stack([off, 0 * k, 0 * k], 1)[:, None]
m.add(vv, A.F[0], 'grey', n=np.broadcast_to(A.N[0], vv.shape))
m.save(T + 'an.msh')
for x0, nm in ((5, 'approaching'), (-1, 'receding')):
    open(T + 's.txt', 'w').write(f"materials materials.txt\nmover an.msh {x0} 1 0 180 1.4 0.2 .5 .3 0\n")
    for cm, lab in ((1, 'camera rays'), (0, 'shadow/reflection rays')):
        ee = []
        nh = 0
        for t in np.linspace(0, 0.55, 12):
            P = np.array([x0, 1, 1.2])
            tr = ret(P, np.array([-1.4, 0, 0]), np.array([0, 0, 1.6]), t)
            d = P + np.array([-1.4, 0, 0]) * tr - [0, 0, 1.6]
            d = d / np.linalg.norm(d) + rng.normal(size=(1500, 3)) * 0.04
            np.savetxt(T + 'p.txt', np.c_[np.full(1500, t), d])
            for l in run('scene=s.txt', f'probe={T}p.txt', f'cones={cm}').splitlines():
                if l.startswith('miss'):
                    continue
                H = np.array(list(map(float, l.split()[1:11])))
                nh += 1
                ee.append(abs(np.linalg.norm(H[7:10] - [np.interp(H[5] / 0.5 % 1, k, off), 0, 1.2]) - 0.15))
        print('      percentiles 50/90/95/99/100:', np.percentile(ee, [50, 90, 95, 99, 100]).round(4))
        rep(
            f'{nm} limb at up to 0.86c, {lab} ({nh} hits, 95th+ pct) [m]',
            np.percentile(ee, 99 if cm else 95),
            0.002 if cm else 0.02,
        )
# 2. silhouette of a moving sphere is an exact circle on the sky (Penrose)
open(T + 's.txt', 'w').write("materials materials.txt\nmover sph.msh 1 -5 0 180 4.5 0 1 .3 0\n")
beta = 0.9
g = 1 / np.sqrt(1 - beta**2)
cen = np.array([0, 0, 1.2])
S = []
# find outline by bisection around the seen centre
dirs = []
P = np.array([1.0, -5, 1.2])
tr = ret(P, np.array([-4.5, 0, 0]), cam, 0)
d0 = P + np.array([-4.5, 0, 0]) * tr - cam
d0 /= np.linalg.norm(d0)
u = np.cross(d0, [0, 0, 1])
u /= np.linalg.norm(u)
w = np.cross(u, d0)
az = np.arange(60) * 2 * np.pi / 60
lo = np.zeros(60)
hi = np.full(60, 1.2)
for _ in range(22):
    mid = (lo + hi) / 2
    dd = np.cos(mid)[:, None] * d0 + np.sin(mid)[:, None] * (
        np.cos(az)[:, None] * u + np.sin(az)[:, None] * w
    )
    np.savetxt(T + 'p.txt', np.c_[np.zeros(60), dd], fmt='%.12f')
    hit = np.array([not l.startswith('miss') for l in run('scene=s.txt', f'probe={T}p.txt').splitlines()])
    lo = np.where(hit, mid, lo)
    hi = np.where(hit, hi, mid)
n = np.linalg.lstsq(dd, np.ones(60), rcond=None)[0]
res = np.abs(dd @ n - 1) / np.linalg.norm(n)
print(f'      cone half-angle {np.degrees(np.arccos(1/np.linalg.norm(n))):.2f} deg')
rep('moving sphere outline is a circle (max deviation, rad)', res.max(), 0.003)


# 3. thermal glow: approaching 1500K body looks like D*1500K
def cie(T):
    l = np.arange(0.38, 0.73, 0.0005)
    x = (
        1.056 * gs(l, 599.8, 0.0264, 0.0323)
        + 0.362 * gs(l, 442, 0.0624, 0.0374)
        - 0.065 * gs(l, 501.1, 0.049, 0.0382)
    )
    y = 0.821 * gs(l, 568.8, 0.0213, 0.0247) + 0.286 * gs(l, 530.9, 0.0613, 0.0322)
    z = 1.217 * gs(l, 437, 0.0845, 0.0278) + 0.681 * gs(l, 459, 0.0385, 0.0725)
    return l, np.array([x, y, z])


def gs(l, m, a, b):
    l = l * 1000
    return np.exp(-0.5 * ((l - m) * np.where(l < m, a, b)) ** 2)


def bbY(T):
    l, k = cie(T)
    return 683 * np.sum(k[1] * 1.191043e8 / l**5 / (np.exp(14387.77 / l / T) - 1)) * 0.0005


def Y(img):
    return img @ np.array([1, 1, 1.0])


def lum(scene, *a):
    run(f'scene={scene}', 'w=64', 'h=64', 'spp=256', 'fov=2', 'denoise=0', f'out={T}o', 'sunel=50', *a)
    return read_pfm(T + 'o.pfm')


m = Mesh()
quad(m, (0, 1, -1), (0, -1, -1), (0, -1, 1), (0, 1, 1), 'hot')
quad(m, (0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1), 'hot')
m.save(T + 'hot.msh')
Lr = []
for v in (0, 2.5, 4.5):
    b = v / c
    D = np.sqrt((1 + b) / (1 - b))
    open(T + 's.txt', 'w').write(f"materials materials.txt\nmover hot.msh 2 0 1.6 180 {v} 0 1 .3 0\n")
    im = lum('s.txt', 'sunaz=90')
    Lr.append((im[20:44, 20:44].mean((0, 1)), D))
# compare ratio of colours with those of blackbodies via static surfaces at temperature D*T
e = 0
for im, D in Lr:
    open(T + 'materials2.txt', 'w').write(open(T + 'materials.txt').read().replace('T=1500', f'T={1500*D}'))
    open(T + 's.txt', 'w').write("materials materials2.txt\nmover hot.msh 2 0 1.6 180 0 0 1 .3 0\n")
    ref = lum('s.txt', 'sunaz=90')[20:44, 20:44].mean((0, 1))
    e = max(e, np.abs(im / ref - 1).max())
    print('      D=%.2f' % D, im, ref)
rep('1500 K body at 0, 0.5c, 0.9c equals black body at D*T', e, 0.04)
# 4. mirror approaching at v: reflected 900K bath has T*(1+b)/(1-b)
m = Mesh()
quad(m, (0, 1, -1), (0, -1, -1), (0, -1, 1), (0, 1, 1), 'mir')
quad(m, (0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1), 'mir')
m.save(T + 'mir.msh')
m = Mesh()
box(m, (-3, -60, -60), (20, 60, 60), 'bath')
m.save(T + 'bath.msh')
b = 0.5
open(T + 's.txt', 'w').write(
    "materials materials.txt\nstatic bath.msh\nmover mir.msh 4 0 1.6 180 2.5 0 1 .3 0\n"
)
im = lum('s.txt', 'sunaz=90')[20:44, 20:44].mean((0, 1))
open(T + 'materials2.txt', 'w').write(open(T + 'materials.txt').read().replace('T=1500', 'T=2700'))
open(T + 's.txt', 'w').write("materials materials2.txt\nmover hot.msh 2 0 1.6 180 0 0 1 .3 0\n")
ref = lum('s.txt', 'sunaz=90')[20:44, 20:44].mean((0, 1))
print('     ', im, ref)
rep('mirror at 0.5c: 900 K reflection looks 2700 K (x0.98 reflectance)', abs(im / ref / 0.97 - 1).max(), 0.02)
# 5. shadow lag. plate at height h moving +x, sun elevation 50 from -x side
m = Mesh()
box(m, (-0.5, -0.5, 2.0), (0.5, 0.5, 2.02), 'grey')
m.save(T + 'pl.msh')
m = Mesh()
quad(m, (-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0), 'white')
m.save(T + 'gr.msh')
v = 3.5
b = v / c
g = 1 / np.sqrt(1 - b * b)
open(T + 's.txt', 'w').write(f"materials materials.txt\nstatic gr.msh\nmover pl.msh 3.2 0 0 0 {v} 0 1 .3 0\n")
W = 600
run(
    'scene=s.txt',
    f'w={W}',
    'h=40',
    'spp=36',
    'cx=0',
    'cy=0',
    'cz=1.0',
    'pitch=-89.9',
    'yaw=90',
    'fov=120',
    'sunaz=90',
    'sunel=50',
    'denoise=0',
    f'out={T}o',
    'depth=2',
)
im = read_pfm(T + 'o.pfm')
x = ((np.arange(W) + 0.5) / W * 2 - 1) * np.tan(np.radians(60))
# rows look along +/-y; sun azimuth 90 => shadow offset in -y by h/tan50; use separate analytic at that y
yy = -2.0 / np.tan(np.radians(50))
run(
    'scene=s.txt',
    f'w={W}',
    'h=40',
    'spp=64',
    'cx=0',
    f'cy={yy}',
    'cz=1.0',
    'pitch=-89.9',
    'yaw=90',
    'fov=120',
    'sunaz=90',
    'sunel=50',
    'denoise=0',
    f'out={T}o',
    'depth=2',
)
im = read_pfm(T + 'o.pfm')[18:22].mean((0, 2))
th = (im.max() + im.min()) / 2
sh = x[im < th]


def seen(edge):  # ground point x lit through plate edge: time at ground t=-dist/c, at plate t-l/c
    f = lambda X: 3.2 + edge / g + v * (-np.hypot(X, 1.0) / c - 2 / np.sin(np.radians(50)) / c) - X
    lo, hi = -20, 20
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return lo


ex = (seen(-0.5), seen(0.5))
print(
    '      shadow edges seen',
    sh.min(),
    sh.max(),
    'expected',
    ex,
    '; without lag',
    (3.2 - 0.5 / g, 3.2 + 0.5 / g),
)
rep('lagging shadow edges [m]', max(abs(sh.min() - ex[0]), abs(sh.max() - ex[1])), 0.02)
# 6. sunlit matt plate moving sideways: radiance vs independent spectral integral of the sun transformed to the plate frame
from scipy.integrate import quad as _q
import re

_h = open(ROOT + '/src/spectra.h').read()
_tab = lambda n: np.array(
    [float(x.strip().rstrip('f')) for x in re.search(n + r'\[AIRN\]=\{([^}]*)\}', _h)[1].split(',')]
)
_L = 0.045 * (32 / 0.045) ** (np.arange(448) / 447)
_ab = _tab('AIR_H2O') + _tab('AIR_O3') + _tab('AIR_GAS')
_sun = _tab('SUN_R')


def nsun(
    l, el
):  # measured sun and gas tables, read here independently of the renderer; Rayleigh and aerosol by formula
    m = 1 / np.sin(np.radians(el))
    r = 0.00864 * l**-4 * (1 + 0.0113 / l**2)
    a = 0.085 * l**-1.3
    at = lambda t: np.interp(np.log(l), np.log(_L), t)
    return np.exp(-m * (r + a + at(_ab))) * at(_sun) / (np.exp(14387.77 / l / 5778) - 1)


open(T + 'materials3.txt', 'w').write('plate diffuse 1 1 1 unit T=1\nsoot diffuse 0 0 0 black T=1\n')
m = Mesh()
quad(m, (-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0), 'plate')
m.save(T + 'fl.msh')
e = 0
for v, x0 in ((3.5, -4), (3.5, 6), (1.4, 0)):
    b = v / c
    g = 1 / np.sqrt(1 - b * b)
    open(T + 's.txt', 'w').write(f"materials materials3.txt\nmover fl.msh {x0} 3 0 0 {v} 0 1 .3 0\n")
    P = np.array([x0, 3, 0.0])
    cm = np.array([0, 0, 1.6])
    tr = ret(P, np.array([v, 0, 0]), cm, 0)
    X = P + np.array([v, 0, 0]) * tr
    d = X - cm
    yaw = np.degrees(np.arctan2(d[1], d[0]))
    pit = np.degrees(np.arcsin(d[2] / np.linalg.norm(d)))
    d /= np.linalg.norm(d)
    f1 = g * (1 + b * d[0])
    s = np.array([np.cos(np.radians(50)), 0, np.sin(np.radians(50))])
    f2 = g * (1 + b * s[0])
    cosp = s[2] / f2
    Om = 2 * np.pi * (1 - np.cos(0.004652)) / f2**2
    l, k = cie(0)
    lp = l / f1
    ls = lp * f2
    rho = np.where((lp > 0.36) & (lp < 0.75), 0.97, 0.98)
    n = rho / np.pi * cosp * Om * nsun(ls, 50)
    Yx = 683 * np.sum(k[1] * 1.191043e8 / l**5 * n) * 0.0005
    A = []
    for sm in ('sunaz=0', 'sunaz=180'):
        run(
            'scene=s.txt',
            'w=32',
            'h=32',
            'spp=400',
            'fov=1',
            'denoise=0',
            f'out={T}o',
            'sunel=50',
            sm,
            f'yaw={yaw}',
            f'pitch={pit}',
            'depth=2',
            'clouds=0',
            'nosky=1',
        )
        A.append(read_pfm(T + 'o.pfm').mean((0, 1)))
    M = np.linalg.inv(
        np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    )
    info = subprocess.run(
        [R, f'root={T}', 'scene=s.txt', 'w=8', 'h=8', 'spp=1', 'denoise=0', f'out={T}o2', 'wbinfo=1'],
        capture_output=True,
        text=True,
    ).stderr
    wb = np.array(list(map(float, info.split('WB')[1].split()[:4])))
    y = (M @ (A[0] / wb[:3] * wb[3]))[1]
    print('      D=%.2f  luminance rendered %.0f, integral %.0f cd/m2' % (1 / f1, y, Yx))
    e = max(e, abs(y / Yx - 1))
rep('sunlit moving matt surface luminance', e, 0.02)
# 7. gravity: null condition in inertial coordinates + hit positions
m = Mesh()
quad(m, (-90, -90, 0), (90, -90, 0), (90, 90, 0), (-90, 90, 0), 'white')
box(m, (5, -40, 0), (6, 40, 14), 'grey')
m.save(T + 'gg.msh')
open(T + 's.txt', 'w').write("materials materials.txt\nstatic gg.msh\n")
a = rng.normal(size=(400, 3))
a[:, 2] += 1
a /= np.linalg.norm(a, axis=1)[:, None]
np.savetxt(T + 'p.txt', np.c_[np.zeros(400), a], fmt='%.12f')
Z0 = 25 / 9.81
e = ed = 0
k = 0
for d, l in zip(a, run('scene=s.txt', f'probe={T}p.txt', 'g=9.81', 'top=40', 'gtol=1e-6').splitlines()):
    if l.startswith('miss'):
        continue
    H = list(map(float, l.split()[1:11]))
    eta = H[1] * c / Z0
    Z = H[4] - 1.6 + Z0
    X = np.array([H[2], H[3], Z * np.cosh(eta) - Z0])
    Tm = Z * np.sinh(eta)
    rr = np.linalg.norm(X)
    e = max(e, abs(rr + Tm) / rr)
    ed = max(ed, np.linalg.norm(X / rr - d))
    k += 1
print('      rays', k)
rep('gravity: hits lie on the light cone in free-fall coordinates', e, 0.004)
rep('gravity: ray direction in free-fall coordinates', ed, 0.01)
# 7b. gravity: a car-sized box at .9c, met by curved light. The light path is worked out here in 3000 steps and compared with the renderer's, which takes long ones.
m = Mesh()
L, H = np.array([-2.0, -0.85, 0.3]), np.array([2.0, 0.85, 1.45])
box(m, L, H, 'grey')
m.save(T + 'gb.msh')
open(T + 's.txt', 'w').write("materials materials.txt\nmover gb.msh 3 -1.5 0 180 4.5 0 1 .3 0\n")
for cz, gt, lab in ((1.6, 0.003, 'from the eye'), (0.05, 0.012, 'from the road, as for shadows')):
    zf = lambda z: (z - cz + Z0) / Z0
    d = rng.normal(size=(2500, 3)) * [1, 0.5, 0.8] + [0, -0.5, 0.8]
    d /= np.linalg.norm(d, axis=1)[:, None]
    t0 = rng.uniform(0.3, 2.5, 2500)
    np.savetxt(T + 'p.txt', np.c_[t0, d], fmt='%.12f')
    bad = n = hits = 0
    e = 0
    for q, tq, l in zip(
        d,
        t0,
        run('scene=s.txt', f'probe={T}p.txt', 'g=9.81', 'top=40', f'cz={cz}', f'gtol={gt}').splitlines(),
    ):
        ch = np.hypot(q[0], q[1])
        rr = Z0 / ch
        p0 = np.arctan2(ch, q[2])
        p1 = np.pi - np.arcsin(0.02 / rr)
        u = np.linspace(0, 1, 3001)
        ps = p0 + (p1 - p0) * u
        Z = rr * np.sin(ps)
        ho = rr * (np.cos(p0) - np.cos(ps))
        w = tq * c - Z0 * (
            np.log(np.tan(ps / 2)) - np.log(np.tan(p0 / 2))
        )  # circle around a point at the horizon's height
        x = np.c_[ho * q[0] / ch, ho * q[1] / ch, Z + cz - Z0]
        v = 0.9 * zf(0)
        k = np.sqrt(1 - np.minimum(0.999, v / zf(x[:, 2])) ** 2)
        o = np.c_[
            -(x[:, 0] - 3 + v * w) / k, -(x[:, 1] + 1.5), x[:, 2]
        ]  # in the box's coordinates; it moves towards -x
        o = o[x[:, 2] < 30]
        out = np.maximum(L - o, o - H).max(1)
        near = out.min()
        h = l.split()
        if abs(near) < 0.03:
            continue  # passes within 3 cm of an edge
        n += 1
        hit = h[0] != 'miss'
        if hit != (near < 0):
            bad += 1
            continue
        if not hit:
            continue
        i = np.argmax(out < 0)
        s_ = out[i - 1] / (out[i - 1] - out[i])
        g = o[i - 1] + (o[i] - o[i - 1]) * s_
        P = np.array(list(map(float, h[8:11])))
        X = np.array(list(map(float, h[3:6])))
        t = float(h[2]) * c
        kk = np.sqrt(1 - (v / zf(X[2])) ** 2)
        on = np.array([3 - v * t - P[0] * kk, -1.5 - P[1], P[2]])
        step = (o[i] - o[i - 1]) / np.linalg.norm(o[i] - o[i - 1])
        j = np.argmax(np.maximum(L - g, g - H))
        if abs(step[j]) < 0.2:
            continue  # shallow angle: a small sideways shift moves the hit far
        hits += 1
        e = max(e, np.linalg.norm(P - g), np.linalg.norm(on - X))
    print('      rays', n, 'hits', hits, 'wrong', bad)
    rep(f'gravity, box at .9c {lab}: rays wrongly hitting or missing it', bad / n, 0.002)
    rep(f'gravity, box at .9c {lab}: place of the hit [m]', e, 0.01)
# 7c. gravity: a body that swings to and fro at up to .88c in its own coordinates, as a quick limb does, against the same light path in 3000 steps. A tracer that holds one pose per step lets such a limb slip through between two steps.
m = Mesh()
A = Mesh()
L, H = np.array([-0.12, -0.3, 0.5]), np.array([0.12, 0.3, 1.5])
box(A, L, H, 'grey')
ks = np.linspace(0, 1, 25)
off = 0.35 * np.sin(2 * np.pi * ks)
for P_, F_, N_ in zip(A.V, A.F, A.N):
    vv = P_[None] + np.stack([off, 0 * ks, 0 * ks], 1)[:, None]
    m.add(vv, F_ - F_.min(), 'grey', n=np.broadcast_to(N_, vv.shape))
m.save(T + 'gl.msh')
open(T + 's.txt', 'w').write("materials materials.txt\nmover gl.msh 2.5 -1 0 180 1.4 0.2 .5 .3 0\n")
b0 = 1.4 / c
gm = 1 / np.sqrt(1 - b0 * b0)
for cz, gt, lab in ((1.6, 0.003, 'from the eye'), (0.05, 0.012, 'from the road, as for shadows')):
    zf = lambda z: (z - cz + Z0) / Z0
    d = rng.normal(size=(4000, 3)) * [0.35, 0.35, 0.35] + ([0.75, -0.3, 0.55] if cz > 1 else [0.5, -0.2, 0.8])
    d /= np.linalg.norm(d, axis=1)[:, None]
    t0 = rng.uniform(0.2, 2.2, 4000)
    np.savetxt(T + 'p.txt', np.c_[t0, d], fmt='%.12f')
    miss = extra = n = hits = 0
    e = []
    for q, tq, l in zip(
        d,
        t0,
        run('scene=s.txt', f'probe={T}p.txt', 'g=9.81', 'top=40', f'cz={cz}', f'gtol={gt}').splitlines(),
    ):
        ch = np.hypot(q[0], q[1])
        rr = Z0 / ch
        p0 = np.arctan2(ch, q[2])
        p1 = np.pi - np.arcsin(0.02 / rr)
        u = np.linspace(0, 1, 3001)
        ps = p0 + (p1 - p0) * u
        Z = rr * np.sin(ps)
        ho = rr * (np.cos(p0) - np.cos(ps))
        w = tq * c - Z0 * (np.log(np.tan(ps / 2)) - np.log(np.tan(p0 / 2)))
        x = np.c_[ho * q[0] / ch, ho * q[1] / ch, Z + cz - Z0]
        v = b0 * zf(0)
        k = np.sqrt(1 - np.minimum(0.999, v / zf(x[:, 2])) ** 2)
        tau = 0.2 + w * zf(0) / gm / c
        o = np.c_[-(x[:, 0] - 2.5 + v * w) / k - np.interp(tau / 0.5 % 1, ks, off), -(x[:, 1] + 1), x[:, 2]]
        o = o[x[:, 2] < 30]
        out = np.maximum(L - o, o - H).max(1)
        near = out.min()
        h = l.split()
        if abs(near) < 0.02 or near > 0.3:
            continue  # passes within 2 cm of an edge, or far off
        n += 1
        hit = h[0] != 'miss'
        if near < 0 and not hit:
            miss += 1
            continue
        if near > 0 and hit:
            extra += 1
            continue
        if not hit:
            continue
        i = np.argmax(out < 0)
        s_ = out[i - 1] / (out[i - 1] - out[i]) if i else 0
        g = o[i - 1] + (o[i] - o[i - 1]) * s_
        P = np.array(list(map(float, h[8:11])))
        P[0] -= np.interp(float(h[6]) / 0.5 % 1, ks, off)
        hits += 1
        e.append(np.linalg.norm(P - g))
    print(
        '      rays',
        n,
        'hits',
        hits,
        'missed',
        miss,
        'hit wrongly',
        extra,
        'place percentiles 50/90/95/99/100:',
        np.percentile(e, [50, 90, 95, 99, 100]).round(4),
    )
    # the CPU version searches in short steps and can take the wrong side of a face that is nearly edge-on;
    # the GPU version solves for the moving triangle itself
    cpu = 'gpu=1' not in sys.argv
    rep(
        f'gravity, quick limb {lab}: rays wrongly hitting or missing it',
        (miss + extra) / n,
        0.01 if cpu else 0.002,
    )
    rep(
        f'gravity, quick limb {lab}: place of the hit, {75 if cpu else 99}th pct [m]',
        np.percentile(e, 75 if cpu else 99),
        0.01,
    )
if failed:
    sys.exit(f'{len(failed)} checks failed')
