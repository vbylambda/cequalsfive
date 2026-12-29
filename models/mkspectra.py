#!/usr/bin/env python3
"""Builds src/spectra.h (all tables) from published data. Not needed at run time or for building; kept so that every number can be traced.
Sources and what is measured, computed or estimated: models/SPECTRA.md
usage: mkspectra.py DATADIR   where DATADIR holds the unpacked PyPI wheels: pvlib/ lowtran/ pyspectral/ (e490_00a.dat inside) prosail/ refractiveindex/
"""

import sys, os, glob, re, csv, numpy as np

np.trapezoid = getattr(np, 'trapezoid', None) or np.trapz
"""LOWTRAN 7 band model, vertical column of the 1976 US standard atmosphere: optical path functions per constituent.
Reads the DATA statements of lowtran7.f (package 'lowtran' on PyPI)."""


class LT7:
    def __init__(s, f):
        L = open(f, errors='replace').read().split('\n')
        st = []
        for l in L:
            if not l.strip() or l[0] in 'Cc*!':
                continue
            l = l.split('!')[0][:72] if len(l) > 72 else l.split('!')[0]
            if len(l) > 5 and l[:5].strip() == '' and l[5] not in ' 0':
                st[-1] += l[6:]
            else:
                st.append(l)
        s.d = {}
        s.com = {}
        for q in st:
            q = q.strip()
            if re.match(r'(?i)DATA\b', q):
                for n, v in re.findall(r'([^/]+)/([^/]*)/', q[4:]):
                    names = [x.strip().split('(')[0] for x in re.split(r',(?![^(]*\))', n) if x.strip()]
                    vals = []
                    for t in v.replace(' ', '').split(','):
                        if not t:
                            continue
                        r = 1
                        if '*' in t:
                            a, t = t.split('*')
                            r = int(a)
                        try:
                            vals += [float(t.upper().replace('D', 'E'))] * r
                        except ValueError:
                            vals = None
                            break
                    if vals is None:
                        continue
                    if len(names) == 1:
                        s.d.setdefault(names[0], vals)
                    else:
                        for a, b in zip(names, vals):
                            s.d.setdefault(a, [b])
        g = lambda *k: np.concatenate([s.d[x] for x in k])
        s.st = st
        s.g = g

    def common(s, name, skip=()):
        for q in s.st:
            m = re.match(r'\s*COMMON\s*/\s*' + name + r'\s*/(.*)', q)
            if m:
                n = [(a, int(b)) for a, b in re.findall(r'(\w+)\s*\(\s*(\d+)\s*\)', m[1])]
                if all(a in s.d for a, b in n if a not in skip):
                    return np.concatenate([np.array(s.d[a])[:b] for a, b in n if a not in skip]), n
        raise KeyError(name)


BANDS = {
    'H2O': [
        (17, 0.9810, 0.3324),
        (18, 1.1406, -2.6343),
        (19, 0.9834, -2.5294),
        (20, 1.0443, -2.4359),
        (21, 0.9681, -1.9537),
        (22, 0.9555, -1.5378),
        (23, 0.9362, -1.6338),
        (24, 0.9233, -0.9398),
        (25, 0.8658, -0.1034),
        (26, 0.8874, -0.2576),
        (27, 0.7982, 0.0588),
        (28, 0.8088, 0.2816),
        (29, 0.6642, 0.2764),
        (30, 0.6656, 0.5061),
    ],
    'O3': [
        (31, 0.42, 1.3909),
        (32, 0.4221, 0.7678),
        (33, 0.3739, 0.1225),
        (34, 0.1770, 0.9827),
        (35, 0.3921, 0.1942),
    ],
    'CO2': [
        (36, 0.6705, -2.2560),
        (37, 0.7038, -5.0768),
        (38, 0.7258, -1.6740),
        (39, 0.6982, -1.8107),
        (40, 0.8867, -0.5327),
        (41, 0.7883, -1.3244),
        (42, 0.6899, -0.8152),
        (43, 0.6035, 0.6026),
        (43, 0.6035, 0.6026),
        (43, 0.6035, 0.6026),
    ],
    'CO': [(44, 0.7589, 0.6911), (45, 0.9267, 0.1716), (45, 0.9267, 0.1716)],
    'CH4': [(46, 0.7139, -0.4185)] * 4,
    'N2O': [(47, 0.3783, 0.9399)] + [(48, 0.7203, -0.1836)] * 5 + [(49, 0.7764, 1.1931)] * 5,
    'O2': [(50, 1.1879, 2.9738)] + [(51, 0.9353, 0.1936)] * 5,
}


class Col:
    """tau(gas, wavenumber) for air mass m; constituents h2o, o3, gas (CO2 N2O CO CH4 O2 N2)"""

    def __init__(s, f, pw=1.416, du=343.8, co2=370.0):
        M = s.M = LT7(f)
        d = M.d
        s.v = np.arange(300.0, 17900, 5.0)
        z = np.array(d['ALT'])
        P = np.array(d['P6'])
        T = np.array(d['T6'])
        am = lambda k: np.array(d['AMOL6%d' % k])
        air = am(8)
        x = {
            'H2O': am(1),
            'CO2': am(2) * co2 / 330,
            'O3': am(3),
            'N2O': am(4),
            'CO': am(5),
            'CH4': am(6),
            'O2': am(7),
        }
        ps = P / 1013.25
        ts = 273.15 / T
        con = 3.7194e-21 * 0 + 1
        Z = np.linspace(0, 120, 4801)

        def col(y):  # log interpolation in height
            y = np.maximum(y, 1e-60)
            return np.trapezoid(np.exp(np.interp(Z, z, np.log(y))), Z)

        cj = 3.7194e-21  # molecules/cm3*ppmv -> atm cm / km
        gm = x['H2O'] * 1e-6 * air * 18.015 / 6.022e23 * 1e6  # g/m3
        k = pw / (col(gm) * 0.1)
        gm = gm * k
        ko = du / 1000 / col(cj * air * x['O3'])
        x['O3'] = x['O3'] * ko
        s.info = (k, ko)
        s.W = {}
        for g, b in BANDS.items():
            base = gm * 0.1 if g == 'H2O' else cj * air * x[g]
            s.W[g] = [col(base * ps**n * ts**m) for _, n, m in b]
        cps = {'H2O': M.common('H2O')[0], 'O3': M.common('O3')[0], 'CO2': M.common('UFMIX1')[0]}
        u = M.common('UFMIX2')[0]
        i = 0
        for g, n in (('CO', 173), ('CH4', 493), ('N2O', 704), ('O2', 382)):
            cps[g] = u[i : i + n]
            i += n
        exps = {
            'H2O': 'AH2O',
            'O3': 'AO3',
            'CO2': 'ACO2',
            'CO': 'ACO',
            'CH4': 'ACH4',
            'N2O': 'AN2O',
            'O2': 'AO2',
        }
        s.c = {}
        for g in BANDS:
            lo = [int(q) for q in d['IWL' + g] if q >= 0]
            hi = [int(q) for q in d['IWH' + g] if q >= 0]
            i = 0
            C = np.full(len(s.v), -20.0)
            A = np.ones(len(s.v))
            W = np.zeros(len(s.v))
            for j, (a, b) in enumerate(zip(lo, hi)):
                n = (b - a) // 5 + 1
                vv = a + 5 * np.arange(n)
                cc = cps[g][i : i + n]
                i += n
                assert len(cc) == n, (g, j, len(cc), n)
                ix = ((vv - s.v[0]) / 5).astype(int)
                q = (ix >= 0) & (ix < len(s.v))
                C[ix[q]] = cc[q]
                A[ix[q]] = d[exps[g]][min(j, len(d[exps[g]]) - 1)]
                W[ix[q]] = s.W[g][j]
            assert i == len(cps[g]), (g, i, len(cps[g]))
            s.c[g] = (C, A, W)
        # water continuum (CKD as in LOWTRAN 7), N2 and O2 collision bands
        v = s.v
        S0 = M.common('SH2O', ('V1',))[0]
        S1 = M.common('S260')[0]
        F = M.common('FH2O')[0]
        gv = -20 + 10 * np.arange(2003.0)
        assert len(S0) == len(F) == 2003, (len(S0), len(F))
        rh = 3.3429e21 * gm / 2.6868e24
        f1 = ps * ts
        xl = 2.6868e24
        rz = 273.15 / 296
        w5 = xl * rh**2 / rz
        w10 = xl * rh * (f1 - rh) / rz
        w9 = w5 * np.clip((296 - T) / 36, 0, 1)
        w9 = w9 * (T <= 296)
        xh = 1 - 0.2333 * 4e4 / ((v - 1050) ** 2 + 4e4)
        r = lambda T: v * np.tanh(v / (0.6952 * T) / 2)
        R0, R1 = r(296.0), r(260.0)
        a0 = np.interp(v, gv, S0) * xh * R0
        a1 = np.interp(v, gv, S1) * xh * R1
        fd = 1 / (
            1 / np.exp(np.log(1.025 * 3.159e-8) - 2.75e-4 * v) + 1 / np.exp(np.log(8.97e-6) - 1.3e-3 * v)
        )
        s.cont = 1e-20 * (a0 * col(w5) + (a1 - a0) * col(w9) + (np.interp(v, gv, F) + fd) * R0 * col(w10))
        C4 = M.g('C401', 'C4115')
        assert len(C4) == 133
        s.n2 = np.where((v >= 2080) & (v <= 2740), np.interp(v, 2080 + 5 * np.arange(133.0), C4), 0) * col(
            0.781 * f1 * ps * np.sqrt(ts)
        )
        wo = cj * air * x['O2'] * ps
        dt = T - 220
        q = [np.array(d.get(k)) for k in ('O2S0', 'O2A', 'O2B')] if 'O2S0' in d else None
        s.o2c = 0 * v
        if q is not None:
            g2 = float(d['V1O2'][0]) + float(d['DVO2'][0]) * np.arange(len(q[0]))
            a = np.interp(v, g2, q[1], 0, 0)
            b = np.interp(v, g2, q[2], 0, 0)
            s.o2c = (
                np.interp(v, g2, q[0], 0, 0)
                / 0.20946
                * (col(wo) + a * col(wo * dt) + (a * a / 2 + b) * col(wo * dt**2))
            )
        s.o2col58 = col((1 + 0.83 * f1) * cj * air * x['O2'])

    def o3hh(s):  # Hartley and Huggins bands at 273 K, 1/(atm cm)
        q = s.M.common('O3HH0', ('V1C', 'V2C', 'DVC', 'NC'))[0]
        return 27370 + 5 * np.arange(len(q)), q * 0.26868

    def T(s, g, m=1.0):
        C, A, W = s.c[g]
        e = A * (np.log10(W * m + 1e-30) + C)
        t = np.exp(-(10 ** np.clip(e, -8, 2.2)))
        return np.where(C > -20, t, 1.0)

    def parts(s, m=1.0):
        h = s.T('H2O', m) * np.exp(-m * s.cont)
        o = s.T('O3', m)
        g = np.exp(-m * (s.n2 + s.o2c))
        for k in ('CO2', 'CO', 'CH4', 'N2O', 'O2'):
            g = g * s.T(k, m)
        return h, o, g


def find(d, n):
    return sorted(glob.glob(d + '/**/' + n, recursive=True))[0]


def interp(x, X, Y):
    return np.interp(np.log(x), np.log(X), Y)


def binavg(
    L, step, l, y, w
):  # triangular average on the logarithmic grid; falls back to interpolation where the source is coarser
    o = []
    ll = np.log(l)
    dw = np.gradient(l) * w
    for c in np.log(L):
        k = np.maximum(0, 1 - np.abs(ll - c) / step) * dw
        o.append((k * y).sum() / k.sum() if (k > 0).sum() > 2 else np.interp(c, ll, y))
    return np.array(o)


def hm(x):
    return (lambda r: '{' + ','.join(r) + '}')(
        [('%.3g' % v).replace('e-0', 'e-').replace('e+0', 'e').lstrip('0') if v else '0' for v in x]
    )


def fl(s):  # valid C++ float literals
    return re.sub(
        r'(?<![\w.])(-?)(\d*\.?\d+(?:e-?\d+)?)(?![\w.])',
        lambda m: m[1] + m[2] + ('f' if '.' in m[2] or 'e' in m[2] else ''),
        s,
    )


def wrap(s, n=150):
    o = []
    l = ''
    for t in s.split(','):
        if len(l) + len(t) > n:
            o.append(l)
            l = ''
        l += t + ','
    return '\n'.join(o + [l[:-1]])


def nk(d, rel):
    f = d + '/refractiveindex/refractiveindex/database/data/' + rel
    t = open(f).read()
    b = t.split('data: |')[-1]
    r = []
    for q in b.split('\n'):
        w = q.split()
        try:
            r.append([float(x) for x in w]) if w else 0
        except ValueError:
            break
    return np.array(r)


def atmosphere(d):
    N, l0, l1 = 448, 0.045, 32.0
    L = l0 * np.exp(np.arange(N) * np.log(l1 / l0) / (N - 1))
    st = np.log(l1 / l0) / (N - 1)
    m = 1.5
    g = np.array([[float(x) for x in r] for r in list(csv.reader(open(find(d, 'ASTMG173.csv'))))[2:]])
    l = g[:, 0] / 1000
    E0 = g[:, 1]
    Ed = g[:, 3]
    e = np.array(
        [
            [float(x) for x in q.split()[:2]]
            for q in open(find(d, 'e490_00a.dat'))
            if q.strip() and q.lstrip()[0] != '#' and len(q.split()) > 1
        ]
    )
    # sun: photon occupation relative to a 5778 K black body of the same angular size
    Om = 2 * np.pi * (1 - np.cos(0.004652))
    bb = lambda x: 1 / np.expm1(14387.77 / x / 5778)
    occ = lambda x, E: E / Om * x**5 / 1.191043e8 / bb(x)  # E in W/m2/um
    r490 = binavg(L, st, e[:, 0], occ(e[:, 0], e[:, 1]), 1 + 0 * e[:, 0])
    rg = binavg(L, st, l, occ(l, E0 * 1000), 1 + 0 * l)
    w = np.clip((np.log(L / 0.281)) / 0.03, 0, 1) * np.clip(np.log(4.0 / L) / 0.03, 0, 1)
    sun = r490 * (1 - w) + rg * w
    sun[L < 0.1195] = 1
    sun = np.where(L > 10, 1 + (sun - 1) * np.clip(np.log(20 / L) / np.log(2), 0, 1), sun)
    # gases, LOWTRAN 7 column at the reference air mass
    c = Col(find(d, 'lowtran7.f'))
    h, o, q = c.parts(m)
    wl = 1e4 / c.v[::-1]
    T = lambda t: -np.log(np.maximum(binavg(L, st, wl, t[::-1], 1 / wl**2), 1e-26)) / m
    th, to, tg = T(h), T(o), T(q)
    th[L < 0.56] = 0
    tg[L < 0.6] = 0
    to[L < 3.0] = 0
    M = c.M
    du = 0.3438
    v = 1e4 / L
    c8 = np.array(M.d['C8'])[:102]
    gv = np.r_[13000 + 200 * np.arange(56.0), 27500 + 500 * np.arange(46.0)]
    # ozone: Molina & Molina 1986 (185-245 nm), Bass & Paur (245-365 nm), Chappuis band
    ov = M.g('C02281', 'C02361') * 0.26868
    bass = c.o3hh()
    lam = 1e4 / (40800 + 100 * np.arange(133.0))
    o3 = np.zeros(N)
    x = [(1e4 / bass[0], bass[1]), (lam, ov)]
    for X, Y in x:
        k = (L >= X.min()) & (L <= X.max())
        o3[k] = binavg(L[k], st, X[::-1], Y[::-1], 1 + 0 * X) * du
    vis = L >= 0.4102
    o3[vis] = np.interp(v[vis], gv, c8, 0, 0) * du
    o3[L < lam.min()] = ov[-1] * du
    to = to + o3
    # O2 below 0.28 um: Herzberg continuum and Schumann-Runge bands (LOWTRAN 7), then saturated Schumann-Runge continuum
    Y = v / 48811.0
    hz = 6.884e-24 * Y * np.exp(-69.738 * np.log(Y) ** 2) - np.where(
        v <= 40000, (40000 - v) / 4000 * 7.917e-27, 0
    )
    hz = np.where((v > 36000), np.maximum(hz, 0), 0) * 2.6868e19 * c.o2col58
    tg = tg + hz
    sh = M.common('SHUR', ('SHDUM',))[0][:423]
    sv = 49600 + 5 * np.arange(len(sh))
    ts = np.exp(-(10 ** np.clip(0.4704 * (np.log10(c.W['O2'][1] * m) + sh), -8, 2)))
    k = (L >= 1e4 / sv[-1]) & (L <= 1e4 / sv[0])
    tg[k] += -np.log(np.maximum(binavg(L[k], st, 1e4 / sv[::-1], ts[::-1], 1 + 0 * sv), 1e-26)) / m
    tg[L < 1e4 / sv[-1]] = 60
    lt = (th.copy(), to.copy(), tg.copy())
    # 0.28 to 4 um: G173 direct beam / extraterrestrial, less Rayleigh and aerosol; shared out in proportion to the LOWTRAN optical depths
    ray = 0.00864 * l**-4 * (1 + 0.0113 / l**2)
    Tt = Ed / np.maximum(E0, 1e-30)
    res = -np.log(np.maximum(Tt, 1e-26)) / m - ray
    oz = np.interp(1e4 / l, gv, c8, 0, 0) * du
    win = [
        (0.395, 0.40),
        (0.44, 0.46),
        (0.49, 0.50),
        (0.675, 0.683),
        (0.745, 0.755),
        (0.775, 0.783),
        (0.865, 0.875),
        (1.02, 1.05),
        (1.235, 1.243),
        (1.62, 1.64),
        (2.12, 2.14),
    ]
    X = []
    Yy = []
    for a, b in win:
        k = (l >= a) & (l <= b)
        X.append(np.log((a + b) / 2))
        Yy.append(np.log(max(1e-4, np.median((res - oz)[k]))))
    A = np.polyfit(X, Yy, 1)
    aer = np.exp(np.polyval(A, np.log(l)))
    rep = ['G173 aerosol fit: tau = %.4f l^%.3f' % (np.exp(A[1]), A[0])]
    gas = binavg(L, st, l, np.clip(Tt * np.exp(m * (ray + aer)), 1e-26, 1), E0 + 1e-12)
    tau = -np.log(gas) / m
    S = th + to + tg
    k = (L > 0.2835) & (L < 3.95)
    S2 = np.where(S > 1e-5, S, 1)
    fr = [np.where(S > 1e-5, t / S2, 1.0 * (i == 2)) for i, t in enumerate((th, to, tg))]
    weak = S <= 1e-5
    fr[1] = np.where(weak & (L < 0.8), 1, fr[1])
    fr[2] = np.where(weak & (L < 0.8), 0, fr[2])
    sm = (L > 0.34) & (L < 0.56)
    tau = np.where(sm, to, tau)  # NO2 and noise of a few 0.001 here: keep the ozone value
    out = [np.clip(np.where(k, tau * f, t), 0, 60) for f, t in zip(fr, (th, to, tg))]
    return L, out, sun, lt, (l, E0, Ed, ray, aer), rep, c


# ---- materials on a logarithmic grid of 96 wavelengths, 0.2 to 16 um
NG, G0, G1 = 96, 0.2, 16.0
MG = G0 * np.exp(np.arange(NG) * np.log(G1 / G0) / (NG - 1))
GS = np.log(G1 / G0) / (NG - 1)


def kn(s):  # "wavelength:value ..." -> table, linear in log wavelength
    a = np.array([[float(x) for x in q.split(':')] for q in s.split()])
    return interp(MG, a[:, 0], a[:, 1])


def fresn(n, k):
    return ((n - 1) ** 2 + k * k) / ((n + 1) ** 2 + k * k)


def nkR(t):
    return binavg(MG, GS, t[:, 0], fresn(t[:, 1], t[:, 2]), 1 + 0 * t[:, 0])


def materials(d):
    C = {}
    one = np.ones(NG)
    z = 0 * one
    L = MG
    w = nk(d, 'main/H2O/nk/Segelstein.yml')
    wk = interp(L, w[:, 0], w[:, 2])
    mw = 4 * np.pi * wk / L * 1e3  # water absorption, 1/mm
    mwf = lambda x: 4 * np.pi * interp(x, w[:, 0], w[:, 2]) / x * 1e3
    # skin: diffusion theory with measured in-vivo coefficients; NIST measurements below 0.35 um
    sp = lambda x: 2.45 * (x / 0.65) ** -1.035
    ma = lambda x: 0.010 + 0.30 * mwf(x)

    def rd(a, s, n=1.4):
        ap = s / (a + s)
        q = np.sqrt(3 * (1 - ap))
        r = -1.44 / n**2 + 0.71 / n + 0.668 + 0.0636 * n
        A = (1 + r) / (1 - r)
        return ap / 2 * (1 + np.exp(-4 / 3 * A * q)) * np.exp(-q)

    mel = lambda x, f: np.exp(-4 * 0.006 * f * 6.6e11 * (x * 1000) ** -3.33)
    lo, hi = (rd(ma(L), sp(L)) * mel(L, f) for f in (0.25, 0.03))
    rl, rh = (rd(0.02, 2.45) * mel(0.65, f) for f in (0.25, 0.03))
    m = (hi - lo) / (rh - rl)
    a = lo - m * rl
    uv = kn('.2:.02 .25:.028 .28:.021 .30:.028 .32:.070 .34:.115 .36:.15 .4:.18')
    u = L < 0.5
    a = np.where(u, 0.01, a)
    m = np.where(u, (uv - 0.01) / 0.27, m)
    C['skin'] = (np.maximum(a, 0.004), np.maximum(m, 0), z)
    # scattering length of light in skin relative to 650 nm (NIR computed, visible and UV estimated as before)
    D = lambda a, s: 1 / np.sqrt(3 * a * (a + s))
    sss = np.where(
        L > 0.72,
        D(ma(L), sp(L)) / D(0.02, 2.45),
        kn('.2:.015 .30:.03 .40:.11 .47:.20 .55:.33 .60:.62 .65:1 .72:1.2'),
    )
    sss = np.maximum(sss, 0.008)
    # leaves: PROSPECT-D
    import types

    pm = types.ModuleType('prosail')
    pm.spectral_lib = None
    sys.modules['prosail'] = pm
    ns = {'np': np}
    exec(open(find(d, 'prospect_d.py')).read(), ns)
    t = np.loadtxt(find(d, 'prospect_d_spectra.txt')).T  # columns: nm nr kab kcar kant kbrown kw km
    wv, R, T = ns['prospect_d'](
        1.5, 45.0, 10.0, 0.0, 0.012, 0.006, 0.0, t[1], t[2], t[3], t[5], t[6], t[7], t[4]
    )
    wv = wv / 1000.0
    R = binavg(L, GS, wv, R, 1 + 0 * wv)
    T = binavg(L, GS, wv, T, 1 + 0 * wv)
    R = np.maximum(R - 0.03, 0.005) / 0.97
    out = kn('2.5:.035 2.7:.012 3.0:.01 3.8:.03 4.5:.015 6:.01 16:.01')
    r = np.where(L < 0.4, 0.03, np.where(L > 2.5, np.minimum(out, R[L <= 2.5][-1]), R))
    tp = np.where(L < 0.4, 0.02, np.where(L > 2.5, 0.05, np.minimum(T / R, 2.0)))
    C['plant'] = (r, z, z)
    # fabric
    C['fabric'] = (
        kn(
            '.2:.03 .25:.04 .30:.05 .36:.06 .5:.2 .70:.30 .76:.50 .80:.54 1.0:.57 1.12:.57 1.2:.55 1.3:.57 1.38:.55 1.49:.46 1.6:.52 1.68:.51 1.8:.52 1.93:.36 2.0:.42 2.106:.35 2.2:.38 2.328:.28 2.5:.22 2.7:.15 3.0:.05 3.4:.05 3.8:.12 4.5:.09 6:.03 8:.03 16:.03'
        ),
        kn('.2:.05 .25:.1 .30:.25 .36:.7 .5:.9 .70:.7 .76:.35 .9:.25 1.3:.2 2.5:.1 3:0 16:0'),
        z,
    )
    hr = lambda r0: (lambda q: 1 + q - np.sqrt(q * q + 2 * q))((1 - r0) ** 2 / (2 * r0) * (L / 0.65) ** -3.33)
    bd = kn(
        '.2:.8 .9:1 1.1:1 1.2:.97 1.35:.95 1.47:.8 1.65:.93 1.73:.85 1.83:.9 1.94:.6 2.05:.68 2.18:.6 2.35:.5 2.5:.42 2.7:.3 3:.08 3.4:.07 4:.15 5:.1 6:.03 16:.03'
    )
    a1, b1 = hr(0.03), hr(0.25)
    m = (b1 - a1) / 0.22
    C['hair'] = (np.maximum((a1 - 0.03 * m) * bd, 0.004), m * bd, z)
    # masonry; silicate bands from optical constants of illite and silica, scaled to the measured total emissivity 0.93
    q = lambda f: nkR(nk(d, f))
    si = 0.6 * q('other/clays/illite/nk/Querry.yml') + 0.4 * q('main/SiO2/nk/Popova.yml')
    k = (L > 8) & (L < 14)
    si = si * 0.065 / si[k].mean()
    tir = np.where(L > 7.2, si, 0)
    mm = kn(
        '.2:.15 .25:.2 .30:.35 .34:.55 .36:.7 .5:.9 .70:1 .78:1.05 .87:1.04 1.1:1.14 1.4:1.10 1.45:1.08 1.65:1.18 1.8:1.16 1.93:1.02 2.1:1.12 2.2:1.07 2.34:1.04 2.5:.95 2.75:.5 3.0:.3 3.4:.4 3.9:.55 4.5:.45 5.5:.25 6.2:.12 7:.05 7.6:0 16:0'
    )
    C['mineral'] = (kn('.2:.02 .5:.01 .7:0 4:0 6:.02 7:.02 7.6:0 16:0') + tir, mm, z)
    C['asphalt'] = (
        kn(
            '.2:.03 .36:.01 .7:0 .8:.008 1.1:.02 1.65:.042 1.72:.036 1.85:.045 2.2:.05 2.31:.036 2.5:.032 2.75:.02 3.0:.01 3.4:.01 3.9:.03 5:.02 7:.01 7.6:0 16:0'
        )
        + 0.45 * tir,
        mm,
        z,
    )
    # paint: TiO2 white and organic pigments; c is the share of near-infrared reflectance that coloured (not black) pigments keep
    C['paint'] = (
        kn('.2:.03 .36:.02 .38:.01 .7:0 5:.01 8:.02 16:.02'),
        kn(
            '.2:.02 .30:.02 .34:.03 .36:.05 .38:.25 .41:.9 .7:1 1.1:.98 1.2:.95 1.4:.9 1.65:.86 1.73:.72 1.85:.76 2.1:.72 2.31:.45 2.5:.4 2.7:.33 3.0:.15 3.4:.06 4:.15 5:.08 6:.03 16:.02'
        ),
        kn(
            '.2:0 .7:0 .76:.25 .85:.34 1.1:.40 1.4:.38 1.65:.36 1.73:.28 2.1:.28 2.31:.16 2.5:.12 3:.02 4:.02 6:0 16:0'
        ),
    )
    C['dark'] = (
        kn('.2:.015 .5:.008 1:.006 2:.01 16:.01'),
        kn('.2:.7 .36:.9 .7:1 1.1:1.05 2.2:1.15 3:.6 3.4:.4 5:.4 16:.2'),
        z,
    )
    # metals: loss relative to that at 650 nm
    for n, t in (('metal', nk(d, 'main/Al/nk/Rakic.yml')), ('chrome', nk(d, 'main/Cr/nk/Rakic-BB.yml'))):
        t = t[t[:, 0] > 0.1]
        R = nkR(t)
        k = (1 - R) / (1 - interp(0.65, t[:, 0], fresn(t[:, 1], t[:, 2])))
        k = np.where(k > 1, 1 + (k - 1) / 3, k) if n == 'metal' else k
        if n == 'chrome':
            k = np.where(L < 0.25, k[np.argmax(L >= 0.25)], k)
        C[n] = (1 - k, k, z)
    C['unit'] = (one, z, z)
    C['black'] = (z, z, z)
    # 5 mm clear float glass, internal transmittance relative to 0.55 um
    g = nk(d, 'glass/misc/soda-lime/nk/Rubin-clear.yml')
    kv = interp(L, g[:, 0], g[:, 1])
    gt = np.exp(-4 * np.pi * kv * 5000 / L)
    g5 = np.exp(-4 * np.pi * interp(0.55, g[:, 0], g[:, 1]) * 5000 / 0.55)
    gl = np.where((L < 0.30) | (L > 4.6), 0, np.minimum(gt / g5, 1.03))
    # clouds: optically thick, 10 um droplets; similarity theory with the measured absorption of water
    s1 = 0.5 * (1 - np.exp(-1.7 * 4 * np.pi * wk / L * 10))
    gg = 0.86
    s = np.sqrt(s1 / (s1 + (1 - s1) * (1 - gg)))
    cl = (1 - s) * (1 - 0.139 * s) / (1 + 1.17 * s)
    cl = np.where(L > 5, np.minimum(cl, 0.02), cl)
    al = lambda n, r: C[n][0] + C[n][1] * r
    vis = np.interp(L, [0.38, 0.7], [0.12, 0.19])
    ga = 0.6 * al('asphalt', 0.077) + 0.4 * al('mineral', 0.33)
    ga = np.where((L >= 0.38) & (L <= 0.70), vis, ga)
    return C, dict(TH_PLANT=tp, GL_T=gl, SSS_L=sss, CLOUD_R=cl, GROUND_A=ga)


ORDER = [
    'mineral',
    'fabric',
    'skin',
    'plant',
    'paint',
    'metal',
    'chrome',
    'unit',
    'black',
    'dark',
    'asphalt',
    'hair',
]
if __name__ == '__main__':
    d = sys.argv[1]
    L, (h, o, g), sun, lt, G, rep, c = atmosphere(d)
    C, X = materials(d)
    arr = lambda n, x, s: 'static const float %s[%s]={\n%s};\n' % (n, s, wrap(fl(hm(np.round(x, 5)))[1:-1]))
    s = '#pragma once\n// Measured and published spectra. Generated by models/mkspectra.py; sources, and what is measured or estimated: models/SPECTRA.md\n// Atmosphere and sun: AIRN wavelengths, equal steps in log wavelength from AIR0 to AIR1 (um), the same grid as the sky tables in sky.h.\n// Vertical optical depths are effective ones: -ln(transmission averaged over the step)/1.5 at air mass 1.5, so bands that are saturated line by line\n// are exact at air mass 1.5 and close to it elsewhere. SUN_R: sunlight above the atmosphere divided by a 5778 K black body.\nconst int AIRN=448;const float AIR0=.045f,AIR1=32.f;\n'
    s += (
        arr('AIR_H2O', h, 'AIRN')
        + arr('AIR_O3', o, 'AIRN')
        + arr('AIR_GAS', g, 'AIRN')
        + arr('SUN_R', sun, 'AIRN')
    )
    s += '// Materials: MGN wavelengths, equal steps in log wavelength from MG0 to MG1 (um).\n// Reflectance outside the visible = A + M*r + C*chroma*(1-r); r = the colour\'s own red (infrared) or blue (ultraviolet) reflectance. Rows follow CLS in material.h.\nconst int MGN=96,NCLS=12;const float MG0=.2f,MG1=16.f;\n'
    for i, n in enumerate(('REF_A', 'REF_M', 'REF_C')):
        s += (
            'static const float %s[NCLS][MGN]={\n' % n
            + ',\n'.join('{' + wrap(fl(hm(np.round(C[k][i], 4)))[1:-1]) + '}/*%s*/' % k for k in ORDER)
            + '};\n'
        )
    for k, cm in (
        ('TH_PLANT', 'transmittance / reflectance of a leaf'),
        ('GL_T', '5 mm clear glass, relative to 0.55 um'),
        ('SSS_L', 'diffusion length in skin relative to 0.65 um'),
        ('CLOUD_R', 'reflectance of thick cloud'),
        ('GROUND_A', 'mean reflectance of the street, for the light it returns to the sky'),
    ):
        s += '// ' + cm + '\n' + arr(k, X[k], 'MGN')
    open(
        (
            sys.argv[2]
            if len(sys.argv) > 2
            else os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src/spectra.h')
        ),
        'w',
    ).write(s)
    print(rep[0], len(s), 'bytes')
