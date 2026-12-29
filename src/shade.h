#pragma once
#include "scene.h"
// Surface textures (surf), reflectance spectra and BSDFs.
// ---------- shading
static inline Rgb mix(Rgb a, Rgb b, D t) {
  return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
}
static inline Rgb mul(Rgb a, D t) {
  return {a.r * t, a.g * t, a.b * t};
}
D PIXA = 6e-4; // half the angle of one pixel (the samples inside it smooth the rest); main() sets it. fp
               // below is the ray footprint in metres: detail finer than that is averaged out
static inline D fade(D w) {
  return 1 - smooth(.3, .9, w);
} // w = footprint / feature size
static D fbmf(V p, int o, D w) {
  D a = .5, s = 0, t = 0;
  for (int i = 0; i < o; i++) {
    D k = fade(w);
    t += a;
    s += a * .5 * (1 - k);
    if (k > 0)
      s += a * k * vnoise(p);
    a *= .5;
    w *= 2.03;
    p = p * 2.03 + V(17.1, 3.7, 9.2);
  }
  return s / t;
} // band-limited fbm, w = footprint in units of p
static D cells(D x, D y, int seed, int &id) {
  int X = floor(x), Y = floor(y);
  D b = 9;
  for (int i = -1; i < 2; i++)
    for (int j = -1; j < 2; j++) {
      uint32_t q = hashi(X + i, Y + j, seed);
      D dx = X + i + .1 + .8 * (q & 0xffff) / 65536. - x, dy = Y + j + .1 + .8 * (q >> 16) / 65536. - y,
        d = dx * dx + dy * dy;
      if (d < b) {
        b = d;
        id = q;
      }
    }
  return sqrt(b);
} // nearest stone centre
struct Tile2 {
  int q, r;
  D fx, fy, ed;
};
static inline Tile2 bond(D U, D W, D bw, D bh) {
  Tile2 t;
  t.r = floor(W / bh);
  D u = U / bw + (t.r & 1) * .5;
  t.q = floor(u);
  t.fx = (u - t.q) * bw;
  t.fy = W - t.r * bh;
  t.ed = min(min(t.fx, bw - t.fx), min(t.fy, bh - t.fy));
  return t;
}
const D BW = .225, BH = .075, PW = .6, PH = .45;
static D crack(D U, D W) {
  return fabs(fbm(V(U * .8, W * .8, 7), 4) - .5);
}
// utility trench reinstatements in the carriageway: signed distance to the edge of the nearest patch (inside
// > 0)
static D patch(D U, D W, int &id) {
  D b = -1e9;
  int q = floor(U / 6.5);
  id = 0;
  for (int i = q - 1; i <= q + 1; i++) {
    if (h01(i, 5, 71) > .55)
      continue;
    D L = .4 + 1.2 * h01(i, 5, 72), H = .25 + .5 * h01(i, 5, 73), x = (i + .2 + .6 * h01(i, 5, 74)) * 6.5,
      y = -8.2 + 6 * h01(i, 5, 75);
    D d = min(L - fabs(U - x), H - fabs(W - y)) + .05 * (vnoise(V(U * 4, W * 4, 61)) - .5);
    if (d > b) {
      b = d;
      id = i;
    }
  }
  return b;
}
static const D RELIEF[] = {0, 4, 2.5, 3, 1, 1, 8, 0,
                           0, 0, 2.5, 0, 1, 0, 2, .5}; // default relief (mm) for each texture
// Height field in metres; the normal comes from its gradient, so joints, stones and folds are lit coherently.
static D height(const Mat &m, D R, D U, D W, V p, D fp) {
  switch (m.tex) {
  case T_BRICK: {
    Tile2 t = bond(U, W, BW, BH);
    D e = .0045 + .003 * vnoise(V(U * 60, W * 60, 1));
    D a = fade(fp / .03), h = 0;
    if (a > 0)
      h = R * a * smooth(e - .003, e + .004 + fp * .5, t.ed) +
          a * ((t.fx - BW / 2) * (h01(t.q, t.r, 21) - .5) + (t.fy - BH / 2) * (h01(t.q, t.r, 22) - .5)) *
              .035;
    return h + R * (.35 * fbmf(V(U * 45, W * 45, 3), 2, fp * 45) +
                    .13 * fbmf(V(U * 230, W * 230, 8), 2, fp * 230));
  }
  case T_PAVE: {
    Tile2 t = bond(U, W, PW, PH);
    D a = fade(fp / .25);
    return R * a * smooth(.0015, .007 + fp * .5, t.ed + .002 * vnoise(V(U * 30, W * 30, 4))) +
           a * ((t.fx - PW / 2) * (h01(t.q, t.r, 41) - .5) + (t.fy - PH / 2) * (h01(t.q, t.r, 42) - .5)) *
               .016 +
           R * (.5 * fbmf(V(U * 7, W * 7, 2), 2, fp * 7) + .12 * fbmf(V(U * 170, W * 170, 6), 2, fp * 170));
  }
  case T_ASPH: {
    D h = 0;
    int id, pi;
    D a = fade(fp * 105);
    D pd = patch(U, W, pi);
    D k = pd > 0 ? .55 : 1;
    if (a > 0) {
      D d = cells(U * 105, W * 105, 3, id);
      h = R * .45 * k * a * (1 - d * d * 1.3);
    }
    h += R * .3 * k * fbmf(V(U * 330, W * 330, 9), 2, fp * 330) +
         R * 1.2 * fbmf(V(U * 1.7, W * 2.3, 5), 2, fp * 2.3);
    a = fade(fp / .012);
    if (a > 0) {
      h -= .004 * a * (1 - smooth(.001, .0045, crack(U, W)));
      h += .002 * a * smooth(-.012, .012, pd);
    }
    return h;
  }
  case T_STUCCO:
    return R * (1.6 * fbmf(V(U * 5, W * 5, 1), 3, fp * 5) + .35 * fbmf(V(U * 90, W * 90, 5), 3, fp * 90));
  case T_TILE: {
    Tile2 t = bond(U, W, .27, .2);
    D a = fade(fp / .08);
    return a * (R * (1 - t.fy / .2) * smooth(0, .002 + fp * .5, min(t.fx, .27 - t.fx)) +
                t.fx * (h01(t.q, t.r, 23) - .5) * .04) +
           R * .12 * fbmf(V(U * 60, W * 30, 2), 3, fp * 60);
  }
  case T_WOOD:
    return R * (.22 * fbmf(V(U * 5, W * 110, 2), 3, fp * 110) + .3 * fbmf(V(U * 1.5, W * 14, 6), 2, fp * 14));
  case T_KERB: {
    D q = U / .915, fx = (q - floor(q)) * .915;
    V c = V(U, p.y, p.z);
    return R * (fade(fp / .05) * smooth(.001, .006 + fp * .5, min(fx, .915 - fx)) +
                .18 * fbmf(c * 140, 3, fp * 140) + .6 * fbmf(c * 9, 2, fp * 9));
  }
  case T_CLOTH:
    return R * (1.3 * fbmf(p * 13., 2, fp * 13) + .45 * fbmf(p * 37., 2, fp * 37) +
                .05 * fbmf(p * 800., 1, fp * 800));
  case T_NOISE:
    return R * (fbmf(p * max(4.f, m.scale) * 2., 4, fp * max(4.f, m.scale) * 2) +
                .25 * fbmf(p * 260., 2, fp * 260));
  case T_STREAK:
    return R * (fbmf(V(U * 30, W * 3, 1), 3, fp * 30));
  default:
    return R * (fbmf(p * 165., 2, fp * 165) + .6 * fbmf(p * 60., 1, fp * 60));
  }
} // lacquer: orange peel with 6-15 mm waves
static void surf(const Hit &h, Surf &s, D fp = 1e9, V dir = V()) {
  const Mesh &M = h.mv < 0 ? *statMesh : *meshes[movers[h.mv].mesh];
  const int *f = &M.f[h.prim * 3];
  float a = 1 - h.u - h.v;
  s.prim = h.prim;
  const Mat &m = mats[M.m[h.prim]];
  s.m = &m;
  s.c = m.c;
  s.rough = m.rough;
  s.b1 = s.b2 = V();
  s.U = a * M.uv[f[0] * 2] + h.u * M.uv[f[1] * 2] + h.v * M.uv[f[2] * 2];
  s.Vv = a * M.uv[f[0] * 2 + 1] + h.u * M.uv[f[1] * 2 + 1] + h.v * M.uv[f[2] * 2 + 1];
  V P[3], Q[3];
  s.tau = h.e.w / C;
  if (grav)
    s.tau *= zf(h.e.p.z);
  s.pos = h.e.p;
  if (h.mv < 0) {
    for (int k = 0; k < 3; k++) {
      const float *q = &M.v[f[k] * 3], *r = &M.n[f[k] * 3];
      P[k] = V(q[0], q[1], q[2]);
      Q[k] = V(r[0], r[1], r[2]);
    }
    s.ng = norm(cross(P[1] - P[0], P[2] - P[0]));
    V nn = Q[0] * a + Q[1] * h.u + Q[2] * h.v;
    s.n = dot(nn, nn) > 1e-8 ? norm(nn) : s.ng;
  } else {
    const Mover &mv = movers[h.mv];
    s.tau = h.tau;
    s.pos = h.ob;
    D fr = 0;
    int t0 = 0, t1 = 0;
    if (M.nT > 1) {
      fr = frac1(h.tau / mv.period) * (M.nT - 1);
      t0 = min((int)fr, M.nT - 2);
      t1 = t0 + 1;
      fr -= t0;
    }
    V vel;
    D wt[3] = {a, h.u, h.v};
    for (int k = 0; k < 3; k++) {
      size_t i0 = ((size_t)t0 * M.nV + f[k]) * 3, i1 = ((size_t)t1 * M.nV + f[k]) * 3;
      V p0(M.v[i0], M.v[i0 + 1], M.v[i0 + 2]), p1(M.v[i1], M.v[i1 + 1], M.v[i1 + 2]);
      P[k] = p0 * (1 - fr) + p1 * fr;
      Q[k] = V(M.n[i0], M.n[i0 + 1], M.n[i0 + 2]) * (1 - fr) + V(M.n[i1], M.n[i1 + 1], M.n[i1 + 2]) * fr;
      if (M.nT > 1) {
        int K = M.nT - 1;
        size_t im = ((size_t)((t0 + K - 1) % K) * M.nV + f[k]) * 3,
               ip = ((size_t)((t1 % K) + 1) * M.nV + f[k]) * 3;
        V pm(M.v[im], M.v[im + 1], M.v[im + 2]),
            pp(M.v[ip], M.v[ip + 1], M.v[ip + 2]); // central differences: continuous limb velocity
        vel = vel + ((p1 - pm) * (1 - fr) + (pp - p0) * fr) * (.5 * wt[k] * K / mv.period / C);
      }
    }
    s.ng = norm(cross(P[1] - P[0], P[2] - P[0]));
    V nn = Q[0] * a + Q[1] * h.u + Q[2] * h.v;
    s.n = dot(nn, nn) > 1e-8 ? norm(nn) : s.ng;
    if (m.wheel) {
      D om = mv.v / mv.Rw / C;
      vel = V(om * s.Vv, 0, -om * s.U);
    }
    D vl = len(vel);
    if (vl > .95)
      vel = vel * (.95 / vl);
    D be = mv.beta;
    if (grav)
      be = mv.beta * zf(0) / zf(h.e.p.z);
    s.b1 = V(be, 0, 0);
    s.b2 = vel;
  }
  if (fp > 1e8 && m.tex != T_IMG)
    return; // shadow rays and probes need no texture
  D cs = dir.x || dir.y || dir.z ? fabs(dot(s.ng, dir)) : 1;
  fp = max(2e-4, fp / sqrt(max(.03, cs))); // footprint widened by grazing incidence
  V p = s.pos;
  D U = s.U, W = s.Vv;
  Rgb c = s.c;
  V tg = fabs(s.n.z) > .9 ? V(1, 0, 0) : norm(cross(V(0, 0, 1), s.n)), bt = cross(s.n, tg);
  tg = cross(bt, s.n);
  if (m.type == GLASS) {
    if (m.wavy >
        0) { // old drawn glass: slow slope variations; radiance() uses the normal for the reflection only
      D k = m.wavy * 4.5;
      V q = p * 4.;
      D sx = (vnoise(q) - .5) + .5 * (vnoise(q * 2.7 + V(3, 9, 1)) - .5),
        sy = (vnoise(q + V(31, 7, 5)) - .5) + .5 * (vnoise(q * 2.7 + V(8, 2, 40)) - .5);
      s.n = norm(s.n + tg * (k * sx) + bt * (k * sy));
    }
    return;
  }
  bool wall = h.mv < 0 && fabs(s.ng.z) < .3;
  if (h.mv >= 0 && meshes[movers[h.mv].mesh]->nT > 1) {
    p = V();
    D w3[3] = {a, h.u, h.v};
    for (int k = 0; k < 3; k++)
      p = p + V(M.v[f[k] * 3], M.v[f[k] * 3 + 1], M.v[f[k] * 3 + 2]) * w3[k];
  } // texture sticks to the body: use its first pose
  switch (m.tex) {
  case T_BRICK: {
    Tile2 t = bond(U, W, BW, BH);
    D e = .0045 + .003 * vnoise(V(U * 60, W * 60, 1)), w = max(.0015, fp * .6);
    D k = h01(t.q, t.r, 7), k2 = h01(t.q, t.r, 9), fd = fade(fp / .09);
    D v = .72 + .5 * k;
    if (k2 > .86)
      v *= .62;
    c = mul(c, .94 + (v - .94) * fd);
    c.r *= 1 + fd * (.12 * h01(t.q, t.r, 3) - .06);
    c = mul(c, .8 + .4 * fbmf(V(U * 45, W * 45, k * 20), 4, fp * 45));
    D mt = 1 - smooth(e - w, e + w, t.ed);
    mt = .17 + (mt - .17) * fade(fp / .05);
    c = mix(c, mul(m.c2, .75 + .5 * fbmf(V(U * 30, W * 30, 4), 2, fp * 30)), mt);
    c = mul(c, .72 + .56 * fbmf(V(U * .5 + p.y, W * .18, 3), 4, fp * .5));
    D ef = smooth(.62, .78, fbmf(V(U * 1.3, W * 1.9, 23 + floor(p.x * .1)), 4, fp * 2));
    c = mix(c, Rgb{.48, .45, .41}, ef * .22);
    s.rough = .9;
    break;
  } // soot and salt bloom
  case T_PAVE: {
    Tile2 t = bond(U, W, PW, PH);
    D w = max(.0015, fp * .6), fd = fade(fp / .4), k = h01(t.q, t.r, 11);
    D v = .86 + .26 * k;
    if (h01(t.q, t.r, 12) > .94)
      v *= 1.22;
    else if (h01(t.q, t.r, 12) < .05)
      v *= .72; // replaced slabs
    c = mul(c, 1 + (v - 1) * fd);
    c.b *= 1 + fd * (.07 * h01(t.q, t.r, 13) - .04);
    c = mul(c, .72 + .56 * fbmf(V(U * 140, W * 140, k * 9), 3, fp * 140));
    c = mul(c, .75 + .50 * fbmf(V(U * 1.1, W * 1.1, 5), 5, fp * 1.1));
    D st = smooth(.60, .72, fbmf(V(U * 2.3, W * 2.3, 37), 4, fp * 2.3));
    c = mul(c, 1 - .25 * st);
    s.rough -= .12 * st; // spills
    for (int i = 0; i < 2; i++) {
      D g = i ? 5.3 : 3.1;
      int gx = floor(U * g), gy = floor(W * g);
      if (h01(gx, gy, 31 + i) > .70) {
        D dx = (U * g - gx - .2 - .6 * h01(gx, gy, 32)) / g,
          dy = (W * g - gy - .2 - .6 * h01(gx, gy, 33)) / g, r = .009 + .012 * h01(gx, gy, 34);
        D q = 1 - smooth(r * .8 - fp * .5, r * 1.1 + fp * .5,
                         sqrt(dx * dx + dy * dy) * (1 + .5 * (vnoise(V(U * 60, W * 60, 3)) - .5)));
        q *= min(1., r * r * 4 / (fp * fp + 1e-9));
        c = mul(c, 1 - (i ? .25 : .42) * q);
      }
    } // chewing gum
    D mt = 1 - smooth(.0035 - w, .0035 + w, t.ed + .002 * vnoise(V(U * 30, W * 30, 4)) - .001);
    mt *= min(1., .006 / max(fp, 1e-4));
    c = mix(c, mul(m.c2, .8), mt);
    c = mul(c, 1 - .18 * (1 - smooth(.0, .05, t.ed)) * fd * fbmf(V(U * 9, W * 9, 8), 2, fp * 9));
    break;
  }
  case T_ASPH: {
    int id = 0, pi = 0;
    D pd = patch(U, W, pi), in = smooth(-.01 - fp, .01 + fp, pd);
    D q = vnoise(V(U * .11, 3, 1)) * .35;
    D tr = 0;
    for (D y : {-3.95, -6.5})
      for (int k = -1; k < 2; k += 2) {
        D d = (W - y - k * .74 + q - .17) / .27;
        tr += exp(-d * d);
      } // wheel tracks: binder worn off, pale polished stone
    D a = fade(fp * 70);
    D v = 1;
    if (a > 0) {
      D d = cells(U * 105, W * 105, 3, id);
      D sh = (id >> 8 & 255) / 255.;
      v = 1 + a * ((d < .42 ? .55 + 1.25 * sh * sh * (1 + .6 * tr) : .42) - .95);
    }
    c = mul(c, v);
    c = mul(c, .72 + .56 * fbmf(V(U * .35, W * .9, 2), 5, fp * .9));
    c = mul(c, 1 + .24 * tr * (1 - in));
    D oil = 0;
    for (D y : {-3.95, -6.5}) {
      D d = (W - y) / .33;
      oil += exp(-d * d);
    }
    oil = clampd(oil * (.35 + .9 * smooth(.45, .7, fbmf(V(U * 2.5, W * 3.5, 29), 4, fp * 3))), 0, 1);
    c = mul(c, 1 - .36 * oil * (1 - in));
    c = mul(c, 1 - in * (.04 + .26 * h01(pi, 5, 76)));
    D sl = exp(-pow(fabs(pd) / (.022 + fp), 2)) * min(1., .03 / (fp + .012));
    c = mul(c, 1 - .38 * sl);
    D cr = 1 - smooth(.0012, .0036 + fp * .05, crack(U, W));
    cr *= (1 - in) * min(1., .02 / (fp + .01));
    c = mul(c, 1 - .6 * cr);
    s.rough = m.rough - .10 * oil - .12 * sl;
    break;
  }
  case T_NOISE:
    c = mix(c, m.c2, smooth(.35, .75, fbmf(p * m.scale, 5, fp * m.scale)) * m.amp);
    break;
  case T_STUCCO: {
    D st = fbmf(V(U * 2.5, W * .25, 3), 4, fp * 2.5), n = fbmf(V(U * 1.2, W * 1.2, 9), 5, fp * 1.2);
    c = mul(c, .80 + .24 * st + .16 * n);
    c = mix(c, m.c2, smooth(.58, .8, fbmf(V(U * 3, W * .3, 13), 4, fp * 3)) * .35);
    c = mul(c, .93 + .14 * fbmf(V(U * 70, W * 70, 4), 3, fp * 70));
    break;
  }
  case T_TILE: {
    Tile2 t = bond(U, W, .27, .2);
    D fd = fade(fp / .15);
    c = mul(c, .95 + fd * (.6 * h01(t.q, t.r, 5) - .3));
    c = mul(c, .7 + .6 * fbmf(V(U * 2, W * 2, 3), 4, fp * 2));
    D w = max(.003, fp * .5);
    c = mul(c, 1 - .65 * fd * (1 - smooth(.006 - w, .006 + w, min(min(t.fx, .27 - t.fx), t.fy * .6))));
    c = mix(c, Rgb{.24, .23, .15}, .5 * smooth(.6, .75, fbmf(V(U * 5, W * 5, 33), 4, fp * 5)));
    s.rough = m.rough + .25 * (h01(t.q, t.r, 6) - .5) * fd;
    break;
  }
  case T_CLOCK: { // uv in [-1,1]; hands driven by the local proper time of the clock
    D r = sqrt(U * U + W * W), an = atan2(U, W);
    if (an < 0)
      an += 2 * M_PI;
    D ts = s.tau + m.clockOff;
    Rgb wh = m.c, bk = m.c2;
    c = wh;
    if (r > .94)
      c = bk;
    D h = an / (2 * M_PI) * 60;
    D dm = fabs(h - floor(h + .5)) * 2 * M_PI / 60 * r;
    if (r > .84 && r < .91 && dm < .012)
      c = bk;
    D hh = an / (2 * M_PI) * 12;
    D dh = fabs(hh - floor(hh + .5)) * 2 * M_PI / 12 * r;
    if (r > .66 && r < .91 && dh < .038)
      c = bk;
    auto hand = [&](D ang, D L, D w, D back) {
      D ca = cos(ang), sa = sin(ang);
      D al = U * sa + W * ca, ac = U * ca - W * sa;
      return al > -back && al < L && fabs(ac) < w;
    };
    if (hand(2 * M_PI * fmod(ts / 43200, 1), .5, .05, .12))
      c = bk;
    if (hand(2 * M_PI * fmod(ts / 3600, 1), .78, .035, .14))
      c = bk;
    if (hand(2 * M_PI * fmod(ts / 60, 1), .86, .022, .2) || r < .06)
      c = {.75, .02, .02};
    break;
  }
  case T_SPOKES:
    if (h.mv >= 0 && m.sw > .005) {
      D sg;
      const Mover &mv = movers[h.mv];
      D e = spokeEdge(m, U, W, s.tau, mv.v / mv.Rw, sg), q = 1 - e / .006;
      if (q > 0) {
        D r = sqrt(U * U + W * W) + 1e-9;
        s.n = norm(s.n + V(-W / r, 0, U / r) * (sg * q * m.amp));
      }
    }
    break; // rounded spoke edges
  case T_IMG: {
    const Img &I = imgs[m.img];
    D x = (U - floor(U)) * I.w, y = (1 - (W - floor(W))) * I.h;
    int xi = min((int)x, I.w - 1), yi = min(max((int)y, 0), I.h - 1);
    const uint8_t *q = &I.d[(yi * I.w + xi) * 3];
    auto L = [](int v) {
      D x = v / 255.;
      return x < .04045 ? x / 12.92 : pow((x + .055) / 1.055, 2.4);
    };
    c = {L(q[0]), L(q[1]), L(q[2])};
    if (m.type == EMIT)
      s.emScale = .2126 * c.r + .7152 * c.g + .0722 * c.b;
    break;
  }
  case T_CLOTH: {
    c = mul(c, (.82 + .36 * fbmf(p * 420., 2, fp * 420)) * (.84 + .32 * fbmf(p * 14., 3, fp * 14)));
    break;
  }
  case T_LEAF: {
    c = mul(c, .55 + .9 * U);
    c.r *= .8 + .7 * W;
    break;
  }
  case T_WOOD: {
    D g = fbmf(V(U * 3, W * 60, 2), 4, fp * 60), w = fbmf(V(U * .7, W * 5, 8), 3, fp * 5);
    c = mul(c, .55 + .6 * g + .35 * w);
    s.rough = m.rough + .3 * (g - .5);
    break;
  }
  case T_CHECK: {
    int q = (int)floor(U * m.scale) + (int)floor(W * m.scale);
    if (q & 1)
      c = m.c2;
    break;
  }
  case T_KERB: {
    int q = floor(U / .915);
    D fx = U - q * .915, w = max(.002, fp * .6);
    V g(U, p.y, p.z);
    c = mul(c, .8 + .35 * h01(q, 1, 1));
    c = mul(c, .62 + .76 * fbmf(g * 150, 3, fp * 150));
    c = mul(c, .75 + .5 * fbmf(g * 3, 4, fp * 3));
    c = mul(c, 1 - .65 * min(1., .01 / (fp + .004)) * (1 - smooth(.004 - w, .004 + w, min(fx, .915 - fx))));
    if (fabs(s.ng.z) < .5)
      c = mul(c, 1 - .5 * smooth(.42, .62, fbmf(V(U * 1.5, p.z * 25, 9), 4, fp * 25)));
    break;
  } // tyre scuffs
  case T_STREAK:
    c = mul(c, .7 + .6 * fbmf(V(U * 6, W * .4, 1), 5, fp * 6));
    break;
  }
  // weathering that follows the building: rain washes soot down below sills, cornices and signs; the foot of
  // the wall is splashed
  if (wall && fp < .15 && (m.tex == T_BRICK || m.tex == T_STUCCO) && statMesh) {
    V o = h.e.p + s.ng * (dot(s.ng, dir) > 0 ? -.025 : .025);
    float t1 = 2.2f, u, v;
    int pr;
    D x = p.x + p.y;
    if (isect(*statMesh, o, V(0, 0, 1), 0, t1, 0, pr, u, v, nullptr, 0, 0) && t1 > .01) {
      D k = exp(-t1 / .55) * (.25 + 1.5 * smooth(.42, .68, fbmf(V(x * 9, p.z * .35, 17), 4, fp * 9)));
      c = mul(c, 1 - .42 * min(1., k));
    }
    D ft = (1 - smooth(.1, .75, p.z - .12)) * (.4 + .9 * fbmf(V(x * 3, p.z * 4, 27), 4, fp * 4));
    c = mix(c, Rgb{.12, .115, .095}, .4 * min(1., ft));
  }
  if (m.dirt > 0) {
    D lo = 1 - smooth(.15, .75, s.pos.z);
    D n = fbmf(p * 5., 4, fp * 5), g = fbmf(p * 38., 3, fp * 38);
    D k = m.dirt * clampd((.25 + .75 * lo) * (.35 + 1.3 * smooth(.35, .7, n)) * (.6 + .8 * g), 0, 1);
    c = mix(c, Rgb{.115, .10, .082}, k * .75);
    s.rough += (1 - s.rough) * (m.dirt * .10 * n + k * .45);
  }
  s.c = c;
  s.rough = clampd(s.rough, .01, 1);
  D R = (m.relief >= 0 ? m.relief : RELIEF[m.tex]) * 1e-3;
  if (R <= 0 || fp > .5)
    return;
  // height differences along the surface: map a step in the tangent plane to steps in uv and in the texture's
  // own position
  V e1 = P[1] - P[0], e2 = P[2] - P[0];
  D g11 = dot(e1, e1), g12 = dot(e1, e2), g22 = dot(e2, e2), dt = g11 * g22 - g12 * g12;
  if (!(dt > 1e-18))
    return;
  D ep = max(4e-4, fp * .5);
  D H[3];
  V r0(M.v[f[0] * 3], M.v[f[0] * 3 + 1], M.v[f[0] * 3 + 2]),
      r1 = V(M.v[f[1] * 3], M.v[f[1] * 3 + 1], M.v[f[1] * 3 + 2]) - r0,
      r2 = V(M.v[f[2] * 3], M.v[f[2] * 3 + 1], M.v[f[2] * 3 + 2]) - r0;
  D u1 = M.uv[f[1] * 2] - M.uv[f[0] * 2], u2 = M.uv[f[2] * 2] - M.uv[f[0] * 2],
    v1 = M.uv[f[1] * 2 + 1] - M.uv[f[0] * 2 + 1], v2 = M.uv[f[2] * 2 + 1] - M.uv[f[0] * 2 + 1];
  for (int k = 0; k < 3; k++) {
    V st = k == 1 ? tg * ep : k == 2 ? bt * ep : V();
    D b1 = dot(st, e1), b2 = dot(st, e2), A = (b1 * g22 - b2 * g12) / dt, B = (b2 * g11 - b1 * g12) / dt;
    H[k] = height(m, R, U + A * u1 + B * u2, W + A * v1 + B * v2, p + r1 * A + r2 * B, fp);
  }
  D bx = (H[1] - H[0]) / ep, by = (H[2] - H[0]) / ep, q = 1 / sqrt(1 + (bx * bx + by * by) / .8);
  s.n = norm(s.n - tg * (bx * q) - bt * (by * q));
}
// Position of a wavelength (um) in the material tables of spectra.h, and interpolation there (constant beyond
// both ends).
struct Mg {
  int i;
  float f;
};
static inline Mg mgPos(float l) {
  float x = logf(l / MG0) * ((MGN - 1) / logf(MG1 / MG0));
  x = x > 0 ? x < MGN - 1.001f ? x : MGN - 1.001f : 0;
  Mg g;
  g.i = (int)x;
  g.f = x - g.i;
  return g;
}
static inline float mgAt(const float *t, Mg g) {
  return t[g.i] + (t[g.i + 1] - t[g.i]) * g.f;
}
// Reflectance: the material's own colour from .38 to .70 um; outside, the class tables, scaled with the
// colour's red (infrared) or blue (ultraviolet) part.
static void reflSpec(const Mat &m, Rgb c, const float *l, float *o) {
  float cf[3];
  for (int k = 0; k < 3; k++)
    cf[k] = (float)clampd(R2S[k][0] * c.r + R2S[k][1] * c.g + R2S[k][2] * c.b, .002, .97);
  float mx = max(cf[0], max(cf[1], cf[2])), mn = min(cf[0], min(cf[1], cf[2])), ch = (mx - mn) / mx;
  const float *A = REF_A[m.cls], *M = REF_M[m.cls], *Q = REF_C[m.cls];
  for (int i = 0; i < N; i++) {
    float x = l[i], v = 0, t = 0, b, g, r;
    if (x > .36f && x < .76f) {
      basis(x < .38f ? .38f : x > .70f ? .70f : x, b, g, r);
      v = b * cf[0] + g * cf[1] + r * cf[2];
      t = x < .38f ? (x - .36f) / .02f : x > .70f ? (.76f - x) / .06f : 1;
      if (t >= 1) {
        o[i] = v;
        continue;
      }
    }
    float u = x < .5f ? cf[0] : cf[2];
    Mg p = mgPos(x);
    float w = mgAt(A, p) + mgAt(M, p) * u + mgAt(Q, p) * ch * (1 - u);
    w = w < 0 ? 0 : w > .98f ? .98f : w;
    o[i] = w + (v - w) * t;
  }
}
static float glassT(const Mat &m, float l) {
  return min(1.f, m.trans * mgAt(GL_T, mgPos(l)));
} // 5 mm soda-lime glass; trans = its transmittance at .55 um
static float fres(float c, float n) {
  c = min(1.f, c);
  float g = sqrtf(n * n - 1 + c * c);
  float a = (g - c) / (g + c), b = (c * (g + c) - 1) / (c * (g - c) + 1);
  return .5f * a * a * (1 + b * b);
}
static inline V local(V n, V v) {
  V t = fabs(n.z) < .9 ? norm(cross(V(0, 0, 1), n)) : norm(cross(V(1, 0, 0), n)), b = cross(n, t);
  return t * v.x + b * v.y + n * v.z;
}
static inline V toloc(V n, V v) {
  V t = fabs(n.z) < .9 ? norm(cross(V(0, 0, 1), n)) : norm(cross(V(1, 0, 0), n)), b = cross(n, t);
  return {dot(v, t), dot(v, b), dot(v, n)};
}
struct Bs {
  const Mat *m;
  V n, ng;
  float a;
  S rho, tr, flk, shc, ab, alb;
  float ps = 0, pt = 0, pf = 0, Eo = 0, Ea = 0, Es = 0, ms = 0;
  int mode = 0;
}; // mode 1: gloss only, 2: light leaving after subsurface travel
static inline D g1h(D c, D a2) {
  return 2 * c / (c + sqrt(a2 + (1 - a2) * c * c));
}
static V ggxSample(V o, D a, D u, D v) {
  V vh = norm(V(a * o.x, a * o.y, max(1e-5, o.z)));
  D l2 = vh.x * vh.x + vh.y * vh.y;
  V T1 = l2 > 0 ? V(-vh.y, vh.x, 0) * (1 / sqrt(l2)) : V(1, 0, 0), T2 = cross(vh, T1);
  D q = sqrt(u), p = 2 * M_PI * v, t1 = q * cos(p), t2 = q * sin(p), s = .5 * (1 + vh.z);
  t2 = (1 - s) * sqrt(1 - t1 * t1) + s * t2;
  V nh = T1 * t1 + T2 * t2 + vh * sqrt(max(0., 1 - t1 * t1 - t2 * t2));
  return norm(V(a * nh.x, a * nh.y, max(0., nh.z)));
}
static inline D sheenD(D nh, D no, D ni) {
  D s2 = max(0., 1 - nh * nh);
  return (2 + 2.5) * pow(s2, 1.25) / (2 * M_PI) / (4 * (no + ni - no * ni) + 1e-4);
} // fibre fuzz: inverted-Gaussian-like distribution, roughness .4
// Directional reflectance of each lobe, tabulated once so that whatever a layer does not reflect is handed on
// or absorbed (and hence emitted).
struct ETab {
  static const int A = 16, CN = 32;
  float F[A][CN], G[A][CN], Fa[A], Sh[CN];
  ETab() {
    for (int i = 0; i < A; i++) {
      D a = max(.012, pow(i / (A - 1.), 2));
      Fa[i] = 0;
      for (int j = 0; j < CN; j++) {
        D c = max(.004, (j + .5) / CN);
        V o(sqrt(1 - c * c), 0, c);
        D f = 0, g = 0;
        const int K = 20;
        for (int p = 0; p < K * K; p++) {
          V h = ggxSample(o, a, (p / K + .5) / K, (p % K + .5) / K);
          D oh = dot(o, h);
          D ci = 2 * oh * h.z - o.z;
          if (ci <= 0)
            continue;
          D w = g1h(ci, a * a);
          g += w;
          f += w * fr(oh);
        }
        F[i][j] = f / (K * K);
        G[i][j] = g / (K * K);
        Fa[i] += 2 * c / CN * F[i][j];
      }
    }
    for (int j = 0; j < CN; j++) {
      D c = (j + .5) / CN;
      V o(sqrt(1 - c * c), 0, c);
      D e = 0;
      const int K = 48;
      for (int p = 0; p < K * K; p++) {
        D ci = (p / K + .5) / K, ph = 2 * M_PI * (p % K + .5) / K, si = sqrt(1 - ci * ci);
        V w(si * cos(ph), si * sin(ph), ci);
        e += sheenD(norm(o + w).z, c, ci) * ci * 2 * M_PI / (K * K);
      }
      Sh[j] = min(1., e);
    }
  }
  static D fr(D c) {
    c = min(1., c);
    D n = 1.5, g = sqrt(n * n - 1 + c * c), a = (g - c) / (g + c), b = (c * (g + c) - 1) / (c * (g - c) + 1);
    return .5 * a * a * (1 + b * b);
  }
  static float at(const float t[A][CN], float a, float c) {
    float x = sqrtf(a) * (A - 1), y = c * CN - .5f;
    x = x < 0 ? 0 : x > A - 1.001f ? A - 1.001f : x;
    y = y < 0 ? 0 : y > CN - 1.001f ? CN - 1.001f : y;
    int i = (int)x, j = (int)y;
    x -= i;
    y -= j;
    return (t[i][j] * (1 - y) + t[i][j + 1] * y) * (1 - x) +
           (t[i + 1][j] * (1 - y) + t[i + 1][j + 1] * y) * x;
  }
  float sh(float c) const {
    float y = c * CN - .5f;
    y = y < 0 ? 0 : y > CN - 1.001f ? CN - 1.001f : y;
    int j = (int)y;
    y -= j;
    return Sh[j] * (1 - y) + Sh[j + 1] * y;
  }
  float avg(float a) const {
    float x = sqrtf(a) * (A - 1);
    x = x > A - 1.001f ? A - 1.001f : x;
    int i = (int)x;
    x -= i;
    return Fa[i] * (1 - x) + Fa[i + 1] * x;
  }
};
static const ETab ETB;
static inline float coatE(const Bs &b, float c) {
  float e = ETab::at(ETB.F, b.a, c);
  if (b.m->ior != 1.5f) {
    float d = (b.m->ior - 1) / (b.m->ior + 1);
    e = min(1.f, e + (d * d - .04f) * (1 - e));
  }
  return e;
}
// Transmitted over reflected light of a leaf (PROSPECT) or cloth, relative to the share thin asks for;
// nothing passes in the thermal infrared.
static float thinSpec(int cls, float l) {
  if (cls == CL_PLANT)
    return mgAt(TH_PLANT, mgPos(l));
  float k = l < .32f ? .05f : l > 2.6f ? .05f : l > 2.3f ? 1 - .95f * float(smooth(2.3, 2.6, l)) : 1;
  if (l < .42f && l >= .32f)
    k = .05f + .95f * float(smooth(.32, .42, l));
  return k;
}
// Fills reflectances (rho, tr, flk), total albedo and absorptivity ab = 1 - reflected - transmitted, which by
// Kirchhoff's law is the emissivity.
static void bsPrep(Bs &b, V wo, const Rgb &c, const float *lm) {
  const Mat &m = *b.m;
  reflSpec(m, c, lm, b.rho.v);
  float no = max(1e-4, dot(b.n, wo)), av = 0, at = 0, af = 0;
  b.mode = 0;
  b.ps = b.pt = b.pf = b.Eo = b.Ea = b.Es = b.ms = 0;
  if (m.type == METAL) {
    float k = powf(1 - no, 5), e = ETab::at(ETB.G, b.a, no);
    b.ms = 1 / max(.2f, e) - 1;
    b.ps = 1;
    for (int i = 0; i < N; i++) {
      b.alb.v[i] = b.rho.v[i] + (1 - b.rho.v[i]) * k;
      b.ab.v[i] = 1 - b.alb.v[i];
    }
    return;
  }
  float fl = m.type == COAT ? m.flake : 0;
  if (m.type == COAT) {
    b.Eo = coatE(b, no);
    b.Ea = ETB.avg(b.a);
  }
  for (int i = 0; i < N; i++) {
    float r = b.rho.v[i];
    b.tr.v[i] = 0;
    b.flk.v[i] = 0;
    b.shc.v[i] = m.sheen > 0 ? m.sheen * sqrtf(r) : 0;
    if (m.thin > 0) {
      float S_ = min(.96f, r / max(.04f, 1 - m.thin)), t = S_ * m.thin;
      b.rho.v[i] = S_ - t;
      b.tr.v[i] = min(.98f - b.rho.v[i], t * thinSpec(m.cls, lm[i]));
    }
    if (fl > 0) {
      b.flk.v[i] = fl * .92f * powf(r, .6f);
      b.rho.v[i] *= 1 - fl;
    }
    av += b.rho.v[i];
    at += b.tr.v[i];
    af += b.flk.v[i];
  }
  if (m.sheen > 0)
    b.Es = ETB.sh(no);
  float sm = av + at + af + 1e-6f, bs = 1 - b.Eo;
  b.ps = m.type == COAT ? clampd(b.Eo / (b.Eo + bs * sm / N + 1e-4), .08, .95) : 0;
  b.pt = (1 - b.ps) * at / sm;
  b.pf = (1 - b.ps) * af / sm;
  for (int i = 0; i < N; i++) {
    float s = b.shc.v[i] * b.Es, q = b.rho.v[i] + b.tr.v[i] + b.flk.v[i];
    b.alb.v[i] = s + (1 - s) * (b.Eo + bs * q);
    b.ab.v[i] = (1 - s) * bs * (1 - q);
  }
}
const float FLA = .16f; // spread of the flakes' orientations
static void lobes(const Bs &b, V n, V wo, V wi, bool through, S &f, D &pdf) {
  D ni = dot(n, wi), no = dot(b.n, wo);
  if (ni <= 0 || no <= 1e-4)
    return;
  const Mat &m = *b.m;
  D pd = ni / M_PI;
  if (b.mode == 2) {
    float k = (1 - coatE(b, ni)) / (1 - b.Ea) * pd;
    if (m.type != COAT)
      k = pd;
    for (int i = 0; i < N; i++)
      f.v[i] += b.rho.v[i] * k;
    pdf += pd;
    return;
  }
  float un = m.type == COAT ? (1 - b.Eo) * (1 - coatE(b, ni)) / (1 - b.Ea) : 1;
  if (through) {
    for (int i = 0; i < N; i++)
      f.v[i] += (1 - b.shc.v[i] * b.Es) * un * b.tr.v[i] * pd;
    pdf += b.pt * pd;
    return;
  }
  V h = wo + wi;
  D hl = len(h);
  h = hl > 1e-9 ? h * (1 / hl) : n;
  D nh = dot(n, h), oh = dot(wo, h);
  D a2 = (D)b.a * b.a;
  auto ggx = [&](D a2, D &ps) {
    D t = nh * nh * (a2 - 1) + 1, Dg = a2 / (M_PI * t * t);
    ps = Dg * g1h(no, a2) / (4 * no);
    return ps * g1h(ni, a2);
  };
  if (m.type == METAL) {
    D ps, sp = ggx(a2, ps), k = pow(1 - oh, 5);
    for (int i = 0; i < N; i++)
      f.v[i] += (b.rho.v[i] + (1 - b.rho.v[i]) * k) * sp * (1 + b.rho.v[i] * b.ms);
    pdf += ps;
    return;
  }
  D sh = m.sheen > 0 ? sheenD(nh, no, ni) * ni : 0;
  D ps = 0, sp = 0, pf = 0, fk = 0;
  if (m.type == COAT)
    sp = ggx(a2, ps) * fres(oh, m.ior);
  if (b.mode == 1) {
    for (int i = 0; i < N; i++)
      f.v[i] += (1 - b.shc.v[i] * b.Es) * sp + b.shc.v[i] * sh;
    pdf += ps;
    return;
  }
  if (b.pf > 0) {
    fk = ggx(FLA * FLA, pf) / max(.2f, ETab::at(ETB.G, FLA, no)) * (1 - b.Eo) *
         min(1.f, (1 - coatE(b, ni)) / (1 - b.Eo));
  }
  for (int i = 0; i < N; i++)
    f.v[i] += b.shc.v[i] * sh + (1 - b.shc.v[i] * b.Es) * (sp + un * b.rho.v[i] * pd + b.flk.v[i] * fk);
  pdf += b.ps * ps + b.pf * pf + (1 - b.ps - b.pf - b.pt) * pd;
}
// BSDF contract: f already includes |cos(n,wi)|; wi may lie on either side (transmission); pdf is per solid
// angle in the material frame. Where relief tilts n away from the true surface normal ng, directions that
// would enter the surface are mirrored back out, so no energy is lost.
static void bsEval(const Bs &b, V wo, V wi, S &f, D &pdf) {
  f = mk(0);
  pdf = 0;
  D c = dot(b.ng, wi);
  bool th = c < 0;
  if (fabs(c) < 1e-9 || (th && (b.pt <= 0 || b.mode)))
    return;
  V n = th ? -b.n : b.n;
  lobes(b, n, wo, wi, th, f, pdf);
  V w2 = wi - b.ng * (2 * c);
  if (dot(n, w2) > 0)
    lobes(b, n, wo, w2, th, f, pdf);
}
static V bsSample(const Bs &b, V wo, Rng &r) {
  D u = r.u(), v = r.u(), x = b.mode || b.m->type == METAL || b.m->type == COAT || b.pt > 0 ? r.u() : 1;
  bool th = false;
  V w;
  D a = 0;
  if (b.mode == 1 || (b.mode == 0 && (b.m->type == METAL || x < b.ps)))
    a = b.a;
  else if (b.mode == 0 && x < b.ps + b.pf)
    a = FLA;
  else
    th = b.mode == 0 && x < b.ps + b.pf + b.pt;
  if (a > 0) {
    V o = toloc(b.n, wo), h = ggxSample(o, a, u, v);
    V q = h * (2 * dot(o, h)) - o;
    if (q.z <= 0)
      return norm(cross(b.ng, fabs(b.ng.z) < .9 ? V(0, 0, 1) : V(1, 0, 0)));
    w = norm(local(b.n, q));
  } // shadowed facet: absorbed, the tables account for it
  else {
    D q = sqrt(u), p = 2 * M_PI * v;
    w = local(th ? -b.n : b.n, V(q * cos(p), q * sin(p), sqrt(max(0., 1 - u))));
  }
  D c = dot(b.ng, w);
  if ((c < 0) != th)
    w = w - b.ng * (2 * c);
  return w;
}
// Skin and wax. Light that enters at one point leaves a few millimetres away (Christensen-Burley diffusion
// profile). Paths run backwards, so from the seen point we look for the entry point by a probe on the same
// mesh, posed at the hit's own proper time. sss = diffusion length at 650 nm in mm.
static float sssLen(float l) {
  return mgAt(SSS_L, mgPos(l));
}
// Splits gloss from diffuse and moves the diffuse part to its entry point. Weights average to exactly 1 per
// wavelength, so energy is conserved; if the probe finds no skin the point stays.
static void sssMove(Hit &h, Surf &s, Bs &b, const float *lm, S &thr, Rng &r, D fp) {
  const Mat &m = *b.m;
  if (b.pt > 0 || b.pf > 0 || grav || fp > 1.2e-3 * m.sss)
    return;
  if (r.u() < b.ps) {
    b.mode = 1;
    for (int i = 0; i < N; i++)
      thr.v[i] /= b.ps;
    return;
  }
  for (int i = 0; i < N; i++) {
    thr.v[i] *= (1 - b.shc.v[i] * b.Es) * (1 - b.Eo) * b.rho.v[i] / (1 - b.ps);
    b.rho.v[i] = 1;
  }
  b.mode = 2;
  float d[N];
  for (int i = 0; i < N; i++)
    d[i] = m.sss * 1e-3f * sssLen(lm[i]) / 3.6f;
  int j = min(N - 1, (int)(r.u() * N));
  D u = r.u(), rr = -d[j] * log(max(1e-12, r.u())) * (u < .25 ? 1 : 3);
  auto pr = [&](int i) { return (exp(-rr / d[i]) + exp(-rr / (3 * d[i]))) / d[i]; };
  D q = 0;
  float w[N];
  for (int i = 0; i < N; i++) {
    w[i] = pr(i);
    q += w[i] / N;
  }
  if (!(q > 0))
    return;
  D ph = 2 * M_PI * r.u();
  const Mover *mv = h.mv >= 0 ? &movers[h.mv] : nullptr;
  Mesh &M = mv ? *meshes[mv->mesh] : *statMesh;
  V p = mv ? h.ob : h.e.p, t = norm(fabs(s.n.z) < .9 ? cross(V(0, 0, 1), s.n) : cross(V(1, 0, 0), s.n)),
    bt = cross(s.n, t), nn = dot(s.n, s.ng) < 0 ? -s.n : s.n;
  if (dot(b.ng, s.ng) < 0)
    nn = -nn;
  D H = min(rr, .02) + .0015;
  V o = p + t * (rr * cos(ph)) + bt * (rr * sin(ph)) + nn * H;
  float t1 = 2 * H, uu, vv;
  int prim;
  if (rr > .05 ||
      !isect(M, o, -nn, 0, t1, M.nT > 1 ? frac1(h.tau / mv->period) : 0, prim, uu, vv, mv, h.tau, 0))
    return;
  const Mat &m2 = mats[M.m[prim]];
  if (m2.sss <= 0)
    return;
  Hit g = h;
  g.prim = prim;
  g.u = uu;
  g.v = vv;
  V to = o - nn * (double)t1, dl = to - p;
  if (mv) {
    g.ob = to;
    V x(dl.x * mv->gam, dl.y, dl.z);
    g.e.p = h.e.p + toW(*mv, x);
    g.e.w = h.e.w + mv->gam * mv->beta * dl.x;
  } else
    g.e.p = to;
  Surf s2;
  surf(g, s2);
  V n = s2.n, ng = s2.ng;
  if (dot(ng, nn) < 0) {
    ng = -ng;
    n = -n;
  }
  if (dot(ng, nn) < .05)
    return;
  for (int i = 0; i < N; i++)
    thr.v[i] *= w[i] / q;
  s2.b1 = s.b1;
  s2.b2 = s.b2;
  s2.m = s.m;
  s = s2;
  s.n = n;
  s.ng = ng;
  h = g;
  D b2 = dot(s.b2, s.b2);
  if (b2 > 1e-8) {
    D ig = sqrt(1 - b2);
    V bh = s.b2 * (1 / sqrt(b2));
    n = norm(n + bh * ((ig - 1) * dot(n, bh)));
    ng = norm(ng + bh * ((ig - 1) * dot(ng, bh)));
  }
  b.n = n;
  b.ng = ng;
}
