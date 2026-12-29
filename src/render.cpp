#include "shade.h"
static bool shadow(Ev e, V d, const float *lamK, S &tr, D smax = 1e30) {
  for (int k = 0; k < 8; k++) {
    Hit h;
    V de;
    if (!trace(e, d, h, de, false, false)) {
      return !(grav && de.z <= 0);
    }
    if (h.s > smax)
      return true;
    smax -= h.s;
    const Mesh &M = h.mv < 0 ? *statMesh : *meshes[movers[h.mv].mesh];
    const Mat &m = mats[M.m[h.prim]];
    if (m.type != GLASS)
      return false;
    Surf s;
    surf(h, s);
    D g = 1, g2;
    V dl = de;
    if (h.mv >= 0) {
      dl = boost(toL(movers[h.mv], de), s.b1, g);
    }
    D c = fabs(dot(dl, s.n));
    float F = fres(c, m.ior);
    F = 2 * F / (1 + F);
    D z = zf(h.e.p.z);
    for (int i = 0; i < N; i++)
      tr.v[i] *= (1 - F) * glassT(m, lamK[i] * z / g);
    (void)g2;
    d = de;
    e = h.e;
    e.p = e.p + d * 1e-4;
    e.w -= 1e-4;
  }
  return false;
}
struct Out {
  D xyz[3] = {0, 0, 0}, alb[3] = {0, 0, 0};
  V nrm;
  D glassy = 0;
};
D clampInd = 0;
int maxDepth = 7;
D exposureHint = 0;
// What a sunlit street and a vehicle in it send out, against wavelength: used only to aim rays, never in the
// result.
const int GLN = 160;
const float GL0 = .05f, GL1 = 60.f;
static inline float glLook(const float *t, float l) {
  float x = logf(l / GL0) * ((GLN - 1) / logf(GL1 / GL0));
  if (x <= 0)
    return t[0];
  if (x >= GLN - 1.001f)
    return t[GLN - 1];
  int i = (int)x;
  x -= i;
  return t[i] + (t[i + 1] - t[i]) * x;
}
struct Glow {
  float amb[GLN];
  vector<vector<float>> car;
  Glow() {
    vector<float> sk(GLN, 0.f);
    for (int i = 0; i < GLN; i += N) {
      float l[N], o[N];
      for (int k = 0; k < N; k++)
        l[k] = GL0 * powf(GL1 / GL0, (i + k) / (float)(GLN - 1));
      float w = .5f * float(SUNOM * sunDir.z / M_PI);
      for (int a = 0; a < 4; a++) {
        sky(norm(V(cos(a * M_PI / 2 + .4), sin(a * M_PI / 2 + .4), .7)), l, o);
        for (int k = 0; k < N; k++)
          sk[i + k] += o[k] * .25f;
      }
      for (int k = 0; k < N; k++) {
        float al = l[k] < .4f ? .06f : l[k] < 2.5f ? .25f : .05f;
        amb[i + k] =
            .45f * sk[i + k] + .55f * (al * (w * nSun(l[k]) + .4f * sk[i + k]) + (1 - al) * bb(l[k], 300));
      }
    }
    for (auto &m : movers) {
      vector<float> t(GLN);
      for (int i = 0; i < GLN; i++) {
        float l = GL0 * powf(GL1 / GL0, i / (float)(GLN - 1)),
              al = l < .4f    ? .08f
                   : l < 2.5f ? .35f
                              : .08f,
              s = 0;
        const int Q = 16;
        for (int q = 0; q < Q; q++)
          s += glLook(amb, l / float(m.gam * (1 - m.beta * sqrt((q + .5) / Q)))) / Q;
        t[i] = (1 - al) * bb(l, 303) + al * s;
      }
      car.push_back(t);
    }
  }
};
// Ceiling lights and lamps of the static scene, for sampling them directly from points behind glass.
// Neighbouring triangles of one material form a group; a group is chosen by its likely contribution, then a
// point on it uniformly by area, so the probability has a closed form. Groups are listed per 2 m cell.
struct Lamp {
  V p, a, b, n;
  D area, cum;
  int prim, grp;
}; // cum: area of the group up to and including this triangle
struct LampGroup {
  V c;
  D R, area, e;
  D nn[6];
  int a, b;
}; // centre, radius, area, brightness, mean of n n^T (xx yy zz xy xz yz), triangles a..b-1
struct Lamps {
  vector<Lamp> v;
  vector<LampGroup> g;
  map<int, int> id;
  map<uint32_t, vector<int>> cell;
  static uint32_t key(int x, int y, int z) {
    return hashi(x, y, z);
  }
  static void reach(const LampGroup &q, int (&lo)[3], int (&hi)[3]) {
    const D c[3] = {q.c.x, q.c.y, q.c.z};
    for (int k = 0; k < 3; k++) {
      lo[k] = floor((c[k] - 4.5) / 2);
      hi[k] = floor((c[k] + (k < 2 ? 4.5 : .5)) / 2);
    }
  } // cells from which a group is sampled
  Lamps() {
    if (!statMesh || grav)
      return;
    const Mesh &M = *statMesh;
    vector<Lamp> t;
    for (int i = 0; i < M.nF; i++) {
      const Mat &m = mats[M.m[i]];
      if (m.type != EMIT || m.power <= 0 || m.led || m.tex != T_NONE || m.exp_ > 0)
        continue;
      V q[3];
      for (int k = 0; k < 3; k++) {
        const float *f = &M.v[M.f[i * 3 + k] * 3];
        q[k] = V(f[0], f[1], f[2]);
      }
      Lamp l;
      l.p = q[0];
      l.a = q[1] - q[0];
      l.b = q[2] - q[0];
      V n = cross(l.a, l.b);
      D A = len(n);
      if (A < 1e-6)
        continue;
      l.n = n * (1 / A);
      l.area = A / 2;
      l.prim = i;
      t.push_back(l);
    }
    auto mid = [](const Lamp &l) { return l.p + (l.a + l.b) * (1. / 3); };
    stable_sort(t.begin(), t.end(), [&](const Lamp &x, const Lamp &y) { return M.m[x.prim] < M.m[y.prim]; });
    vector<pair<int, int>> st;
    for (int a = 0, b; a < (int)t.size(); a = b) {
      for (b = a; b < (int)t.size() && M.m[t[b].prim] == M.m[t[a].prim];)
        b++;
      st.push_back({a, b});
    }
    while (!st.empty()) {
      auto [a, b] = st.back();
      st.pop_back();
      D lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
      for (int i = a; i < b; i++) {
        V c = mid(t[i]);
        for (int k = 0; k < 3; k++) {
          D x = (&c.x)[k];
          lo[k] = min(lo[k], x);
          hi[k] = max(hi[k], x);
        }
      }
      int ax = 0;
      for (int k = 1; k < 3; k++)
        if (hi[k] - lo[k] > hi[ax] - lo[ax])
          ax = k;
      if (hi[ax] - lo[ax] > .6) {
        D h = (lo[ax] + hi[ax]) / 2;
        auto at = [&](const Lamp &l) {
          V c = mid(l);
          return (&c.x)[ax] < h;
        };
        int m = stable_partition(t.begin() + a, t.begin() + b, at) - t.begin();
        st.push_back({a, m});
        st.push_back({m, b});
        continue;
      }
      LampGroup q;
      q.a = v.size();
      q.area = 0;
      q.c = V();
      for (D &x : q.nn)
        x = 0;
      for (int i = a; i < b; i++) {
        Lamp l = t[i];
        q.area += l.area;
        q.c = q.c + mid(l) * l.area;
        D x[6] = {l.n.x * l.n.x, l.n.y * l.n.y, l.n.z * l.n.z, l.n.x * l.n.y, l.n.x * l.n.z, l.n.y * l.n.z};
        for (int k = 0; k < 6; k++)
          q.nn[k] += x[k] * l.area;
        l.cum = q.area;
        l.grp = g.size();
        id[l.prim] = v.size();
        v.push_back(l);
      }
      q.b = v.size();
      q.c = q.c * (1 / q.area);
      for (D &x : q.nn)
        x /= q.area;
      q.R = 0;
      for (int i = q.a; i < q.b; i++)
        for (V d : {v[i].p, v[i].p + v[i].a, v[i].p + v[i].b})
          q.R = max(q.R, len(d - q.c));
      const Mat &m = mats[M.m[v[q.a].prim]];
      q.e = m.power * bb(.55f, m.emT);
      int A[3], B[3];
      reach(q, A, B);
      for (int x = A[0]; x <= B[0]; x++)
        for (int y = A[1]; y <= B[1]; y++)
          for (int z = A[2]; z <= B[2]; z++)
            cell[key(x, y, z)].push_back(g.size());
      g.push_back(q);
    }
    D top = 0;
    for (auto &q : g)
      top = max(top, q.e);
    for (auto &q : g)
      q.e /= top;
  }
  const vector<int> *at(V p) const {
    auto i = cell.find(key(floor(p.x / 2), floor(p.y / 2), floor(p.z / 2)));
    return i == cell.end() ? nullptr : &i->second;
  }
  D w(int i, V p, V n) const {
    const LampGroup &l = g[i];
    V d = l.c - p;
    D r2 = dot(d, d) + .25 * l.R * l.R + .02,
      fa = l.nn[0] * d.x * d.x + l.nn[1] * d.y * d.y + l.nn[2] * d.z * d.z +
           2 * (l.nn[3] * d.x * d.y + l.nn[4] * d.x * d.z + l.nn[5] * d.y * d.z);
    return l.e * l.area * (sqrt(max(0., fa)) + .05) * (max(0., dot(d, n) + .5 * l.R) + .02) / (r2 * r2);
  }
};
// Aiming at a moving vehicle: a point of its bounding box, in its rest frame, on one of the (up to three)
// faces turned to us. Every ray that can meet the vehicle enters through exactly one of these faces, so the
// density of a direction is known in closed form and no part of the body is missed.
struct BoxAim {
  V o, lo, hi;
  D w[3], A[3], W = 0;
  int nf = 0;
  void set(V o_, const Mesh &M) {
    o = o_;
    lo = M.lo;
    hi = M.hi;
    W = 0;
    V c = (lo + hi) * .5, e = hi - lo;
    const D *O = &o.x, *L = &lo.x, *H = &hi.x, *E = &e.x;
    for (int k = 0; k < 3; k++) {
      w[k] = 0;
      D g = O[k] < L[k] ? L[k] - O[k] : O[k] > H[k] ? O[k] - H[k] : 0;
      if (g <= 0)
        continue;
      int a = (k + 1) % 3, b = (k + 2) % 3;
      A[k] = E[a] * E[b];
      D da = max(0., max(L[a] - O[a], O[a] - H[a])), db = max(0., max(L[b] - O[b], O[b] - H[b]));
      D ma = fabs((&c.x)[a] - O[a]), mb = fabs((&c.x)[b] - O[b]);
      da = .5 * (da + ma);
      db = .5 * (db + mb);
      D r2 = g * g + da * da + db * db;
      w[k] = min(2 * M_PI, A[k] * g / (r2 * sqrt(r2)));
      W += w[k];
    }
  }
  V sample(D x, D u, D v) const {
    x *= W;
    int k = 0;
    while (k < 2 && (x >= w[k] || w[k] <= 0)) {
      x -= w[k];
      k++;
    }
    while (k > 0 && w[k] <= 0)
      k--;
    const D *O = &o.x, *L = &lo.x, *H = &hi.x;
    V q;
    D *Q = &q.x;
    int a = (k + 1) % 3, b = (k + 2) % 3;
    Q[k] = O[k] < L[k] ? L[k] : H[k];
    Q[a] = L[a] + (H[a] - L[a]) * u;
    Q[b] = L[b] + (H[b] - L[b]) * v;
    return norm(q - o);
  }
  D pdf(V d) const {
    D t = -1;
    int k = -1;
    const D *O = &o.x, *L = &lo.x, *H = &hi.x, *X = &d.x;
    for (int i = 0; i < 3; i++)
      if (w[i] > 0) {
        D q = ((O[i] < L[i] ? L[i] : H[i]) - O[i]) / (fabs(X[i]) < 1e-12 ? 1e-12 : X[i]);
        if (q <= 0)
          return 0;
        if (q > t) {
          t = q;
          k = i;
        }
      }
    if (k < 0)
      return 0;
    for (int i = 0; i < 3; i++)
      if (i != k) {
        D y = O[i] + X[i] * t;
        if (y < L[i] || y > H[i])
          return 0;
      }
    return w[k] / W * t * t / (A[k] * fabs(X[k]));
  }
};
// A moving body meets the light of the street concentrated around its direction of motion and strongly
// blue-shifted there: even the street's own heat (300 K, 10 um) arrives as near infrared and leaves again as
// visible light. Directions are drawn with density proportional to (1-beta mu)^-HP, mu = cosine to the
// motion.
static D RRK = 20, HP = 5, HW = .35, AIMK = .003, UPK = .5;
static inline D headPdf(D be, D mu) {
  D a = pow(1 + be, 1 - HP), b = pow(1 - be, 1 - HP);
  return be * (HP - 1) / (2 * M_PI * (b - a)) * pow(1 - be * mu, -HP);
}
static inline V headSample(D be, D u, D v) {
  D a = pow(1 + be, 1 - HP), b = pow(1 - be, 1 - HP),
    mu = clampd((1 - pow(a + u * (b - a), 1 / (1 - HP))) / be, -1, 1), s = sqrt(1 - mu * mu);
  return V(mu, s * cos(2 * M_PI * v), s * sin(2 * M_PI * v));
}
// Window panes of the street that mirror sunlight down into it: upright panes on fronts parallel to the x
// axis that face the sun.
struct Windows {
  D y = 0, top = -1, sg = 0;
  V normal(int i) const {
    const Mesh &M = *statMesh;
    V q[3];
    for (int k = 0; k < 3; k++) {
      const float *f = &M.v[M.f[i * 3 + k] * 3];
      q[k] = V(f[0], f[1], f[2]);
    }
    V n = norm(cross(q[1] - q[0], q[2] - q[0]));
    return dot(n, sunDir) < 0 ? -n : n;
  }
  bool sel(int i) const {
    return mats[statMesh->m[i]].type == GLASS && fabs(normal(i).y) > .98;
  }
  Windows() {
    if (!statMesh || grav || fabs(sunDir.y) < .02 || sunDir.z <= 0)
      return;
    sg = sunDir.y > 0 ? 1 : -1;
    const Mesh &M = *statMesh;
    vector<pair<D, D>> t;
    for (int i = 0; i < M.nF; i++)
      if (sel(i)) {
        const float *f = &M.v[M.f[i * 3] * 3];
        D z = 0;
        for (int k = 0; k < 3; k++)
          z = max(z, (D)M.v[M.f[i * 3 + k] * 3 + 2]);
        t.push_back({f[1] * sg, z});
      }
    if (t.empty())
      return;
    vector<D> v;
    for (auto &q : t)
      v.push_back(q.first);
    sort(v.begin(), v.end());
    D mid = .5 * (v[0] + v.back()), lo = -1e9;
    for (auto &q : t)
      if (q.first < mid) {
        lo = max(lo, q.first);
        top = max(top, q.second);
      }
    y = lo;
  } // the row across the street from the sun
  bool reach(V p) const {
    D t = (p.y * sg - y) / fabs(sunDir.y);
    return top > 0 && t > 0 && p.z + t * sunDir.z < top;
  }
  bool pane(const Hit &h) const {
    return h.mv < 0 && sel(h.prim);
  }
  V wave(D ph, D u) const {
    const D r = .0047 * sqrt(-2 * log(max(1e-6, 1 - u)));
    return norm(V(r * cos(ph * 7), sg, r * sin(ph * 7)));
  }
}; // panes sit a few milliradians out of true and are themselves wavy; at this grazing sun that shifts a
   // patch by decimetres, so the tilt is drawn at random (slope spread of the panes in street.py plus that of
   // the glass in surf())
static void radiance(Ev e, V d, Rng &rng, Out &O) {
  float lamK[N];
  static const Glow glow;
  static const Lamps lamps;
  static const Windows wins;
  rng.at(8);
  D u0 = rng.u();
  float yw[N];
  for (int i = 0; i < N; i++) {
    lamK[i] = LMIN + (LMAX - LMIN) * (i + u0) / N;
    float c[3];
    cmf(lamK[i], c);
    yw[i] = (c[1] + .3f * c[0] + .2f * c[2]) / powf(lamK[i], 5);
  }
  S thr = mk(1), L = mk(0), Lind = mk(0);
  bool inside = false;
  const vector<int> *lit = nullptr;
  V litP, litN;
  D litPdf = 0, litW = 0;
  bool delta = true, first = true, cone = true, mirrored = false;
  const D WU = 683 * LK * (LMAX - LMIN) / N / whiteY;
  D fpW = 0, fpA = PIXA; // ray footprint
  for (int dep = 0; dep < maxDepth; dep++) {
    Hit h;
    V de;
    S *acc = dep == 0 || first ? &L : &Lind;
    const int qd = 10 + 16 * dep;
    rng.at(qd);
    if (!trace(e, d, h, de, cone, first)) {
      if (grav && de.z <= 0)
        break;
      float l[N], o[N];
      D z = grav ? HZ / Z0 : 1;
      for (int i = 0; i < N; i++)
        l[i] = lamK[i] * (noDopplerG ? 1 : z);
      sky(V(de.x, de.y, max(de.z, 1e-3)), l, o);
      if (de.z < -.02)
        for (int i = 0; i < N; i++)
          o[i] = o[i] * .3f;
      if (delta && !mirrored && dot(de, sunDir) > cos(SUNR))
        for (int i = 0; i < N; i++)
          o[i] += nSun(l[i]);
      for (int i = 0; i < N; i++)
        acc->v[i] += thr.v[i] * o[i];
      if (first) {
        for (int k = 0; k < 3; k++)
          O.alb[k] += .0;
        first = false;
      }
      break;
    }
    fpW += fpA * h.s;
    Surf s;
    surf(h, s, fpW, de);
    const Mover *mv = h.mv >= 0 ? &movers[h.mv] : nullptr;
    D g1 = 1, g2 = 1;
    V dl = de;
    if (mv)
      dl = boost(toL(*mv, de), s.b1, g1);
    V dm = boost(dl, s.b2, g2);
    D gt = g1 * g2;
    V n = s.n, ng = s.ng;
    D zz = noDopplerG ? 1 : zf(h.e.p.z);
    float lm[N];
    for (int i = 0; i < N; i++)
      lm[i] = lamK[i] * zz / gt;
    D b2 = dot(s.b2, s.b2);
    if (b2 > 1e-8) {
      D ig = sqrt(1 - b2);
      V bh = s.b2 * (1 / sqrt(b2));
      n = norm(n + bh * ((ig - 1) * dot(n, bh)));
      ng = norm(ng + bh * ((ig - 1) * dot(ng, bh)));
    }
    V wo = -dm;
    if (dot(ng, wo) < 0) {
      ng = -ng;
      n = -n;
    }
    {
      D lo = .25 * dot(ng, wo) + .005, c = dot(n, wo);
      if (c < lo)
        n = norm(n + wo * (lo - c));
    }
    const Mat &m = *s.m;
    Bs b;
    b.m = &m;
    b.n = n;
    b.ng = ng;
    b.a = max(.012f, s.rough * s.rough);
    V ngL = s.ng;
    if (dot(ngL, dl) > 0)
      ngL = -ngL;
    V offW = mv ? toW(*mv, ngL) : ngL;
    if (mv && meshes[mv->mesh]->nT > 1)
      offW = offW * 8.;
    if (m.type == GLASS) {
      D c = fabs(dot(n, wo));
      float F = fres(c, m.ior), R = 2 * F / (1 + F);
      for (int i = 0; i < N; i++) {
        float em = (1 - R) * (1 - glassT(m, lm[i]));
        acc->v[i] += thr.v[i] * em * bb(lm[i], m.T);
      }
      // The sun mirrored in a pane is far smaller than a pixel's share of the glass: found by chance it would
      // flash. It is sampled directly instead, through a very narrow gloss lobe (that of every other polished
      // surface here), and left out where the mirrored ray itself meets the sun.
      if ((delta || dep == 0) && !grav && m.sss <= 0) {
        V dn = sunDir;
        D x1 = 1, x2 = 1;
        V wl = mv ? boost(toL(*mv, dn), s.b1, x1) : dn;
        V wi = norm(boost(wl, s.b2, x2));
        D gg = x1 * x2, ni = dot(n, wi), no = dot(n, wo);
        if (ni > 1e-4 && no > 1e-4) {
          V hh = norm(wo + wi);
          const D a2 = .012 * .012;
          D nh = dot(n, hh), q = nh * nh * (a2 - 1) + 1,
            f = a2 / (M_PI * q * q) * g1h(no, a2) * g1h(ni, a2) / (4 * no);
          float Fh = fres(dot(wo, hh), m.ior);
          f *= 2 * Fh / (1 + Fh);
          if (f > 1e-5) {
            float lk[N];
            S tr;
            for (int i = 0; i < N; i++) {
              lk[i] = lm[i] * gg / zz;
              tr.v[i] = thr.v[i] * float(f * SUNOM / (gg * gg)) * nSun(lk[i]);
            }
            Ev q2 = h.e;
            q2.p = q2.p + offW * 2e-4;
            if (shadow(q2, dn, lk, tr))
              for (int i = 0; i < N; i++)
                L.v[i] += tr.v[i];
          }
        }
      }
      bool rf = rng.u() < max(.1f, R);
      if (!rf && !mv)
        inside = !inside;
      if (rf) {
        lit = nullptr;
        cone = false;
        if (!grav && (delta || dep == 0) && m.sss <= 0)
          mirrored = true;
        float pr = max(.1f, R);
        for (int i = 0; i < N; i++)
          thr.v[i] *= R / pr;
        V wi = dm - n * (2 * dot(dm, n));
        D x1, x2;
        V q = boost(wi, -s.b2, x1);
        q = boost(q, -s.b1, x2);
        D gg = 1 / (x1 * x2);
        for (int i = 0; i < N; i++)
          lamK[i] = lm[i] * gg / zz;
        d = mv ? toW(*mv, q) : q;
        d = norm(d);
        e = h.e;
        e.p = e.p + offW * 2e-4;
      } else {
        float pr = 1 - max(.1f, R);
        bool any = false;
        for (int i = 0; i < N; i++) {
          thr.v[i] *= (1 - R) * glassT(m, lm[i]) / pr;
          any |= thr.v[i] > 1e-7f;
        }
        if (!any)
          break;
        d = de;
        e = h.e;
        e.p = e.p + d * 2e-4;
        e.w -= 2e-4;
      }
      delta = delta || dep == 0;
      if (dep == 0)
        delta = true;
      continue;
    }
    bsPrep(b, wo, s.c, lm);
    {
      if (first) {
        for (int i = 0; i < N; i++) {
          float al = b.alb.v[i];
          float bb_, gg, rr;
          basis(lamK[i], bb_, gg, rr);
          O.alb[0] += al * rr / N * 2.4;
          O.alb[1] += al * gg / N * 3.6;
          O.alb[2] += al * bb_ / N * 3.1;
        }
        O.nrm = O.nrm + (mv ? toW(*mv, s.n) : s.n);
        first = false;
      }
      float wLit = 1;
      if (lit && !mv && m.type == EMIT) {
        auto it = lamps.id.find(h.prim);
        if (it != lamps.id.end()) {
          const Lamp &l = lamps.v[it->second];
          if (find(lit->begin(), lit->end(), l.grp) != lit->end()) {
            V q = h.e.p - litP;
            D pl = lamps.w(l.grp, litP, litN) / litW * dot(q, q) /
                   (lamps.g[l.grp].area * max(1e-6, fabs(dot(norm(q), l.n))));
            wLit = litPdf / (litPdf + pl);
          }
        }
      } // a lamp out of reach could only be met this way
      for (int i = 0; i < N; i++) {
        float em = b.ab.v[i] * bb(lm[i], m.T);
        if (m.type == EMIT) {
          float k = h.e.w >= m.from * C && h.e.w < m.until * C ? m.power * s.emScale * wLit : 0;
          if (m.exp_ > 0)
            k *= powf(max(0., dot(n, wo)), m.exp_);
          if (m.led) { // LED line(s): radiance given relative to a 5778 K-shaped daylight peak
            float x = (lm[i] - m.ledL) / m.ledW;
            em += k * bb(m.ledL, 5778) * expf(-.5f * x * x);
          } else
            em += k * bb(lm[i], m.emT);
        }
        acc->v[i] += thr.v[i] * em;
      }
    }
    if (dep == maxDepth - 1)
      break;
    if (m.sss > 0) {
      rng.at(qd + 12);
      sssMove(h, s, b, lm, thr, rng, fpW);
      n = b.n;
      ng = b.ng;
      offW = mv ? toW(*mv, s.ng) : s.ng;
      if (dot(s.ng, ngL) < 0)
        offW = -offW;
      if (mv && meshes[mv->mesh]->nT > 1)
        offW = offW * 8.;
    }
    auto leave = [&](V w) {
      Ev q = h.e;
      q.p = q.p + offW * (dot(ng, w) > 0 ? 2e-4 : -2e-4);
      return q;
    };
    Ev eo = leave(ng);
    // direct sun, sampled in the street frame and boosted into the surface's frame
    auto sunlit = [&](V ds, D om, D R, const Ev *from) {
      V dn = ds;
      if (grav) {
        D k = (eo.p.z - ZE + Z0) / HZ;
        D ce = sqrt(ds.x * ds.x + ds.y * ds.y), se = ds.z, c2 = k * ce, s2 = sqrt(1 - c2 * c2);
        dn = V(ds.x * k, ds.y * k, s2);
        om *= k * k * se / s2;
      }
      V dg = from ? ds : dn;
      if (from)
        dn = norm(from->p - eo.p);
      D x1 = 1, x2 = 1;
      V wl = mv ? boost(toL(*mv, dn), s.b1, x1) : dn;
      V wi = boost(wl, s.b2, x2);
      D gg = x1 * x2;
      S f;
      D pdf;
      bsEval(b, wo, wi, f, pdf);
      float lk[N];
      S tr = mk(1);
      bool any = false;
      for (int i = 0; i < N; i++) {
        lk[i] = lm[i] * gg / zz;
        D ls = noDopplerG ? lk[i] : lk[i] * (grav ? HZ / Z0 : 1);
        tr.v[i] = thr.v[i] * f.v[i] * float(R * om / (gg * gg)) * nSun(ls);
        any |= tr.v[i] > 0;
      }
      if (any && shadow(from ? *from : leave(wi), dg, lk, tr))
        for (int i = 0; i < N; i++)
          (dep == 0 ? L : Lind).v[i] += tr.v[i];
    };
    {
      rng.at(qd + 2);
      D a = rng.u(), q = 2 * M_PI * rng.u();
      D ct = 1 - a * (1 - cos(SUNR)), st = sqrt(max(0., 1 - ct * ct));
      V ds = norm(local(sunDir, V(st * cos(q), st * sin(q), ct)));
      sunlit(ds, SUNOM, 1, nullptr);
      // sunlight thrown back by the windows: straight to the pane that mirrors the sun to this point, since
      // no scattered ray ever finds the sun that way
      if (dep < 3 && !grav && wins.reach(eo.p)) {
        V nw = wins.wave(q, a);
        Hit w;
        V de, m1 = norm(ds - nw * (2 * dot(ds, nw)));
        if (trace(leave(m1), m1, w, de) && wins.pane(w)) {
          float F = fres(fabs(dot(ds, nw)), mats[statMesh->m[w.prim]].ior);
          Ev r = w.e;
          r.p = r.p + V(0, wins.sg * 2e-4, 0);
          sunlit(ds, SUNOM, 2 * F / (1 + F), &r);
        }
      }
    }
    lit = nullptr;
    if (inside && !mv && !grav && (lit = lamps.at(eo.p))) {
      rng.at(qd + 8);
      D W0 = 0;
      for (int j : *lit)
        W0 += lamps.w(j, eo.p, n);
      litP = eo.p;
      litN = n;
      litW = W0;
      D x = rng.u() * W0;
      size_t j = 0;
      D wj;
      while (wj = lamps.w((*lit)[j], eo.p, n), x > wj && j + 1 < lit->size()) {
        x -= wj;
        j++;
      }
      const LampGroup &lg = lamps.g[(*lit)[j]];
      D ar = rng.u() * lg.area;
      int lo = lg.a, hi = lg.b - 1;
      while (lo < hi) {
        int md = (lo + hi) / 2;
        if (lamps.v[md].cum < ar)
          lo = md + 1;
        else
          hi = md;
      }
      const Lamp &l = lamps.v[lo];
      rng.at(qd + 10);
      D a = sqrt(rng.u()), c = rng.u();
      V q = l.p + l.a * (1 - a) + l.b * (a * c) - eo.p;
      D r = len(q);
      V w = q * (1 / r);
      S f;
      D pb;
      bsEval(b, wo, w, f, pb);
      D pl = wj / W0 * r * r / (lg.area * max(1e-6, fabs(dot(w, l.n))));
      if (pb > 0) {
        const Mat &k = mats[statMesh->m[l.prim]];
        S tr;
        float lk[N];
        bool any = false;
        for (int i = 0; i < N; i++) {
          lk[i] = lm[i] / zz;
          tr.v[i] = thr.v[i] * f.v[i] * k.power * bb(lm[i], k.emT) / float(pl + pb);
          any |= tr.v[i] > 0;
        }
        if (any && shadow(leave(w), w, lk, tr, r - 2e-3))
          for (int i = 0; i < N; i++)
            (dep == 0 ? L : Lind).v[i] += tr.v[i];
      }
    }
    // next direction: BSDF sampling mixed with aiming at strongly Doppler-boosted vehicles and, on moving
    // bodies, with the direction of motion
    struct Cone {
      int i;
      BoxAim x;
      D pw;
    };
    Cone cs[64];
    int nc = 0;
    D W = 0;
    if (!grav)
      for (size_t i = 0; i < movers.size() && nc < 64; i++) {
        const Mover &k = movers[i];
        if (!k.bright || (int)i == h.mv || k.beta < .3)
          continue;
        V q = toL(k, eo.p - k.p);
        V o(k.gam * (q.x - k.beta * eo.w), q.y, q.z);
        const Mesh &bm = *meshes[k.mesh];
        if (o.x < bm.lo.x - .5)
          continue; // the vehicle has passed
        BoxAim &bx = cs[nc].x;
        bx.set(o, bm);
        if (!(bx.W > 0))
          continue;
        V dv = k.front - o;
        dv = dv * (1 / len(dv));
        D x;
        V dw = boost(dv, V(-k.beta, 0, 0), x);
        V dW = toW(k, dw);
        D boo = 1 / x; // boo = nu'/nu into car frame (<1 when approaching)
        if (boo > .8)
          continue;
        V nw = mv ? toW(*mv, s.n) : n;
        D cw = dot(nw, dW);
        if (mv == nullptr && b.pt <= 0 && cw < -.2 && bx.W < .5)
          continue;
        D im = 0;
        const float *gl = &glow.car[i][0];
        for (int j = 1; j < N; j += 2)
          im += thr.v[j] * yw[j] * glLook(gl, lamK[j] * zz / (float)boo);
        im *= min(2 * M_PI, bx.W) * boo * boo * (.15 + (b.pt > 0 ? fabs(cw) : max(0., cw)));
        if (!(im > 0))
          continue;
        cs[nc].i = i;
        cs[nc++].pw = im;
        W += im;
      }
    D Wa = 0;
    if (nc)
      for (int j = 1; j < N; j += 2)
        Wa += thr.v[j] * yw[j] * glLook(glow.amb, lamK[j] * zz);
    if (!(W > 0))
      nc = 0;
    D pc = 0;
    if (nc) {
      D q = sqrt(AIMK * W);
      pc = min(.6, q / (q + sqrt(max(0., Wa))));
    } // rare but very bright light: aimed at in proportion to the square root of its share
    D ph = 0;
    if (mv && !grav && mv->beta > .3 && (b.pt > 0 || s.n.x > -.7))
      ph = HW * (1 - pc);
    V wi, dn;
    rng.at(qd + 4);
    D us = rng.u();
    rng.at(qd + 6);
    bool aimedNow = nc && us < pc;
    auto fromStreet = [&](V dn) {
      D a1 = 1, a2;
      V wl = mv ? boost(toL(*mv, dn), s.b1, a1) : dn;
      return norm(boost(wl, s.b2, a2));
    };
    // under gravity all light from above gathers in a narrow cone overhead, brighter towards its middle: half
    // of the scattered rays are sent there
    const D gk = grav ? (eo.p.z - ZE + Z0) / HZ : 1;
    D pu = 0;
    if (gk < .9 && (b.pt > 0 || (mv ? toW(*mv, s.n) : n).z > -.1))
      pu = UPK;
    auto upPdf = [&](V w) {
      D s2 = w.x * w.x + w.y * w.y;
      return w.z <= 0       ? 0.
             : s2 < gk * gk ? .5 * w.z / (M_PI * gk * gk)
                            : .5 * w.z / (2 * M_PI * s2 * log(1 / gk));
    };
    if (pu > 0 && us < pu) {
      D x = 2 * us / pu, q = 2 * M_PI * rng.u(), st = x < 1 ? gk * sqrt(x) : pow(gk, 2 - x);
      dn = V(st * cos(q), st * sin(q), sqrt(max(0., 1 - st * st)));
      wi = fromStreet(dn);
    } else if (aimedNow) {
      D x = us / pc * W;
      int j = 0;
      while (j < nc - 1 && x > cs[j].pw) {
        x -= cs[j].pw;
        j++;
      }
      const Mover &k = movers[cs[j].i];
      D x0;
      D uu = rng.u(), vv = rng.u();
      V q = cs[j].x.sample(clampd(x / cs[j].pw, 0, .999999), uu, vv);
      dn = norm(toW(k, boost(q, V(-k.beta, 0, 0), x0)));
      wi = fromStreet(dn);
    } else if (us < pc + ph) {
      D uu = rng.u(), vv = rng.u(), a2;
      wi = norm(boost(headSample(mv->beta, uu, vv), s.b2, a2));
    } else {
      wi = bsSample(b, wo, rng);
    }
    S f;
    D pdf;
    bsEval(b, wo, wi, f, pdf);
    litPdf = pdf;
    D x1, x2;
    V q = boost(wi, -s.b2, x1);
    V qm = q;
    q = boost(q, -s.b1, x2);
    D gg = 1 / (x1 * x2);
    dn = norm(mv ? toW(*mv, q) : q); // gg = nu_mat/nu_static
    bool aimed = false;
    if (nc || ph > 0) {
      D pg = 0;
      for (int j = 0; j < nc; j++) {
        const Mover &k = movers[cs[j].i];
        D x;
        V c = boost(toL(k, dn), V(k.beta, 0, 0), x);
        D pb = cs[j].x.pdf(c);
        if (pb > 0)
          pg += cs[j].pw / W * pb / (x * x);
      } // see dOmega' = dOmega/x^2
      aimed = pg > 0 || ph > 0;
      D pH = ph > 0 ? headPdf(mv->beta, qm.x / len(qm)) / (x1 * x1) : 0;
      pdf = (1 - pc - ph) * pdf + pc * pg * gg * gg + ph * pH;
    }
    if (pu > 0)
      pdf = (1 - pu) * pdf + pu * upPdf(dn) * gg * gg;
    if (!(pdf > 1e-12))
      break;
    fpA = max(fpA, min(.3, .5 / sqrt(pdf)));
    D mx = 0;
    for (int i = 0; i < N; i++) {
      thr.v[i] *= f.v[i] / pdf;
      lamK[i] = lm[i] * gg / zz;
      mx = max(mx, (D)thr.v[i]);
    }
    if (mx <= 0 || !isfinite(mx))
      break;
    if (dep >= 2) {
      D q = 0;
      for (int j = 0; j < N; j++)
        q += thr.v[j] * yw[j] *
             glLook(glow.amb, lamK[j] * (grav ? 1 : zz)); // roulette on the light this path may still find at
                                                          // its (blue-shifted) wavelengths, 1 = white
      D pr = clampd(q * WU * RRK, .05, 1);
      rng.at(qd + 5);
      if (rng.u() >= pr)
        break;
      for (int i = 0; i < N; i++)
        thr.v[i] /= pr;
    }
    d = dn;
    e = leave(wi);
    delta = false;
    cone = false;
  }
  // camera spectra (lamK mutated along path; recompute the camera wavelengths)
  D xi[3] = {0, 0, 0}, xl[3] = {0, 0, 0};
  for (int i = 0; i < N; i++) {
    D l = LMIN + (LMAX - LMIN) * (i + u0) / N;
    float c[3];
    cmf(l, c);
    D k = 683 * LK / pow(l, 5) * (LMAX - LMIN) / N;
    for (int j = 0; j < 3; j++) {
      xl[j] += c[j] * L.v[i] * k;
      xi[j] += c[j] * Lind.v[i] * k;
    }
  }
  if (clampInd > 0 && xi[1] > clampInd)
    for (int j = 0; j < 3; j++)
      xi[j] *= clampInd / xi[1];
  for (int j = 0; j < 3; j++) {
    D v = xl[j] + xi[j];
    if (isfinite(v))
      O.xyz[j] += v;
  }
}
// What in this camera sample can differ from frame to frame although the street stands still? mov: a moving
// body is seen, directly, through glass or mirrored in smooth surfaces; sh: a moving body (and nothing
// static) blocks the sun. Traced exactly, so free of light-sampling noise.
static inline bool moves(const Hit &h) {
  return h.mv >= 0 && (movers[h.mv].v != 0 || meshes[movers[h.mv].mesh]->nT > 1);
} // parked cars count as street
static V sunDirAt(V ds, D z) {
  if (!grav)
    return ds;
  D k = (z - ZE + Z0) / HZ, c2 = k * sqrt(ds.x * ds.x + ds.y * ds.y);
  return V(ds.x * k, ds.y * k, sqrt(1 - c2 * c2));
} // direction at height z of sunlight that comes along ds above the scene (it bends under gravity)
static bool sunByMover(Ev e, Rng &r) {
  D a = r.u(), q = 2 * M_PI * r.u(), ct = 1 - a * (1 - cos(SUNR)), st = sqrt(max(0., 1 - ct * ct));
  V d = norm(local(sunDir, V(st * cos(q), st * sin(q), ct)));
  d = sunDirAt(d, e.p.z);
  Ev x = e;
  bool mv = false;
  for (int k = 0; k < 12; k++) {
    Hit h;
    V de;
    if (!trace(x, d, h, de, false, false))
      return mv;
    const Mesh &M = h.mv < 0 ? *statMesh : *meshes[movers[h.mv].mesh];
    if (mats[M.m[h.prim]].type != GLASS) {
      if (!moves(h))
        return false;
      mv = true;
    }
    d = de;
    x = h.e;
    x.p = x.p + d * 1e-3;
    x.w -= 1e-3;
  }
  return mv;
}
static inline bool sways(const Hit &h) {
  return h.mv >= 0 && movers[h.mv].v == 0 && meshes[movers[h.mv].mesh]->nT > 1;
} // moves on the spot: foliage
static void changeProbe(Ev e, V d, Rng &r, D &mov, D &sh, D &mir, D &sway) {
  bool seen = false;
  for (int k = 0; k < 6; k++) {
    Hit h;
    V de;
    if (!trace(e, d, h, de, true, false))
      return;
    if (moves(h)) {
      (sways(h) ? sway : mov) += 1;
      return;
    }
    Surf s;
    surf(h, s);
    if (h.mv >= 0) {
      s.n = toW(movers[h.mv], s.n);
      s.ng = toW(movers[h.mv], s.ng);
    }
    V n = dot(s.n, de) > 0 ? -s.n : s.n;
    bool gl = s.m->type == GLASS;
    if (gl || (s.m->type != DIFF && s.m->type != EMIT && s.rough < .2)) {
      Hit h2;
      V d2;
      Ev q = h.e;
      q.p = q.p + n * 1e-3;
      if (trace(q, norm(de - n * (2 * dot(de, n))), h2, d2, false, false) && moves(h2) && !seen) {
        mir += 1;
        seen = true;
      }
    }
    if (!gl) {
      Ev q = h.e;
      q.p = q.p + (dot(s.ng, de) > 0 ? -s.ng : s.ng) * 1e-3;
      if (dot(n, sunDirAt(sunDir, q.p.z)) > 0)
        sh += sunByMover(q, r);
      return;
    }
    d = de;
    e = h.e;
    e.p = e.p + d * 2e-4;
    e.w -= 2e-4;
  }
}
// Denoising. Colour goes through OIDN in linear Rec.2020 so that spectral (Doppler) colours, negative in
// linear sRGB, survive; files hold signed linear sRGB.
static void cmat(vector<float> &v, const float (&m)[9]) {
  for (size_t i = 0; i + 2 < v.size(); i += 3) {
    float a = v[i], b = v[i + 1], c = v[i + 2];
    for (int k = 0; k < 3; k++)
      v[i + k] = m[k * 3] * a + m[k * 3 + 1] * b + m[k * 3 + 2] * c;
  }
}
static const float TO2020[9] = {.627404f, .329283f, .043313f, .069097f, .919540f,
                                .011362f, .016391f, .088013f, .895595f},
                   TO709[9] = {1.660491f, -.587641f, -.072850f, -.124550f, 1.132900f,
                               -.008349f, -.018151f, -.100579f, 1.118730f};
static void denoise(oidn::DeviceRef &od, vector<float> &I, const vector<float> &A, const vector<float> &Nn,
                    int W, int H, bool clean) {
  size_t nb = I.size() * 4;
  auto mkb = [&](const vector<float> &v) {
    auto b = od.newBuffer(nb);
    memcpy(b.getData(), v.data(), nb);
    return b;
  };
  cmat(I, TO2020);
  auto bi = mkb(I), ba = mkb(A), bn = mkb(Nn), bo = od.newBuffer(nb);
  auto F3 = oidn::Format::Float3;
  if (clean) {
    const char *nm[2] = {"albedo", "normal"};
    oidn::BufferRef *b[2] = {&ba, &bn};
    for (int k = 0; k < 2; k++) {
      oidn::FilterRef f = od.newFilter("RT");
      f.setImage(nm[k], *b[k], F3, W, H);
      f.setImage("output", *b[k], F3, W, H);
      f.commit();
      f.execute();
    }
  }
  oidn::FilterRef f = od.newFilter("RT");
  f.setImage("color", bi, F3, W, H);
  f.setImage("albedo", ba, F3, W, H);
  f.setImage("normal", bn, F3, W, H);
  f.setImage("output", bo, F3, W, H);
  f.set("hdr", true);
  f.set("cleanAux", clean);
  f.commit();
  f.execute();
  const char *er;
  if (od.getError(er) != oidn::Error::None) {
    fprintf(stderr, "oidn %s\n", er);
    exit(1);
  }
  memcpy(I.data(), bo.getData(), nb);
  cmat(I, TO709);
}
static vector<float> rpfm(string f, int &w, int &h) {
  FILE *p = fopen(f.c_str(), "rb");
  char t[8];
  float sc;
  if (!p || fscanf(p, "%7s %d %d %f", t, &w, &h, &sc) != 4) {
    fprintf(stderr, "cannot read %s\n", f.c_str());
    exit(1);
  }
  fgetc(p);
  vector<float> b((size_t)w * h * 3);
  for (int y = h - 1; y >= 0; y--)
    if (fread(&b[(size_t)y * w * 3], 4, w * 3, p) != (size_t)w * 3) {
      fprintf(stderr, "short %s\n", f.c_str());
      exit(1);
    }
  fclose(p);
  return b;
}
static void wpfm(string f, int w, int h, const vector<float> &b) {
  string t = f + ".part";
  FILE *p = fopen(t.c_str(), "wb");
  if (!p) {
    fprintf(stderr, "cannot write %s\n", f.c_str());
    exit(1);
  }
  fprintf(p, "PF\n%d %d\n-1.0\n", w, h);
  for (int y = h - 1; y >= 0; y--)
    fwrite(&b[(size_t)y * w * 3], 4, w * 3, p);
  if (fclose(p)) {
    fprintf(stderr, "disk full? %s\n", t.c_str());
    exit(1);
  }
  remove(f.c_str());
  if (rename(t.c_str(), f.c_str())) {
    fprintf(stderr, "cannot rename %s\n", t.c_str());
    exit(1);
  }
} // a file under its final name is always complete
#include "gpu/gpu.h"
#include "options.h"
int main(int ac, char **av) {
  map<string, string> a;
  for (int i = 1; i < ac; i++) {
    string s = av[i];
    size_t e = s.find('=');
    a[s.substr(0, e)] = e == string::npos ? "1" : s.substr(e + 1);
  }
  if (ac < 2 || a.count("help") || a.count("--help") || a.count("-h")) {
    printOptions();
    return ac < 2;
  }
  for (auto &o : a)
    if (!isOption(o.first.c_str())) {
      fprintf(stderr, "unknown option %s, see: render help\n", o.first.c_str());
      return 1;
    }
  if (!a.count("scene") && !a.count("dnfile")) {
    fprintf(stderr, "no scene given, for example: scene=scene_main.txt\n");
    return 1;
  }
  auto g = [&](string k, D d) { return a.count(k) ? atof(a[k].c_str()) : d; };
  if (a.count("dnfile")) {
    string b = a["dnfile"], c = a.count("dncolor") ? a["dncolor"] : b + ".raw";
    int w, h;
    auto I = rpfm(c, w, h), A = rpfm(b + ".alb", w, h), Q = rpfm(b + ".nrm", w, h);
    if (I.size() != A.size() || I.size() != Q.size()) {
      fprintf(stderr, "size mismatch\n");
      return 1;
    }
    auto od = oidn::newDevice(oidn::DeviceType::CPU);
    if (a.count("threads"))
      od.set("numThreads", (int)g("threads", 0));
    od.commit();
    denoise(od, I, A, Q, w, h, g("cleanaux", 1));
    wpfm(a["out"] + ".pfm", w, h, I);
    return 0;
  } // denoise saved buffers only
  root = a.count("root") ? a["root"] : ".";
  C = g("c", 5);
  G = g("g", 0);
  GTOL = g("gtol", .003);
  GTOL2 = g("gtol2", 4 * GTOL);
  GCAP = g("gcap", GCAP);
  MTOL = g("mtol", MTOL);
  speedScale = g("speed", 1);
  int W = g("w", 640), H = g("h", 360), spp = g("spp", 16);
  cloudAmt = g("clouds", .45);
  clampInd = g("clamp", 0);
  maxDepth = g("depth", 7);
  noDopplerG = g("gnoshift", 0);
  D sa = g("sunaz", 0) * M_PI / 180, se = g("sunel", 50) * M_PI / 180;
  sunDir = V(cos(sa) * cos(se), sin(sa) * cos(se), sin(se));
  V cp(g("cx", 0), g("cy", 0), g("cz", 1.6));
  ZE = cp.z;
  if (G > 0) {
    grav = true;
    Z0 = C * C / G;
    HZ = g("top", 40) - ZE + Z0;
  }
  D yaw = g("yaw", 0) * M_PI / 180, pit = g("pitch", 0) * M_PI / 180, fov = g("fov", 70) * M_PI / 180,
    shy = g("shift", 0);
  {
    int wg = a.count("gpu") ? (int)g("gpu", 0) : -1;
    useGpu = wg != 0;
    if (useGpu && !gpu::find(wg < 0 ? -2 : (int)g("gpudev", -1))) {
      fprintf(stderr, "gpu: no graphics chip with ray tracing found, using the CPU\n");
      useGpu = false;
    }
  } // The light transport runs on the GPU if there is a real one; gpu=0: on the CPU, the reference for
    // accuracy; gpu=1: on any GPU, even a software one, or stop. gpudev=<number> picks one, gpuwave=32 or 64
    // sets its vector width, gpupool=<paths> sets how many light paths are in flight, gpucl=<n> triangles per
    // box on animated bodies, gpuprof=1 prints the time per stage
  int nth = g("threads", thread::hardware_concurrency());
  {
    char q[64];
    snprintf(q, 64, "threads=%d,set_affinity=0", nth);
    dev = rtcNewDevice(q);
  }
  initColor();
  NOSKY = g("nosky", 0);
  HP = g("hp", HP);
  HW = g("hw", HW);
  AIMK = g("aimk", AIMK);
  UPK = g("upk", UPK);
  RRK = g("rrk", RRK);
  loadScene(root + "/" + a["scene"]);
  initCull();
  V fw(cos(yaw) * cos(pit), sin(yaw) * cos(pit), sin(pit)), rt(sin(yaw), -cos(yaw), 0), up = cross(rt, fw);
  D tx = tan(fov / 2), ty = tx * H / W;
  PIXA = tx / W;
  bool fish = g("fish", 0);
  auto camdir = [&](D x, D y) {
    D sx = (2 * x / W - 1), sy = (1 - 2 * y / H);
    if (fish) {
      D r = sqrt(sx * sx + pow(sy * H / W, 2)), th = r * fov / 2;
      if (th > M_PI)
        th = M_PI;
      V q = r > 1e-9 ? rt * (sx / r) + up * (sy * H / W / r) : V();
      return norm(fw * cos(th) + q * sin(th));
    }
    return norm(fw + rt * (sx * tx) + up * (sy * ty + shy * ty));
  };
  // Lens: aperture = pupil diameter in mm (0 = pinhole), focus = distance of the sharp plane in m. By
  // Fermat's principle light from the focus point reaches the image through all parts of the lens at one
  // time, so a ray through lens point (lx,ly) enters the pupil earlier or later by the path difference.
  D lensR = g("aperture", 0) * .5e-3, focus = g("focus", 7);
  auto lens = [&](Ev &e, V &d, D lx, D ly) {
    V F = d * (fish ? focus : focus / max(.05, dot(d, fw))), l = rt * lx + up * ly, k = F - l;
    D kl = len(k);
    e.w += kl - len(F);
    e.p = e.p + l;
    d = k * (1 / kl);
  };
  // shutter = exposure in s, centred on the frame time
  D shut = max(0., g("shutter", 0));
  int Ks = shut > 0 ? g("subframes", clampd(ceil(shut / .0027), 1, 64)) : 0;
  bool aov = g("aov", 0);
  if (useGpu)
    gpu::init(a.count("probe"), aov, a.count("gpucache") ? a["gpucache"] : "gpu_shaders.cache",
              g("gpums", 60), (uint32_t)g("gpupool", 1048576), g("gpuprof", 0), (int)g("gpucl", 4),
              (int)g("gpuwave", 0), g("gpuwhole", 0), (uint32_t)g("gpuarc", 65536));
  if (a.count("probe") && useGpu) {
    ifstream in(a["probe"]);
    if (!in) {
      fprintf(stderr, "no probe file %s\n", a["probe"].c_str());
      return 1;
    }
    D t, dx, dy, dz;
    vector<float> q;
    while (in >> t >> dx >> dy >> dz) {
      V d = norm(V(dx, dy, dz));
      for (D x : {cp.x, cp.y, cp.z, t * C, d.x, d.y, d.z, 0.})
        q.push_back(x);
    }
    auto o = gpu::probe(q, 0);
    for (size_t i = 0; i < q.size() / 8; i++) {
      const float *r = &o[i * 16];
      if (r[0] < -5) {
        printf("miss\n");
        continue;
      }
      printf("%d %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %s\n", (int)r[0], r[1], r[2] / C, r[3],
             r[4], r[5], r[6], r[7], r[8], r[9], r[10], mats[(int)r[11]].name.c_str());
    }
    return 0;
  }
  if (a.count("probe")) {
    ifstream in(a["probe"]);
    if (!in) {
      fprintf(stderr, "no probe file %s\n", a["probe"].c_str());
      return 1;
    }
    D t, dx, dy, dz;
    while (in >> t >> dx >> dy >> dz) {
      Hit h;
      V de;
      Ev e{t * C, cp};
      useCones = g("cones", 1);
      if (!cones.size())
        buildCones(shut > 0 ? Ev{(g("t0", 0) - shut / 2) * C, cp} : e, shut * C, Ks);
      if (shut > 0)
        apexT = (t - g("t0", 0)) / shut + .5;
      V dp = norm(V(dx, dy, dz));
      if (lensR > 0)
        lens(e, dp, g("lx", 0) * lensR, g("ly", 0) * lensR);
      bool ok = trace(e, dp, h, de, useCones);
      if (!ok) {
        printf("miss\n");
        continue;
      }
      Surf s;
      surf(h, s);
      D g1 = 1;
      if (h.mv >= 0)
        boost(toL(movers[h.mv], de), s.b1, g1);
      printf("%d %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %s\n", h.mv, h.s, h.e.w / C, h.e.p.x,
             h.e.p.y, h.e.p.z, s.tau, 1 / g1 / (1), s.pos.x, s.pos.y, s.pos.z, s.m->name.c_str());
    }
    return 0;
  }
  if (g("wbinfo", 0))
    fprintf(stderr, "WB %g %g %g %g\n", WB[0], WB[1], WB[2], whiteY);
  if (statMesh)
    fprintf(stderr, "static tris %d, movers %zu, white %.0f cd/m2\n", statMesh->nF, movers.size(), whiteY);
  D t0 = g("t0", 0), dt = g("dt", 1. / 24);
  int f0 = g("f0", 0), nf = g("nf", 1);
  bool dn = g("denoise", 1);
  string out = a.count("out") ? a["out"] : "out";
  { // find out now, not after hours of rendering, if the folder is missing
    string t = out + ".test";
    FILE *p = fopen(t.c_str(), "wb");
    if (!p) {
      fprintf(stderr, "cannot write to %s, does the folder exist?\n", out.c_str());
      return 1;
    }
    fclose(p);
    remove(t.c_str());
  }
  View view;
  if (!fish) {
    view.on = true;
    V c[4] = {camdir(0, 0), camdir(W, 0), camdir(W, H), camdir(0, H)};
    for (int k = 0; k < 4; k++) {
      V n = norm(cross(c[k], c[(k + 1) & 3]));
      view.n[k] = dot(n, camdir(W * .5, H * .5)) < 0 ? -n : n;
    }
  }
  static const uint64_t SEED = (uint64_t)g("seed", 0);
  {
    static const Windows w;
    gpu::sc.winY = w.y;
    gpu::sc.winTop = w.top;
    gpu::sc.winSg = w.sg;
  }
  oidn::DeviceRef od;
  if (dn) {
    od = oidn::newDevice(oidn::DeviceType::CPU);
    if (a.count("threads"))
      od.set("numThreads", nth);
    od.commit();
  }
  thread after;
  for (int fi = f0; fi < f0 + nf; fi++) {
    char fn[512];
    snprintf(fn, 512, nf > 1 || f0 > 0 ? "%s_%04d.pfm" : "%s.pfm", out.c_str(), fi);
    if (nf > 1 && g("resume", 0)) {
      if (FILE *p = fopen(fn, "rb")) {
        fclose(p);
        continue;
      }
    }
    D tc = t0 + fi * dt;
    size_t n3 = (size_t)W * H * 3;
    vector<float> I(n3), A(n3), Nn(n3), Mk(aov ? n3 : 0);
    atomic<int> next(0);
    int q = max(1, (int)floor(sqrt((D)spp)));
    auto work = [&]() {
      _mm_setcsr(_mm_getcsr() | 0x8040);
      int y;
      while ((y = next++) < H)
        for (int x = 0; x < W; x++) {
          uint64_t id = (uint64_t)y * W + x + 1 + ((uint64_t)fi + SEED) * 7919 * W * H;
          Rng r(id), rl(id ^ 0x5bd1e995ull << 32);
          Rng rp(id * 31 + 7);
          D mov = 0, sh = 0, mir = 0, sway = 0;
          const int ps = max(1, spp / 4);
          Out O;
          D ul[3] = {rl.u(), rl.u(), rl.u()}, y2 = 0, yp = 0;
          for (int s = 0; s < spp; s++) {
            r.start(mix32((uint32_t)(y * W + x) + 0x9E3779B9u * (uint32_t)(fi + SEED)), s);
            D jx = r.u(), jy = r.u();

            V d = camdir(x + jx, y + jy);
            Ev e{tc * C, cp};
            if (shut > 0) {
              apexT = frac1(ul[0] + s * .6180339887498949);
              e.w += shut * C * (apexT - .5);
            }
            if (lensR > 0) {
              D rr = lensR * sqrt(frac1(ul[1] + s * .7548776662466927)),
                ph = 2 * M_PI * frac1(ul[2] + s * .5698402909980532);
              lens(e, d, rr * cos(ph), rr * sin(ph));
            }
            radiance(e, d, r, O);
            if (aov) {
              if (s % ps == 0)
                changeProbe(e, d, rp, mov, sh, mir, sway);
              D v = O.xyz[1] - yp;
              yp = O.xyz[1];
              y2 += v * v;
            }
          }
          D rgb[3];
          x2r(O.xyz, rgb);
          size_t i = ((size_t)y * W + x) * 3;
          for (int k = 0; k < 3; k++) {
            I[i + k] = rgb[k] * WB[k] / spp / whiteY;
            A[i + k] = clampd(O.alb[k] / spp, 0, 1);
          }
          V n = O.nrm;
          D ln = len(n);
          if (ln > 0)
            n = n * (1. / spp);
          Nn[i] = n.x;
          Nn[i + 1] = n.y;
          Nn[i + 2] = n.z;
          if (aov) {
            D m = O.xyz[1] / spp;
            D np = (spp + ps - 1) / ps;
            Mk[i] = mov / np + 2 * sway;
            Mk[i + 2] = sh / np + 2 * mir;
            Mk[i + 1] = sqrt(max(0., y2 / spp - m * m) / max(1, spp - 1)) / whiteY;
          }
        }
    }; // mask file: share of samples showing a travelling body + 2 x number showing one that sways on the
       // spot, standard error of luminance, share whose sunlight a moving body blocks + 2 x number that
       // mirror a moving body
    auto unpack = [&](const float *q0) {
      atomic<int> nx(0);
      auto job = [&] {
        int y;
        while ((y = nx++) < H)
          for (size_t p = (size_t)y * W; p < (size_t)(y + 1) * W; p++) {
            const float *q = q0 + p * 12;
            size_t i = p * 3;
            D x[3] = {q[0], q[1], q[2]}, rgb[3];
            x2r(x, rgb);
            for (int k = 0; k < 3; k++) {
              I[i + k] = rgb[k] * WB[k] / spp / whiteY;
              A[i + k] = clampd(q[4 + k] / spp, 0, 1);
              Nn[i + k] = q[8 + k] / spp;
            }
            if (aov) {
              D m = q[1] / spp;
              int ps = max(1, spp / 4);
              D np = (spp + ps - 1) / ps;
              D a = floor(q[7] / 1024), b = floor(q[11] / 1024);
              Mk[i] = (q[7] - 1024 * a) / np + 2 * a;
              Mk[i + 2] = (q[11] - 1024 * b) / np + 2 * b;
              Mk[i + 1] = sqrt(max(0., q[3] / spp - m * m) / max(1, spp - 1)) / whiteY;
            }
          }
      };
      vector<thread> th;
      for (int i = 0; i < min(nth, 8); i++)
        th.emplace_back(job);
      for (auto &t : th)
        t.join();
    };
    auto T0 = chrono::steady_clock::now();
    auto sec = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - T0).count(); };
    double tb = 0, busy = 0;
    if (useGpu)
      unpack(gpu::frame({cp, fw, rt, up, tx, ty, shy, fov, lensR, focus, shut, fish}, tc * C, W, H, spp, aov,
                        (int)(fi + SEED), ((uint64_t)fi + SEED) * 7919 * W * H, busy));
    else {
      useCones = g("cones", 1);
      buildCones(Ev{(tc - shut / 2) * C, cp}, shut * C, Ks, nth, view);
      tb = sec();
      vector<thread> th;
      for (int i = 0; i < nth; i++)
        th.emplace_back(work);
      for (auto &t : th)
        t.join();
    }
    double el = sec();
    // Denoising and writing need only the CPU: with the GPU they run beside the next frame.
    auto finish = [&, f = string(fn), I = move(I), A = move(A), Nn = move(Nn), Mk = move(Mk), el, tc, tb,
                   busy]() mutable {
      auto T1 = chrono::steady_clock::now();
      if (g("raw", 0) || aov)
        wpfm(f + ".raw", W, H, I);
      if (dn)
        denoise(od, I, A, Nn, W, H, g("cleanaux", 1));
      double ed = chrono::duration<double>(chrono::steady_clock::now() - T1).count();
      if (aov) {
        wpfm(f + ".alb", W, H, A);
        wpfm(f + ".nrm", W, H, Nn);
        wpfm(f + ".msk", W, H, Mk);
      }
      wpfm(f, W, H, I);
      if (useGpu)
        fprintf(stderr, "%s t=%.3f %.2fs (gpu busy %.2f, denoise %.1f)\n", f.c_str(), tc, el, busy, ed);
      else
        fprintf(stderr, "%s t=%.3f %.1fs (light cones %.2f, denoise %.1f)\n", f.c_str(), tc, el, tb, ed);
    };
    if (after.joinable())
      after.join();
    if (useGpu)
      after = thread(move(finish));
    else
      finish();
  }
  if (after.joinable())
    after.join();
}
