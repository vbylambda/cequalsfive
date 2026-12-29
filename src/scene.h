#pragma once
#include "material.h"
// Meshes, movers, frames and ray tracing in flat space-time and uniform gravity.
struct Mesh {
  int nT = 1, nV = 0, nF = 0;
  vector<float> v, n, uv;
  vector<int> f, m;
  RTCScene sc = nullptr;
  V lo, hi;
  D step = 0;
}; // step: largest vertex displacement between two frames (m)
RTCDevice dev;
static Mesh loadMesh(string f) {
  FILE *p = fopen(f.c_str(), "rb");
  if (!p) {
    fprintf(stderr, "no mesh %s\n", f.c_str());
    exit(1);
  }
  Mesh M;
  char mg[4];
  int h[4];
  auto rd = [&](void *q, size_t n) {
    if (fread(q, 1, n, p) != n) {
      fprintf(stderr, "short mesh %s\n", f.c_str());
      exit(1);
    }
  };
  rd(mg, 4);
  rd(h, 16);
  M.nT = h[0];
  M.nV = h[1];
  M.nF = h[2];
  vector<int> mm;
  for (int i = 0; i < h[3]; i++) {
    char nm[64];
    rd(nm, 64);
    nm[63] = 0;
    if (!matId.count(nm)) {
      fprintf(stderr, "%s: unknown material %s\n", f.c_str(), nm);
      exit(1);
    }
    mm.push_back(matId[nm]);
  }
  size_t k = (size_t)M.nT * M.nV * 3;
  M.v.resize(k + 4);
  M.n.resize(k + 4);
  M.uv.resize(M.nV * 2);
  M.f.resize(M.nF * 3 + 1);
  M.m.resize(M.nF);
  rd(M.v.data(), k * 4);
  rd(M.n.data(), k * 4);
  rd(M.uv.data(), M.nV * 8);
  rd(M.f.data(), M.nF * 12);
  rd(M.m.data(), M.nF * 4);
  for (auto &x : M.m)
    x = mm[x];
  fclose(p);
  M.lo = V(1e9, 1e9, 1e9);
  M.hi = M.lo * -1;
  for (size_t i = 0; i < k; i += 3) {
    M.lo.x = min(M.lo.x, (D)M.v[i]);
    M.lo.y = min(M.lo.y, (D)M.v[i + 1]);
    M.lo.z = min(M.lo.z, (D)M.v[i + 2]);
    M.hi.x = max(M.hi.x, (D)M.v[i]);
    M.hi.y = max(M.hi.y, (D)M.v[i + 1]);
    M.hi.z = max(M.hi.z, (D)M.v[i + 2]);
  }
  for (size_t i = 0, q = (size_t)M.nV * 3; i + q < k; i += 3) {
    D x = M.v[i + q] - M.v[i], y = M.v[i + q + 1] - M.v[i + 1], z = M.v[i + q + 2] - M.v[i + 2];
    M.step = max(M.step, x * x + y * y + z * z);
  }
  M.step = sqrt(M.step);
  return M;
}
static bool useGpu = false; // gpu=1: the GPU backend builds its own trees
static void build(Mesh &M) {
  if (useGpu)
    return;
  M.sc = rtcNewScene(dev);
  bool fol = M.nT > 1 && M.nF > 100000; /* animated foliage: save memory */
  rtcSetSceneBuildQuality(M.sc, fol ? RTC_BUILD_QUALITY_MEDIUM : RTC_BUILD_QUALITY_HIGH);
  rtcSetSceneFlags(M.sc, fol ? RTCSceneFlags(RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_COMPACT)
                             : RTC_SCENE_FLAG_ROBUST);
  RTCGeometry g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
  rtcSetGeometryTimeStepCount(g, M.nT);
  for (int t = 0; t < M.nT; t++)
    rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, t, RTC_FORMAT_FLOAT3, M.v.data(),
                               (size_t)t * M.nV * 12, 12, M.nV);
  rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, M.f.data(), 0, 12, M.nF);
  rtcCommitGeometry(g);
  rtcAttachGeometry(M.sc, g);
  rtcReleaseGeometry(g);
  rtcCommitScene(M.sc);
}
struct Mover {
  int mesh;
  V p;
  D cy, sy, beta, gam, tau0, period, Rw;
  int bright;
  D v;
  V front;
  D fr;
  D slow = 0;
}; // slow: top surface speed in the body frame, units of c
vector<Mesh *> meshes;
vector<Mover> movers;
Mesh *statMesh = nullptr;
D speedScale = 1;
static void loadScene(string f) {
  ifstream in(f);
  if (!in) {
    fprintf(stderr, "no scene file %s\n", f.c_str());
    exit(1);
  }
  string line;
  map<string, int> mi;
  Mesh *S0 = new Mesh;
  S0->lo = V(1e9, 1e9, 1e9);
  while (getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    stringstream s(line);
    string k, fn;
    s >> k >> fn;
    if (k == "materials") {
      loadMats(root + "/" + fn);
      continue;
    }
    if (k == "static") {
      Mesh m = loadMesh(root + "/" + fn);
      int o = S0->nV;
      S0->v.resize(o * 3);
      S0->n.resize(o * 3);
      S0->f.resize(S0->nF * 3);
      S0->v.insert(S0->v.end(), m.v.begin(), m.v.begin() + m.nV * 3);
      S0->n.insert(S0->n.end(), m.n.begin(), m.n.begin() + m.nV * 3);
      S0->uv.insert(S0->uv.end(), m.uv.begin(), m.uv.end());
      for (int i = 0; i < m.nF * 3; i++)
        S0->f.push_back(m.f[i] + o);
      S0->m.insert(S0->m.end(), m.m.begin(), m.m.end());
      S0->nV += m.nV;
      S0->nF += m.nF;
      continue;
    }
    if (k == "mover") {
      Mover m;
      D yaw, v;
      s >> m.p.x >> m.p.y >> m.p.z >> yaw >> v >> m.tau0 >> m.period >> m.Rw >> m.bright;
      if (!s) {
        fprintf(stderr, "bad mover %s\n", line.c_str());
        exit(1);
      }
      if (!mi.count(fn)) {
        Mesh *q = new Mesh(loadMesh(root + "/" + fn));
        build(*q);
        mi[fn] = meshes.size();
        meshes.push_back(q);
      }
      m.mesh = mi[fn];
      yaw *= M_PI / 180;
      m.cy = cos(yaw);
      m.sy = sin(yaw);
      m.v = v * speedScale;
      m.beta = m.v / C;
      if (m.beta >= 1) {
        fprintf(stderr, "superluminal mover\n");
        exit(1);
      }
      m.gam = 1 / sqrt(1 - m.beta * m.beta);
      Mesh &q = *meshes[m.mesh];
      m.slow = q.step * (q.nT - 1) / m.period / C;
      m.front = V(q.hi.x - .35 * (q.hi.x - q.lo.x) * .5, (q.lo.y + q.hi.y) / 2, (q.lo.z + q.hi.z) / 2);
      m.fr = .55 * sqrt(pow(q.hi.y - q.lo.y, 2) + pow(q.hi.z - q.lo.z, 2));
      movers.push_back(m);
      continue;
    }
    fprintf(stderr, "bad scene line %s\n", line.c_str());
    exit(1);
  }
  S0->v.resize(S0->nV * 3 + 4);
  if (S0->nF) {
    build(*S0);
    statMesh = S0;
  }
}
// ---------- frames
struct Ev {
  D w;
  V p;
};
static inline D zf(D z) {
  return grav ? max(1e-3, (z - ZE + Z0) / Z0) : 1.;
} // sqrt(-g_tt) relative to the eye
static inline V toL(const Mover &m, V a) {
  return {a.x * m.cy + a.y * m.sy, -a.x * m.sy + a.y * m.cy, a.z};
}
static inline D sqr(D x) {
  return x * x;
}
static inline V toW(const Mover &m, V a) {
  return {a.x * m.cy - a.y * m.sy, a.x * m.sy + a.y * m.cy, a.z};
}
// Boost of a backward ray direction d into a frame moving with velocity b (units of c). g = nu'/nu.
static inline V boost(V d, V b, D &g) {
  D b2 = dot(b, b);
  if (b2 < 1e-16) {
    g = 1;
    return d;
  }
  D gm = 1 / sqrt(1 - b2);
  D bd = dot(b, d);
  g = gm * (1 + bd);
  V r = d + b * ((gm - 1) * bd / b2 + gm);
  return r * (1 / g);
}
struct Hit {
  D s = 1e30;
  int mv = -2, prim = -1;
  float u = 0, v = 0;
  Ev e;
  V ob;
  D tau = 0;
};
struct Surf {
  const Mat *m;
  Rgb c;
  float rough;
  V n, ng;
  V b1, b2;
  V pos;
  float U, Vv;
  D tau;
  int prim;
  float alpha = 1;
  float emScale = 1;
};
static inline float frac1(D x) {
  x -= floor(x);
  return x >= 1 ? 0 : x;
}
// signed distance (m, >0 inside) to the edge of a wheel spoke; sg = side of the nearest edge. Keys: off
// phase, exp twist (rad/m), power half gap of twin spokes (m)
static D spokeEdge(const Mat &m, D x, D z, D tau, D om, D &sg) {
  D r = sqrt(x * x + z * z);
  sg = 0;
  if (r < m.hub || r > m.rim)
    return 1;
  D a = atan2(z, x) + om * tau + m.clockOff + m.exp_ * (r - m.hub);
  D st = 2 * M_PI / m.nsp;
  D k = a - st * floor(a / st + .5);
  bool big = m.sw > .005;
  D w =
      m.sw *
      (big ? (1.25 - .5 * r / m.rim) * (1 + .7 * exp((m.hub - r) / .012) + .7 * exp((r - m.rim) / .01)) : 1);
  D q = r * sin(k);
  sg = q < 0 ? -1 : 1;
  q = fabs(q);
  if (m.power > 0) {
    q -= m.power;
    if (q < 0) {
      sg = -sg;
      q = -q;
    }
  }
  return w - q;
}
static bool spokeSolid(const Mat &m, D x, D z, D tau, D om) {
  D g;
  return spokeEdge(m, x, z, tau, om, g) > 0;
}
static bool isect(Mesh &M, V o, V d, float t0, float &t1, float time, int &prim, float &u, float &v,
                  const Mover *mv, D taus, D tauSlope, RTCScene alt = nullptr) {
  RTCRayHit r;
  r.ray.org_x = o.x;
  r.ray.org_y = o.y;
  r.ray.org_z = o.z;
  r.ray.dir_x = d.x;
  r.ray.dir_y = d.y;
  r.ray.dir_z = d.z;
  r.ray.tnear = t0;
  r.ray.time = time;
  r.ray.mask = -1;
  r.ray.flags = 0;
  for (int k = 0; k < 32; k++) {
    r.ray.tfar = t1;
    r.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    r.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
    rtcIntersect1(alt ? alt : M.sc, &r);
    if (r.hit.geomID == RTC_INVALID_GEOMETRY_ID)
      return false;
    const Mat &mm = mats[M.m[r.hit.primID]];
    if (mm.tex == T_SPOKES && mv) {
      const int *f = &M.f[r.hit.primID * 3];
      float a = 1 - r.hit.u - r.hit.v;
      D x = a * M.uv[f[0] * 2] + r.hit.u * M.uv[f[1] * 2] + r.hit.v * M.uv[f[2] * 2],
        z = a * M.uv[f[0] * 2 + 1] + r.hit.u * M.uv[f[1] * 2 + 1] + r.hit.v * M.uv[f[2] * 2 + 1];
      if (!spokeSolid(mm, x, z, taus + tauSlope * r.ray.tfar, mv->v / mv->Rw)) {
        r.ray.tnear = r.ray.tfar * (1 + 1e-6f) + 1e-5f;
        continue;
      }
    }
    t1 = r.ray.tfar;
    prim = r.hit.primID;
    u = r.hit.u;
    v = r.hit.v;
    return true;
  }
  return false;
}
static inline bool boxHit(const Mesh &M, V o, V d, D tmax) {
  D a = 0, b = tmax;
  const D *O = &o.x, *Di = &d.x, *L = &M.lo.x, *H = &M.hi.x;
  for (int k = 0; k < 3; k++) {
    D i = 1 / (fabs(Di[k]) < 1e-12 ? 1e-12 : Di[k]);
    D t0 = (L[k] - .01 - O[k]) * i, t1 = (H[k] + .01 - O[k]) * i;
    if (t0 > t1)
      swap(t0, t1);
    a = max(a, t0);
    b = min(b, t1);
    if (a > b)
      return false;
  }
  return true;
}
struct Cull {
  int n = 0;
  float px[128], py[128], pz[128], cy[128], sy[128], b[128], g[128], lx[128], ly[128], lz[128], hx[128],
      hy[128], hz[128];
} CU;
static void initCull() {
  CU.n = movers.size();
  if (CU.n > 128) {
    fprintf(stderr, "too many movers\n");
    exit(1);
  }
  for (int i = 0; i < CU.n; i++) {
    const Mover &m = movers[i];
    const Mesh &M = *meshes[m.mesh];
    CU.px[i] = m.p.x;
    CU.py[i] = m.p.y;
    CU.pz[i] = m.p.z;
    CU.cy[i] = m.cy;
    CU.sy[i] = m.sy;
    CU.b[i] = m.beta;
    CU.g[i] = m.gam;
    CU.lx[i] = M.lo.x - .03;
    CU.ly[i] = M.lo.y - .03;
    CU.lz[i] = M.lo.z - .03;
    CU.hx[i] = M.hi.x + .03;
    CU.hy[i] = M.hi.y + .03;
    CU.hz[i] = M.hi.z + .03;
  }
}
static inline float mxf(float a, float b) {
  return a > b ? a : b;
}
static inline float mnf(float a, float b) {
  return a < b ? a : b;
}
static int cull(Ev e, V d, float tmax, int *out) {
  float ex = e.p.x, ey = e.p.y, ez = e.p.z, ew = e.w, dx = d.x, dy = d.y, dz = d.z;
  int ok[128];
  int n = CU.n;
#pragma GCC ivdep
  for (int i = 0; i < n; i++) {
    float ax = ex - CU.px[i], ay = ey - CU.py[i];
    float qx = ax * CU.cy[i] + ay * CU.sy[i], qy = ay * CU.cy[i] - ax * CU.sy[i], qz = ez - CU.pz[i];
    float kx = dx * CU.cy[i] + dy * CU.sy[i], ky = dy * CU.cy[i] - dx * CU.sy[i];
    float X = CU.g[i] * (qx - CU.b[i] * ew), K = CU.g[i] * (kx + CU.b[i]);
    float ix = 1.f / (K + 1e-9f), iy = 1.f / (ky + 1e-9f),
          iz = 1.f / (dz + 1e-9f); // direction left unnormalised: same path parameter as the street frame
    float a0 = (CU.lx[i] - X) * ix, a1 = (CU.hx[i] - X) * ix, b0 = (CU.ly[i] - qy) * iy,
          b1 = (CU.hy[i] - qy) * iy, c0 = (CU.lz[i] - qz) * iz, c1 = (CU.hz[i] - qz) * iz;
    float t0 = mxf(mxf(mnf(a0, a1), mnf(b0, b1)), mxf(mnf(c0, c1), 0.f)),
          t1 = mnf(mnf(mxf(a0, a1), mxf(b0, b1)), mxf(c0, c1));
    ok[i] = t0 <= t1 & t0 <= tmax;
  }
  int k = 0;
  for (int i = 0; i < n; i++)
    if (ok[i])
      out[k++] = i;
  return k;
}
// straight-line (flat space-time) trace. s is path length in metres of the static street frame.
// Every camera ray shares one past light cone, so for animated bodies each vertex's retarded position is
// solved exactly once per frame (bisection; unique because nothing outruns light) and camera rays hit that
// mesh directly. Open shutter: the cones of K+1 apex times span the exposure and Embree interpolates each
// vertex's seen position between them (error ~ a dt^2/8, microns to tenths of a millimetre), so every ray has
// its own continuous arrival time. Finite lens: a ray arriving at lens point l on the wavefront focused at
// distance f differs from the shared cone by l^2/2*(1/s-1/f), microns.
struct Cone0 {
  vector<float> v;
  RTCScene sc = nullptr;
};
static vector<Cone0> cones;
static bool useCones = true;
static thread_local float apexT =
    0; // camera ray's apex time as a fraction of the exposure spanned by the cones
struct View {
  V n[4];
  bool on = false;
}; // inward normals of the frame's four edges
// Conservative visibility: the body's bounding sphere is a circle on the sky in its rest frame and stays an
// exact circle after the boost.
static bool inView(const View &w, const Mover &m, const Mesh &M, V o) {
  if (!w.on)
    return true;
  V c = (M.lo + M.hi) * .5 - o;
  D R = len(M.hi - M.lo) * .5 + .02, r = len(c);
  if (r < R * 1.15)
    return true;
  c = c * (1 / r);
  D sa = R / r, ca = sqrt(1 - sa * sa);
  V t = norm(fabs(c.z) < .9 ? cross(V(0, 0, 1), c) : cross(V(1, 0, 0), c)), b = cross(c, t);
  int out[4] = {0, 0, 0, 0};
  for (int k = 0; k < 24; k++) {
    D g, a = k * M_PI / 12;
    V d = norm(toW(m, boost(c * ca + (t * cos(a) + b * sin(a)) * sa, V(-m.beta, 0, 0), g)));
    for (int j = 0; j < 4; j++)
      out[j] += dot(d, w.n[j]) < -.05;
  }
  for (int j = 0; j < 4; j++)
    if (out[j] == 24)
      return false;
  return true;
}
static void buildCones(Ev e, D span = 0, int K0 = 0, int nth = 4, View view = View()) {
  for (auto &c : cones)
    if (c.sc)
      rtcReleaseScene(c.sc);
  cones.clear();
  cones.resize(movers.size());
  if (!useCones || grav)
    return;
  atomic<int> nx(0);
  if (span <= 0)
    K0 = 0;
  auto job = [&]() {
    int i;
    while ((i = nx++) < (int)movers.size()) {
      const Mover &m = movers[i];
      Mesh &M = *meshes[m.mesh];
      if (M.nT < 2)
        continue;
      Cone0 &c = cones[i];
      V q = toL(m, e.p - m.p);
      int K = M.nT - 1, Ks = K0;
      {
        V oa(m.gam * (q.x - m.beta * e.w), q.y, q.z), ob(m.gam * (q.x - m.beta * (e.w + span)), q.y, q.z);
        if (!inView(view, m, M, oa) && !inView(view, m, M, ob))
          continue; // not in the picture: stray rays fall back to the marching tracer
        D dn = len(V(max(0., max(M.lo.x - oa.x, oa.x - M.hi.x)), max(0., max(M.lo.y - oa.y, oa.y - M.hi.y)),
                     max(0., max(M.lo.z - oa.z, oa.z - M.hi.z))));
        if (K0)
          Ks = max(1, (int)ceil(K0 * sqrt(min(1., 2.5 / max(dn, .1)))));
      } // distant bodies need fewer sub-frames
      vector<float> rr(M.nV);
      c.v.resize((size_t)M.nV * 3 * (Ks + 1) + 4);
      for (int ks = 0; ks <= Ks; ks++) {
        float *cv = &c.v[(size_t)ks * M.nV * 3];
        D ew = e.w + (Ks ? span * ks / Ks : 0.);
        V o(m.gam * (q.x - m.beta * ew), q.y, q.z);
        D tauA = m.tau0 + m.gam * (ew - m.beta * q.x) / C;
        D far_ =
            len(V(max(fabs(o.x - M.lo.x), fabs(o.x - M.hi.x)), max(fabs(o.y - M.lo.y), fabs(o.y - M.hi.y)),
                  max(fabs(o.z - M.lo.z), fabs(o.z - M.hi.z))));
        D nx_ = max(0., max(max(M.lo.x - o.x, o.x - M.hi.x),
                            max(max(M.lo.y - o.y, o.y - M.hi.y), max(M.lo.z - o.z, o.z - M.hi.z))));
        for (int j = 0; j < M.nV; j++) {
          auto pos = [&](D r) {
            D f = frac1((tauA - r / C) / m.period) * K;
            int a = min((int)f, K - 1);
            f -= a;
            const float *p = &M.v[((size_t)a * M.nV + j) * 3], *z = &M.v[((size_t)(a + 1) * M.nV + j) * 3];
            return V(p[0] + (z[0] - p[0]) * f, p[1] + (z[1] - p[1]) * f, p[2] + (z[2] - p[2]) * f);
          };
          D lo = nx_ - .01, hi = far_ + .01;
          V p;
          int nb = 22;
          if (ks) {
            D dl = .004, r = rr[j];
            bool far0 = len(pos(r) - o) > r;
            for (;; dl *= 3) {
              D x = far0 ? r + dl : r - dl;
              if (x <= lo || x >= hi) {
                if (far0)
                  lo = r;
                else
                  hi = r;
                break;
              }
              if ((len(pos(x) - o) > x) != far0) {
                lo = min(r, x);
                hi = max(r, x);
                break;
              }
              r = x;
            }
            nb = max(1, (int)ceil(log2((hi - lo) / 2e-6)));
          } // later sub-frames start from the previous root
          for (int k = 0; k < nb; k++) {
            D r = (lo + hi) / 2;
            p = pos(r);
            if (len(p - o) > r)
              lo = r;
            else
              hi = r;
          }
          rr[j] = (lo + hi) / 2;
          p = pos(rr[j]);
          cv[j * 3] = p.x;
          cv[j * 3 + 1] = p.y;
          cv[j * 3 + 2] = p.z;
        }
      }
      c.sc = rtcNewScene(dev);
      rtcSetSceneFlags(c.sc, RTC_SCENE_FLAG_ROBUST);
      RTCGeometry g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
      rtcSetGeometryTimeStepCount(g, Ks + 1);
      for (int ks = 0; ks <= Ks; ks++)
        rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, ks, RTC_FORMAT_FLOAT3, c.v.data(),
                                   (size_t)ks * M.nV * 12, 12, M.nV);
      rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, M.f.data(), 0, 12, M.nF);
      rtcCommitGeometry(g);
      rtcAttachGeometry(c.sc, g);
      rtcReleaseGeometry(g);
      rtcCommitScene(c.sc);
    }
  };
  vector<thread> t;
  for (int i = 0; i < nth; i++)
    t.emplace_back(job);
  for (auto &x : t)
    x.join();
}
static bool traceFlat(Ev e, V d, Hit &h, bool cone = false, D smax = 1e4) {
  h.s = smax;
  h.mv = -2;
  if (statMesh) {
    float t1 = smax;
    int pr;
    float u, v;
    if (isect(*statMesh, e.p, d, 0, t1, 0, pr, u, v, nullptr, 0, 0)) {
      h.s = t1;
      h.mv = -1;
      h.prim = pr;
      h.u = u;
      h.v = v;
    }
  }
  int cl[128];
  int nc = cull(e, d, h.s * 1.0001f, cl);
  for (int j = 0; j < nc; j++) {
    int i = cl[j];
    const Mover &m = movers[i];
    const Mesh &M = *meshes[m.mesh];
    V q = toL(m, e.p - m.p), k = toL(m, d);
    D X = m.gam * (q.x - m.beta * e.w), W = m.gam * (e.w - m.beta * q.x);
    D f = m.gam * (1 + m.beta * k.x);
    V o(X, q.y, q.z), dd(m.gam * (k.x + m.beta) / f, k.y / f, k.z / f);
    D lim = h.s * f;
    if (!boxHit(M, o, dd, min(lim, 1e5)))
      continue;
    D tauA = m.tau0 + W / C;
    float t1 = lim;
    int pr;
    float u, v;
    bool ok = false;
    if (M.nT > 1 && cone && cones.size() && cones[i].sc)
      ok = isect(*meshes[m.mesh], o, dd, 0, t1, apexT, pr, u, v, &m, tauA, -1 / C, cones[i].sc);
    else if (M.nT > 1) { // other rays: march through the body, always using the pose at the ray's own
                         // (retarded) time, then refine
      D a = 0, b = lim;
      {
        const D *O = &o.x, *Di = &dd.x, *L = &M.lo.x, *H = &M.hi.x;
        for (int k = 0; k < 3; k++) {
          D q = 1 / (fabs(Di[k]) < 1e-12 ? 1e-12 : Di[k]);
          D x0 = (L[k] - .01 - O[k]) * q, x1 = (H[k] + .01 - O[k]) * q;
          if (x0 > x1)
            swap(x0, x1);
          a = max(a, x0);
          b = min(b, x1);
        }
      }
      auto at = [&](D t) { return frac1((tauA - t / C) / m.period); };
      bool inside = a <= 0;
      D st = inside ? .03 : .045, segA = 0, segB = 0;
      if (m.slow <
          .1) { // gently moving body (foliage in a breeze): over a segment of length st the pose changes by
                // less than 2 cm, so one pose per segment suffices, then one refinement at the hit's own time
        D mx = clampd(.04 / (m.slow + 1e-9), .06, 1e5);
        st = inside ? min(.2, mx) : mx;
        D x = a;
        for (bool first = inside; x < b && !ok; first = false, x += st, st = min(st * 3, mx)) {
          float te = min(b, x + st) + 1e-4;
          ok = isect(*meshes[m.mesh], o, dd, x, te, at(first ? x : (x + te) / 2), pr, u, v, &m, tauA, -1 / C);
          if (ok)
            t1 = te;
        }
        if (ok && !(inside && t1 < .2)) {
          float t2 = min((float)lim, t1 + .04f);
          int p2;
          float u2, v2;
          if (isect(*meshes[m.mesh], o, dd, max(a, (D)t1 - .04), t2, at(t1), p2, u2, v2, &m, tauA, -1 / C)) {
            t1 = t2;
            pr = p2;
            u = u2;
            v = v2;
          }
        }
      } else {
        for (D x = a; x < b && !ok; x += st, st = inside ? min(st * 1.5, .06) : .045) {
          float te = min(b, x + st) + 1e-4;
          if (isect(*meshes[m.mesh], o, dd, x, te, at(x), pr, u, v, &m, tauA, -1 / C)) {
            ok = true;
            t1 = te;
            segA = x;
            segB = te;
          }
        }
        if (ok && !inside) {
          D lo = segA, hi = segB;
          for (int k = 0; k < 6; k++) {
            D md = (lo + hi) / 2;
            float t2 = min((float)lim, (float)hi + .05f);
            int p2;
            float u2, v2;
            if (isect(*meshes[m.mesh], o, dd, max(0., lo - .05), t2, at(md), p2, u2, v2, &m, tauA, -1 / C)) {
              t1 = t2;
              pr = p2;
              u = u2;
              v = v2;
              if (fabs(t2 - md) < 1e-3)
                break;
              if (t2 >= md)
                lo = md;
              else
                hi = md;
            } else
              hi = md;
          }
        }
      }
    } else
      ok = isect(*meshes[m.mesh], o, dd, 0, t1, 0, pr, u, v, &m, tauA, -1 / C);
    if (ok && t1 / f < h.s) {
      h.s = t1 / f;
      h.mv = i;
      h.prim = pr;
      h.u = u;
      h.v = v;
      h.tau = tauA - t1 / C;
      h.ob = o + dd * t1;
    }
  }
  if (h.mv == -2)
    return false;
  h.e.w = e.w - h.s;
  h.e.p = e.p + d * h.s;
  return true;
}
// Place of a hit on a body, in the body's coordinates, from the triangle it lies on.
static V onBody(const Hit &h) {
  const Mover &m = movers[h.mv];
  const Mesh &M = *meshes[m.mesh];
  const int *f = &M.f[h.prim * 3];
  const D w[3] = {1. - h.u - h.v, h.u, h.v};
  D fr = 0;
  size_t t0 = 0, t1 = 0;
  if (M.nT > 1) {
    fr = frac1(h.tau / m.period) * (M.nT - 1);
    t0 = min((int)fr, M.nT - 2);
    t1 = t0 + 1;
    fr -= t0;
  }
  V p;
  for (int k = 0; k < 3; k++) {
    const float *a = &M.v[(t0 * M.nV + f[k]) * 3], *b = &M.v[(t1 * M.nV + f[k]) * 3];
    p = p + (V(a[0], a[1], a[2]) * (1 - fr) + V(b[0], b[1], b[2]) * fr) * w[k];
  }
  return p;
}
// A light path in uniform gravity near a moving body. In the body's own coordinates the path is far from
// straight even where it is nearly straight in the street's: the body is shortened by its local speed, which
// is .9c at the pavement and .35c two metres up. So the piece near the body is cut again, into steps that
// stray less than MTOL from the true path in the body's coordinates, all beginning and ending exactly on it.
template <class F> static bool hitBody(const Mover &m, F at, float &best, Hit &h, bool begins) {
  Mesh &M = *meshes[m.mesh];
  const D bc = m.beta * zf(0),
          rate = zf(0) / m.gam / C; // bc: coordinate velocity chosen so pavement-level local speed is m.v
  auto rest = [&](D t, D &w, D &g) {
    V p;
    at(t, p, w);
    V q = toL(m, p - m.p);
    q.x -= bc * w;
    g = sqrt(1 - sqr(min(.999, bc / zf(p.z))));
    return q;
  };
  D wa, wb, wm, ga, gb, gm;
  V a = rest(0, wa, ga), b = rest(1, wb, gb), k = rest(.5, wm, gm), d = b - a, e = k - (a + b) * .5;
  D lo = 0, hi = best; // first a safe test: a straight line, against the body's box made larger by what the
                       // path strays from it
  for (int c = 0; c < 3; c++) {
    D o = c == 0   ? a.x
          : c == 1 ? a.y
                   : a.z,
      v = c == 0   ? d.x
          : c == 1 ? d.y
                   : d.z,
      x = 1.3 * fabs(c == 0   ? e.x
                     : c == 1 ? e.y
                              : e.z) +
          .012,
      L = c == 0   ? M.lo.x
          : c == 1 ? M.lo.y
                   : M.lo.z,
      H = c == 0   ? M.hi.x
          : c == 1 ? M.hi.y
                   : M.hi.z;
    if (c == 0) {
      L *= L < 0 ? max(ga, gb) : min(ga, gb);
      H *= H > 0 ? max(ga, gb) : min(ga, gb);
    }
    if (fabs(v) < 1e-12)
      v = 1e-12;
    D x0 = (L - x - o) / v, x1 = (H + x - o) / v;
    if (x0 > x1)
      swap(x0, x1);
    lo = max(lo, x0 - .003);
    hi = min(hi, x1 + .003);
  }
  if (!(lo < hi))
    return false;
  a = rest(lo, wa, ga);
  b = rest(hi, wb, gb);
  k = rest((lo + hi) / 2, wm, gm);
  a.x /= ga;
  b.x /= gb;
  k.x /= gm;
  int n = (int)ceil(clampd(sqrt(1.3 * len(k - (a + b) * .5) / MTOL), 1, 64));
  if (M.nT > 1)
    n = max(n, min(400, (int)ceil((wa - wb) * rate * m.slow / .003)));
  for (int i = 0; i < n; i++, a = b, wa = wb) {
    b = rest(lo + (hi - lo) * (i + 1) / n, wb, gb);
    b.x /= gb;
    V dd = b - a;
    if (!boxHit(M, a, dd, 1))
      continue;
    D ta = m.tau0 + wa * rate, ts = (wb - wa) * rate;
    float t1 = 1;
    int pr;
    float u, v;
    if (M.nT < 2) {
      if (!isect(M, a, dd, 0, t1, 0, pr, u, v, &m, ta, ts))
        continue;
    } else { // The body moves its limbs while light covers this step. With one pose held for the step, a limb
             // could slip through between two steps: beyond the end of one, already behind the start of the
             // next.
      // So the step reaches back by as far as a limb can move meanwhile, and every hit is looked up again in
      // the pose of its own moment until the two agree; a hit that is not confirmed is passed over.
      const D ld = len(dd), x = (m.slow * C * fabs(ts) * 1.05 + 5e-4) / max(ld, 1e-9),
              back = begins && i == 0 && lo <= 0 ? 0 : x;
      const float ph0 = frac1(ta / m.period);
      bool ok = false;
      D from = -back;
      for (int g = 0; g < 6 && !ok && from < 1; g++) {
        float f1 = float(1 - from);
        if (!isect(M, a + dd * from, dd, 0, f1, ph0, pr, u, v, &m, ta + ts * from, ts))
          break;
        D s = from + f1, first = s;
        const int fp = pr;
        const float fu = u, fv = v;
        bool lost = false;
        D prev = 0;
        for (int k = 0; k < 16; k++) {
          D o = max(-back, s - x);
          float q = float(s + x - o);
          int p2;
          float u2, v2;
          if (!isect(M, a + dd * o, dd, 0, q, frac1((ta + ts * s) / m.period), p2, u2, v2, &m, ta + ts * o,
                     ts)) {
            ok = false;
            break;
          }
          D n2 = o + q, st = n2 - s;
          if (k && fabs(st) > fabs(prev)) {
            lost = true;
            break;
          }
          prev = st;
          s = n2;
          pr = p2;
          u = u2;
          v = v2;
          ok = true;
          if (fabs(st) * ld < 5e-5)
            break;
        }
        if ((lost || !ok) && (first < 0 || lost)) {
          s = first;
          pr = fp;
          u = fu;
          v = fv;
          ok = true;
        } // seen at a grazing angle the place runs along the path faster than light: the steps are short
          // enough to keep the first answer
        if (ok && (s > 1 + 1e-6 || lo + (hi - lo) * (i + s) / n < 0 && begins))
          ok = false; // belongs to the next step, or lies before the path begins
        if (ok)
          t1 = float(s);
        else
          from = first + 1e-4 / max(ld, 1e-9);
      }
      if (!ok)
        continue;
    }
    D t = max(0., lo + (hi - lo) * (i + t1) / n);
    if (t >= best)
      return false;
    best = t;
    h.prim = pr;
    h.u = u;
    h.v = v;
    return true;
  }
  return false;
}
// Rindler (uniform-gravity) trace: spatial light paths are circles centred on the horizon plane Z=0.
static bool traceGrav(Ev e, V d, Hit &h, V &dend, bool fine) {
  h.mv = -2;
  D Z = e.p.z - ZE + Z0;
  D ch = sqrt(d.x * d.x + d.y * d.y);
  if (ch < 1e-7) {
    d.x += 1e-7;
    ch = sqrt(d.x * d.x + d.y * d.y);
    d = norm(d);
    ch = sqrt(d.x * d.x + d.y * d.y);
  }
  V hd(d.x / ch, d.y / ch, 0);
  D R = Z / ch;
  D psi = atan2(ch, -d.z); // psi: angle from +h axis measured so Z=R sin psi, horiz=-R cos psi
  // param: horiz = -R cos(psi), Z = R sin(psi); direction (sin psi, cos psi)
  psi = atan2(ch, d.z);
  D h0 = -R * cos(psi);
  V base = e.p - hd * h0;
  D psiEnd = M_PI;
  bool esc = false;
  D Hh = HZ;
  if (R > Hh) {
    psiEnd = asin(Hh / R);
    if (psi < psiEnd)
      esc = true;
    else
      psiEnd = M_PI;
  }
  D wa = e.w;
  V pa = e.p;
  D la = log(tan(psi / 2));
  const D psiLow = R > .02 ? M_PI - asin(.02 / R) : 0; // psiLow: below everything, just above the horizon
  for (int it = 0; it < 400000 && psi < psiEnd; it++) {
    if (psi >= psiLow)
      return false;
    D dp = clampd(
        sqrt(8 * min(GTOL * (1 + 4 * len(pa - e.p)), (fine ? GTOL : GTOL2) * (1 + .25 * len(pa - e.p))) / R),
        1e-5, GCAP);
    D pn = min(min(psi + dp, psiEnd), psiLow);
    D sn = sin(pn), Zn = R * sn;
    V pb = base + hd * (-R * cos(pn));
    pb.z = Zn - Z0 + ZE;
    D lb = log(tan(pn / 2));
    D wb = wa - Z0 * (lb - la);
    V dd = pb - pa;
    D best = 1;
    int hm = -2;
    auto at = [&](D t, V &p, D &w) {
      D ph = psi + (pn - psi) * t;
      p = base + hd * (-R * cos(ph));
      p.z = R * sin(ph) - Z0 + ZE;
      w = wa - Z0 * (log(tan(ph / 2)) - la);
    };
    V hp;
    if (statMesh) {
      float t1 = 1;
      int pr;
      float u, v;
      bool ok = isect(*statMesh, pa, dd, 0, t1, 0, pr, u, v, nullptr, 0, 0);
      hp = pa + dd * t1;
      if (ok) {
        const int *f = &statMesh->f[pr * 3];
        V q[3];
        for (int k = 0; k < 3; k++) {
          const float *x = &statMesh->v[f[k] * 3];
          q[k] = V(x[0], x[1], x[2]);
        }
        V n = norm(cross(q[1] - q[0], q[2] - q[0])); // a surface met at a smaller angle than the path turns
                                                     // within the step: look again in finer steps
        if (fabs(dot(n, dd)) < 2 * (pn - psi) * len(dd)) {
          ok = false;
          const int m = 8;
          V a = pa, b;
          D w;
          for (int i = 0; i < m && !ok; i++, a = b) {
            at((i + 1.) / m, b, w);
            t1 = 1;
            ok = isect(*statMesh, a, b - a, 0, t1, 0, pr, u, v, nullptr, 0, 0);
            if (ok) {
              hp = a + (b - a) * t1;
              t1 = (i + t1) / m;
            }
          }
        }
      }
      if (ok) {
        best = t1;
        hm = -1;
        h.prim = pr;
        h.u = u;
        h.v = v;
      }
    }
    float bt = best;
    for (size_t i = 0; i < movers.size(); i++)
      if (hitBody(movers[i], at, bt, h, it == 0))
        hm = i;
    best = bt;
    if (hm != -2) {
      V p;
      at(best, p, h.e.w);
      h.mv = hm;
      h.e.p = hp;
      if (hm >= 0) {
        const Mover &m = movers[hm];
        h.tau = m.tau0 + h.e.w * zf(0) / m.gam / C;
        h.ob = onBody(h);
        p = h.ob;
        p.x = p.x * sqrt(1 - sqr(min(.999, m.beta * zf(0) / zf(m.p.z + p.z)))) + m.beta * zf(0) * h.e.w;
        h.e.p = m.p + toW(m, p);
      } // exactly on the surface, so that the light leaving it starts there
      h.s = len(h.e.p - e.p);
      D ph = psi + (pn - psi) * best;
      dend = norm(hd * sin(ph) + V(0, 0, cos(ph)));
      return true;
    }
    psi = pn;
    pa = pb;
    wa = wb;
    la = lb;
  }
  if (esc) {
    dend = norm(hd * sin(psiEnd) + V(0, 0, cos(psiEnd)));
    h.e.w = wa;
    h.e.p = pa;
  } else
    dend = V(0, 0, -1);
  return false;
}
static inline bool trace(Ev e, V d, Hit &h, V &dend, bool cone = false, bool fine = true) {
  if (grav)
    return traceGrav(e, d, h, dend, fine);
  dend = d;
  return traceFlat(e, d, h, cone);
}
