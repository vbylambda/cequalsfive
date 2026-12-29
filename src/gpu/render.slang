// GPU version of the flat space-time renderer: the same estimator as radiance() in render.cpp, in 32-bit
// arithmetic, with Vulkan ray queries. Moving bodies: each ray is boosted into the body's rest frame.
// Animated bodies are stored as boxes round clusters of triangles, one tree per interval between two poses;
// the triangles themselves are met where they were when the light left them (moving-triangle solve), for
// every kind of ray.
#include "shared.h"
[[vk::push_constant]] GPush pc;
#define G pc.sc
// Compiled twice: for flat space-time, and with GRAV for uniform gravity (light runs in arcs, see traceGrav()
// in scene.h).
#ifdef GRAV
static const bool GR = true;
static float gSlope; // clock rate of the body being tested per unit of the ray parameter
#define TAUAT(a, t) ((a) + (t) * gSlope)
#else
static const bool GR = false;
#define TAUAT(a, t) (a - t / G.C)
#endif
static const float PI = 3.14159265359f, SUNR = .004652f, SUNOMC = 1.0820533e-5f,
                   SUNOM = 6.7987415e-5f; // SUNOMC = 1-cos(SUNR)
static const int N = 8, GLN = 160, SKL = 448, SKM = 96, SKC = 44, SKH = 4, TAUN = 8192;
static const float LMIN = .38f, LMAX = .73f, LK = 1.191043e8f, TAIR = 291.f;
enum : int { DIFF = 0, COAT, METAL, GLASS, EMIT };
enum : int {
  T_NONE = 0,
  T_BRICK,
  T_PAVE,
  T_ASPH,
  T_NOISE,
  T_STUCCO,
  T_TILE,
  T_CLOCK,
  T_IMG,
  T_SPOKES,
  T_CLOTH,
  T_LEAF,
  T_WOOD,
  T_CHECK,
  T_KERB,
  T_STREAK
};
float3 f3(float a[3]) {
  return float3(a[0], a[1], a[2]);
}
float3 ld3(float *p, uint i) {
  return *(float3 *)(p + i * 3);
}
float smooth(float a, float b, float x) {
  x = saturate((x - a) / (b - a));
  return x * x * (3 - 2 * x);
}
float4 smooth(float a, float b, float4 x) {
  x = saturate((x - a) / (b - a));
  return x * x * (3 - 2 * x);
}
float frac1(float x) {
  x -= floor(x);
  return x >= 1 ? 0 : x;
}
bool finite(float x) {
  return abs(x) < 1e30f;
}
// eight wavelengths at a time
struct S {
  float4 a, b;
};
S mk(float x) {
  S s;
  s.a = x;
  s.b = x;
  return s;
}
S mk(float4 a, float4 b) {
  S s;
  s.a = a;
  s.b = b;
  return s;
}
S operator*(S x, S y) {
  return mk(x.a * y.a, x.b * y.b);
}
S operator*(S x, float y) {
  return mk(x.a * y, x.b * y);
}
S operator/(S x, S y) {
  return mk(x.a / y.a, x.b / y.b);
}
S operator+(S x, S y) {
  return mk(x.a + y.a, x.b + y.b);
}
S operator+(S x, float y) {
  return mk(x.a + y, x.b + y);
}
S operator-(S x, S y) {
  return mk(x.a - y.a, x.b - y.b);
}
S rsub(float y, S x) {
  return mk(y - x.a, y - x.b);
}
float sum(S x) {
  return dot(x.a + x.b, float4(1));
}
float maxc(S x) {
  float4 m = max(x.a, x.b);
  return max(max(m.x, m.y), max(m.z, m.w));
}
float4 bb(float4 l, float T) {
  float4 x = 14387.77f / (l * T);
  return select(x > 80, float4(0), 1 / (exp(min(x, 81)) - 1));
}
float bb(float l, float T) {
  return bb(float4(l), T).x;
}
S bb(S l, float T) {
  return mk(bb(l.a, T), bb(l.b, T));
}
// ---------- random numbers: the same Owen-scrambled Sobol points as the CPU, so both versions draw the same
// samples
uint rev32(uint x) {
  return reversebits(x);
}
uint owenR(uint x, uint s) {
  x ^= x * 0x3d20adeau;
  x += s;
  x *= (s >> 16) | 1;
  x ^= x * 0x05526c56u;
  x ^= x * 0x53a22864u;
  return x;
}
uint mix32(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
float u01(uint r) {
  return min(r * (1.f / 4294967296.f), .99999994f);
}
struct Rng {
  uint ix, sd, c1, ps;
  int dim, pair;
  __init(uint seed, uint k) {
    ix = rev32(k);
    sd = mix32(seed ^ 0x5bd1e995u);
    dim = 0;
    pair = -1;
    c1 = 0;
    ps = mix32(sd + k * 0x9E3779B9u);
  }
  [mutating] void at(int k) {
    if (dim < 112 || k >= 112)
      dim = max(k, 0);
  }[mutating] float pr() {
    ps = ps * 747796405u + 2891336453u;
    uint w = ((ps >> ((ps >> 28) + 4)) ^ ps) * 277803737u;
    return u01((w >> 22) ^ w);
  }
  [mutating] float u() {
    if (dim >= 112)
      return pr();
    int p = dim >> 1;
    bool odd = (dim & 1) != 0;
    dim++;
    if (p == pair && odd)
      return u01(c1);
    pair = p;
    uint h = mix32(sd + 0x9E3779B9u * (p + 1));
    uint i = rev32(owenR(ix, h));
    uint b = i;
    b ^= (b & 0xaaaaaaaau) >> 1;
    b ^= (b & 0xccccccccu) >> 2;
    b ^= (b & 0xf0f0f0f0u) >> 4;
    b ^= (b & 0xff00ff00u) >> 8;
    b ^= b >> 16;
    c1 = rev32(owenR(b, mix32(h ^ 0xb5297a4du)));
    uint r = rev32(owenR(i, mix32(h ^ 0x68e31da4u)));
    return u01(odd ? c1 : r);
  }
};
struct Rng64 {
  uint64_t s;
  __init(uint64_t a) {
    s = a * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (int i = 0; i < 3; i++)
      pr();
  }
  [mutating] float pr() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    uint64_t r = s * 2685821657736338717ull;
    return min(uint(r >> 40) * (1.f / 16777216.f), .99999994f);
  }
};
// ---------- noise
uint hashi(int x, int y, int z) {
  uint h = uint(x) * 374761393u + uint(y) * 668265263u + uint(z) * 2147483645u + uint(z) * 1274126177u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h ^= h >> 16;
  h *= 2246822519u;
  return h ^ (h >> 13);
}
float h01(int x, int y, int z = 0) {
  return hashi(x, y, z) * (1.f / 4294967296.f);
}
float vnoise(float3 p) {
  float3 q = floor(p);
  int3 i = int3(q);
  float3 f = p - q;
  f = f * f * (3 - 2 * f);
  float4 lo = float4(h01(i.x, i.y, i.z), h01(i.x + 1, i.y, i.z), h01(i.x, i.y + 1, i.z),
                     h01(i.x + 1, i.y + 1, i.z)),
         hi = float4(h01(i.x, i.y, i.z + 1), h01(i.x + 1, i.y, i.z + 1), h01(i.x, i.y + 1, i.z + 1),
                     h01(i.x + 1, i.y + 1, i.z + 1));
  float4 a = lerp(lo, hi, f.z);
  float2 b = lerp(a.xy, a.zw, f.y);
  return lerp(b.x, b.y, f.x);
}
float fade(float w) {
  return 1 - smooth(.3f, .9f, w);
}
float fbmf(float3 p, int o, float w) {
  float a = .5f, s = 0, t = 0;
  [loop] for (int i = 0; i < o; i++) {
    float k = fade(w);
    t += a;
    s += a * .5f * (1 - k);
    if (k > 0)
      s += a * k * vnoise(p);
    a *= .5f;
    w *= 2.03f;
    p = p * 2.03f + float3(17.1f, 3.7f, 9.2f);
  }
  return s / t;
}
float fbmf(float x, float y, float z, int o, float w) {
  return fbmf(float3(x, y, z), o, w);
}
float cells(float x, float y, int seed, out int id) {
  int X = int(floor(x)), Y = int(floor(y));
  float b = 9;
  id = 0;
  [loop] for (int k = 0; k < 9; k++) {
    int i = k % 3 - 1, j = k / 3 - 1;
    uint q = hashi(X + i, Y + j, seed);
    float dx = X + i + .1f + .8f * (q & 0xffff) / 65536.f - x,
          dy = Y + j + .1f + .8f * (q >> 16) / 65536.f - y, d = dx * dx + dy * dy;
    if (d < b) {
      b = d;
      id = int(q);
    }
  }
  return sqrt(b);
}
struct Tile2 {
  int q, r;
  float fx, fy, ed;
};
Tile2 bond(float U, float W, float bw, float bh) {
  Tile2 t;
  t.r = int(floor(W / bh));
  float u = U / bw + (t.r & 1) * .5f;
  t.q = int(floor(u));
  t.fx = (u - t.q) * bw;
  t.fy = W - t.r * bh;
  t.ed = min(min(t.fx, bw - t.fx), min(t.fy, bh - t.fy));
  return t;
}
static const float BW = .225f, BH = .075f, PW = .6f, PH = .45f;
float crack(float U, float W) {
  return abs(fbmf(U * .8f, W * .8f, 7, 4, 0) - .5f);
}
float patch(float U, float W, out int id) {
  float b = -1e9f;
  int q = int(floor(U / 6.5f));
  id = 0;
  [loop] for (int i = q - 1; i <= q + 1; i++) {
    if (h01(i, 5, 71) > .55f)
      continue;
    float L = .4f + 1.2f * h01(i, 5, 72), H = .25f + .5f * h01(i, 5, 73),
          x = (i + .2f + .6f * h01(i, 5, 74)) * 6.5f, y = -8.2f + 6 * h01(i, 5, 75);
    float d = min(L - abs(U - x), H - abs(W - y)) + .05f * (vnoise(float3(U * 4, W * 4, 61)) - .5f);
    if (d > b) {
      b = d;
      id = i;
    }
  }
  return b;
}
// ---------- frames
float3 toL(GMover *m, float3 a) {
  return float3(a.x * m.cy + a.y * m.sy, -a.x * m.sy + a.y * m.cy, a.z);
}
float3 toW(GMover *m, float3 a) {
  return float3(a.x * m.cy - a.y * m.sy, a.x * m.sy + a.y * m.cy, a.z);
}
float3 boost(float3 d, float3 b, out float g) {
  float b2 = dot(b, b);
  if (b2 < 1e-14f) {
    g = 1;
    return d;
  }
  float r1 = sqrt(1 - b2), gm = 1 / r1, bd = dot(b, d);
  g = gm * (1 + bd);
  return (d + b * (gm * gm / (gm + 1) * bd + gm)) * (1 / g);
} // (gm-1)/b2 = gm^2/(gm+1)
struct Hit {
  float s;
  int mv, prim;
  float2 uv;
  float3 p;
  float w;
  float3 ob;
  float tau;
};
// ---------- wheels
float spokeEdge(GMat *m, float x, float z, float tau, float om, out float sg) {
  float r = sqrt(x * x + z * z);
  sg = 0;
  if (r < m.hub || r > m.rim)
    return 1;
  float a = atan2(z, x) + om * tau + m.clockOff + m.exp_ * (r - m.hub);
  float st = 2 * PI / m.nsp;
  float k = a - st * floor(a / st + .5f);
  float w = m.sw;
  if (m.sw > .005f)
    w *= (1.25f - .5f * r / m.rim) * (1 + .7f * exp((m.hub - r) / .012f) + .7f * exp((r - m.rim) / .01f));
  float q = r * sin(k);
  sg = q < 0 ? -1 : 1;
  q = abs(q);
  if (m.power > 0) {
    q -= m.power;
    if (q < 0) {
      sg = -sg;
      q = -q;
    }
  }
  return w - q;
}
float2 uvAt(GMesh *M, uint *f, float2 b) {
  float2 *u = (float2 *)M.uv;
  return u[f[0]] * (1 - b.x - b.y) + u[f[1]] * b.x + u[f[2]] * b.y;
}
bool holed(GMesh *M, GMat *m, int prim, float2 b, float tau, float om) {
  if (m.tex != T_SPOKES)
    return false;
  float2 x = uvAt(M, M.idx + prim * 3, b);
  float g;
  return spokeEdge(m, x.x, x.y, tau, om, g) <= 0;
}
float fres(float c, float n) {
  c = min(1.f, c);
  float g = sqrt(n * n - 1 + c * c);
  float a = (g - c) / (g + c), b = (c * (g + c) - 1) / (c * (g - c) + 1);
  return .5f * a * a * (1 + b * b);
}
// place of a wavelength in the material tables of spectra.h; the tables lie one after another behind G.cls:
// three per class, then leaf, glass and skin
static const int MGN = 96, NCLS = 12;
static const float MG0 = .2f, MG1 = 16.f;
float mgAt(int t, float l) {
  float x = clamp(log(l / MG0) * ((MGN - 1) / log(MG1 / MG0)), 0, MGN - 1.001f);
  int i = int(x);
  float *q = G.cls + t * MGN;
  return lerp(q[i], q[i + 1], x - i);
}
float4 mgAt(int t, float4 l) {
  return float4(mgAt(t, l.x), mgAt(t, l.y), mgAt(t, l.z), mgAt(t, l.w));
}
float4 glassT(GMat *m, float4 l) {
  return min(float4(1), m.trans * mgAt(3 * NCLS + 1, l));
}
S glassT(GMat *m, S l) {
  return mk(glassT(m, l.a), glassT(m, l.b));
}
// What a shadow ray meets: glass dims it, anything else ends it.
struct Shade {
  S lam, tr;
  bool blocked;
  int n;
  [mutating] void glass(GMat *m, float c) {
    float F = fres(c, m.ior);
    F = 2 * F / (1 + F);
    tr = tr * (glassT(m, lam) * (1 - F));
    if (++n > 8)
      blocked = true;
  }
};
float3 nrmAt(GMesh *M, uint *f, float2 b, int seg, float fr) {
  float a = 1 - b.x - b.y;
  float *q = M.n + uint(seg) * uint(M.nV) * 3;
  float3 n = ld3(q, f[0]) * a + ld3(q, f[1]) * b.x + ld3(q, f[2]) * b.y;
  if (M.nT > 1) {
    q = q + uint(M.nV) * 3;
    float3 k = ld3(q, f[0]) * a + ld3(q, f[1]) * b.x + ld3(q, f[2]) * b.y;
    n = lerp(n, k, fr);
  }
  return n;
}
RayDesc ray(float3 o, float3 d, float a, float b) {
  RayDesc r;
  r.Origin = o;
  r.Direction = d;
  r.TMin = a;
  r.TMax = b;
  return r;
}
// rigid mesh. SH: shadow ray (stop at the first solid thing, collect glass)
bool hitRigid<let SH : bool>(GMesh *M, float3 o, float3 d, float t0, inout float t1, out int prim,
                             out float2 uv, float tauA, float om, inout Shade sh) {
  prim = -1;
  uv = 0;
  if (!(t1 > t0))
    return false;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  q.TraceRayInline(RaytracingAccelerationStructure(M.tlas[0]),
                   SH ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 0xff, ray(o, d, t0, t1));
  while (q.Proceed()) {
    int p = M.nO + int(q.CandidatePrimitiveIndex());
    GMat *m = &G.mats[M.mat[p]];
    float2 b = q.CandidateTriangleBarycentrics();
    if (SH && m.type == GLASS) {
      float3 n = nrmAt(M, M.idx + p * 3, b, 0, 0);
      sh.glass(m, abs(dot(normalize(d), normalize(n))));
      if (sh.blocked) {
        q.Abort();
        return true;
      }
      continue;
    }
    if (!holed(M, m, p, b, TAUAT(tauA, q.CandidateTriangleRayT()), om))
      q.CommitNonOpaqueTriangleHit();
  }
  if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    return false;
  prim = int(q.CommittedPrimitiveIndex()) + (q.CommittedGeometryIndex() != 0 || M.nO == 0 ? M.nO : 0);
  uv = q.CommittedTriangleBarycentrics();
  t1 = q.CommittedRayT();
  return true;
}
// moving triangle: vertices A+D*fr with fr falling by kf per metre of ray. Newton steps in the triangle's own
// motion; exact at once for a pure translation.
bool movingTri(float3 A[3], float3 D[3], float3 o, float3 d, float ta, float tb, float fa, float kf,
               out float t, out float2 uv) {
  t = .5f * (ta + tb);
  uv = float2(1 / 3.f);
  [loop] for (int k = 0; k < 3; k++) {
    float fr = fa - (t - ta) * kf;
    float3 p0 = A[0] + D[0] * fr, e1 = A[1] + D[1] * fr - p0, e2 = A[2] + D[2] * fr - p0;
    float3 dr = d + (D[0] * (1 - uv.x - uv.y) + D[1] * uv.x + D[2] * uv.y) * kf;
    float3 P = cross(dr, e2);
    float det = dot(e1, P);
    if (abs(det) < 1e-20f)
      return false;
    det = 1 / det;
    float3 T = o + d * t - p0;
    float2 b;
    b.x = dot(T, P) * det;
    float3 Q = cross(T, e1);
    b.y = dot(dr, Q) * det;
    float dt = dot(e2, Q) * det;
    if (k == 0 && (b.x < -.5f || b.y < -.5f || b.x + b.y > 1.5f))
      return false;
    t += dt;
    uv = k < 2 ? saturate(b) : b;
    if (k > 0 && abs(dt) < 2e-6f) {
      uv = b;
      break;
    }
  }
  return uv.x >= -1e-5f && uv.y >= -1e-5f && uv.x + uv.y <= 1.00001f && t >= ta - 2e-6f && t <= tb + 2e-6f;
}
// gently moving body: one tree of boxes covers the whole cycle; the pose is looked up at the light's own time
// and the step repeated
bool movingTriSlow(GMesh *M, uint *f, float3 o, float3 d, float a, float b, float tauA, float per, float g,
                   out float t, out float2 uv, out int sg, out float fr) {
  t = g;
  uv = float2(1 / 3.f);
  int K = M.nT - 1;
  uint st = uint(M.nV) * 3;
  sg = 0;
  fr = 0;
  float kf = K / (per * G.C);
  [loop] for (int k = 0; k < 4; k++) {
    fr = frac1((tauA - t / G.C) / per) * K;
    sg = min(int(fr), K - 1);
    fr -= sg;
    float *A = M.v + uint(sg) * st, *B = A + st;
    float3 p0 = ld3(A, f[0]), p1 = ld3(A, f[1]), p2 = ld3(A, f[2]), d0 = ld3(B, f[0]) - p0,
           d1 = ld3(B, f[1]) - p1, d2 = ld3(B, f[2]) - p2;
    p0 += d0 * fr;
    float3 e1 = p1 + d1 * fr - p0, e2 = p2 + d2 * fr - p0,
           dr = d + (d0 * (1 - uv.x - uv.y) + d1 * uv.x + d2 * uv.y) * kf;
    float3 P = cross(dr, e2);
    float det = dot(e1, P);
    if (abs(det) < 1e-20f)
      return false;
    det = 1 / det;
    float3 T = o + d * t - p0;
    float2 c;
    c.x = dot(T, P) * det;
    float3 Q = cross(T, e1);
    c.y = dot(dr, Q) * det;
    float dt = dot(e2, Q) * det;
    float lim = k == 0 ? 10 : 1;
    if (k < 2 && (any(c < -lim) || c.x + c.y > 1 + lim))
      return false;
    t += dt;
    uv = k < 3 ? saturate(c) : c;
    if (k > 0 && abs(dt) < 2e-6f) {
      uv = c;
      break;
    }
  }
  return uv.x >= -1e-5f && uv.y >= -1e-5f && uv.x + uv.y <= 1.00001f && t >= a && t <= b;
}
bool hitSlow<let SH : bool>(GMesh *M, float3 o, float3 d, float ta, float tb, inout float t1, inout int prim,
                            inout float2 uv, float tauA, float per, float om, inout Shade sh) {
  RayQuery<RAY_FLAG_SKIP_TRIANGLES> q;
  q.TraceRayInline(RaytracingAccelerationStructure(M.tlas[0]),
                   SH ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 0xff, ray(o, d, ta, tb));
  float best = tb;
  bool ok = false;
  while (q.Proceed()) {
    uint c = q.CandidatePrimitiveIndex(), e = M.clus[c + 1];
    bool com = false;
    [loop] for (uint p = M.clus[c]; p < e; p++) {
      uint *f = M.idx + p * 3;
      float g = clamp(dot(ld3(M.v, f[0]) - o, d), ta, best);
      float t, fr;
      float2 b;
      int sg;
      if (!movingTriSlow(M, f, o, d, ta, best, tauA, per, g, t, b, sg, fr))
        continue;
      GMat *m = &G.mats[M.mat[p]];
      if (SH && m.type == GLASS) {
        float3 n = nrmAt(M, f, b, sg, fr);
        sh.glass(m, abs(dot(d, normalize(n))));
        if (sh.blocked) {
          q.Abort();
          return true;
        }
        continue;
      }
      if (holed(M, m, int(p), b, TAUAT(tauA, t), om))
        continue;
      best = t;
      t1 = t;
      prim = int(p);
      uv = b;
      ok = true;
      com = true;
    }
    if (com)
      q.CommitProceduralPrimitiveHit(best);
  }
  return ok;
}
// one interval between two poses, ta..tb along the ray
bool hitSeg<let SH : bool>(GMesh *M, int seg, float3 o, float3 d, float ta, float tb, float fa, float kf,
                           inout float t1, inout int prim, inout float2 uv, float tauA, float om,
                           inout Shade sh) {
  RayQuery<RAY_FLAG_SKIP_TRIANGLES> q;
  q.TraceRayInline(RaytracingAccelerationStructure(M.tlas[seg]),
                   SH ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 0xff, ray(o, d, ta, tb));
  float best = tb;
  bool ok = false;
  float *V0 = M.v + uint(seg) * uint(M.nV) * 3, *V1 = V0 + uint(M.nV) * 3;
  while (q.Proceed()) {
    uint c = q.CandidatePrimitiveIndex(), e = M.clus[c + 1];
    bool com = false;
    [loop] for (uint p = M.clus[c]; p < e; p++) {
      uint *f = M.idx + p * 3;
      float3 A[3], D[3];
      for (int k = 0; k < 3; k++) {
        A[k] = ld3(V0, f[k]);
        D[k] = ld3(V1, f[k]) - A[k];
      }
      float t;
      float2 b;
      if (!movingTri(A, D, o, d, ta, best, fa, kf, t, b))
        continue;
      t = clamp(t, ta, best);
      GMat *m = &G.mats[M.mat[p]];
      if (SH && m.type == GLASS) {
        float3 n = nrmAt(M, f, b, seg, fa - (t - ta) * kf);
        sh.glass(m, abs(dot(d, normalize(n))));
        if (sh.blocked) {
          q.Abort();
          return true;
        }
        continue;
      }
      if (holed(M, m, int(p), b, TAUAT(tauA, t), om))
        continue;
      best = t;
      t1 = t;
      prim = int(p);
      uv = b;
      ok = true;
      com = true;
    }
    if (com)
      q.CommitProceduralPrimitiveHit(best);
  }
  return ok;
}
bool hitAnim<let SH : bool>(GMesh *M, GMover *m, float3 o, float3 d, float a, float b, inout float t1,
                            out int prim, out float2 uv, inout Shade sh, float tauA) {
  prim = -1;
  uv = 0;
  if (!(b > a))
    return false;
  if (M.whole != 0)
    return hitSlow<SH>(M, o, d, a, b, t1, prim, uv, tauA, m.period, m.om, sh);
  float3 ik = 1 / (d + 1e-9f);
  int K = M.nT - 1;
  float pk = m.period / K, kf = 1 / (pk * G.C);
  float ph = (tauA - a / G.C) / pk;
  int sg = int(ceil(ph)) - 1;
  float ta = a;
  [loop] for (int it = 0; it < 200 && ta < b; it++, sg--) {
    float tb = min(b, (tauA - sg * pk) * G.C);
    if (it == 199)
      tb = b;
    if (tb <= ta)
      continue;
    int s = sg % K;
    if (s < 0)
      s += K;
    float3 a0 = (ld3(M.segBox, s * 2) - o) * ik, a1 = (ld3(M.segBox, s * 2 + 1) - o) * ik, lo = min(a0, a1),
           hi = max(a0, a1);
    float t0 = max(max(lo.x, lo.y), max(lo.z, ta)), te = min(min(hi.x, hi.y), min(hi.z, tb));
    if (t0 <= te && hitSeg<SH>(M, s, o, d, t0, te, saturate((tauA - t0 / G.C) / pk - sg), kf, t1, prim, uv,
                               tauA, m.om, sh))
      return true;
    ta = tb;
  }
  return false;
}
// All bodies along a straight ray. Returns a hit (closest), or for shadow rays whether something solid blocks
// it.
bool hitStreet<let SH : bool>(float3 o, float3 d, inout float t1, out int mv, out int prim, out float2 uv,
                              inout Shade sh) {
  mv = -1;
  prim = -1;
  uv = 0;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  q.TraceRayInline(RaytracingAccelerationStructure(G.street),
                   SH ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 0xff, ray(o, d, 0, t1));
  while (q.Proceed()) {
    int i = int(q.CandidateInstanceID() & 0xffffff) - 1;
    GMesh *M = i < 0 ? &G.meshes[0] : &G.meshes[G.movers[i].mesh];
    int p = M.nO + int(q.CandidatePrimitiveIndex());
    GMat *m = &G.mats[M.mat[p]];
    float2 b = q.CandidateTriangleBarycentrics();
    if (SH && m.type == GLASS) {
      float3 n = nrmAt(M, M.idx + p * 3, b, 0, 0);
      sh.glass(m, abs(dot(normalize(q.CandidateObjectRayDirection()), normalize(n))));
      if (sh.blocked) {
        q.Abort();
        return true;
      }
      continue;
    }
    if (i < 0 || !holed(M, m, p, b, 0, 0))
      q.CommitNonOpaqueTriangleHit();
  }
  if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    return false;
  mv = int(q.CommittedInstanceID() & 0xffffff) - 1;
  GMesh *M = mv < 0 ? &G.meshes[0] : &G.meshes[G.movers[mv].mesh];
  prim = int(q.CommittedPrimitiveIndex()) + (q.CommittedGeometryIndex() != 0 || M.nO == 0 ? M.nO : 0);
  uv = q.CommittedTriangleBarycentrics();
  t1 = q.CommittedRayT();
  return true;
}
// Which of the bodies base..base+n-1 of the list of moving ones does the ray's path cross, nearer than smax?
uint near(float3 p, float w, float3 d, float smax, int base, int n) {
  uint mask = 0;
  [loop] for (int j = 0; j < n; j++) {
    GMover *m = &G.movers[G.going[base + j]];
    float3 q = toL(m, p - float3(m.px, m.py, m.pz)), k = toL(m, d);
    q.x = m.gam * (q.x - m.beta * w);
    k.x = m.gam * (k.x + m.beta);
    float3 ik = 1 / (k + 1e-9f), a0 = (f3(m.blo) - q) * ik, a1 = (f3(m.bhi) - q) * ik, lo = min(a0, a1),
           hi = max(a0, a1);
    float t0 = max(max(lo.x, lo.y), max(lo.z, 0)), t1 = min(min(hi.x, hi.y), hi.z);
    if (t0 <= t1 && t0 <= smax)
      mask |= 1u << j;
  }
  return mask;
}
// One moving body: true if met nearer than h.s (h is updated), or for shadow rays if something solid blocks
// the light.
bool hitMover<let SH : bool, let RIGID : bool>(int i, float3 p, float w, float3 d, inout Hit h, S lamK,
                                               inout Shade sh) {
  GMover *m = &G.movers[i];
  GMesh *M = &G.meshes[m.mesh];
  float3 q = toL(m, p - float3(m.px, m.py, m.pz)), k = toL(m, d);
  float f = m.gam * (1 + m.beta * k.x), tauA = m.tauA + m.gam * (w - m.beta * q.x) / G.C;
  float3 o = float3(m.gam * (q.x - m.beta * w), q.y, q.z), dd = float3(m.gam * (k.x + m.beta), k.y, k.z) / f;
  float t1 = h.s * f;
  int pr;
  float2 b;
  bool ok;
  if (SH)
    sh.lam = lamK * (1 / f);
  if (!RIGID && m.anim != 0) {
    float3 ik = 1 / (dd + 1e-9f), a0 = (f3(m.blo) - o) * ik, a1 = (f3(m.bhi) - o) * ik, lo = min(a0, a1),
           hi = max(a0, a1);
    float ta = max(max(lo.x, lo.y), max(lo.z, 0)), tb = min(min(min(hi.x, hi.y), hi.z), t1);
    ok = hitAnim<SH>(M, m, o, dd, ta, tb, t1, pr, b, sh, tauA);
  } else
    ok = hitRigid<SH>(M, o, dd, 0, t1, pr, b, tauA, m.om, sh);
  if (!ok)
    return false;
  if (SH)
    return true;
  if (!(t1 / f < h.s))
    return false;
  h.s = t1 / f;
  h.mv = i;
  h.prim = pr;
  h.uv = b;
  h.tau = tauA - t1 / G.C;
  h.ob = o + dd * t1;
  return true;
}
// everything at rest
bool hitRest<let SH : bool>(float3 p, float w, float3 d, inout Hit h, inout Shade sh) {
  if (G.street == 0)
    return false;
  float t1 = h.s;
  int pr, mv;
  float2 b;
  if (!hitStreet<SH>(p, d, t1, mv, pr, b, sh))
    return false;
  h.s = t1;
  h.mv = mv;
  h.prim = pr;
  h.uv = b;
  if (!SH && mv >= 0) {
    GMover *m = &G.movers[mv];
    h.ob = toL(m, p + d * t1 - float3(m.px, m.py, m.pz));
    h.tau = m.tauA + (w - t1) / G.C;
  }
  return true;
}
Shade newShade(S lam) {
  Shade s;
  s.lam = lam;
  s.tr = mk(1);
  s.blocked = false;
  s.n = 0;
  return s;
}
bool trace(float3 p, float w, float3 d, out Hit h) {
  S x = mk(1);
  Shade sh = newShade(x);
  h = {};
  h.s = 1e4f;
  h.mv = -2;
  hitRest<false>(p, w, d, h, sh);
  [loop] for (int base = 0; base < G.nGo; base += 32) {
    uint mask = near(p, w, d, h.s, base, min(32, G.nGo - base));
    while (mask != 0) {
      int i = int(G.going[base + int(firstbitlow(mask))]);
      mask &= mask - 1;
      hitMover<false, false>(i, p, w, d, h, x, sh);
    }
  }
  if (h.mv == -2)
    return false;
  h.p = p + d * h.s;
  h.w = w - h.s;
  return true;
}
#ifdef GRAV
float zf(float z) {
  return max(1e-3f, (z - G.gEye + G.gZ0) / G.gZ0);
} // clock rate at height z relative to the eye
struct Arc {
  float3 a, dd;
  float2 h;
  float wa, dw, s, c, dp, R;
  bool top, dead;
}; // chord a..a+dd, time wa..wa+dw; the direction turns from (s,c) by dp. top: ends at the top of the scene,
   // dead: falls below everything
float2 across(float3 d) {
  float2 h = d.xy;
  if (dot(h, h) < 1e-14f)
    h.x += 1e-7f;
  return h / length(h);
}
void arcStart(out GMarch m, float3 o, float w, float3 d) {
  m.p[0] = o.x;
  m.p[1] = o.y;
  m.p[2] = o.z;
  m.w = w;
  m.s = max(1e-7f, length(d.xy));
  m.c = d.z;
  m.k = 0;
}
// o,d: where the path began. Every kernel works the same step out again from the stored state.
Arc arc(float3 o, float3 d, GMarch m, bool fine) {
  Arc r;
  r.a = float3(m.p[0], m.p[1], m.p[2]);
  r.wa = m.w;
  r.s = m.s;
  r.c = m.c;
  r.top = false;
  float ch = max(1e-7f, length(d.xy)), Zo = o.z - G.gEye + G.gZ0, R = Zo / ch;
  const float far = length(r.a - o);
  float dp = clamp(sqrt(8 * min(G.gTol * (1 + 4 * far), (fine ? G.gTol : G.gTol2) * (1 + .25f * far)) / R),
                   1e-5f, G.gCap);
  if (R > G.gTop && Zo < G.gTop && d.z > 0) {
    float x = G.gTop / R, rem = x * r.c - sqrt((1 - x) * (1 + x)) * r.s;
    if (rem <= sin(dp)) {
      dp = asin(max(rem, 0.f));
      r.top = true;
    }
  }
  float low = R > .02f ? PI - asin(.02f / R) - atan2(r.s, r.c) : 0;
  dp = min(dp, low); // no further than the lowest level, just above the horizon
  r.R = R;
  r.h = across(d);
  float sh = sin(.5f * dp), co = cos(.5f * dp), sm = r.s * co + r.c * sh, cm = r.c * co - r.s * sh;
  r.dp = dp;
  r.dead = low < 2e-5f;
  float q = 2 * R * sh, k = sh / sm;
  r.dd = float3(r.h * (sm * q), cm * q);
  r.dw = -G.gZ0 * log((1 + k) / (1 - k));
  return r;
}
float3 arcDir(float3 d, Arc r, float t) {
  float x = r.dp * t;
  float2 v = normalize(float2(r.s * cos(x) + r.c * sin(x), r.c * cos(x) - r.s * sin(x)));
  return float3(across(d) * v.x, v.y);
}
void arcNext(inout GMarch m, Arc r) {
  float3 p = r.a + r.dd;
  m.p[0] = p.x;
  m.p[1] = p.y;
  m.p[2] = p.z;
  m.w = r.wa + r.dw;
  float x = r.dp;
  float2 v = normalize(float2(r.s * cos(x) + r.c * sin(x), r.c * cos(x) - r.s * sin(x)));
  m.s = v.x;
  m.c = v.y;
  m.k++;
}
// the true path at the part t of a chord
void arcAt(Arc r, float t, out float3 p, out float w) {
  float x = .5f * r.dp * t, sh = sin(x), co = cos(x), sm = r.s * co + r.c * sh, cm = r.c * co - r.s * sh,
        q = 2 * r.R * sh, k = sh / sm;
  p = r.a + float3(r.h * (sm * q), cm * q);
  w = r.wa - G.gZ0 * log((1 + k) / (1 - k));
}
// Near a moving body the path is cut again, in the body's own coordinates: see hitBody() in scene.h. g: how
// much the body is shortened there; x is left unstretched.
float shorter(GMover *m, float z) {
  float b = min(.999f, m.beta / zf(z));
  return sqrt(1 - b * b);
}
float3 rest(GMover *m, float3 p, float w, out float g) {
  float3 q = toL(m, p - float3(m.px, m.py, m.pz));
  q.x -= m.beta * w;
  g = shorter(m, p.z);
  return q;
}
float3 restAt(GMover *m, Arc r, float t, out float w) {
  float3 p;
  float g;
  arcAt(r, t, p, w);
  float3 q = rest(m, p, w, g);
  q.x /= g;
  return q;
}
// a safe first test: which part of the path may lie in the body's box
bool nearBody(GMover *m, Arc r, float t, out float ta, out float tb) {
  float3 p, lo = f3(m.blo), hi = f3(m.bhi);
  float w, ga, gb, g;
  float3 a = rest(m, r.a, r.wa, ga), b = rest(m, r.a + r.dd, r.wa + r.dw, gb);
  arcAt(r, .5f, p, w);
  float3 x = 1.3f * abs(rest(m, p, w, g) - (a + b) * .5f) + .002f, d = b - a;
  lo.x *= lo.x < 0 ? max(ga, gb) : min(ga, gb);
  hi.x *= hi.x > 0 ? max(ga, gb) : min(ga, gb);
  float3 ik = 1 / (d + 1e-9f), u = (lo - x - a) * ik, v = (hi + x - a) * ik, l = min(u, v) - .003f,
         h = max(u, v) + .003f;
  ta = max(max(l.x, l.y), max(l.z, 0));
  tb = min(min(h.x, h.y), min(h.z, t));
  return ta < tb;
}
// animated body held in the pose it has at the start of the chord
bool hitPose<let SH : bool>(GMesh *M, float3 o, float3 d, float ta, float tb, float phase, inout float t1,
                            out int prim, out float2 uv, float tauA, float om, inout Shade sh) {
  prim = -1;
  uv = 0;
  int K = M.nT - 1;
  float fr = frac1(phase) * K;
  int seg = min(int(fr), K - 1);
  fr -= seg;
  RayQuery<RAY_FLAG_SKIP_TRIANGLES> q;
  q.TraceRayInline(RaytracingAccelerationStructure(M.tlas[M.whole != 0 ? 0 : seg]),
                   SH ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 0xff, ray(o, d, ta, tb));
  float best = tb;
  bool ok = false;
  float *V0 = M.v + uint(seg) * uint(M.nV) * 3, *V1 = V0 + uint(M.nV) * 3;
  while (q.Proceed()) {
    uint c = q.CandidatePrimitiveIndex(), e = M.clus[c + 1];
    bool com = false;
    [loop] for (uint p = M.clus[c]; p < e; p++) {
      uint *f = M.idx + p * 3;
      float3 p0 = lerp(ld3(V0, f[0]), ld3(V1, f[0]), fr), e1 = lerp(ld3(V0, f[1]), ld3(V1, f[1]), fr) - p0,
             e2 = lerp(ld3(V0, f[2]), ld3(V1, f[2]), fr) - p0;
      float3 P = cross(d, e2);
      float det = dot(e1, P);
      if (abs(det) < 1e-20f)
        continue;
      det = 1 / det;
      float3 T = o - p0;
      float2 b;
      b.x = dot(T, P) * det;
      float3 Q = cross(T, e1);
      b.y = dot(d, Q) * det;
      float t = dot(e2, Q) * det;
      if (!(b.x >= -1e-5f && b.y >= -1e-5f && b.x + b.y <= 1.00001f && t >= ta && t <= best))
        continue;
      GMat *m = &G.mats[M.mat[p]];
      if (SH && m.type == GLASS) {
        float3 n = nrmAt(M, f, b, seg, fr);
        sh.glass(m, abs(dot(normalize(d), normalize(n))));
        if (sh.blocked) {
          q.Abort();
          return true;
        }
        continue;
      }
      if (holed(M, m, int(p), b, TAUAT(tauA, t), om))
        continue;
      best = t;
      t1 = t;
      prim = int(p);
      uv = b;
      ok = true;
      com = true;
    }
    if (com)
      q.CommitProceduralPrimitiveHit(best);
  }
  return ok;
}
// Animated body: the triangles are met where they are when the light passes them (as in hitAnim), so no limb
// slips through between two steps. tauA: the body's clock at t=0, gSlope: its rate along the ray (negative)
bool hitMoving<let SH : bool>(GMesh *M, float3 o, float3 d, float a, float b, inout float t1, out int prim,
                              out float2 uv, float tauA, float per, float om, inout Shade sh) {
  prim = -1;
  uv = 0;
  if (!(b > a))
    return false;
  if (M.whole != 0 || gSlope >= 0)
    return hitPose<SH>(M, o, d, a, b, tauA / per, t1, prim, uv, tauA, om, sh);
  float3 ik = 1 / (d + 1e-9f);
  int K = M.nT - 1;
  float pk = per / K, kf = -gSlope / pk, p0 = tauA / pk;
  int sg = int(ceil(p0 - a * kf)) - 1;
  float ta = a;
  [loop] for (int it = 0; it < 200 && ta < b; it++, sg--) {
    float tb = min(b, (p0 - sg) / kf);
    if (it == 199)
      tb = b;
    if (tb <= ta)
      continue;
    int s = sg % K;
    if (s < 0)
      s += K;
    float3 a0 = (ld3(M.segBox, s * 2) - o) * ik, a1 = (ld3(M.segBox, s * 2 + 1) - o) * ik, lo = min(a0, a1),
           hi = max(a0, a1);
    float t0 = max(max(lo.x, lo.y), max(lo.z, ta)), te = min(min(hi.x, hi.y), min(hi.z, tb));
    if (t0 <= te &&
        hitSeg<SH>(M, s, o, d, t0, te, saturate(p0 - t0 * kf - sg), kf, t1, prim, uv, tauA, om, sh))
      return true;
    ta = tb;
  }
  return false;
}
// The part ta..tb of a path against one body. RIGID: not animated
bool hitBody<let SH : bool, let RIGID : bool>(GMover *m, Arc r, float ta, float tb, out float t, out int prim,
                                              out float2 uv, S lamK, inout Shade sh) {
  GMesh *M = &G.meshes[m.mesh];
  const float rate = m.gam / G.C;
  float wa, wb, wm;
  t = 1;
  prim = -1;
  uv = 0;
  float3 a = restAt(m, r, ta, wa), b = restAt(m, r, tb, wb), k = restAt(m, r, .5f * (ta + tb), wm);
  int n = int(ceil(clamp(sqrt(1.3f * length(k - (a + b) * .5f) / G.mTol), 1.f, 64.f)));
  if (!RIGID && M.whole != 0)
    n = max(n, min(64, int(ceil((wa - wb) * rate / .02f))));
  if (SH) {
    float x, z = r.a.z + r.dd.z * .5f * (ta + tb), v = m.beta / zf(z);
    boost(normalize(toL(m, r.dd)), float3(v, 0, 0), x);
    sh.lam = lamK * (zf(z) / x);
  }
  [loop] for (int i = 0; i < n; i++) {
    b = restAt(m, r, ta + (tb - ta) * (i + 1) / n, wb);
    float3 d = b - a, ik = 1 / (d + 1e-9f), u = (f3(m.blo) - a) * ik, v = (f3(m.bhi) - a) * ik, l = min(u, v),
           h = max(u, v);
    float t0 = max(max(l.x, l.y), max(l.z, 0)), te = min(min(h.x, h.y), min(h.z, 1));
    if (t0 <= te) {
      float tauA = m.tauA + wa * rate, t1 = 1;
      gSlope = (wb - wa) * rate;
      bool ok;
      if (RIGID)
        ok = hitRigid<SH>(M, a, d, 0, t1, prim, uv, tauA, m.om, sh);
      else
        ok = hitMoving<SH>(M, a, d, t0, te, t1, prim, uv, tauA, m.period, m.om, sh);
      if (ok) {
        t = ta + (tb - ta) * (i + t1) / n;
        return true;
      }
    }
    a = b;
    wa = wb;
  }
  return false;
}
// Place of a hit on a mesh from the triangle it lies on, in the mesh's coordinates.
float3 onMesh(GMesh *M, Hit h, float phase) {
  uint *f = M.idx + h.prim * 3;
  float3 w = float3(1 - h.uv.x - h.uv.y, h.uv);
  float *A = M.v, *B = A;
  float fr = 0;
  if (M.nT > 1) {
    fr = frac1(phase) * (M.nT - 1);
    int k = min(int(fr), M.nT - 2);
    fr -= k;
    A = M.v + uint(k) * uint(M.nV) * 3;
    B = A + uint(M.nV) * 3;
  }
  float3 p = 0;
  [loop] for (int k = 0; k < 3; k++) {
    float3 q = ld3(A, f[k]);
    if (M.nT > 1)
      q = lerp(q, ld3(B, f[k]), fr);
    p += q * w[k];
  }
  return p;
}
// Everything at rest met on one chord. A surface met at a smaller angle than the path turns within the chord:
// look again in finer steps.
bool streetArc<let SH : bool>(Arc r, inout float t, out int mv, out int prim, out float2 uv, inout Shade sh) {
  Shade s0 = sh;
  if (!hitStreet<SH>(r.a, r.dd, t, mv, prim, uv, sh))
    return false;
  if (prim < 0)
    return true;
  GMesh *M = mv < 0 ? &G.meshes[0] : &G.meshes[G.movers[mv].mesh];
  uint *f = M.idx + prim * 3;
  float3 p0 = ld3(M.v, f[0]), n = normalize(cross(ld3(M.v, f[1]) - p0, ld3(M.v, f[2]) - p0));
  if (mv >= 0)
    n = toW(&G.movers[mv], n);
  if (abs(dot(n, r.dd)) >= 2 * r.dp * length(r.dd))
    return true;
  sh = s0;
  float3 a = r.a, b;
  float w;
  [loop] for (int i = 0; i < 8; i++) {
    arcAt(r, (i + 1) * .125f, b, w);
    t = 1;
    if (hitStreet<SH>(a, b - a, t, mv, prim, uv, sh)) {
      t = (i + t) * .125f;
      return true;
    }
    a = b;
  }
  t = 1;
  return false;
}
// Everything met on one chord; t: part of the chord used up. True when met (for shadow rays: blocked).
bool hitArc<let SH : bool>(Arc r, inout float t, out int mv, out int prim, out float2 uv, S lamK,
                           inout Shade sh) {
  mv = -2;
  prim = -1;
  uv = 0;
  if (SH)
    sh.lam = lamK * zf(r.a.z + .5f * r.dd.z);
  bool ok = false;
  if (G.street != 0) {
    float t1 = t;
    int i, pr;
    float2 b;
    if (streetArc<SH>(r, t1, i, pr, b, sh)) {
      if (SH)
        return true;
      t = t1;
      mv = i;
      prim = pr;
      uv = b;
      ok = true;
    }
  }
  [loop] for (int j = 0; j < G.nGo; j++) {
    int i = int(G.going[j]);
    GMover *m = &G.movers[i];
    float ta, tb;
    if (!nearBody(m, r, t, ta, tb))
      continue;
    float t1;
    int pr;
    float2 b;
    bool h = m.anim != 0 ? hitBody<SH, false>(m, r, ta, tb, t1, pr, b, lamK, sh)
                         : hitBody<SH, true>(m, r, ta, tb, t1, pr, b, lamK, sh);
    if (h) {
      if (SH)
        return true;
      t = t1;
      mv = i;
      prim = pr;
      uv = b;
      ok = true;
    }
  }
  return ok;
}
// position, clocks and direction at a hit: exactly on the surface, so that the light leaving it starts there
void arcHit(float3 o, float3 d, Arc r, float t, inout Hit h, out float3 de) {
  float3 p;
  arcAt(r, t, p, h.w);
  de = arcDir(d, r, t);
  if (h.mv == -2) {
    h.p = p;
    h.s = length(p - o);
    return;
  }
  if (h.mv < 0)
    h.p = onMesh(&G.meshes[0], h, 0);
  else {
    GMover *m = &G.movers[h.mv];
    h.tau = m.tauA + h.w * m.gam / G.C;
    h.ob = onMesh(&G.meshes[m.mesh], h, h.tau / m.period);
    p = h.ob;
    p.x = p.x * shorter(m, m.pz + p.z) + m.beta * h.w;
    h.p = float3(m.px, m.py, m.pz) + toW(m, p);
  }
  h.s = length(h.p - o);
}
#endif
// ---------- spectra
void basis(float4 l, out float4 b, out float4 g, out float4 r) {
  float4 s1 = 1 / (1 + exp((.492f - l) / .011f)), s2 = 1 / (1 + exp((.588f - l) / .010f));
  b = 1 - s1;
  r = s2;
  g = s1 * (1 - s2);
}
float3 basis(float l) {
  float4 b, g, r;
  basis(float4(l), b, g, r);
  return float3(b.x, g.x, r.x);
}
float gs(float x, float m, float a, float b) {
  float t = (x - m) * (x < m ? a : b);
  return exp(-.5f * t * t);
}
float3 cmf(float um) {
  float l = um * 1000;
  return float3(1.056f * gs(l, 599.8f, .0264f, .0323f) + .362f * gs(l, 442.f, .0624f, .0374f) -
                    .065f * gs(l, 501.1f, .0490f, .0382f),
                .821f * gs(l, 568.8f, .0213f, .0247f) + .286f * gs(l, 530.9f, .0613f, .0322f),
                1.217f * gs(l, 437.f, .0845f, .0278f) + .681f * gs(l, 459.f, .0385f, .0725f));
}
float comp(S s, int i) {
  return i < 4 ? s.a[i] : s.b[i - 4];
}
S lam0(float u0) {
  float4 k = float4(0, 1, 2, 3);
  return mk(LMIN + (LMAX - LMIN) * (k + u0) / N, LMIN + (LMAX - LMIN) * (k + 4 + u0) / N);
}
// sunlight at the ground: black body times the tabulated absorption of the air and the measured sun's share
// of a black body, of the air
float4 nSun(float4 l) {
  float4 x = clamp((log(l) + 4.6051702f) * ((TAUN - 1) / 9.2103404f), 0, TAUN - 1.01f);
  uint4 i = uint4(x);
  x -= float4(i);
  float *t = G.tau;
  float4 a = float4(t[i.x], t[i.y], t[i.z], t[i.w]),
         b = float4(t[i.x + 1], t[i.y + 1], t[i.z + 1], t[i.w + 1]);
  return bb(l, 5778) * exp(-lerp(a, b, x));
}
S nSun(S l) {
  return mk(nSun(l.a), nSun(l.b));
}
float hg(float c, float g) {
  float q = 1 + g * g - 2 * g * c;
  return (1 - g * g) / (4 * PI * q * sqrt(q));
}
S sky(float3 d, S ls) {
  if (G.noSky != 0)
    return mk(0);
  float3 sd = f3(G.sun);
  float z = saturate(d.z), cs = clamp(dot(d, sd), -1, 1), pr = 3 / (16 * PI) * (1 + cs * cs),
        pa = .975f * hg(cs, .70f) + .025f * hg(cs, .95f);
  float sh = sqrt(max(1e-12f, (1 - z * z) * (1 - sd.z * sd.z))), c1 = clamp((cs - z * sd.z) / sh, -1, 1),
        c2 = 2 * c1 * c1 - 1, c3 = c1 * (2 * c2 - 1);
  float um = sqrt(z) * (SKM - 1);
  int m = min(int(um), SKM - 2);
  um -= m;
  float4 *q0 = (float4 *)G.skq + m * SKL, *q1 = q0 + SKL;
  float4 *t0 = (float4 *)G.skms + m * SKC, *t1 = t0 + SKC;
  float al = 0, cS = 0, cA = 0;
  if (G.cloudAmt > 0 && d.z > .03f) {
    int M = G.skcn;
    float x = clamp((d.x / (1 + d.z) * .5f + .5f) * M - .5f, 0, M - 2),
          y = clamp((d.y / (1 + d.z) * .5f + .5f) * M - .5f, 0, M - 2);
    int a = int(x), b = int(y);
    x -= a;
    y -= b;
    float *p = G.skcm;
    uint k = uint(b * M + a);
    float3 c = lerp(lerp(ld3(p, k), ld3(p, k + 1), x), lerp(ld3(p, k + M), ld3(p, k + M + 1), x), y);
    al = c.x;
    cS = c.y;
    cA = c.z;
  }
  float mv = 1 / (z + .50572f * pow(6.07995f + asin(z) * 57.29578f, -1.6364f));
  float o[8];
  [loop] for (int i = 0; i < N; i++) {
    float x = comp(ls, i), lx = log(x), f = clamp((lx - G.lF0) * G.sF, 0, SKL - 1.001f);
    int k = int(f);
    f -= k;
    float g = clamp((lx - G.lC0) * G.sC, 0, SKC - 1.001f);
    int c = int(g);
    g -= c;
    float4 q = lerp(lerp(q0[k], q0[k + 1], f), lerp(q1[k], q1[k + 1], f), um);
    float R =
        max(0, dot(lerp(lerp(t0[c], t0[c + 1], g), lerp(t1[c], t1[c + 1], g), um), float4(1, c1, c2, c3)));
    float F0 = bb(x, 5778) * q.w * SUNOM,
          n = F0 * (q.x * pr + q.y * pa + (q.x + q.y) * (1 / (4 * PI)) * R) + q.z * bb(x, TAIR);
    if (al > 0) {
      float4 *L = (float4 *)G.skl1;
      float4 u = lerp(L[k * 2], L[k * 2 + 2], f);
      float ts = lerp(L[k * 2 + 1].x, L[k * 2 + 3].x, f);
      float tb = mv * u.w, T = exp(-tb), fb = (1 - T) / (1 - exp(-mv * ts) + 1e-6f);
      float cl = F0 * u.z * (cS * u.x * (1 / PI) + cA * u.y) + al * (1 - u.z) * bb(x, 281.f);
      n = n * (1 - al) + cl * T + al * n * min(1, fb);
    }
    o[i] = n;
  }
  return mk(float4(o[0], o[1], o[2], o[3]), float4(o[4], o[5], o[6], o[7]));
}
float reflOut(int cls, float3 cf, float ch, float x) {
  float v = 0, t = 0;
  if (x > .36f && x < .76f) {
    v = dot(basis(clamp(x, .38f, .70f)), cf);
    t = x < .38f ? (x - .36f) / .02f : (.76f - x) / .06f;
  }
  float u = x < .5f ? cf.x : cf.z,
        w = clamp(mgAt(cls, x) + mgAt(cls + NCLS, x) * u + mgAt(cls + 2 * NCLS, x) * ch * (1 - u), 0, .98f);
  return lerp(w, v, t);
}
float4 reflSpec(int cls, float3 cf, float ch, float4 l) {
  float4 b, g, r;
  basis(l, b, g, r);
  float4 o = b * cf.x + g * cf.y + r * cf.z;
  [loop] for (int i = 0; i < 4; i++) if (l[i] < .38f || l[i] > .70f) o[i] = reflOut(cls, cf, ch, l[i]);
  return o;
}
S reflSpec(GMat *m, float3 c, S l) {
  float3 cf =
      clamp(float3(dot(float3(G.R2S[0], G.R2S[1], G.R2S[2]), c), dot(float3(G.R2S[3], G.R2S[4], G.R2S[5]), c),
                   dot(float3(G.R2S[6], G.R2S[7], G.R2S[8]), c)),
            .002f, .97f);
  float mx = max(cf.x, max(cf.y, cf.z)), ch = (mx - min(cf.x, min(cf.y, cf.z))) / mx;
  return mk(reflSpec(m.cls, cf, ch, l.a), reflSpec(m.cls, cf, ch, l.b));
}
// ---------- surfaces
struct Surf {
  GMat *m;
  float3 c;
  float rough;
  float3 n, ng, b1, b2, pos;
  float U, V, tau, emScale;
};
static const float RELIEF[16] = {0, 4, 2.5f, 3, 1, 1, 8, 0, 0, 0, 2.5f, 0, 1, 0, 2, .5f};
float height(GMat *m, float R, float U, float W, float3 p, float fp) {
  switch (m.tex) {
  case T_BRICK: {
    Tile2 t = bond(U, W, BW, BH);
    float e = .0045f + .003f * vnoise(float3(U * 60, W * 60, 1));
    float a = fade(fp / .03f), h = 0;
    if (a > 0)
      h = R * a * smooth(e - .003f, e + .004f + fp * .5f, t.ed) +
          a * ((t.fx - BW / 2) * (h01(t.q, t.r, 21) - .5f) + (t.fy - BH / 2) * (h01(t.q, t.r, 22) - .5f)) *
              .035f;
    return h +
           R * (.35f * fbmf(U * 45, W * 45, 3, 2, fp * 45) + .13f * fbmf(U * 230, W * 230, 8, 2, fp * 230));
  }
  case T_PAVE: {
    Tile2 t = bond(U, W, PW, PH);
    float a = fade(fp / .25f);
    return R * a * smooth(.0015f, .007f + fp * .5f, t.ed + .002f * vnoise(float3(U * 30, W * 30, 4))) +
           a * ((t.fx - PW / 2) * (h01(t.q, t.r, 41) - .5f) + (t.fy - PH / 2) * (h01(t.q, t.r, 42) - .5f)) *
               .016f +
           R * (.5f * fbmf(U * 7, W * 7, 2, 2, fp * 7) + .12f * fbmf(U * 170, W * 170, 6, 2, fp * 170));
  }
  case T_ASPH: {
    float h = 0;
    int id, pi;
    float a = fade(fp * 105);
    float pd = patch(U, W, pi);
    float k = pd > 0 ? .55f : 1;
    if (a > 0) {
      float d = cells(U * 105, W * 105, 3, id);
      h = R * .45f * k * a * (1 - d * d * 1.3f);
    }
    h += R * .3f * k * fbmf(U * 330, W * 330, 9, 2, fp * 330) +
         R * 1.2f * fbmf(U * 1.7f, W * 2.3f, 5, 2, fp * 2.3f);
    a = fade(fp / .012f);
    if (a > 0) {
      h -= .004f * a * (1 - smooth(.001f, .0045f, crack(U, W)));
      h += .002f * a * smooth(-.012f, .012f, pd);
    }
    return h;
  }
  case T_STUCCO:
    return R * (1.6f * fbmf(U * 5, W * 5, 1, 3, fp * 5) + .35f * fbmf(U * 90, W * 90, 5, 3, fp * 90));
  case T_TILE: {
    Tile2 t = bond(U, W, .27f, .2f);
    float a = fade(fp / .08f);
    return a * (R * (1 - t.fy / .2f) * smooth(0, .002f + fp * .5f, min(t.fx, .27f - t.fx)) +
                t.fx * (h01(t.q, t.r, 23) - .5f) * .04f) +
           R * .12f * fbmf(U * 60, W * 30, 2, 3, fp * 60);
  }
  case T_WOOD:
    return R * (.22f * fbmf(U * 5, W * 110, 2, 3, fp * 110) + .3f * fbmf(U * 1.5f, W * 14, 6, 2, fp * 14));
  case T_KERB: {
    float q = U / .915f, fx = (q - floor(q)) * .915f;
    float3 c = float3(U, p.y, p.z);
    return R * (fade(fp / .05f) * smooth(.001f, .006f + fp * .5f, min(fx, .915f - fx)) +
                .18f * fbmf(c * 140, 3, fp * 140) + .6f * fbmf(c * 9, 2, fp * 9));
  }
  case T_CLOTH:
    return R * (1.3f * fbmf(p * 13, 2, fp * 13) + .45f * fbmf(p * 37, 2, fp * 37) +
                .05f * fbmf(p * 800, 1, fp * 800));
  case T_NOISE: {
    float k = max(4.f, m.scale) * 2;
    return R * (fbmf(p * k, 4, fp * k) + .25f * fbmf(p * 260, 2, fp * 260));
  }
  case T_STREAK:
    return R * fbmf(U * 30, W * 3, 1, 3, fp * 30);
  default:
    return R * (fbmf(p * 165, 2, fp * 165) + .6f * fbmf(p * 60, 1, fp * 60));
  }
}
float3 texImg(GMat *m, float U, float W) {
  float x = (U - floor(U)) * m.imgW, y = (1 - (W - floor(W))) * m.imgH;
  int xi = min(int(x), m.imgW - 1), yi = clamp(int(y), 0, m.imgH - 1);
  uint q = m.img[yi * m.imgW + xi];
  float3 v = float3(q & 255, q >> 8 & 255, q >> 16 & 255) / 255.f;
  return select(v < .04045f, v / 12.92f, pow((v + .055f) / 1.055f, 2.4f));
}
bool hand(float U, float W, float ang, float L, float w, float back) {
  float ca = cos(ang), sa = sin(ang), al = U * sa + W * ca, ac = U * ca - W * sa;
  return al > -back && al < L && abs(ac) < w;
}
struct Geo {
  float3 P0, e1, e2;
  uint *f;
  GMesh *M;
};
// geometry, normals and motion of the hit point
Geo surfGeo(Hit h, out Surf s) {
  s = {};
  GMover *mv = &G.movers[max(h.mv, 0)];
  GMesh *M = h.mv < 0 ? &G.meshes[0] : &G.meshes[mv.mesh];
  uint *f = M.idx + h.prim * 3;
  float2 b = h.uv;
  float a = 1 - b.x - b.y;
  GMat *m = &G.mats[M.mat[h.prim]];
  s.m = m;
  s.c = f3(m.c);
  s.rough = m.rough;
  s.b1 = 0;
  s.b2 = 0;
  s.emScale = 1;
  float2 t = uvAt(M, f, b);
  s.U = t.x;
  s.V = t.y;
  float3 P[3];
  Geo g;
  g.f = f;
  g.M = M;
  float3 nn;
  if (h.mv < 0 || M.nT == 1) {
    for (int k = 0; k < 3; k++)
      P[k] = ld3(M.v, f[k]);
    nn = nrmAt(M, f, b, 0, 0);
  }
  if (h.mv < 0) {
    s.tau = G.tau0Static + h.w / G.C;
#ifdef GRAV
    s.tau *= zf(h.p.z);
#endif
    s.pos = h.p;
  } else {
    s.tau = h.tau;
    s.pos = h.ob;
    float3 vel = 0;
    if (M.nT > 1) {
      int K = M.nT - 1;
      float fr = frac1(h.tau / mv.period) * K;
      int t0 = min(int(fr), M.nT - 2), t1 = t0 + 1;
      fr -= t0;
      uint st = uint(M.nV) * 3;
      float *A = M.v + t0 * st, *B = M.v + t1 * st, *Am = M.v + ((t0 + K - 1) % K) * st,
            *Bp = M.v + ((t1 % K) + 1) * st;
      float3 wt = float3(a, b);
      for (int k = 0; k < 3; k++) {
        float3 p0 = ld3(A, f[k]), p1 = ld3(B, f[k]);
        P[k] = lerp(p0, p1, fr);
        vel += ((p1 - ld3(Am, f[k])) * (1 - fr) + (ld3(Bp, f[k]) - p0) * fr) *
               (.5f * wt[k] * K / mv.period / G.C);
      }
      nn = nrmAt(M, f, b, t0, fr);
    }
    if (m.wheel != 0)
      vel = float3(mv.om * s.V, 0, -mv.om * s.U) / G.C;
    float vl = length(vel);
    if (vl > .95f)
      vel *= .95f / vl;
    s.b1 = float3(mv.beta, 0, 0);
#ifdef GRAV
    s.b1.x = mv.beta / zf(h.p.z);
#endif
    s.b2 = vel;
  }
  g.P0 = P[0];
  g.e1 = P[1] - P[0];
  g.e2 = P[2] - P[0];
  s.ng = normalize(cross(g.e1, g.e2));
  s.n = dot(nn, nn) > 1e-8f ? normalize(nn) : s.ng;
  return g;
}
// The hardware's distance to very long thin triangles (road markings) can be millimetres off: put the point
// back on the triangle's plane.
void onPlane(inout Hit h, inout Surf s, Geo g) {
  if (h.mv >= 0 && g.M.nT > 1)
    return;
  float3 d = s.ng * dot(g.P0 - s.pos, s.ng);
  if (!(dot(d, d) < 1e-4f))
    return;
  s.pos += d;
  if (h.mv < 0)
    h.p += d;
  else {
    h.ob += d;
    h.p += toW(&G.movers[h.mv], d);
  }
}
void surf(inout Hit h, out Surf s, float fp, float3 dir) {
  Geo g = surfGeo(h, s);
  onPlane(h, s, g);
  GMat *m = s.m;
  GMesh *M = g.M;
  uint *f = g.f;
  float cs = abs(dot(s.ng, dir));
  fp = max(2e-4f, fp / sqrt(max(.03f, cs)));
  float3 p = s.pos;
  float U = s.U, W = s.V;
  float3 c = s.c, c2 = f3(m.c2);
  float3 tg = abs(s.n.z) > .9f ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), s.n)),
         bt = cross(s.n, tg);
  tg = cross(bt, s.n);
  if (m.type == GLASS) {
    if (m.wavy > 0) {
      float k = m.wavy * 4.5f;
      float3 q = p * 4;
      float sx = (vnoise(q) - .5f) + .5f * (vnoise(q * 2.7f + float3(3, 9, 1)) - .5f),
            sy = (vnoise(q + float3(31, 7, 5)) - .5f) + .5f * (vnoise(q * 2.7f + float3(8, 2, 40)) - .5f);
      s.n = normalize(s.n + tg * (k * sx) + bt * (k * sy));
    }
    return;
  }
  bool wall = h.mv < 0 && abs(s.ng.z) < .3f;
  float3 r0 = ld3(M.v, f[0]), r1 = ld3(M.v, f[1]) - r0, r2 = ld3(M.v, f[2]) - r0;
  if (h.mv >= 0 && M.nT > 1)
    p = r0 + r1 * h.uv.x + r2 * h.uv.y;
  switch (m.tex) {
  case T_BRICK: {
    Tile2 t = bond(U, W, BW, BH);
    float e = .0045f + .003f * vnoise(float3(U * 60, W * 60, 1)), w = max(.0015f, fp * .6f),
          k = h01(t.q, t.r, 7), k2 = h01(t.q, t.r, 9), fd = fade(fp / .09f);
    float v = .72f + .5f * k;
    if (k2 > .86f)
      v *= .62f;
    c *= .94f + (v - .94f) * fd;
    c.r *= 1 + fd * (.12f * h01(t.q, t.r, 3) - .06f);
    c *= .8f + .4f * fbmf(U * 45, W * 45, k * 20, 4, fp * 45);
    float mt = 1 - smooth(e - w, e + w, t.ed);
    mt = .17f + (mt - .17f) * fade(fp / .05f);
    c = lerp(c, c2 * (.75f + .5f * fbmf(U * 30, W * 30, 4, 2, fp * 30)), mt);
    c *= .72f + .56f * fbmf(U * .5f + p.y, W * .18f, 3, 4, fp * .5f);
    float ef = smooth(.62f, .78f, fbmf(U * 1.3f, W * 1.9f, 23 + floor(p.x * .1f), 4, fp * 2));
    c = lerp(c, float3(.48f, .45f, .41f), ef * .22f);
    s.rough = .9f;
    break;
  }
  case T_PAVE: {
    Tile2 t = bond(U, W, PW, PH);
    float w = max(.0015f, fp * .6f), fd = fade(fp / .4f), k = h01(t.q, t.r, 11);
    float v = .86f + .26f * k, k2 = h01(t.q, t.r, 12);
    if (k2 > .94f)
      v *= 1.22f;
    else if (k2 < .05f)
      v *= .72f;
    c *= 1 + (v - 1) * fd;
    c.b *= 1 + fd * (.07f * h01(t.q, t.r, 13) - .04f);
    c *= .72f + .56f * fbmf(U * 140, W * 140, k * 9, 3, fp * 140);
    c *= .75f + .50f * fbmf(U * 1.1f, W * 1.1f, 5, 5, fp * 1.1f);
    float st = smooth(.60f, .72f, fbmf(U * 2.3f, W * 2.3f, 37, 4, fp * 2.3f));
    c *= 1 - .25f * st;
    s.rough -= .12f * st;
    [loop] for (int i = 0; i < 2; i++) {
      float g = i != 0 ? 5.3f : 3.1f;
      int gx = int(floor(U * g)), gy = int(floor(W * g));
      if (h01(gx, gy, 31 + i) > .70f) {
        float dx = (U * g - gx - .2f - .6f * h01(gx, gy, 32)) / g,
              dy = (W * g - gy - .2f - .6f * h01(gx, gy, 33)) / g, r = .009f + .012f * h01(gx, gy, 34);
        float q = 1 - smooth(r * .8f - fp * .5f, r * 1.1f + fp * .5f,
                             sqrt(dx * dx + dy * dy) * (1 + .5f * (vnoise(float3(U * 60, W * 60, 3)) - .5f)));
        q *= min(1.f, r * r * 4 / (fp * fp + 1e-9f));
        c *= 1 - (i != 0 ? .25f : .42f) * q;
      }
    }
    float mt = 1 - smooth(.0035f - w, .0035f + w, t.ed + .002f * vnoise(float3(U * 30, W * 30, 4)) - .001f);
    mt *= min(1.f, .006f / max(fp, 1e-4f));
    c = lerp(c, c2 * .8f, mt);
    c *= 1 - .18f * (1 - smooth(0, .05f, t.ed)) * fd * fbmf(U * 9, W * 9, 8, 2, fp * 9);
    break;
  }
  case T_ASPH: {
    int id = 0, pi = 0;
    float pd = patch(U, W, pi), in_ = smooth(-.01f - fp, .01f + fp, pd);
    float q = vnoise(float3(U * .11f, 3, 1)) * .35f, tr = 0, oil = 0;
    for (int j = 0; j < 2; j++) {
      float y = j != 0 ? -6.5f : -3.95f;
      for (int k = -1; k < 2; k += 2) {
        float d = (W - y - k * .74f + q - .17f) / .27f;
        tr += exp(-d * d);
      }
      float d = (W - y) / .33f;
      oil += exp(-d * d);
    }
    float a = fade(fp * 70), v = 1;
    if (a > 0) {
      float d = cells(U * 105, W * 105, 3, id);
      float sh = (id >> 8 & 255) / 255.f;
      v = 1 + a * ((d < .42f ? .55f + 1.25f * sh * sh * (1 + .6f * tr) : .42f) - .95f);
    }
    c *= v;
    c *= .72f + .56f * fbmf(U * .35f, W * .9f, 2, 5, fp * .9f);
    c *= 1 + .24f * tr * (1 - in_);
    oil = saturate(oil * (.35f + .9f * smooth(.45f, .7f, fbmf(U * 2.5f, W * 3.5f, 29, 4, fp * 3))));
    c *= 1 - .36f * oil * (1 - in_);
    c *= 1 - in_ * (.04f + .26f * h01(pi, 5, 76));
    float x = abs(pd) / (.022f + fp), sl = exp(-x * x) * min(1.f, .03f / (fp + .012f));
    c *= 1 - .38f * sl;
    float cr = 1 - smooth(.0012f, .0036f + fp * .05f, crack(U, W));
    cr *= (1 - in_) * min(1.f, .02f / (fp + .01f));
    c *= 1 - .6f * cr;
    s.rough = m.rough - .10f * oil - .12f * sl;
    break;
  }
  case T_NOISE:
    c = lerp(c, c2, smooth(.35f, .75f, fbmf(p * m.scale, 5, fp * m.scale)) * m.amp);
    break;
  case T_STUCCO: {
    float st = fbmf(U * 2.5f, W * .25f, 3, 4, fp * 2.5f), n = fbmf(U * 1.2f, W * 1.2f, 9, 5, fp * 1.2f);
    c *= .80f + .24f * st + .16f * n;
    c = lerp(c, c2, smooth(.58f, .8f, fbmf(U * 3, W * .3f, 13, 4, fp * 3)) * .35f);
    c *= .93f + .14f * fbmf(U * 70, W * 70, 4, 3, fp * 70);
    break;
  }
  case T_TILE: {
    Tile2 t = bond(U, W, .27f, .2f);
    float fd = fade(fp / .15f);
    c *= .95f + fd * (.6f * h01(t.q, t.r, 5) - .3f);
    c *= .7f + .6f * fbmf(U * 2, W * 2, 3, 4, fp * 2);
    float w = max(.003f, fp * .5f);
    c *= 1 - .65f * fd * (1 - smooth(.006f - w, .006f + w, min(min(t.fx, .27f - t.fx), t.fy * .6f)));
    c = lerp(c, float3(.24f, .23f, .15f), .5f * smooth(.6f, .75f, fbmf(U * 5, W * 5, 33, 4, fp * 5)));
    s.rough = m.rough + .25f * (h01(t.q, t.r, 6) - .5f) * fd;
    break;
  }
  case T_CLOCK: {
    float r = sqrt(U * U + W * W), an = atan2(U, W);
    if (an < 0)
      an += 2 * PI;
    float ts = s.tau + m.clockOff;
    c = f3(m.c);
    if (r > .94f)
      c = c2;
    float h1 = an / (2 * PI) * 60, dm = abs(h1 - floor(h1 + .5f)) * 2 * PI / 60 * r;
    if (r > .84f && r < .91f && dm < .012f)
      c = c2;
    float hh = an / (2 * PI) * 12, dh = abs(hh - floor(hh + .5f)) * 2 * PI / 12 * r;
    if (r > .66f && r < .91f && dh < .038f)
      c = c2;
    if (hand(U, W, 2 * PI * fmod(ts / 43200, 1), .5f, .05f, .12f))
      c = c2;
    if (hand(U, W, 2 * PI * fmod(ts / 3600, 1), .78f, .035f, .14f))
      c = c2;
    if (hand(U, W, 2 * PI * fmod(ts / 60, 1), .86f, .022f, .2f) || r < .06f)
      c = float3(.75f, .02f, .02f);
    break;
  }
  case T_SPOKES:
    if (h.mv >= 0 && m.sw > .005f) {
      float sg;
      float e = spokeEdge(m, U, W, s.tau, G.movers[h.mv].om, sg), q = 1 - e / .006f;
      if (q > 0) {
        float r = sqrt(U * U + W * W) + 1e-9f;
        s.n = normalize(s.n + float3(-W / r, 0, U / r) * (sg * q * m.amp));
      }
    }
    break;
  case T_IMG:
    c = texImg(m, U, W);
    if (m.type == EMIT)
      s.emScale = dot(c, float3(.2126f, .7152f, .0722f));
    break;
  case T_CLOTH:
    c *= (.82f + .36f * fbmf(p * 420, 2, fp * 420)) * (.84f + .32f * fbmf(p * 14, 3, fp * 14));
    break;
  case T_LEAF:
    c *= .55f + .9f * U;
    c.r *= .8f + .7f * W;
    break;
  case T_WOOD: {
    float g = fbmf(U * 3, W * 60, 2, 4, fp * 60), w = fbmf(U * .7f, W * 5, 8, 3, fp * 5);
    c *= .55f + .6f * g + .35f * w;
    s.rough = m.rough + .3f * (g - .5f);
    break;
  }
  case T_CHECK:
    if (((int(floor(U * m.scale)) + int(floor(W * m.scale))) & 1) != 0)
      c = c2;
    break;
  case T_KERB: {
    int q = int(floor(U / .915f));
    float fx = U - q * .915f, w = max(.002f, fp * .6f);
    float3 g = float3(U, p.y, p.z);
    c *= .8f + .35f * h01(q, 1, 1);
    c *= .62f + .76f * fbmf(g * 150, 3, fp * 150);
    c *= .75f + .5f * fbmf(g * 3, 4, fp * 3);
    c *= 1 - .65f * min(1.f, .01f / (fp + .004f)) * (1 - smooth(.004f - w, .004f + w, min(fx, .915f - fx)));
    if (abs(s.ng.z) < .5f)
      c *= 1 - .5f * smooth(.42f, .62f, fbmf(U * 1.5f, p.z * 25, 9, 4, fp * 25));
    break;
  }
  case T_STREAK:
    c *= .7f + .6f * fbmf(U * 6, W * .4f, 1, 5, fp * 6);
    break;
  default:
    break;
  }
  if (wall && fp < .15f && (m.tex == T_BRICK || m.tex == T_STUCCO)) {
    float3 o = h.p + s.ng * (dot(s.ng, dir) > 0 ? -.025f : .025f);
    float t1 = 2.2f;
    float2 b;
    int pr;
    float x = p.x + p.y;
    Shade sh = {};
    if (hitRigid<false>(&G.meshes[0], o, float3(0, 0, 1), 0, t1, pr, b, 0, 0, sh) && t1 > .01f) {
      float k = exp(-t1 / .55f) * (.25f + 1.5f * smooth(.42f, .68f, fbmf(x * 9, p.z * .35f, 17, 4, fp * 9)));
      c *= 1 - .42f * min(1.f, k);
    }
    float ft = (1 - smooth(.1f, .75f, p.z - .12f)) * (.4f + .9f * fbmf(x * 3, p.z * 4, 27, 4, fp * 4));
    c = lerp(c, float3(.12f, .115f, .095f), .4f * min(1.f, ft));
  }
  if (m.dirt > 0) {
    float lo = 1 - smooth(.15f, .75f, s.pos.z);
    float n = fbmf(p * 5, 4, fp * 5), g = fbmf(p * 38, 3, fp * 38);
    float k = m.dirt * saturate((.25f + .75f * lo) * (.35f + 1.3f * smooth(.35f, .7f, n)) * (.6f + .8f * g));
    c = lerp(c, float3(.115f, .10f, .082f), k * .75f);
    s.rough += (1 - s.rough) * (m.dirt * .10f * n + k * .45f);
  }
  s.c = c;
  s.rough = clamp(s.rough, .01f, 1);
  float R = (m.relief >= 0 ? m.relief : RELIEF[m.tex]) * 1e-3f;
  if (R <= 0 || fp > .5f)
    return;
  float3 e1 = g.e1, e2 = g.e2;
  float g11 = dot(e1, e1), g12 = dot(e1, e2), g22 = dot(e2, e2), dt = g11 * g22 - g12 * g12;
  if (!(dt > 1e-18f))
    return;
  float ep = max(4e-4f, fp * .5f);
  float2 *uv = (float2 *)M.uv;
  float2 u0 = uv[f[0]], u1 = uv[f[1]] - u0, u2 = uv[f[2]] - u0;
  float H[3];
  [loop] for (int k = 0; k < 3; k++) {
    float3 st = k == 1 ? tg * ep : k == 2 ? bt * ep : float3(0);
    float b1 = dot(st, e1), b2 = dot(st, e2), A = (b1 * g22 - b2 * g12) / dt, B = (b2 * g11 - b1 * g12) / dt;
    H[k] = height(m, R, U + A * u1.x + B * u2.x, W + A * u1.y + B * u2.y, p + r1 * A + r2 * B, fp);
  }
  float bx = (H[1] - H[0]) / ep, by = (H[2] - H[0]) / ep, q = 1 / sqrt(1 + (bx * bx + by * by) / .8f);
  s.n = normalize(s.n - tg * (bx * q) - bt * (by * q));
}
// ---------- BSDFs
float3 onbX(float3 n) {
  return abs(n.z) < .9f ? normalize(cross(float3(0, 0, 1), n)) : normalize(cross(float3(1, 0, 0), n));
}
float3 local(float3 n, float3 v) {
  float3 t = onbX(n);
  return t * v.x + cross(n, t) * v.y + n * v.z;
}
float3 toloc(float3 n, float3 v) {
  float3 t = onbX(n);
  return float3(dot(v, t), dot(v, cross(n, t)), dot(v, n));
}
struct Bs {
  GMat *m;
  float3 n, ng;
  float a;
  S rho, tr, flk, shc, ab, alb;
  float ps, pt, pf, Eo, Ea, Es, ms;
  int mode;
};
float g1h(float c, float a2) {
  return 2 * c / (c + sqrt(a2 + (1 - a2) * c * c));
}
float3 ggxSample(float3 o, float a, float u, float v) {
  float3 vh = normalize(float3(a * o.x, a * o.y, max(1e-5f, o.z)));
  float l2 = vh.x * vh.x + vh.y * vh.y;
  float3 T1 = l2 > 1e-20f ? float3(-vh.y, vh.x, 0) / sqrt(l2) : float3(1, 0, 0), T2 = cross(vh, T1);
  float q = sqrt(u), p = 2 * PI * v, t1 = q * cos(p), t2 = q * sin(p), s = .5f * (1 + vh.z);
  t2 = (1 - s) * sqrt(max(0, 1 - t1 * t1)) + s * t2;
  float3 nh = T1 * t1 + T2 * t2 + vh * sqrt(max(0.f, 1 - t1 * t1 - t2 * t2));
  return normalize(float3(a * nh.x, a * nh.y, max(0.f, nh.z)));
}
float sheenD(float nh, float no, float ni) {
  float s2 = max(0.f, 1 - nh * nh);
  return 4.5f * pow(s2, 1.25f) / (2 * PI) / (4 * (no + ni - no * ni) + 1e-4f);
}
float etAt(int off, float a, float c) {
  float *t = G.etab + off;
  float x = clamp(sqrt(a) * 15, 0, 14.999f), y = clamp(c * 32 - .5f, 0, 30.999f);
  int i = int(x), j = int(y);
  x -= i;
  y -= j;
  t = t + (i * 32 + j);
  return lerp(lerp(t[0], t[1], y), lerp(t[32], t[33], y), x);
}
float etSh(float c) {
  float y = clamp(c * 32 - .5f, 0, 30.999f);
  int j = int(y);
  y -= j;
  float *t = G.etab + 1040 + j;
  return lerp(t[0], t[1], y);
}
float etAvg(float a) {
  float x = min(sqrt(a) * 15, 14.999f);
  int i = int(x);
  x -= i;
  float *t = G.etab + 1024 + i;
  return lerp(t[0], t[1], x);
}
float coatE(GMat *m, float a, float c) {
  float e = etAt(0, a, c);
  if (m.ior != 1.5f) {
    float d = (m.ior - 1) / (m.ior + 1);
    e = min(1.f, e + (d * d - .04f) * (1 - e));
  }
  return e;
}
float4 thinSpec(int cls, float4 l) {
  if (cls == 3)
    return mgAt(3 * NCLS, l);
  float4 k =
      select(l < .32f, float4(.05f),
             select(l > 2.6f, float4(.05f), select(l > 2.3f, 1 - .95f * smooth(2.3f, 2.6f, l), float4(1))));
  return select(l < .42f && l >= .32f, .05f + .95f * smooth(.32f, .42f, l), k);
}
void bsPrep(inout Bs b, float3 wo, float3 c, S lm) {
  GMat *m = b.m;
  b.rho = reflSpec(m, c, lm);
  float no = max(1e-4f, dot(b.n, wo));
  b.mode = 0;
  b.ps = b.pt = b.pf = b.Eo = b.Ea = b.Es = b.ms = 0;
  b.tr = b.flk = b.shc = mk(0);
  if (m.type == METAL) {
    float x = 1 - no, k = x * x;
    k = k * k * x;
    float e = etAt(512, b.a, no);
    b.ms = 1 / max(.2f, e) - 1;
    b.ps = 1;
    b.alb = b.rho + rsub(1, b.rho) * k;
    b.ab = rsub(1, b.alb);
    return;
  }
  float fl = 0;
  if (m.type == COAT) {
    fl = m.flake;
    b.Eo = coatE(m, b.a, no);
    b.Ea = etAvg(b.a);
  }
  if (m.sheen > 0) {
    b.shc = mk(sqrt(b.rho.a), sqrt(b.rho.b)) * m.sheen;
    b.Es = etSh(no);
  }
  if (m.thin > 0) {
    float q = max(.04f, 1 - m.thin);
    S s_ = mk(min(.96f, b.rho.a / q), min(.96f, b.rho.b / q)), t = s_ * m.thin;
    b.rho = s_ - t;
    b.tr = mk(min(.98f - b.rho.a, t.a * thinSpec(m.cls, lm.a)),
              min(.98f - b.rho.b, t.b * thinSpec(m.cls, lm.b)));
  }
  if (fl > 0) {
    b.flk = mk(pow(b.rho.a, .6f), pow(b.rho.b, .6f)) * (fl * .92f);
    b.rho = b.rho * (1 - fl);
  }
  float at = sum(b.tr), af = sum(b.flk), sm = sum(b.rho) + at + af + 1e-6f, bs = 1 - b.Eo;
  b.ps = m.type == COAT ? clamp(b.Eo / (b.Eo + bs * sm / N + 1e-4f), .08f, .95f) : 0;
  b.pt = (1 - b.ps) * at / sm;
  b.pf = (1 - b.ps) * af / sm;
  S s = b.shc * b.Es, q = b.rho + b.tr + b.flk;
  b.alb = s + rsub(1, s) * (q * bs + b.Eo);
  b.ab = rsub(1, s) * rsub(1, q) * bs;
}
static const float FLA = .16f;
float ggx(float a2, float nh, float sn2, float no, float ni, out float ps) {
  float t = nh * nh * a2 + sn2, Dg = a2 / (PI * t * t);
  ps = Dg * g1h(no, a2) / (4 * no);
  return ps * g1h(ni, a2);
} // t = cos^2(a2-1)+1 written without cancellation
void lobes(Bs b, float3 n, float3 wo, float3 wi, bool through, inout S f, inout float pdf) {
  float ni = dot(n, wi), no = dot(b.n, wo);
  if (ni <= 0 || no <= 1e-4f)
    return;
  GMat *m = b.m;
  float pd = ni / PI;
  bool coat = m.type == COAT;
  float un = 1;
  if (coat && b.mode != 1)
    un = (1 - coatE(m, b.a, ni)) / (1 - b.Ea);
  if (b.mode == 2) {
    f = f + b.rho * (un * pd);
    pdf += pd;
    return;
  }
  un *= 1 - b.Eo;
  S ks = rsub(1, b.shc * b.Es);
  if (through) {
    f = f + ks * b.tr * (un * pd);
    pdf += b.pt * pd;
    return;
  }
  float3 h = wo + wi;
  float hl = length(h);
  h = hl > 1e-9f ? h / hl : n;
  float nh = dot(n, h), oh = dot(wo, h);
  float3 cx = cross(n, h);
  float sn2 = dot(cx, cx), a2 = b.a * b.a;
  if (m.type == METAL) {
    float ps, sp = ggx(a2, nh, sn2, no, ni, ps), x = 1 - oh, k = x * x;
    k = k * k * x;
    f = f + (b.rho + rsub(1, b.rho) * k) * (b.rho * b.ms + 1) * sp;
    pdf += ps;
    return;
  }
  float sh = m.sheen > 0 ? sheenD(nh, no, ni) * ni : 0, ps = 0, sp = 0, pf = 0, fk = 0;
  if (coat)
    sp = ggx(a2, nh, sn2, no, ni, ps) * fres(oh, m.ior);
  if (b.mode == 1) {
    f = f + ks * sp + b.shc * sh;
    pdf += ps;
    return;
  }
  if (b.pf > 0)
    fk = ggx(FLA * FLA, nh, sn2, no, ni, pf) / max(.2f, etAt(512, FLA, no)) * (1 - b.Eo) *
         min(1.f, (1 - coatE(m, b.a, ni)) / (1 - b.Eo));
  f = f + b.shc * sh + ks * (b.rho * (un * pd) + b.flk * fk + sp);
  pdf += b.ps * ps + b.pf * pf + (1 - b.ps - b.pf - b.pt) * pd;
}
void bsEval(Bs b, float3 wo, float3 wi, out S f, out float pdf) {
  f = mk(0);
  pdf = 0;
  float c = dot(b.ng, wi);
  bool th = c < 0;
  if (abs(c) < 1e-9f || (th && (b.pt <= 0 || b.mode != 0)))
    return;
  float3 n = th ? -b.n : b.n;
  lobes(b, n, wo, wi, th, f, pdf);
  float3 w2 = wi - b.ng * (2 * c);
  if (dot(n, w2) > 0)
    lobes(b, n, wo, w2, th, f, pdf);
}
float3 bsSample(Bs b, float3 wo, inout Rng r) {
  float u = r.u(), v = r.u(),
        x = b.mode != 0 || b.m.type == METAL || b.m.type == COAT || b.pt > 0 ? r.u() : 1;
  bool th = false;
  float3 w;
  float a = 0;
  if (b.mode == 1 || (b.mode == 0 && (b.m.type == METAL || x < b.ps)))
    a = b.a;
  else if (b.mode == 0 && x < b.ps + b.pf)
    a = FLA;
  else
    th = b.mode == 0 && x < b.ps + b.pf + b.pt;
  if (a > 0) {
    float3 o = toloc(b.n, wo), h = ggxSample(o, a, u, v);
    float3 q = h * (2 * dot(o, h)) - o;
    if (q.z <= 0)
      return normalize(cross(b.ng, abs(b.ng.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0)));
    w = normalize(local(b.n, q));
  } else {
    float q = sqrt(u), p = 2 * PI * v;
    w = local(th ? -b.n : b.n, float3(q * cos(p), q * sin(p), sqrt(max(0.f, 1 - u))));
  }
  float c = dot(b.ng, w);
  if ((c < 0) != th)
    w = w - b.ng * (2 * c);
  return w;
}
float sssLen(float l) {
  return mgAt(3 * NCLS + 2, l);
}
void tilt(float3 b2v, inout float3 n, inout float3 ng) {
  float b2 = dot(b2v, b2v);
  if (b2 > 1e-8f) {
    float ig = sqrt(1 - b2);
    float3 bh = b2v / sqrt(b2);
    n = normalize(n + bh * ((ig - 1) * dot(n, bh)));
    ng = normalize(ng + bh * ((ig - 1) * dot(ng, bh)));
  }
}
void sssMove(inout Hit h, inout Surf s, inout Bs b, S lm, inout S thr, inout Rng r, float fp) {
  if (GR)
    return;
  GMat *m = b.m;
  if (b.pt > 0 || b.pf > 0 || fp > 1.2e-3f * m.sss)
    return;
  if (r.u() < b.ps) {
    b.mode = 1;
    thr = thr * (1 / b.ps);
    return;
  }
  thr = thr * rsub(1, b.shc * b.Es) * b.rho * ((1 - b.Eo) / (1 - b.ps));
  b.rho = mk(1);
  b.mode = 2;
  S d;
  for (int i = 0; i < 4; i++) {
    d.a[i] = sssLen(lm.a[i]);
    d.b[i] = sssLen(lm.b[i]);
  }
  d = d * (m.sss * 1e-3f / 3.6f);
  int j = min(N - 1, int(r.u() * N));
  float u = r.u();
  float rr = -comp(d, j) * log(max(1e-12f, r.u())) * (u < .25f ? 1 : 3);
  S w = mk((exp(-rr / d.a) + exp(-rr / (3 * d.a))) / d.a, (exp(-rr / d.b) + exp(-rr / (3 * d.b))) / d.b);
  float q = sum(w) / N;
  if (!(q > 0))
    return;
  float ph = 2 * PI * r.u();
  GMover *mv = &G.movers[max(h.mv, 0)];
  GMesh *M = h.mv >= 0 ? &G.meshes[mv.mesh] : &G.meshes[0];
  float3 p = h.mv >= 0 ? h.ob : h.p, t = onbX(s.n), bt = cross(s.n, t), nn = dot(s.n, s.ng) < 0 ? -s.n : s.n;
  if (dot(b.ng, s.ng) < 0)
    nn = -nn;
  float H = min(rr, .02f) + .0015f;
  float3 o = p + t * (rr * cos(ph)) + bt * (rr * sin(ph)) + nn * H;
  float t1 = 2 * H;
  float2 uv = 0;
  int prim = -1;
  if (rr > .05f)
    return;
  Shade sh = {};
  if (M.nT > 1) {
    int K = M.nT - 1;
    float fr = frac1(h.tau / mv.period) * K;
    int sg = min(int(fr), K - 1);
    if (M.whole != 0 || !hitSeg<false>(M, sg, o, -nn, 0, t1, fr - sg, 0, t1, prim, uv, h.tau, mv.om, sh))
      return;
  } else if (!hitRigid<false>(M, o, -nn, 0, t1, prim, uv, h.tau, mv.om, sh))
    return;
  if (G.mats[M.mat[prim]].sss <= 0)
    return;
  Hit g = h;
  g.prim = prim;
  g.uv = uv;
  float3 to = o - nn * t1, dl = to - p;
  if (h.mv >= 0) {
    g.ob = to;
    g.p = h.p + toW(mv, float3(dl.x * mv.gam, dl.y, dl.z));
    g.w = h.w + mv.gam * mv.beta * dl.x;
  } else
    g.p = to;
  Surf s2;
  surfGeo(g, s2);
  float3 n = s2.n, ng = s2.ng;
  if (dot(ng, nn) < 0) {
    ng = -ng;
    n = -n;
  }
  if (dot(ng, nn) < .05f)
    return;
  thr = thr * w * (1 / q);
  s2.b1 = s.b1;
  s2.b2 = s.b2;
  s2.m = s.m;
  s = s2;
  s.n = n;
  s.ng = ng;
  h = g;
  tilt(s.b2, n, ng);
  b.n = n;
  b.ng = ng;
}
// ---------- light transport
float glLook(float *t, float l) {
  float x = clamp(log(l / .05f) * ((GLN - 1) / log(60.f / .05f)), 0, GLN - 1.001f);
  int i = int(x);
  return lerp(t[i], t[i + 1], x - i);
}
float lampW(uint g, float3 p, float3 n) {
  GLampGroup *l = &G.lampGroups[g];
  float3 d = f3(l.c) - p;
  float r2 = dot(d, d) + .25f * l.R * l.R + .02f,
        fa = l.nn[0] * d.x * d.x + l.nn[1] * d.y * d.y + l.nn[2] * d.z * d.z +
             2 * (l.nn[3] * d.x * d.y + l.nn[4] * d.x * d.z + l.nn[5] * d.y * d.z);
  return l.ea * (sqrt(max(0.f, fa)) + .05f) * (max(0.f, dot(d, n) + .5f * l.R) + .02f) / (r2 * r2);
}
int lampCell(float3 p) {
  int3 c = int3(floor(p / 2)) - int3(G.lampLo[0], G.lampLo[1], G.lampLo[2]);
  int3 n = int3(G.lampN[0], G.lampN[1], G.lampN[2]);
  if (any(c < 0) || any(c >= n))
    return -1;
  int k = (c.z * n.y + c.y) * n.x + c.x;
  return G.lampStart[k] == G.lampStart[k + 1] ? -1 : k;
}
float lampSum(int k, float3 p, float3 n) {
  float s = 0;
  [loop] for (uint j = G.lampStart[k]; j < G.lampStart[k + 1]; j++) s += lampW(G.lampList[j], p, n);
  return s;
}
// Aiming at a moving vehicle's bounding box, see BoxAim in render.cpp. The 0.01% slack of the face test keeps
// 32-bit rounding from losing a sampled direction at an edge.
struct BoxAim {
  float3 o, lo, hi, w, A;
  float W;
  [mutating] void set(float3 o_, GMesh *M) {
    o = o_;
    lo = f3(M.lo);
    hi = f3(M.hi);
    W = 0;
    w = 0;
    float3 c = (lo + hi) * .5f, e = hi - lo;
    A = float3(e.y * e.z, e.z * e.x, e.x * e.y);
    float3 g = max(max(lo - o, o - hi), float3(0)), m = .5f * (g + abs(c - o));
    for (int k = 0; k < 3; k++)
      if (g[k] > 0) {
        int a = (k + 1) % 3, b = (k + 2) % 3;
        float r2 = g[k] * g[k] + m[a] * m[a] + m[b] * m[b];
        w[k] = min(2 * PI, A[k] * g[k] / (r2 * sqrt(r2)));
        W += w[k];
      }
  } float3 sample(float x, float u, float v) {
    x *= W;
    int k = 0;
    while (k < 2 && (x >= w[k] || w[k] <= 0)) {
      x -= w[k];
      k++;
    }
    while (k > 0 && w[k] <= 0)
      k--;
    int a = (k + 1) % 3, b = (k + 2) % 3;
    float3 q;
    q[k] = o[k] < lo[k] ? lo[k] : hi[k];
    q[a] = lerp(lo[a], hi[a], u);
    q[b] = lerp(lo[b], hi[b], v);
    return normalize(q - o);
  }
  float pdf(float3 d) {
    float t = -1;
    int k = -1;
    for (int i = 0; i < 3; i++)
      if (w[i] > 0) {
        float q = ((o[i] < lo[i] ? lo[i] : hi[i]) - o[i]) / (abs(d[i]) < 1e-12f ? 1e-12f : d[i]);
        if (q <= 0)
          return 0;
        if (q > t) {
          t = q;
          k = i;
        }
      }
    if (k < 0)
      return 0;
    float3 y = o + d * t, sl = (hi - lo) * 1e-4f;
    for (int i = 0; i < 3; i++)
      if (i != k && (y[i] < lo[i] - sl[i] || y[i] > hi[i] + sl[i]))
        return 0;
    return w[k] / W * t * t / (A[k] * abs(d[k]));
  }
};
float headPdf(float be, float mu) {
  float a = pow(1 + be, 1 - G.headP), b = pow(1 - be, 1 - G.headP);
  return be * (G.headP - 1) / (2 * PI * (b - a)) * pow(1 - be * mu, -G.headP);
}
float3 headSample(float be, float u, float v) {
  float a = pow(1 + be, 1 - G.headP), b = pow(1 - be, 1 - G.headP),
        mu = clamp((1 - pow(a + u * (b - a), 1 / (1 - G.headP))) / be, -1, 1),
        s = sqrt(max(0.f, 1 - mu * mu));
  return float3(mu, s * cos(2 * PI * v), s * sin(2 * PI * v));
}
struct Path {
  float3 p;
  float w;
  float3 d;
  S lamK, yw, thr;
  float3 litP, litN;
  float litPdf, litW, fpW, fpA, u0, dop;
  int litC;
  bool inside, delta, first, mirrored;
};
float3 sunSample(float a, float u) {
  float x = a * SUNOMC, st = sqrt(x * (2 - x)), q = 2 * PI * u;
  return normalize(local(f3(G.sun), float3(st * cos(q), st * sin(q), 1 - x)));
}

// ---------- path state
void put3(out float a[3], float3 v) {
  a[0] = v.x;
  a[1] = v.y;
  a[2] = v.z;
}
S lds(float a[8]) {
  return mk(float4(a[0], a[1], a[2], a[3]), float4(a[4], a[5], a[6], a[7]));
}
void puts(out float a[8], S v) {
  for (int i = 0; i < 4; i++) {
    a[i] = v.a[i];
    a[i + 4] = v.b[i];
  }
}
Path load(uint i) {
  GPath g = G.paths[i];
  Path P;
  P.p = f3(g.p);
  P.w = g.w;
  P.d = f3(g.d);
  P.u0 = g.u0;
  P.dop = g.dop;
  P.lamK = lam0(g.u0) * g.dop;
  P.thr = lds(g.thr);
  P.litP = f3(g.litP);
  P.litN = f3(g.litN);
  P.litPdf = g.litPdf;
  P.litW = g.litW;
  P.litC = g.litC;
  P.fpW = g.fpW;
  P.fpA = g.fpA;
  P.inside = (g.flags & 1) != 0;
  P.delta = (g.flags & 2) != 0;
  P.first = (g.flags & 4) != 0;
  P.mirrored = (g.flags & 8) != 0;
  P.yw = mk(0);
  return P;
}
void store(uint i, Path P) {
  GPath g;
  put3(g.p, P.p);
  g.w = P.w;
  put3(g.d, P.d);
  g.u0 = P.u0;
  puts(g.thr, P.thr);
  put3(g.litP, P.litP);
  g.litPdf = P.litPdf;
  g.litW = P.litW;
  put3(g.litN, P.litN);
  g.litC = P.litC;
  g.dop = P.dop;
  g.fpW = P.fpW;
  g.fpA = P.fpA;
  g.flags = (P.inside ? 1 : 0) | (P.delta ? 2 : 0) | (P.first ? 4 : 0) | (P.mirrored ? 8 : 0);
  G.paths[i] = g;
}
uint2 pixOf(uint i) {
  uint n = uint(pc.s1 - pc.s0), k = i / n, w = uint(pc.x1 - pc.x0);
  return uint2(uint(pc.x0) + k % w, uint(pc.y0) + k / w);
}
Rng rngOf(uint i) {
  uint2 px = pixOf(i);
  return Rng(mix32(uint(px.y * G.W + px.x) + 0x9E3779B9u * uint(G.seed)),
             uint(pc.s0) + i % uint(pc.s1 - pc.s0));
}
void push(int q, uint i) {
  uint k;
  InterlockedAdd(G.counts[q], 1u, k);
  G.queues[uint(q) * uint(pc.pool) + k] = i;
}
S ywOf(float u0) {
  S l = lam0(u0), y;
  for (int i = 0; i < 4; i++) {
    float3 c = cmf(l.a[i]), e = cmf(l.b[i]);
    float a = l.a[i], b = l.b[i], a2 = a * a, b2 = b * b;
    y.a[i] = (c.y + .3f * c.x + .2f * c.z) / (a2 * a2 * a);
    y.b[i] = (e.y + .3f * e.x + .2f * e.z) / (b2 * b2 * b);
  }
  return y;
}
float3 xyzOf(float u0, S v) {
  float3 r = 0;
  S l = lam0(u0);
  [loop] for (int i = 0; i < N; i++) {
    float x = comp(l, i), x2 = x * x;
    r += cmf(x) * (683 * LK / (x2 * x2 * x) * (LMAX - LMIN) / N * comp(v, i));
  }
  return r;
}
void addTo(uint i, float u0, bool direct, S v) {
  if (!(maxc(v) > 0))
    return;
  float3 x = xyzOf(u0, v);
  if (!all(abs(x) < 1e30f))
    return;
  GRes *r = &G.res[i];
  if (direct) {
    r.xyz[0] += x.x;
    r.xyz[1] += x.y;
    r.xyz[2] += x.z;
  } else {
    r.xyzI[0] += x.x;
    r.xyzI[1] += x.y;
    r.xyzI[2] += x.z;
  }
}
void pushShadow(uint i, float3 p, float w, float3 d, float smax, float dop, S thr, bool direct) {
  uint k;
  InterlockedAdd(G.counts[6], 1u, k);
  GShadow s;
  put3(s.p, p);
  s.w = w;
  put3(s.d, d);
  s.smax = smax;
  puts(s.thr, thr);
  s.dop = dop;
  s.path = i | (direct ? 0x80000000u : 0);
  G.shadows[k] = s;
}

#ifdef GRAV
float3 seen(uint i, Path P, out Hit h) {
  GHit g = G.hits[i];
  h = {};
  h.mv = g.mv;
  h.prim = g.prim;
  h.uv = float2(g.u, g.v);
  float3 de;
  arcHit(P.p, P.d, arc(P.p, P.d, G.march[i], P.first), g.s, h, de);
  return de;
} // the hit again; returns the direction the light has there
float zAt(Hit h) {
  return G.gNoShift != 0 ? 1 : zf(h.p.z);
}
#else
bool sameHit(uint i, Path P, out Hit h) {
  GHit g = G.hits[i];
  h = {};
  h.s = g.s;
  h.mv = g.mv;
  h.prim = g.prim;
  h.uv = float2(g.u, g.v);
  h.p = P.p + P.d * g.s;
  h.w = P.w - g.s;
  if (g.mv >= 0) {
    GMover *m = &G.movers[g.mv];
    float3 q = toL(m, P.p - float3(m.px, m.py, m.pz)), k = toL(m, P.d);
    float f = m.gam * (1 + m.beta * k.x), t1 = g.s * f;
    h.tau = m.tauA + m.gam * (P.w - m.beta * q.x) / G.C - t1 / G.C;
    h.ob = float3(m.gam * (q.x - m.beta * P.w), q.y, q.z) + float3(m.gam * (k.x + m.beta), k.y, k.z) * g.s;
  }
  return g.mv != -2;
}
float3 seen(uint i, Path P, out Hit h) {
  sameHit(i, P, h);
  return P.d;
}
float zAt(Hit h) {
  return 1;
}
#endif
// Glass panes: reflect or pass straight on. False when the path ends.
bool shadeGlass(uint i, inout Path P) {
  const int dep = pc.dep, qd = 10 + 16 * dep;
  Rng rng = rngOf(i);
  rng.at(qd);
  bool toL0 = dep == 0 || P.first;
  S thr = P.thr, lamK = P.lamK, add = mk(0);
  Hit h;
  float3 de = seen(i, P, h);
  P.fpW += P.fpA * h.s;
  Surf s;
  surf(h, s, P.fpW, de);
  bool mv = h.mv >= 0;
  GMover *m1 = &G.movers[max(h.mv, 0)];
  float g1 = 1, g2 = 1;
  float3 dl = de;
  if (mv)
    dl = boost(toL(m1, de), s.b1, g1);
  float3 dm = boost(dl, s.b2, g2);
  float gt = g1 * g2;
  float3 n = s.n, ng = s.ng;
  S lm = lamK * (1 / gt);
  if (GR)
    lm = lm * zAt(h);
  tilt(s.b2, n, ng);
  float3 wo = -dm;
  if (dot(ng, wo) < 0) {
    ng = -ng;
    n = -n;
  }
  {
    float lo = .25f * dot(ng, wo) + .005f, c = dot(n, wo);
    if (c < lo)
      n = normalize(n + wo * (lo - c));
  }
  GMat *m = s.m;
  Bs b;
  b.m = m;
  b.n = n;
  b.ng = ng;
  b.a = max(.012f, s.rough * s.rough);
  float3 ngL = s.ng;
  if (dot(ngL, dl) > 0)
    ngL = -ngL;
  float3 offW = mv ? toW(m1, ngL) : ngL;
  if (mv && m1.anim != 0)
    offW *= 8;
  float c = abs(dot(n, wo)), F = fres(c, m.ior), R = 2 * F / (1 + F), pr = max(.1f, R);
  S gT = glassT(m, lm);
  add = thr * rsub(1, gT) * bb(lm, m.T) * (1 - R);
  addTo(i, P.u0, toL0, add);
  bool sunHere = !GR && (P.delta || dep == 0) &&
                 m.sss <= 0; // the sun mirrored in the pane is sampled directly, see radiance()
  if (sunHere) {
    float3 dn = f3(G.sun);
    float x1 = 1, x2;
    float3 wl = mv ? boost(toL(m1, dn), s.b1, x1) : dn, wi = normalize(boost(wl, s.b2, x2));
    float gg = x1 * x2, ni = dot(n, wi), no = dot(n, wo);
    if (ni > 1e-4f && no > 1e-4f) {
      float3 hh = normalize(wo + wi), cx = cross(n, hh);
      float ps, q = ggx(.012f * .012f, dot(n, hh), dot(cx, cx), no, ni, ps), Fh = fres(dot(wo, hh), m.ior);
      q *= 2 * Fh / (1 + Fh);
      if (q > 1e-5f) {
        S tr = thr * nSun(lm * gg) * (q * SUNOM / (gg * gg));
        if (maxc(tr) > 0)
          pushShadow(i, h.p + offW * 2e-4f, h.w, dn, 1e4f, P.dop / gt * gg, tr, true);
      }
    }
  }
  bool rf = rng.u() < pr;
  if (!rf && !mv)
    P.inside = !P.inside;
  if (rf) {
    P.litC = -1;
    P.mirrored = P.mirrored || sunHere;
    P.thr = thr * (R / pr);
    float3 wi = dm - n * (2 * dot(dm, n));
    float x1, x2;
    float3 q = boost(wi, -s.b2, x1);
    q = boost(q, -s.b1, x2);
    P.dop *= 1 / (gt * x1 * x2);
    P.d = normalize(mv ? toW(m1, q) : q);
    P.p = h.p + offW * 2e-4f;
    P.w = h.w;
  } else {
    P.thr = thr * gT * ((1 - R) / (1 - pr));
    if (!(maxc(P.thr) > 1e-7f))
      return false;
    P.d = de;
    P.p = h.p + de * 2e-4f;
    P.w = h.w - 2e-4f;
  }
  return dep + 1 < G.maxDepth;
}

// Everything else: emission, direct sun and lamps, next direction. LAMPS: the full version, for rooms with
// lamps and for skin; the plain one needs no rays of its own and runs faster.
bool shadeSurf<let LAMPS : bool>(uint i, inout Path P) {
  const int dep = pc.dep, qd = 10 + 16 * dep;
  Rng rng = rngOf(i);
  rng.at(qd);
  bool toL0 = dep == 0 || P.first;
  S thr = P.thr, lamK = P.lamK, add = mk(0);
  Hit h;
  float3 de = seen(i, P, h);
  P.fpW += P.fpA * h.s;
  Surf s;
  surf(h, s, P.fpW, de);
  bool mv = h.mv >= 0;
  GMover *m1 = &G.movers[max(h.mv, 0)];
  float g1 = 1, g2 = 1;
  float3 dl = de;
  if (mv)
    dl = boost(toL(m1, de), s.b1, g1);
  float3 dm = boost(dl, s.b2, g2);
  float gt = g1 * g2;
  float3 n = s.n, ng = s.ng;
  S lm = lamK * (1 / gt);
  if (GR)
    lm = lm * zAt(h);
  tilt(s.b2, n, ng);
  float3 wo = -dm;
  if (dot(ng, wo) < 0) {
    ng = -ng;
    n = -n;
  }
  {
    float lo = .25f * dot(ng, wo) + .005f, c = dot(n, wo);
    if (c < lo)
      n = normalize(n + wo * (lo - c));
  }
  GMat *m = s.m;
  Bs b;
  b.m = m;
  b.n = n;
  b.ng = ng;
  b.a = max(.012f, s.rough * s.rough);
  float3 ngL = s.ng;
  if (dot(ngL, dl) > 0)
    ngL = -ngL;
  float3 offW = mv ? toW(m1, ngL) : ngL;
  if (mv && m1.anim != 0)
    offW *= 8;
  bsPrep(b, wo, s.c, lm);
  if (P.first) {
    float4 x, y, z;
    float3 A = 0;
    basis(lamK.a, x, y, z);
    A += float3(dot(b.alb.a, z), dot(b.alb.a, y), dot(b.alb.a, x));
    basis(lamK.b, x, y, z);
    A += float3(dot(b.alb.b, z), dot(b.alb.b, y), dot(b.alb.b, x));
    put3(G.res[i].alb, A / N * float3(2.4f, 3.6f, 3.1f));
    put3(G.res[i].nrm, mv ? toW(m1, s.n) : s.n);
    P.first = false;
  }
  {
    S em = bb(lm, m.T);
    if (m.type == EMIT) {
      float wLit = 1;
      if (LAMPS && P.litC >= 0 && !mv) {
        int id = G.lampId[h.prim];
        if (id >= 0) {
          GLamp *l = &G.lamps[id];
          bool near = false;
          [loop] for (uint j = G.lampStart[P.litC]; j < G.lampStart[P.litC + 1]; j++) near =
              near || G.lampList[j] == uint(l.grp);
          if (near) {
            float3 q = h.p - P.litP;
            float r2 = dot(q, q);
            float pl = lampW(l.grp, P.litP, P.litN) / P.litW * r2 /
                       (G.lampGroups[l.grp].area * max(1e-6f, abs(dot(q, f3(l.n))) / sqrt(r2)));
            wLit = P.litPdf / (P.litPdf + pl);
          }
        }
      }
      float k = h.w >= (m.from - G.tau0Static) * G.C && h.w < (m.until - G.tau0Static) * G.C
                    ? m.power * s.emScale * wLit
                    : 0;
      if (m.exp_ > 0)
        k *= pow(max(0.f, dot(n, wo)), m.exp_);
      if (m.led != 0) {
        S x = (lm + (-m.ledL)) * (1 / m.ledW);
        em = em * b.ab + mk(exp(-.5f * x.a * x.a), exp(-.5f * x.b * x.b)) * (k * bb(m.ledL, 5778));
      } else
        em = em * b.ab + bb(lm, m.emT) * k;
    } else
      em = em * b.ab;
    add = thr * em;
  }
  addTo(i, P.u0, toL0, add);
  if (dep + 1 >= G.maxDepth)
    return false;
  toL0 = dep == 0;
  P.yw = ywOf(P.u0);
  float dm_ = P.dop / gt;
  if ((LAMPS || GR) && m.sss > 0) {
    rng.at(qd + 12);
    sssMove(h, s, b, lm, thr, rng, P.fpW);
    n = b.n;
    ng = b.ng;
    offW = mv ? toW(m1, s.ng) : s.ng;
    if (dot(s.ng, ngL) < 0)
      offW = -offW;
    if (mv && m1.anim != 0)
      offW *= 8;
  }
#define LEAVE(w) (h.p + offW * (dot(ng, w) > 0 ? 2e-4f : -2e-4f))
  float3 eo = LEAVE(ng);
  {
    rng.at(qd + 2);
    float a = rng.u();
    float u = rng.u();
    float3 dn = sunSample(a, u);
    float om = SUNOM;
#ifdef GRAV
    {
      float k = (eo.z - G.gEye + G.gZ0) / G.gTop, ce = length(dn.xy), se = dn.z, c2 = k * ce,
            s2 = sqrt(max(1e-9f, 1 - c2 * c2));
      dn = normalize(float3(dn.xy * k, s2));
      om *= k * k * se / s2;
    }
#endif
    float x1 = 1, x2;
    float3 wl = mv ? boost(toL(m1, dn), s.b1, x1) : dn, wi = boost(wl, s.b2, x2);
    float gg = x1 * x2;
    S f;
    float pdf;
    bsEval(b, wo, wi, f, pdf);
    if (maxc(f) > 0) {
      S lk = lm * gg;
      if (GR)
        lk = lk * (G.gSky / zAt(h));
      S tr = thr * f * nSun(lk) * (om / (gg * gg));
      if (maxc(tr) > 0)
        pushShadow(i, LEAVE(wi), h.w, dn, 1e4f, dm_ * gg, tr, toL0);
    }
#ifndef GRAV
    // sunlight thrown back by the windows, see radiance(). The way to the pane is tested against everything
    // at rest here, against moving bodies by a second shadow ray.
    float tw = (eo.y * G.winSg - G.winY) / max(1e-6f, abs(G.sun[1]));
    if (dep < 3 && G.winTop > 0 && tw > 0 && eo.z + tw * G.sun[2] < G.winTop) {
      float3 ds = dn;
      float ph = 14 * PI * u, rr = .0047f * sqrt(-2 * log(max(1e-6f, 1 - a)));
      float3 nw = normalize(float3(rr * cos(ph), G.winSg, rr * sin(ph))),
             mr = normalize(ds - nw * (2 * dot(ds, nw)));
      float y1 = 1, y2;
      float3 wl2 = mv ? boost(toL(m1, mr), s.b1, y1) : mr, wi2 = boost(wl2, s.b2, y2);
      float g2_ = y1 * y2;
      S fw;
      float pw;
      bsEval(b, wo, wi2, fw, pw);
      if (maxc(fw) > 0) {
        S tr = thr * fw * nSun(lm * g2_) * (SUNOM / (g2_ * g2_));
        if (maxc(tr) > 0) {
          uint k, l;
          InterlockedAdd(G.counts[6], 2u, k);
          GShadow q;
          put3(q.p, LEAVE(mr));
          q.w = h.w;
          put3(q.d, mr);
          q.smax = 1e4f;
          puts(q.thr, mk(1));
          q.dop = dm_ * g2_;
          q.path = i | 0x20000000u;
          G.shadows[k + 1] = q;
          put3(q.d, ds);
          puts(q.thr, tr);
          q.path = i | 0x40000000u | (toL0 ? 0x80000000u : 0);
          G.shadows[k] = q;
          InterlockedAdd(G.counts[48], 1u, l);
          G.queues[6 * uint(pc.pool) + l] = k;
        }
      }
    } // finished in pane()
#endif
  }
  P.litC = -1;
  if (LAMPS && P.inside && !mv && G.lampN[0] > 0 && (P.litC = lampCell(eo)) >= 0) {
    rng.at(qd + 8);
    float W0 = lampSum(P.litC, eo, n);
    P.litW = W0;
    P.litP = eo;
    P.litN = n;
    float x = rng.u() * W0, wj = 0;
    uint j = G.lampStart[P.litC], e = G.lampStart[P.litC + 1];
    [loop] for (;;) {
      wj = lampW(G.lampList[j], eo, n);
      if (!(x > wj && j + 1 < e))
        break;
      x -= wj;
      j++;
    }
    GLampGroup *lg = &G.lampGroups[G.lampList[j]];
    float ar = rng.u() * lg.area;
    int lo = lg.a, hi = lg.b - 1;
    [loop] while (lo < hi) {
      int md = (lo + hi) / 2;
      if (G.lamps[md].cum < ar)
        lo = md + 1;
      else
        hi = md;
    }
    GLamp *l = &G.lamps[lo];
    rng.at(qd + 10);
    float a = sqrt(rng.u()), c = rng.u();
    float3 q = f3(l.p) + f3(l.a) * (1 - a) + f3(l.b) * (a * c) - eo;
    float r = length(q);
    float3 w = q / r;
    S f;
    float pb;
    bsEval(b, wo, w, f, pb);
    float pl = wj / W0 * r * r / (lg.area * max(1e-6f, abs(dot(w, f3(l.n)))));
    if (pb > 0) {
      S tr = thr * f * bb(lm, l.emT) * (l.power / (pl + pb));
      if (maxc(tr) > 0)
        pushShadow(i, LEAVE(w), h.w, w, r - 2e-3f, dm_, tr, toL0);
    }
  }

  // next direction: BSDF sampling mixed with aiming at strongly Doppler-boosted vehicles and, on moving
  // bodies, with the direction of motion
  float im[32];
  float W = 0;
  int nb = GR ? 0 : G.nBright;
  float3 nw = mv ? toW(m1, s.n) : n;
  S ty = thr * P.yw;
#define BOX(j)                                                                                               \
  GMover *k = &G.movers[G.bright[j]];                                                                        \
  GMesh *bm = &G.meshes[k.mesh];                                                                             \
  float3 q = toL(k, eo - float3(k.px, k.py, k.pz));                                                          \
  BoxAim bx;                                                                                                 \
  bx.set(float3(k.gam *(q.x - k.beta * h.w), q.y, q.z), bm);
  [loop] for (int j = 0; j < nb; j++) {
    im[j] = 0;
    if (int(G.bright[j]) == h.mv)
      continue;
    BOX(j) if (bx.o.x < bx.lo.x - .5f || !(bx.W > 0)) continue;
    float x;
    float3 dW = toW(k, boost(normalize(f3(k.front) - bx.o), float3(-k.beta, 0, 0), x));
    float boo = 1 / x;
    if (boo > .8f)
      continue;
    float cw = dot(nw, dW);
    if (!mv && b.pt <= 0 && cw < -.2f && bx.W < .5f)
      continue;
    float *gl = G.glow + (G.bright[j] + 1) * GLN;
    float s_ = ty.a.y * glLook(gl, lamK.a.y / boo) + ty.a.w * glLook(gl, lamK.a.w / boo) +
               ty.b.y * glLook(gl, lamK.b.y / boo) + ty.b.w * glLook(gl, lamK.b.w / boo);
    float v = s_ * min(2 * PI, bx.W) * boo * boo * (.15f + (b.pt > 0 ? abs(cw) : max(0.f, cw)));
    if (v > 0) {
      im[j] = v;
      W += v;
    }
  }
  float pcn = 0;
  if (W > 0) {
    float *gl = G.glow;
    float Wa = ty.a.y * glLook(gl, lamK.a.y) + ty.a.w * glLook(gl, lamK.a.w) + ty.b.y * glLook(gl, lamK.b.y) +
               ty.b.w * glLook(gl, lamK.b.w);
    float q = sqrt(G.aimK * W);
    pcn = min(.6f, q / (q + sqrt(max(0.f, Wa))));
  }
  float phd = !GR && mv && m1.beta > .3f && (b.pt > 0 || s.n.x > -.7f) ? G.headW * (1 - pcn) : 0;
  float3 wi, dn;
  rng.at(qd + 4);
  float us = rng.u();
  rng.at(qd + 6);
#ifdef GRAV
  const float gk = zf(eo.z) * G.gZ0 / G.gTop;
  const float pu =
      gk < .9f && (b.pt > 0 || nw.z > -.1f) ? G.upK : 0; // light from overhead, see radiance() in render.cpp
  if (pu > 0 && us < pu) {
    float x = 2 * us / pu, q = 2 * PI * rng.u();
    float st = x < 1 ? gk * sqrt(x) : pow(gk, 2 - x);
    dn = float3(st * cos(q), st * sin(q), sqrt(max(0.f, 1 - st * st)));
    float a1 = 1, a2;
    float3 wl = mv ? boost(toL(m1, dn), s.b1, a1) : dn;
    wi = normalize(boost(wl, s.b2, a2));
  } else
#endif
      if (us < pcn) {
    float x = us / pcn * W;
    int j = 0, last = 0;
    [loop] for (; j < nb; j++) {
      if (im[j] <= 0)
        continue;
      last = j;
      if (x <= im[j])
        break;
      x -= im[j];
    }
    j = last;
    BOX(j) float uu = rng.u(), vv = rng.u(), x0;
    dn =
        normalize(toW(k, boost(bx.sample(clamp(x / im[j], 0, .999999f), uu, vv), float3(-k.beta, 0, 0), x0)));
    float a1 = 1, a2;
    float3 wl = mv ? boost(toL(m1, dn), s.b1, a1) : dn;
    wi = normalize(boost(wl, s.b2, a2));
  } else if (us < pcn + phd) {
    float uu = rng.u(), vv = rng.u(), a2;
    wi = normalize(boost(headSample(m1.beta, uu, vv), s.b2, a2));
  } else
    wi = bsSample(b, wo, rng);
  S f;
  float pdf;
  bsEval(b, wo, wi, f, pdf);
  P.litPdf = pdf;
  float x1, x2;
  float3 qm = boost(wi, -s.b2, x1);
  {
    float3 q = boost(qm, -s.b1, x2);
    dn = normalize(mv ? toW(m1, q) : q);
  }
  float gg = 1 / (x1 * x2);
  if (pcn > 0 || phd > 0) {
    float pg = 0;
    if (pcn > 0)
      [loop] for (int j = 0; j < nb; j++) {
        if (im[j] <= 0)
          continue;
        BOX(j) float x;
        float3 c = boost(toL(k, dn), float3(k.beta, 0, 0), x);
        pg += im[j] / W * bx.pdf(c) / (x * x);
      }
    pdf = (1 - pcn - phd) * pdf + pcn * pg * gg * gg;
    if (phd > 0)
      pdf += phd * headPdf(m1.beta, qm.x / length(qm)) / (x1 * x1);
  }
#ifdef GRAV
  if (pu > 0) {
    float s2 = dot(dn.xy, dn.xy);
    pdf = (1 - pu) * pdf + (dn.z <= 0 ? 0
                                      : pu * gg * gg * .5f * dn.z / PI *
                                            (s2 < gk * gk ? 1 / (gk * gk) : 1 / (2 * s2 * log(1 / gk))));
  }
#endif
  if (!(pdf > 1e-12f))
    return false;
  P.fpA = max(P.fpA, min(.3f, .5f / sqrt(pdf)));
  thr = thr * f * (1 / pdf);
  P.dop = dm_ * gg;
  float mx = maxc(thr);
  if (!(mx > 0) || !finite(mx))
    return false;
  if (dep >= 2) {
    S l = lam0(P.u0) * P.dop, t = thr * P.yw;
    float q = 0;
    [loop] for (int k = 0; k < N; k++) q += comp(t, k) * glLook(G.glow, comp(l, k));
    float pr = clamp(q * G.rrK, .05f, 1);
    rng.at(qd + 5);
    if (rng.u() >= pr)
      return false;
    thr = thr * (1 / pr);
  } // roulette on the light the path may still find at its shifted wavelengths
  P.thr = thr;
  P.d = dn;
  P.p = LEAVE(wi);
  P.w = h.w;
  P.delta = false;
  return true;
}
// ---------- camera
float3 camdir(float x, float y) {
  float sx = 2 * x / G.W - 1, sy = 1 - 2 * y / G.H;
  float3 fw = f3(G.fw), rt = f3(G.rt), up = f3(G.up);
  if (G.fish != 0) {
    float a = sy * G.H / G.W, r = sqrt(sx * sx + a * a), th = min(PI, r * G.fov / 2);
    float3 q = r > 1e-9f ? rt * (sx / r) + up * (a / r) : float3(0);
    return normalize(fw * cos(th) + q * sin(th));
  }
  return normalize(fw + rt * (sx * G.tx) + up * (sy * G.ty + G.shy * G.ty));
}
void lens(inout float3 p, inout float w, inout float3 d, float lx, float ly) {
  float3 F = d * (G.fish != 0 ? G.focus : G.focus / max(.05f, dot(d, f3(G.fw)))),
         l = f3(G.rt) * lx + f3(G.up) * ly, k = F - l;
  float kl = length(k);
  w += dot(l, l - 2 * F) / (kl + length(F));
  p += l;
  d = k / kl;
}
void camera(uint2 px, int s, float3 ul, out Rng r, out float3 p, out float w, out float3 d) {
  uint idx = uint(px.y * G.W + px.x);
  r = Rng(mix32(idx + 0x9E3779B9u * uint(G.seed)), uint(s));
  float jx = r.u(), jy = r.u();
  d = camdir(px.x + jx, px.y + jy);
  p = f3(G.cam);
  w = 0;
  if (G.shutW > 0)
    w = G.shutW * (frac1(ul.x + frac1(s * .6180339887f)) - .5f);
  if (G.lensR > 0) {
    float rr = G.lensR * sqrt(frac1(ul.y + frac1(s * .7548776662f))),
          ph = 2 * PI * frac1(ul.z + frac1(s * .5698402910f));
    lens(p, w, d, rr * cos(ph), rr * sin(ph));
  }
}
uint64_t pixId(uint2 px) {
  return G.idBase + uint64_t(px.y) * uint64_t(G.W) + uint64_t(px.x) + 1ull;
}
float3 pixU(uint2 px) {
  Rng64 q = Rng64(pixId(px) ^ (0x5bd1e995ull << 32));
  float a = q.pr(), b = q.pr();
  return float3(a, b, q.pr());
}
// ---------- stages. A batch of paths moves on together: trace all, sort by kind of surface, shade, trace the
// shadow rays, repeat.
#define QUEUE(q)                                                                                             \
  uint i;                                                                                                    \
  {                                                                                                          \
    if (id.x >= G.counts[q])                                                                                 \
      return;                                                                                                \
    i = G.queues[uint(q) * uint(pc.pool) + id.x];                                                            \
  }
[shader("compute")][numthreads(64, 1, 1)] void gen(uint3 id : SV_DispatchThreadID) {
  uint i = id.x, n = uint(pc.s1 - pc.s0) * uint(pc.x1 - pc.x0) * uint(pc.y1 - pc.y0);
  if (i == 0) {
    G.counts[0] = n;
    for (int k = 1; k < 8; k++)
      G.counts[k] = 0;
  }
  if (i >= n)
    return;
  uint2 px = pixOf(i);
  Path P = {};
  Rng r;
  float3 p, d;
  float w;
  camera(px, pc.s0 + int(i % uint(pc.s1 - pc.s0)), pixU(px), r, p, w, d);
  r.at(8);
  P.p = p;
  P.w = w;
  P.d = d;
  P.u0 = r.u();
  P.dop = 1;
  P.thr = mk(1);
  P.litC = -1;
  P.fpA = G.pixA;
  P.delta = true;
  P.first = true;
  store(i, P);
  GRes z = {};
  G.res[i] = z;
  G.queues[i] = i;
}[shader("compute")][numthreads(1, 1, 1)] void prep(uint3 id : SV_DispatchThreadID) {
  uint *c = G.counts;
  const uint M = uint(G.pairN);
  uint a[3] = {c[7], c[44], c[40]};
  for (int k = 0; k < 3; k++) {
    const uint L = k == 2 ? 3 * M : M;
    if (a[k] > L) {
      c[32] += a[k] - L;
      a[k] = L;
    }
    if ((pc.s0 & (0x100 << k)) != 0)
      c[33 + (k == 2 ? 3 : k == 1 ? 4 : 0)] += a[k];
    if ((pc.s0 & 0x80) != 0)
      a[k] = 0;
  }
  c[7] = a[0];
  c[44] = a[1];
  c[40] = a[2];
  for (int k = 0; k < 8; k++) {
    if ((pc.s0 >> k & 1) != 0)
      c[k] = 0;
    c[8 + k * 3] = (c[k] + 63) / 64;
    c[9 + k * 3] = 1;
    c[10 + k * 3] = 1;
  }
  c[45] = (a[1] + 63) / 64;
  c[46] = c[47] = 1;
  c[41] = (a[2] + 63) / 64;
  c[42] = c[43] = 1;
  if ((pc.s0 & 0x800) != 0)
    c[48] = 0;
  c[49] = (c[48] + 63) / 64;
  c[50] = c[51] = 1;
}
// Tracing in steps, so that rays needing much work do not hold up their neighbours: everything at rest; then
// each (ray, rigid body) pair by itself; then, for animated bodies, each interval between two poses that the
// ray may meet; then the nearest. The list of pairs has three parts: rigid (word 7), animated (44), intervals
// (40, three times as long).
void pairUp(uint i, float3 p, float w, float3 d, float smax) {
  [loop] for (int base = 0; base < G.nGo; base += 32) {
    uint mask = near(p, w, d, smax, base, min(32, G.nGo - base));
    if (mask == 0)
      continue;
    uint an = mask & G.goAnim[base >> 5], ri = mask & ~an, k = 0, l = 0;
    if (ri != 0)
      InterlockedAdd(G.counts[7], countbits(ri), k);
    if (an != 0)
      InterlockedAdd(G.counts[44], countbits(an), l);
    [loop] while (mask != 0) {
      uint b = firstbitlow(mask);
      mask &= mask - 1;
      bool A = (an >> b & 1) != 0;
      uint x;
      if (A)
        x = l++;
      else
        x = k++;
      if (x < uint(G.pairN)) {
        GPair q;
        q.ray = i;
        q.mv = int(G.going[base + int(b)]);
        q.s = -1;
        q.prim = 0;
        q.u = q.v = 0;
        G.pairs[A ? x + uint(G.pairN) : x] = q;
      }
    }
  }
}
[shader("compute")][numthreads(64, 1, 1)] void ptrace(uint3 id : SV_DispatchThreadID) {
  QUEUE(pc.dep & 1) GPath *g = &G.paths[i];
  Hit h = {};
  h.s = 1e4f;
  h.mv = -2;
  Shade sh = newShade(mk(1));
  float3 p = f3(g.p), d = f3(g.d);
  hitRest<false>(p, g.w, d, h, sh);
  GHit o;
  o.s = h.s;
  o.mv = h.mv;
  o.prim = h.prim;
  o.u = h.uv.x;
  o.v = h.uv.y;
  G.hits[i] = o;
  pairUp(i, p, g.w, d, h.s);
}[shader("compute")][numthreads(64, 1, 1)] void pbody(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[7])
    return;
  GPair *q = &G.pairs[id.x];
  uint i = q.ray;
  GPath *g = &G.paths[i];
  Hit h = {};
  h.s = G.hits[i].s;
  h.mv = -2;
  Shade sh = newShade(mk(1));
  if (!hitMover<false, true>(q.mv, f3(g.p), g.w, f3(g.d), h, mk(1), sh))
    return;
  q.s = h.s;
  q.prim = h.prim;
  q.u = h.uv.x;
  q.v = h.uv.y;
  InterlockedMin(*(uint *)&G.hits[i].s, asuint(h.s));
} // distances are positive, so their bit patterns sort like the numbers
[shader("compute")][numthreads(64, 1, 1)] void pnear(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[pc.s0 != 0 ? 40 : 7])
    return;
  GPair q = G.pairs[id.x + (pc.s0 != 0 ? 2 * uint(G.pairN) : 0)];
  if (q.s < 0 || q.s != G.hits[q.ray].s)
    return;
  GHit o;
  o.s = q.s;
  o.mv = q.mv;
  o.prim = q.prim;
  o.u = q.u;
  o.v = q.v;
  G.hits[q.ray] = o;
}
// The ray of an animated pair in the body's frame; pc.s1: 0 light path, 1 shadow ray
struct BRay {
  float3 o, d;
  float f, tauA, smax, dop;
  uint path;
  bool on;
};
BRay bodyRay(GPair q) {
  float3 p, d;
  float w;
  BRay r;
  r.on = true;
  r.dop = 1;
  r.path = q.ray;
  if (pc.s1 == 0) {
    GPath *g = &G.paths[q.ray];
    p = f3(g.p);
    w = g.w;
    d = f3(g.d);
    r.smax = G.hits[q.ray].s;
  } else {
    GShadow *s = &G.shadows[q.ray];
    p = f3(s.p);
    w = s.w;
    d = f3(s.d);
    r.smax = s.smax;
    r.dop = s.dop;
    r.path = s.path & 0x1fffffffu;
    r.on = r.dop != 0;
  }
  GMover *m = &G.movers[q.mv];
  float3 a = toL(m, p - float3(m.px, m.py, m.pz)), k = toL(m, d);
  r.f = m.gam * (1 + m.beta * k.x);
  r.tauA = m.tauA + m.gam * (w - m.beta * a.x) / G.C;
  r.o = float3(m.gam * (a.x - m.beta * w), a.y, a.z);
  r.d = float3(m.gam * (k.x + m.beta), k.y, k.z) / r.f;
  return r;
}
// Does the stretch t0..te of a ray come near anything of the body in this interval? Tested layer by layer,
// see addMesh in gpu.h; never says no when there is something.
bool inSlabs(GMesh *M, int s, float3 o, float3 d, float3 ik, float t0, float te) {
  const int K = M.whole != 0 ? 1 : M.nT - 1;
  const float z0 = M.segBox[s * 6 + 2], dz = (M.segBox[s * 6 + 5] - z0) / NSLAB, za = o.z + d.z * t0,
              zb = o.z + d.z * te;
  float4 *L = (float4 *)(M.segBox + K * 6 + s * NSLAB * 4);
  const int a = clamp(int(floor((min(za, zb) - z0) / dz - .01f)), 0, NSLAB - 1),
            b = clamp(int(floor((max(za, zb) - z0) / dz + .01f)), 0, NSLAB - 1);
  [loop] for (int i = a; i <= b; i++) {
    float4 q = L[i];
    float3 u = (float3(q.xy, z0 + (i - .01f) * dz) - o) * ik,
           v = (float3(q.zw, z0 + (i + 1.01f) * dz) - o) * ik, l = min(u, v), h = max(u, v);
    if (q.x <= q.z && max(max(l.x, l.y), max(l.z, t0 - 1e-4f)) <= min(min(h.x, h.y), min(h.z, te + 1e-4f)))
      return true;
  }
  return false;
}
[shader("compute")][numthreads(64, 1, 1)] void psplit(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[44])
    return;
  const uint N0 = uint(G.pairN);
  GPair q = G.pairs[id.x + N0];
  BRay r = bodyRay(q);
  if (!r.on)
    return;
  GMover *m = &G.movers[q.mv];
  GMesh *M = &G.meshes[m.mesh];
  float3 ik = 1 / (r.d + 1e-9f), a0 = (f3(m.blo) - r.o) * ik, a1 = (f3(m.bhi) - r.o) * ik, lo = min(a0, a1),
         hi = max(a0, a1);
  float a = max(max(lo.x, lo.y), max(lo.z, 0)), b = min(min(min(hi.x, hi.y), hi.z), r.smax * r.f);
  if (!(b > a))
    return;
  const int K = M.nT - 1;
  float pk = m.period / K;
  int sg = M.whole != 0 ? 0 : int(ceil((r.tauA - a / G.C) / pk)) - 1;
  float ta = a;
  [loop] for (int it = 0; it < 200 && ta < b; it++, sg--) {
    float tb = min(b, (r.tauA - sg * pk) * G.C);
    if (it == 199 || M.whole != 0)
      tb = b;
    if (tb <= ta)
      continue;
    int s = sg % K;
    if (s < 0)
      s += K;
    float3 c0 = (ld3(M.segBox, s * 2) - r.o) * ik, c1 = (ld3(M.segBox, s * 2 + 1) - r.o) * ik,
           l = min(c0, c1), h = max(c0, c1);
    float t0 = max(max(l.x, l.y), max(l.z, ta)), te = min(min(h.x, h.y), min(h.z, tb));
    if (t0 <= te && inSlabs(M, s, r.o, r.d, ik, t0, te)) {
      uint k;
      InterlockedAdd(G.counts[40], 1u, k);
      if (k < 3 * N0) {
        q.s = -1;
        q.prim = sg;
        q.u = t0;
        q.v = te;
        G.pairs[k + 2 * N0] = q;
      }
    }
    ta = tb;
  }
}
// one interval; the hit's distance goes to q.s, still along the ray in the street frame
bool interval<let SH : bool>(inout GPair q, BRay r, S lamK, inout Shade sh) {
  GMover *m = &G.movers[q.mv];
  GMesh *M = &G.meshes[m.mesh];
  const int K = M.nT - 1;
  float pk = m.period / K, t0 = q.u, te = min(q.v, r.smax * r.f), t1 = te;
  if (!(t0 <= te))
    return false;
  int s = q.prim % K;
  if (s < 0)
    s += K;
  if (SH)
    sh.lam = lamK * (1 / r.f);
  int pr = -1;
  float2 uv = 0;
  bool ok = M.whole != 0 ? hitSlow<SH>(M, r.o, r.d, t0, te, t1, pr, uv, r.tauA, m.period, m.om, sh)
                         : hitSeg<SH>(M, s, r.o, r.d, t0, te, saturate((r.tauA - t0 / G.C) / pk - q.prim),
                                      1 / (pk * G.C), t1, pr, uv, r.tauA, m.om, sh);
  if (!ok)
    return false;
  q.s = t1 / r.f;
  q.prim = pr;
  q.u = uv.x;
  q.v = uv.y;
  return true;
}
[shader("compute")][numthreads(64, 1, 1)] void pseg(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[40])
    return;
  GPair *x = &G.pairs[id.x + 2 * uint(G.pairN)];
  GPair q = *x;
  BRay r = bodyRay(q);
  Shade sh = newShade(mk(1));
  if (!interval<false>(q, r, mk(1), sh) || !(q.s < r.smax))
    return;
  *x = q;
  InterlockedMin(*(uint *)&G.hits[q.ray].s, asuint(q.s));
}[shader("compute")][numthreads(64, 1, 1)] void sseg(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[40])
    return;
  GPair q = G.pairs[id.x + 2 * uint(G.pairN)];
  BRay r = bodyRay(q);
  if (!r.on)
    return;
  S l = lam0(G.paths[r.path].u0) * r.dop;
  Shade sh = newShade(l);
  GShadow *s = &G.shadows[q.ray];
  if (interval<true>(q, r, l, sh)) {
    s.dop = 0;
    return;
  }
  if (sh.n > 0)
    [loop] for (int k = 0; k < N; k++) atomicMul((uint *)&s.thr[k], comp(sh.tr, k));
}
[shader("compute")][numthreads(64, 1, 1)] void psort(uint3 id : SV_DispatchThreadID) {
  QUEUE(pc.dep & 1) GHit h = G.hits[i];
  int q = 2;
  if (h.mv != -2) {
    GPath *g = &G.paths[i];
    GMesh *M = h.mv < 0 ? &G.meshes[0] : &G.meshes[G.movers[h.mv].mesh];
    GMat *m = &G.mats[M.mat[h.prim]];
    q = m.type == GLASS ? 3 : !GR && (((g.flags & 1) != 0 || g.litC >= 0) && h.mv < 0 || m.sss > 0) ? 5 : 4;
  }
  push(q, i);
}[shader("compute")][numthreads(64, 1, 1)] void miss(uint3 id : SV_DispatchThreadID) {
  QUEUE(2) Path P = load(i);
  float3 de = P.d;
#ifdef GRAV
  if (G.hits[i].s < 0)
    return;
  {
    GMarch m = G.march[i];
    de = float3(across(de) * m.s, m.c);
    if (de.z <= 0)
      return;
  }
  P.lamK = P.lamK * G.gSky;
#endif
  S o = sky(float3(de.xy, max(de.z, 1e-3f)), P.lamK);
  if (de.z < -.02f)
    o = o * .3f;
  if (P.delta && !P.mirrored) {
    float3 cx = cross(de, f3(G.sun));
    if (dot(cx, cx) < SUNR * SUNR && dot(de, f3(G.sun)) > 0)
      o = o + nSun(P.lamK);
  }
  addTo(i, P.u0, pc.dep == 0 || P.first, P.thr * o);
}
void go(uint i, Path P) {
  store(i, P);
  push((pc.dep + 1) & 1, i);
}
[shader("compute")][numthreads(64, 1, 1)] void glass(uint3 id : SV_DispatchThreadID) {
  QUEUE(3) Path P = load(i);
  if (shadeGlass(i, P))
    go(i, P);
}[shader("compute")][numthreads(64, 1, 1)] void solid(uint3 id : SV_DispatchThreadID) {
  QUEUE(4) Path P = load(i);
  if (shadeSurf<false>(i, P))
    go(i, P);
}
[shader("compute")][numthreads(64, 1, 1)] void indoor(uint3 id : SV_DispatchThreadID) {
  QUEUE(5) Path P = load(i);
  if (shadeSurf<true>(i, P))
    go(i, P);
} void atomicAdd(uint *p, float v) {
  uint o = *p;
  [loop] for (int k = 0; k < 64; k++) {
    uint r;
    InterlockedCompareExchange(*p, o, asuint(asfloat(o) + v), r);
    if (r == o)
      return;
    o = r;
  }
}
#ifdef GRAV
// ---------- gravity: arcs are followed a few chords at a time and unfinished ones queued again, so that no
// dispatch runs long. The marching queue is queue 7, stored in two halves of the list of pairs; word 34
// counts the next round, 35 the arcs given up. pc.s0: round, pc.s1: last round
uint *marchQ(int half) {
  return (uint *)G.pairs + uint(half) * uint(pc.pool) * 2;
}
void again(int half, uint i) {
  uint k;
  InterlockedAdd(G.counts[34], 1u, k);
  marchQ(half)[k] = i;
}
[shader("compute")][numthreads(1, 1, 1)] void gnext(uint3 id : SV_DispatchThreadID) {
  uint *c = G.counts;
  c[7] = c[34];
  c[34] = 0;
  c[29] = (c[7] + 63) / 64;
  c[30] = 1;
  c[31] = 1;
}[shader("compute")][numthreads(64, 1, 1)] void gstart(uint3 id : SV_DispatchThreadID) {
  QUEUE(pc.dep & 1) GPath *g = &G.paths[i];
  GMarch m;
  arcStart(m, f3(g.p), g.w, f3(g.d));
  G.march[i] = m;
  G.keys[i] = ~0u;
  GHit o;
  o.s = -1;
  o.mv = -2;
  o.prim = 0;
  o.u = o.v = 0;
  G.hits[i] = o;
  again(0, i);
}
// Chords are first followed through everything at rest. Moving bodies they may meet go on a list (GArcPair)
// that is worked off afterwards, animated and rigid bodies apart, so that no ray waits for its neighbour's
// body. keys: how far along its path a ray has met something, chord number (10 bits) and place on the chord
// (22 bits).
uint keyOf(int k, float t) {
  return uint(min(k, 1023)) << 22 | uint(saturate(t) * 4194303.f);
}
void arcPairs(uint ray, Arc r, GMarch m, float t) {
  float3 pm;
  float wm;
  arcAt(r, .5f, pm, wm);
  pm -= r.a + .5f * r.dd;
  wm -= r.wa + .5f * r.dw;
  const float ey = 1.3f * length(pm.xy) + .002f, ez = 1.3f * abs(pm.z) + .002f, ew = 1.3f * abs(wm),
              zlo = min(r.a.z, r.a.z + r.dd.z) - ez, zhi = max(r.a.z, r.a.z + r.dd.z) + ez;
  [loop] for (int j = 0; j < G.nGo; j++) {
    GCull *c = &G.cull[j];
    if (zlo > c.pz + c.bhi[2] || zhi < c.pz + c.blo[2])
      continue;
    const float ax = r.a.x - c.px, ay = r.a.y - c.py, y0 = ay * c.cy - ax * c.sy,
                y1 = y0 + r.dd.y * c.cy - r.dd.x * c.sy;
    if (min(y0, y1) - ey > c.bhi[1] || max(y0, y1) + ey < c.blo[1])
      continue;
    const float ex = ey + c.beta * ew, x0 = ax * c.cy + ay * c.sy - c.beta * r.wa,
                x1 = x0 + r.dd.x * c.cy + r.dd.y * c.sy - c.beta * r.dw;
    if (min(x0, x1) - ex > max(0.f, c.bhi[0]) || max(x0, x1) + ex < min(0.f, c.blo[0]))
      continue; // height, side and length; a body only ever gets shorter
    const int i = int(G.going[j]);
    GMover *b = &G.movers[i];
    float ta, tb;
    if (!nearBody(b, r, t, ta, tb))
      continue;
    const bool an = b.anim != 0;
    uint n;
    InterlockedAdd(G.counts[an ? 44 : 40], 1u, n);
    if (n < uint(G.pairN) * (an ? 1 : 3)) {
      GArcPair q;
      q.ray = ray;
      q.mv = i;
      q.s = -1;
      q.prim = 0;
      q.u = ta;
      q.v = tb;
      q.m = m;
      G.arcs[an ? n : n + uint(G.pairN)] = q;
    }
  }
}
[shader("compute")][numthreads(64, 1, 1)] void gtrace(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[7])
    return;
  uint i = marchQ(pc.s0 & 1)[id.x];
  GPath *g = &G.paths[i];
  float3 p = f3(g.p), d = f3(g.d);
  GMarch m = G.march[i];
  Shade sh = newShade(mk(1));
  [loop] for (int k = 0; k < 8; k++) {
    Arc r = arc(p, d, m, (g.flags & 4) != 0);
    if (r.dead)
      return;
    GHit o;
    o.s = 1;
    float2 b;
    bool hit = G.street != 0 && streetArc<false>(r, o.s, o.mv, o.prim, b, sh);
    arcPairs(i, r, m, o.s);
    if (hit) {
      o.u = b.x;
      o.v = b.y;
      G.hits[i] = o;
      G.march[i] = m;
      G.keys[i] = keyOf(m.k, o.s);
      return;
    }
    arcNext(m, r);
    if (r.top) {
      G.hits[i].s = 1;
      G.march[i] = m;
      return;
    }
  }
  if (pc.s1 != 0) {
    InterlockedAdd(G.counts[35], 1u);
    return;
  }
  G.march[i] = m;
  again(~pc.s0 & 1, i);
}[shader("compute")][numthreads(64, 1, 1)] void gstarts(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[6])
    return;
  GShadow *s = &G.shadows[id.x];
  GMarch m;
  arcStart(m, f3(s.p), s.w, f3(s.d));
  G.march[id.x] = m;
  again(0, id.x);
}
[shader("compute")][numthreads(64, 1, 1)] void gshadow(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[7])
    return;
  uint i = marchQ(pc.s0 & 1)[id.x];
  GShadow *s = &G.shadows[i];
  float3 p = f3(s.p), d = f3(s.d);
  GMarch m = G.march[i];
  S l = lam0(G.paths[s.path & 0x1fffffffu].u0) * s.dop;
  Shade sh = newShade(l);
  bool done = false;
  [loop] for (int k = 0; k < 8; k++) {
    Arc r = arc(p, d, m, false);
    float t = 1;
    int mv, pr;
    float2 b;
    sh.lam = l * zf(r.a.z + .5f * r.dd.z);
    if (r.dead || G.street != 0 && streetArc<true>(r, t, mv, pr, b, sh)) {
      s.dop = 0;
      return;
    }
    arcPairs(i, r, m, 1);
    arcNext(m, r);
    if (r.top) {
      done = true;
      break;
    }
  }
  if (sh.n > 0)
    puts(s.thr, lds(s.thr) * sh.tr);
  if (done)
    return;
  if (pc.s1 != 0) {
    InterlockedAdd(G.counts[35], 1u);
    s.dop = 0;
    return;
  }
  G.march[i] = m;
  again(~pc.s0 & 1, i);
}
// Part u..v of a chord against one body
bool arcBody<let SH : bool, let RIGID : bool>(inout GArcPair q, float3 p, float3 d, bool fine, S lamK,
                                              inout Shade sh) {
  Arc r = arc(p, d, q.m, fine);
  float t;
  int pr;
  float2 b;
  if (!hitBody<SH, RIGID>(&G.movers[q.mv], r, q.u, q.v, t, pr, b, lamK, sh))
    return false;
  q.s = t;
  q.prim = pr;
  q.u = b.x;
  q.v = b.y;
  return true;
}
void arcView<let RIGID : bool>(uint k) {
  GArcPair q = G.arcs[k];
  if (keyOf(q.m.k, 0) > G.keys[q.ray])
    return;
  GPath *g = &G.paths[q.ray];
  Shade sh = newShade(mk(1));
  if (!arcBody<false, RIGID>(q, f3(g.p), f3(g.d), (g.flags & 4) != 0, mk(1), sh))
    return;
  const uint y = keyOf(q.m.k, q.s);
  if (y >= G.keys[q.ray])
    return;
  G.arcs[k] = q;
  InterlockedMin(G.keys[q.ray], y);
}
void arcShade<let RIGID : bool>(uint k) {
  GArcPair q = G.arcs[k];
  GShadow *s = &G.shadows[q.ray];
  const float dop = s.dop;
  if (dop == 0)
    return;
  S l = lam0(G.paths[s.path & 0x1fffffffu].u0) * dop;
  Shade sh = newShade(l);
  if (arcBody<true, RIGID>(q, f3(s.p), f3(s.d), false, l, sh)) {
    s.dop = 0;
    return;
  }
  if (sh.n > 0)
    [loop] for (int j = 0; j < N; j++) atomicMul((uint *)&s.thr[j], comp(sh.tr, j));
}
[shader("compute")][numthreads(64, 1, 1)] void ganim(uint3 id : SV_DispatchThreadID) {
  if (id.x < G.counts[44])
    arcView<false>(id.x);
}[shader("compute")][numthreads(64, 1, 1)] void grigid(uint3 id : SV_DispatchThreadID) {
  if (id.x < G.counts[40])
    arcView<true>(id.x + uint(G.pairN));
}
[shader("compute")][numthreads(64, 1, 1)] void gsanim(uint3 id : SV_DispatchThreadID) {
  if (id.x < G.counts[44])
    arcShade<false>(id.x);
}[shader("compute")][numthreads(64, 1, 1)] void gsrigid(uint3 id : SV_DispatchThreadID) {
  if (id.x < G.counts[40])
    arcShade<true>(id.x + uint(G.pairN));
}
[shader("compute")][numthreads(64, 1, 1)] void gnear(uint3 id : SV_DispatchThreadID) {
  const bool rg = pc.s0 != 0;
  if (id.x >= G.counts[rg ? 40 : 44])
    return;
  GArcPair q = G.arcs[id.x + (rg ? uint(G.pairN) : 0)];
  if (q.s < 0 || keyOf(q.m.k, q.s) != G.keys[q.ray])
    return;
  GHit o;
  o.s = q.s;
  o.mv = q.mv;
  o.prim = q.prim;
  o.u = q.u;
  o.v = q.v;
  G.hits[q.ray] = o;
  G.march[q.ray] = q.m;
}
#endif
void atomicMul(uint *p, float v) {
  uint o = *p;
  [loop] for (int k = 0; k < 64; k++) {
    uint r;
    InterlockedCompareExchange(*p, o, asuint(asfloat(o) * v), r);
    if (r == o)
      return;
    o = r;
  }
}
// Second half of the window sunlight in shadeSurf: find the pane, start the sun ray there, and end the way to
// the pane just before it. In a step of its own, so that the few such rays do not hold up all surfaces.
[shader("compute")][numthreads(64, 1, 1)] void pane(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[48])
    return;
  uint k = G.queues[6 * uint(pc.pool) + id.x];
  GShadow *s = &G.shadows[k], *e = &G.shadows[k + 1];
  float3 p = f3(e.p), d = f3(e.d), ds = f3(s.d);
  Hit w = {};
  w.s = 1e4f;
  w.mv = -2;
  Shade sh = newShade(mk(1));
  if (hitRest<false>(p, e.w, d, w, sh) && w.mv < 0) {
    GMesh *M = &G.meshes[0];
    GMat *m = &G.mats[M.mat[w.prim]];
    if (m.type == GLASS) {
      uint *f = M.idx + w.prim * 3;
      float3 v0 = ld3(M.v, f[0]);
      if (abs(normalize(cross(ld3(M.v, f[1]) - v0, ld3(M.v, f[2]) - v0)).y) > .98f) {
        float F = fres(.5f * length(ds - d), m.ior);
        puts(s.thr, lds(s.thr) * (2 * F / (1 + F)));
        put3(s.p, p + d * w.s + float3(0, G.winSg * 2e-4f, 0));
        s.w = e.w - w.s;
        e.smax = w.s - 1e-3f;
        return;
      }
    }
  }
  s.dop = 0;
  e.dop = 0;
}[shader("compute")][numthreads(64, 1, 1)] void shadow(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[6])
    return;
  GShadow *s = &G.shadows[id.x];
  if (s.dop == 0)
    return;
  Hit h = {};
  h.s = s.smax;
  h.mv = -2;
  float3 p = f3(s.p), d = f3(s.d);
  Shade sh = newShade(lam0(G.paths[s.path & 0x1fffffffu].u0) * s.dop);
  if (hitRest<true>(p, s.w, d, h, sh)) {
    s.dop = 0;
    return;
  }
  if (sh.n > 0)
    puts(s.thr, lds(s.thr) * sh.tr);
  pairUp(id.x, p, s.w, d, s.smax);
} // dop = 0 marks a blocked ray
[shader("compute")][numthreads(64, 1, 1)] void sbody(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[7])
    return;
  GPair q = G.pairs[id.x];
  GShadow *s = &G.shadows[q.ray];
  float dop = s.dop;
  if (dop == 0)
    return;
  Hit h = {};
  h.s = s.smax;
  h.mv = -2;
  S l = lam0(G.paths[s.path & 0x1fffffffu].u0) * dop;
  Shade sh = newShade(l);
  if (hitMover<true, true>(q.mv, f3(s.p), s.w, f3(s.d), h, l, sh)) {
    s.dop = 0;
    return;
  }
  if (sh.n > 0)
    [loop] for (int k = 0; k < N; k++) atomicMul((uint *)&s.thr[k], comp(sh.tr, k));
}[shader("compute")][numthreads(64, 1, 1)] void sdone(uint3 id : SV_DispatchThreadID) {
  if (id.x >= G.counts[6])
    return;
  GShadow s = G.shadows[id.x];
  if (s.dop == 0 || (s.path & 0x20000000u) != 0)
    return;
  uint i = s.path & 0x1fffffffu;
  S t = lds(s.thr);
  if ((s.path & 0x40000000u) != 0) {
    GShadow e = G.shadows[id.x + 1];
    if (e.dop == 0)
      return;
    t = t * lds(e.thr);
  }
  float3 x = xyzOf(G.paths[i].u0, t);
  if (!all(abs(x) < 1e30f))
    return;
  uint *r = (uint *)&G.res[i] + ((s.path >> 31) != 0 ? 0 : 3);
  atomicAdd(r, x.x);
  atomicAdd(r + 1, x.y);
  atomicAdd(r + 2, x.z);
}
[shader("compute")][numthreads(8, 8, 1)] void resolve(uint3 id : SV_DispatchThreadID) {
  uint2 px = id.xy + uint2(pc.x0, pc.y0);
  if (px.x >= uint(pc.x1) || px.y >= uint(pc.y1))
    return;
  uint n = uint(pc.s1 - pc.s0), i = (id.y * uint(pc.x1 - pc.x0) + id.x) * n;
  float4 a = 0, b = 0, c = 0;
  [loop] for (uint k = 0; k < n; k++) {
    GRes r = G.res[i + k];
    float3 l = f3(r.xyzI);
    if (G.clampInd > 0 && l.y > G.clampInd)
      l *= G.clampInd / l.y;
    float3 v = f3(r.xyz) + l;
    a += float4(v, v.y * v.y);
    b.xyz += f3(r.alb);
    c.xyz += f3(r.nrm);
  }
  float4 *o = G.accum + (px.y * G.W + px.x) * 3;
  o[0] += a;
  o[1] += b;
  o[2] += c;
}
// ---------- change mask, see changeProbe() in render.cpp
bool moves(Hit h) {
  return h.mv >= 0 && (G.movers[h.mv].beta != 0 || G.movers[h.mv].anim != 0);
}
bool sunByMover(float3 p, float w, float a, float u) {
  float3 d = sunSample(a, u);
  bool mv = false;
  [loop] for (int k = 0; k < 12; k++) {
    Hit h;
    if (!trace(p, w, d, h))
      return mv;
    GMesh *M = h.mv < 0 ? &G.meshes[0] : &G.meshes[G.movers[h.mv].mesh];
    if (G.mats[M.mat[h.prim]].type != GLASS) {
      if (!moves(h))
        return false;
      mv = true;
    }
    p = h.p + d * 1e-3f;
    w = h.w - 1e-3f;
  }
  return mv;
}
[shader("compute")][numthreads(8, 8, 1)] void change(uint3 id : SV_DispatchThreadID) {
  uint2 px = id.xy + uint2(pc.x0, pc.y0);
  if (px.x >= uint(pc.x1) || px.y >= uint(pc.y1))
    return;
  float3 ul = pixU(px);
  Rng64 rp = Rng64(pixId(px) * 31ull + 7ull + uint64_t(pc.s0) * 0x9E3779B97F4A7C15ull);
  float mov = 0, sh = 0;
  [loop] for (int s = (pc.s0 + G.ps - 1) / G.ps * G.ps; s < pc.s1; s += G.ps) {
    Rng r;
    float3 p, d;
    float w;
    camera(px, s, ul, r, p, w, d);
    bool seenM = false;
    [loop] for (int k = 0; k < 6; k++) {
      Hit h;
      if (!trace(p, w, d, h))
        break;
      if (moves(h)) {
        mov += G.movers[h.mv].beta == 0 ? 1024 : 1;
        break;
      }
      Surf f;
      surf(h, f, 1e6f, d);
      float3 n = f.n, ng = f.ng;
      if (h.mv >= 0) {
        n = toW(&G.movers[h.mv], n);
        ng = toW(&G.movers[h.mv], ng);
      }
      if (dot(n, d) > 0)
        n = -n;
      bool gl = f.m.type == GLASS;
      if (gl || (f.m.type != DIFF && f.m.type != EMIT && f.rough < .2f)) {
        Hit h2;
        if (trace(h.p + n * 1e-3f, h.w, normalize(d - n * (2 * dot(d, n))), h2) && moves(h2) && !seenM) {
          sh += 1024;
          seenM = true;
        }
      }
      if (!gl) {
        if (dot(n, f3(G.sun)) > 0) {
          float a = rp.pr();
          if (sunByMover(h.p + (dot(ng, d) > 0 ? -ng : ng) * 1e-3f, h.w, a, rp.pr()))
            sh += 1;
        }
        break;
      }
      p = h.p + d * 2e-4f;
      w = h.w - 2e-4f;
    }
  }
  float4 *o = G.accum + (px.y * G.W + px.x) * 3;
  o[1].w += mov;
  o[2].w += sh;
}
#ifdef GRAV
// ---------- change mask with gravity: changeProbe() as a small path tracer of its own. Slot i follows the
// view ray through the panes, slots i+n and i+2n (even and odd steps) the ray mirrored on the way. Counters
// in GRes: xyz[0] travelling body seen, xyz[1] body that sways on the spot, xyz[2] moving body mirrored,
// xyzI[0] sunlight blocked by moving bodies only. When the view ray ends, its slot follows a ray to the sun
// (flag inside; delta: has met a moving body). pc.s0..s1: which of the probing samples; pc.pool as usual.
float3 sunAt(float3 d, float z) {
  float k = (z - G.gEye + G.gZ0) / G.gTop, c = k * length(d.xy);
  return normalize(float3(d.xy * k, sqrt(max(1e-9f, 1 - c * c))));
} // see sunDirAt() in render.cpp
uint probes() {
  return uint(pc.s1 - pc.s0) * uint(pc.x1 - pc.x0) * uint(pc.y1 - pc.y0);
}
[shader("compute")][numthreads(64, 1, 1)] void cstart(uint3 id : SV_DispatchThreadID) {
  uint i = id.x, n = probes();
  if (i == 0) {
    G.counts[0] = n;
    for (int k = 1; k < 8; k++)
      G.counts[k] = 0;
  }
  if (i >= n)
    return;
  uint2 px = pixOf(i);
  Path P = {};
  Rng r;
  float3 p, d;
  float w;
  camera(px, (pc.s0 + int(i % uint(pc.s1 - pc.s0))) * G.ps, pixU(px), r, p, w, d);
  P.p = p;
  P.w = w;
  P.d = d;
  P.dop = 1;
  store(i, P);
  GRes z = {};
  G.res[i] = z;
  G.queues[i] = i;
}[shader("compute")][numthreads(64, 1, 1)] void cstep(uint3 id : SV_DispatchThreadID) {
  QUEUE(pc.dep & 1) const uint n = probes();
  Path P = load(i);
  bool mirror = i >= n;
  GRes *c = &G.res[i % n];
  const int next = (pc.dep + 1) & 1;
  if (G.hits[i].mv == -2) {
    if (P.inside && P.delta)
      c.xyzI[0] = 1;
    return;
  }
  Hit h;
  float3 d = seen(i, P, h);
  if (P.inside) {
    GMesh *M = h.mv < 0 ? &G.meshes[0] : &G.meshes[G.movers[h.mv].mesh];
    if (G.mats[M.mat[h.prim]].type != GLASS) {
      if (!moves(h))
        return;
      P.delta = true;
    }
    P.p = h.p + d * 1e-3f;
    P.w = h.w - 1e-3f;
    P.d = d;
    store(i, P);
    push(next, i);
    return;
  }
  if (moves(h)) {
    c.xyz[mirror ? 2 : G.movers[h.mv].beta == 0 ? 1 : 0] = 1;
    return;
  }
  if (mirror)
    return;
  Surf f;
  surf(h, f, 1e6f, d);
  float3 m = f.n;
  if (h.mv >= 0)
    m = toW(&G.movers[h.mv], m);
  if (dot(m, d) > 0)
    m = -m;
  bool gl = f.m.type == GLASS;
  P.w = h.w;
  if (gl || (f.m.type != DIFF && f.m.type != EMIT && f.rough < .2f)) {
    Path Q = P;
    Q.p = h.p + m * 1e-3f;
    Q.d = normalize(d - m * (2 * dot(d, m)));
    const uint j = i + n * (1 + uint(pc.dep & 1));
    store(j, Q);
    push(next, j);
  }
  if (gl) {
    if (pc.dep < 5) {
      P.p = h.p + d * 2e-4f;
      P.d = d;
      P.w = h.w - 2e-4f;
      store(i, P);
      push(next, i);
    }
    return;
  }
  float3 g = f.ng;
  if (h.mv >= 0)
    g = toW(&G.movers[h.mv], g);
  P.p = h.p + (dot(g, d) > 0 ? -g : g) * 1e-3f;
  if (!(dot(m, sunAt(f3(G.sun), P.p.z)) > 0))
    return;
  Rng64 r = Rng64(pixId(pixOf(i)) * 31ull + 7ull +
                  uint64_t(pc.s0 + int(i % uint(pc.s1 - pc.s0))) * 0x9E3779B97F4A7C15ull);
  float a = r.pr();
  P.d = sunAt(sunSample(a, r.pr()), P.p.z);
  P.inside = true;
  P.delta = false;
  store(i, P);
  push(next, i);
}
[shader("compute")][numthreads(8, 8, 1)] void csum(uint3 id : SV_DispatchThreadID) {
  uint2 px = id.xy + uint2(pc.x0, pc.y0);
  if (px.x >= uint(pc.x1) || px.y >= uint(pc.y1))
    return;
  uint n = uint(pc.s1 - pc.s0), i = (id.y * uint(pc.x1 - pc.x0) + id.x) * n;
  float a = 0, b = 0;
  [loop] for (uint k = 0; k < n; k++) {
    GRes r = G.res[i + k];
    a += r.xyz[0] + 1024 * r.xyz[1];
    b += r.xyzI[0] + 1024 * r.xyz[2];
  }
  float4 *o = G.accum + (px.y * G.W + px.x) * 3;
  o[1].w += a;
  o[2].w += b;
}
#endif
    // ---------- single rays for the physics checks: in x,y,z,w,dx,dy,dz,- ; out mv,s,w,p,tau,g,pos,mat
    [shader("compute")][numthreads(64, 1, 1)] void probe(uint3 id : SV_DispatchThreadID) {
  if (id.x >= uint(pc.x1))
    return;
  float *i = G.probeIn + id.x * 8, *o = G.probeOut + id.x * 16;
  Hit h;
  float3 p = float3(i[0], i[1], i[2]), d = float3(i[4], i[5], i[6]);
#ifdef GRAV
  {
    GMarch m;
    arcStart(m, p, i[3], d);
    bool ok = false;
    Shade sh = newShade(mk(1));
    h = {};
    [loop] for (int k = 0; k < 40000; k++) {
      Arc r = arc(p, d, m, true);
      if (r.dead)
        break;
      float t = 1;
      if (hitArc<false>(r, t, h.mv, h.prim, h.uv, mk(1), sh)) {
        float3 de;
        arcHit(p, d, r, t, h, de);
        d = de;
        ok = true;
        break;
      }
      arcNext(m, r);
      if (r.top)
        break;
    }
    if (!ok) {
      o[0] = -9;
      return;
    }
  }
#else
  if (!trace(p, i[3], d, h)) {
    o[0] = -9;
    return;
  }
#endif

  Surf s;
  surfGeo(h, s);
  float g = 1;
  if (h.mv >= 0)
    boost(toL(&G.movers[h.mv], d), s.b1, g);
  o[0] = h.mv;
  o[1] = h.s;
  o[2] = h.w;
  o[3] = h.p.x;
  o[4] = h.p.y;
  o[5] = h.p.z;
  o[6] = s.tau;
  o[7] = 1 / g;
  o[8] = s.pos.x;
  o[9] = s.pos.y;
  o[10] = s.pos.z;
  GMesh *M = h.mv < 0 ? &G.meshes[0] : &G.meshes[G.movers[h.mv].mesh];
  o[11] = M.mat[h.prim];
}
