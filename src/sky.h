#pragma once
#include "base.h"
#include "spectra.h"
#include <mutex>
// Sun, atmosphere and sky. Interface used elsewhere: tauAtm, nSun(l), sky(dir,l[N],out n[N]).
// Clear sky: spherical-shell single scattering (Rayleigh + continental aerosol, exact sun and view paths)
// plus all higher orders and ground bounce from a discrete-ordinate successive-orders solution, tabulated
// once per run over view height and log wavelength (azimuth as a cosine series). Air also glows thermally,
// layer by layer. Clouds: ray-marched fair-weather cumulus and thin cirrus, stored once per run as a map of
// the hemisphere.
struct TauC {
  float ray, aer, o3, h2o, gas;
}; // vertical optical depths by constituent, l in um
static inline int airPos(float l, float &f) {
  float x = logf(l / AIR0) * ((AIRN - 1) / logf(AIR1 / AIR0));
  x = x > 0 ? x < AIRN - 1.001f ? x : AIRN - 1.001f : 0;
  int i = (int)x;
  f = x - i;
  return i;
} // place in the tables of spectra.h
static inline float sunTop(float l) {
  float f;
  int i = airPos(l, f);
  return bb(l, 5778) * (SUN_R[i] + (SUN_R[i + 1] - SUN_R[i]) * f);
} // photon occupation number of the sun's disc above the atmosphere (measured)
static inline TauC tauParts(float l) {
  TauC t;
  float l2 = 1 / (l * l);
  t.ray = 0.00864f * l2 * l2 * (1 + 0.0113f * l2);
  t.aer = 0.085f * powf(l, -1.3f);
  float f;
  int i = airPos(l, f);
  t.o3 = AIR_O3[i] + (AIR_O3[i + 1] - AIR_O3[i]) * f;
  t.h2o = AIR_H2O[i] + (AIR_H2O[i + 1] - AIR_H2O[i]) * f;
  t.gas = AIR_GAS[i] + (AIR_GAS[i + 1] - AIR_GAS[i]) * f;
  return t;
}
static inline void tauAtm(float l, float &ray, float &aer, float &ab) {
  TauC t = tauParts(l);
  ray = t.ray;
  aer = t.aer;
  ab = t.o3 + t.h2o + t.gas;
}
static float nSun(float l) {
  float r, a, b;
  tauAtm(l, r, a, b);
  float m = 1 / max(.05, sunDir.z);
  return sunTop(l) * expf(-m * (r + a + b));
}
bool NOSKY = false;
// aerosol phase function: broad lobe plus the narrow forward lobe of coarse particles that makes the aureole;
// mean cosine .706
static inline float hg(float c, float g) {
  float q = 1 + g * g - 2 * g * c;
  return (1 - g * g) / (4 * (float)M_PI * q * sqrtf(q));
}
static inline float phAer(float c) {
  return .975f * hg(c, .70f) + .025f * hg(c, .95f);
}
static inline float phRay(float c) {
  return 3 / (16 * (float)M_PI) * (1 + c * c);
}
const int SKL = AIRN, SKM = 96, SKC = 44,
          SKH = 4; // fine wavelengths, view heights, coarse wavelengths, azimuth harmonics
const float SKL0 = AIR0, SKL1 = AIR1, SKC0 = .25f, SKC1 = 5.f, AERW = .95f, TAIR = 291.f;
struct SkyTab {
  struct Q {
    float r, a, th, pad;
  };
  struct L1 {
    float sunC, amb, cld, tb, ts, p[3];
  };
  vector<Q> q;
  vector<L1> l1;
  vector<float> ms;
  float sF, sC, lF0, lC0;
  atomic<int> ready{0}, cready{0};
  mutex mu;
  vector<float> cm;
  int cn = 0;
};
static SkyTab SK;
static inline float mgTab(const float *t, float l) {
  float x = logf(l / MG0) * ((MGN - 1) / logf(MG1 / MG0));
  x = x > 0 ? x < MGN - 1.001f ? x : MGN - 1.001f : 0;
  int i = (int)x;
  return t[i] + (t[i + 1] - t[i]) * (x - i);
}
static inline float groundAlb(float l) {
  return mgTab(GROUND_A, l);
}
// ---- layers: cumulative fraction of each constituent below height h (km)
static void skyFrac(D h, D *o) {
  auto ex = [&](D H) { return (1 - exp(-h / H)) / (1 - exp(-80 / H)); };
  auto oz = [&](D x) { return .5 * (1 + erf((x - 22) / 6.)); };
  o[0] = ex(8);
  o[1] = ex(1.2);
  o[2] = (oz(h) - oz(0)) / (oz(80) - oz(0));
  o[3] = ex(2);
  o[4] = ex(8);
}
static void skyInit() {
  lock_guard<mutex> lk(SK.mu);
  if (SK.ready)
    return;
  const int NZ = 32;
  const D RE = 6371;
  D hz[NZ + 1], fr[NZ + 1][5], df[NZ][5];
  for (int k = 0; k <= NZ; k++) {
    D x = k / (D)NZ;
    hz[k] = 80 * (.03 * x + .97 * x * x * x);
    skyFrac(hz[k], fr[k]);
  }
  for (int k = 0; k < NZ; k++)
    for (int c = 0; c < 5; c++)
      df[k][c] = fr[k + 1][c] - fr[k][c];
  D ms = 1 / max(.05, sunDir.z), mus = max(.05, sunDir.z), sns = sqrt(1 - mus * mus);
  SK.lF0 = logf(SKL0);
  SK.sF = (SKL - 1) / logf(SKL1 / SKL0);
  SK.lC0 = logf(SKC0);
  SK.sC = (SKC - 1) / logf(SKC1 / SKC0);
  // single scattering without phase function, thermal glow
  vector<TauC> T(SKL);
  vector<float> lam(SKL);
  for (int i = 0; i < SKL; i++) {
    lam[i] = SKL0 * expf(i / SK.sF);
    T[i] = tauParts(lam[i]);
  }
  vector<float> sunT(NZ * SKL), dt(NZ * SKL), pr(NZ * SKL), pa(NZ * SKL), th(NZ * SKL);
  for (int k = 0; k < NZ; k++) {
    D hm = .5 * (hz[k] + hz[k + 1]), f[5];
    skyFrac(hm, f);
    float Tk = max(217., TAIR - 6.5 * hm);
    if (hm > 25)
      Tk = min(270., 217 + 2. * (hm - 25));
    for (int i = 0; i < SKL; i++) {
      const TauC &t = T[i];
      float ab = t.o3 * df[k][2] + t.h2o * df[k][3] + t.gas * df[k][4], r = t.ray * df[k][0],
            a = t.aer * df[k][1], e = r + a + ab;
      sunT[k * SKL + i] = expf(-ms * (t.ray * (1 - f[0]) + t.aer * (1 - f[1]) + t.o3 * (1 - f[2]) +
                                      t.h2o * (1 - f[3]) + t.gas * (1 - f[4])));
      dt[k * SKL + i] = e;
      pr[k * SKL + i] = r / (e + 1e-20f);
      pa[k * SKL + i] = AERW * a / (e + 1e-20f);
      float x = 14387.77f / lam[i];
      th[k * SKL + i] = (ab + (1 - AERW) * a) / (e + 1e-20f) * expf(max(-80.f, -x * (1 / Tk - 1 / TAIR)));
    }
  }
  SK.q.assign(SKM * SKL, {0, 0, 0, 0});
  for (int m = 0; m < SKM; m++) {
    D u = m / (D)(SKM - 1), mu = u * u;
    vector<float> tr(SKL, 1.f);
    auto S = [&](D h) { return -RE * mu + sqrt(RE * RE * mu * mu + 2 * RE * h + h * h); };
    SkyTab::Q *q = &SK.q[m * SKL];
    for (int k = 0; k < NZ; k++) {
      float sl = (S(hz[k + 1]) - S(hz[k])) / (hz[k + 1] - hz[k]);
      for (int i = 0; i < SKL; i++) {
        int j = k * SKL + i;
        float e = expf(-sl * dt[j]), w = tr[i] * (1 - e);
        q[i].r += w * pr[j] * sunT[j];
        q[i].a += w * pa[j] * sunT[j];
        q[i].th += w * th[j];
        tr[i] *= e;
      }
    }
  }
  // higher orders: directions on a mu,phi grid (phi from the sun's azimuth, half circle by symmetry), sources
  // smooth in angle
  const int NU = 12, NP = 8, ND = 2 * NU * NP;
  vector<float> mu(ND), wt(ND), am(ND), P0(ND), A0(ND), PR(ND * ND), PA(ND * ND);
  vector<D> ph(ND);
  for (int s = 0; s < 2; s++)
    for (int a = 0; a < NU; a++)
      for (int p = 0; p < NP; p++) {
        int i = (s * NU + a) * NP + p;
        D u = (a + .5) / NU, m = u * u;
        mu[i] = s ? -m : m;
        ph[i] = (p + .5) * M_PI / NP;
        wt[i] = 2 * u / NU * 2 * M_PI / NP; // mu>0: light travelling down, seen at height mu
        am[i] = 1 / (m + .50572 * pow(96.07995 - acos(m) * 180 / M_PI, -1.6364));
        D c = mu[i] * mus + sqrt(1 - m * m) * sns * cos(ph[i]);
        P0[i] = phRay(c);
        A0[i] = phAer(c);
      }
  {
    D a = 0, b = 0;
    for (int i = 0; i < ND; i++) {
      a += wt[i] * P0[i];
      b += wt[i] * A0[i];
    }
    for (int i = 0; i < ND; i++) {
      P0[i] *= 1 / a;
      A0[i] *= 1 / b;
    }
  }
  for (int i = 0; i < ND; i++) {
    for (int j = 0; j < ND; j++) {
      D si = sqrt(1 - mu[i] * mu[i]), r = 0, a = 0;
      for (int k = 0; k < 4; k++) {
        D uj = sqrt(fabs(mu[j])) + ((k & 1) - .5) * .5 / NU, m = uj * uj * (mu[j] < 0 ? -1 : 1),
          sj = sqrt(1 - m * m);
        for (int q = 0; q < 8; q++) {
          D pj = (q & 1 ? -1 : 1) * (ph[j] + ((q >> 1) - 1.5) * .25 * M_PI / NP);
          D c = mu[i] * m + si * sj * cos(ph[i] - pj);
          r += phRay(c) / 32;
          a += hg(c, .706f) / 32;
        }
      }
      PR[i * ND + j] = r * wt[j];
      PA[i * ND + j] = a * wt[j];
    }
  }
  for (int j = 0; j < ND; j++) {
    D r = 0, a = 0;
    for (int i = 0; i < ND; i++) {
      r += PR[i * ND + j] * wt[i];
      a += PA[i * ND + j] * wt[i];
    }
    r = wt[j] / r;
    a = wt[j] / a;
    for (int i = 0; i < ND; i++) {
      PR[i * ND + j] *= r;
      PA[i * ND + j] *= a;
    }
  } // every direction scatters exactly what it loses
  SK.ms.assign(SKM * SKC * SKH, 0);
  vector<float> I((NZ + 1) * ND), J(NZ * ND), TI(ND);
  vector<D> sum(ND);
  for (int c = 0; c < SKC; c++) {
    float l = SKC0 * expf(c / SK.sC);
    TauC t = tauParts(l);
    float Alb = groundAlb(l);
    vector<float> e(NZ), wr(NZ), wa(NZ), sT(NZ);
    for (int k = 0; k < NZ; k++) {
      float r = t.ray * df[k][0], a = t.aer * df[k][1];
      e[k] = r + a + t.o3 * df[k][2] + t.h2o * df[k][3] + t.gas * df[k][4] + 1e-12f;
      wr[k] = r / e[k];
      wa[k] = AERW * a / e[k];
      D f[5];
      skyFrac(.5 * (hz[k] + hz[k + 1]), f);
      sT[k] = expf(-ms * (t.ray * (1 - f[0]) + t.aer * (1 - f[1]) + t.o3 * (1 - f[2]) + t.h2o * (1 - f[3]) +
                          t.gas * (1 - f[4])));
    }
    float up = Alb / M_PI * mus * expf(-ms * (t.ray + t.aer + t.o3 + t.h2o + t.gas));
    fill(sum.begin(), sum.end(), 0.);
    D first = 0;
    for (int o = 1; o <= 24; o++) { // solar irradiance outside the atmosphere = 1
      if (o == 1)
        for (int k = 0; k < NZ; k++)
          for (int i = 0; i < ND; i++)
            J[k * ND + i] = sT[k] * (wr[k] * P0[i] + wa[k] * A0[i]);
      else
        for (int k = 0; k < NZ; k++) {
          const float *a = &I[k * ND], *b = &I[(k + 1) * ND];
          for (int j = 0; j < ND; j++)
            TI[j] = .5f * (a[j] + b[j]);
          for (int i = 0; i < ND; i++) {
            const float *x = &PR[i * ND], *y = &PA[i * ND];
            float r = 0, s = 0;
            for (int j = 0; j < ND; j++) {
              r += x[j] * TI[j];
              s += y[j] * TI[j];
            }
            J[k * ND + i] = wr[k] * r + wa[k] * s;
          }
        }
      for (int i = 0; i < ND; i++) {
        if (mu[i] > 0) {
          float x = 0;
          I[NZ * ND + i] = 0;
          for (int k = NZ - 1; k >= 0; k--) {
            float q = expf(-e[k] * am[i]);
            x = x * q + J[k * ND + i] * (1 - q);
            I[k * ND + i] = x;
          }
        }
      }
      for (int i = 0; i < ND; i++)
        if (mu[i] < 0) {
          float x = up;
          I[i] = x;
          for (int k = 0; k < NZ; k++) {
            float q = expf(-e[k] * am[i]);
            x = x * q + J[k * ND + i] * (1 - q);
            I[(k + 1) * ND + i] = x;
          }
        }
      D fl = 0, mx = 0;
      for (int i = 0; i < ND / 2; i++) {
        fl += I[i] * wt[i] * mu[i];
        if (o > 1) {
          sum[i] += I[i];
        }
        mx += I[i] * wt[i];
      }
      up = Alb / M_PI * fl;
      if (o == 1)
        first = mx;
      else if (mx < 1e-4 * first)
        break;
    }
    // store as ratio to the isotropic single-scattering term, which carries all the sharp wavelength
    // structure
    D R[NU][SKH];
    for (int a = 0; a < NU; a++) {
      for (int h = 0; h < SKH; h++) {
        R[a][h] = 0;
        for (int p = 0; p < NP; p++)
          R[a][h] += sum[a * NP + p] * cos(h * ph[a * NP + p]) * (h ? 2. : 1.) / NP;
      }
      D u = (a + .5) / NU * (SKM - 1);
      int m = min((int)u, SKM - 2);
      D f = u - m;
      float x = (logf(l) - SK.lF0) * SK.sF;
      int i = min((int)x, SKL - 2);
      // same grid values for the denominator
      D z = 0;
      for (int mm = 0; mm < 2; mm++) {
        const SkyTab::Q &q0 = SK.q[(m + mm) * SKL + i], &q1 = SK.q[(m + mm) * SKL + i + 1];
        D g = x - i;
        z += (mm ? f : 1 - f) * ((q0.r + q0.a) * (1 - g) + (q1.r + q1.a) * g);
      }
      for (int h = 0; h < SKH; h++)
        R[a][h] = clampd(R[a][h] / (z / (4 * M_PI) + 1e-30), -4, 4);
    }
    for (int m = 0; m < SKM; m++) {
      D u = m / (D)(SKM - 1) * NU - .5;
      int a = min(max((int)floor(u), 0), NU - 2);
      D f = u - a;
      for (int h = 0; h < SKH; h++) {
        auto at = [&](int k) {
          return k < 0 ? 2 * R[0][h] - R[1][h] : k >= NU ? 2 * R[NU - 1][h] - R[NU - 2][h] : R[k][h];
        };
        D p0 = at(a - 1), p1 = at(a), p2 = at(a + 1), p3 = at(a + 2);
        D v = f < 0 ? p1
              : f > 1
                  ? p2 + (f - 1) * (p2 - p1)
                  : p1 + .5 * f *
                             (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)));
        SK.ms[(m * SKC + c) * SKH + h] = v;
      }
    }
  }
  // wavelength-only quantities for clouds
  SK.l1.resize(SKL);
  D f[5], g[5];
  skyFrac(1.6, f);
  skyFrac(1.1, g);
  for (int i = 0; i < SKL; i++) {
    const TauC &t = T[i];
    float l = lam[i];
    SkyTab::L1 &q = SK.l1[i];
    q.sunC = expf(-ms * (t.ray * (1 - f[0]) + t.aer * (1 - f[1]) + t.o3 * (1 - f[2]) + t.h2o * (1 - f[3]) +
                         t.gas * (1 - f[4]))) *
             mus;
    q.tb = t.ray * g[0] + t.aer * g[1] + t.h2o * g[3] + t.gas * g[4];
    q.ts = t.ray + t.aer + t.o3 + t.h2o + t.gas;
    D am_ = 0, w = 0;
    for (int m = 0; m < SKM; m++) {
      D u = m / (D)(SKM - 1);
      float x = clampd((logf(l) - SK.lC0) * SK.sC, 0, SKC - 1.001);
      int c = x;
      x -= c;
      const SkyTab::Q &qq = SK.q[m * SKL + i];
      D ph1 = 0;
      for (int p = 0; p < 24; p++) {
        D cs = u * u * mus + sqrt(1 - u * u * u * u) * sns * cos((p + .5) * M_PI / 24);
        ph1 += qq.r * phRay(cs) + qq.a * phAer(cs);
      }
      D v = ph1 / 24 + (qq.r + qq.a) / (4 * M_PI) *
                           (SK.ms[(m * SKC + c) * SKH] * (1 - x) + SK.ms[(m * SKC + c + 1) * SKH] * x);
      am_ += v * u * u * u;
      w += u * u * u;
    }
    q.amb = am_ / w; // mean sky radiance on a horizontal plane
    q.cld = mgTab(CLOUD_R, l);
  }
  SK.ready = 1;
}
// ---- clouds. Map channels: opacity, sunlit part, skylit part (both opacity-weighted, relative to a white
// matt surface)
static void cloudInit() {
  lock_guard<mutex> lk(SK.mu);
  if (SK.cready)
    return;
  const int M = 1536, W = 1024, Q = 64;
  const D EXT = 48; // km covered by the tiling cover map
  vector<float> cov(W * W), ns((size_t)Q * Q * Q);
  int nt = max(1u, min(4u, thread::hardware_concurrency()));
  auto par = [&](int n, auto fn) {
    atomic<int> nx(0);
    vector<thread> t;
    for (int i = 0; i < nt; i++)
      t.emplace_back([&] {
        int y;
        while ((y = nx++) < n)
          fn(y);
      });
    for (auto &x : t)
      x.join();
  };
  par(W, [&](int y) {
    for (int x = 0; x < W; x++) {
      V p((x - W / 2) * EXT / W, (y - W / 2) * EXT / W, 0);
      V wq(p.x + .5 * fbm(p * 1.1 + V(5, 1, 3), 2), p.y + .5 * fbm(p * 1.1 + V(1, 7, 9), 2), 0);
      D big = fbm(wq * .16 + V(31.7, 8.2, 0), 2), f = .64 * vnoise(wq * 1.05 + V(3.3, 8.1, 2)) +
                                                      .24 * vnoise(wq * 2.4 + V(1, 2, 4)) +
                                                      .12 * vnoise(wq * 5.1 + V(4, 2, 1));
      cov[y * W + x] = f + .55 * (big - .5);
    }
  });
  // choose the threshold that gives the requested share of the sky plane
  {
    vector<float> s(cov);
    size_t k = clampd(1 - cloudAmt * .50, 0, .999) * s.size();
    nth_element(s.begin(), s.begin() + k, s.end());
    float th = s[k];
    for (auto &v : cov)
      v = (v - th) * 3.2f;
  }
  auto nz = [&](int per, V p) {
    int x = floor(p.x), y = floor(p.y), z = floor(p.z);
    D fx = p.x - x, fy = p.y - y, fz = p.z - z, r = 0;
    fx = fx * fx * (3 - 2 * fx);
    fy = fy * fy * (3 - 2 * fy);
    fz = fz * fz * (3 - 2 * fz);
    auto w = [&](int a) { return ((a % per) + per) % per; };
    for (int i = 0; i < 8; i++) {
      int a = i & 1, b = i >> 1 & 1, c = i >> 2;
      r += h01(w(x + a) + per * 17, w(y + b), w(z + c)) * (a ? fx : 1 - fx) * (b ? fy : 1 - fy) *
           (c ? fz : 1 - fz);
    }
    return r;
  };
  par(Q, [&](int z) {
    for (int y = 0; y < Q; y++)
      for (int x = 0; x < Q; x++) {
        V p(x / (D)Q, y / (D)Q, z / (D)Q);
        ns[((size_t)z * Q + y) * Q + x] = .52 * nz(4, p * 4) + .28 * nz(8, p * 8) + .20 * nz(16, p * 16) - .5;
      }
  });
  auto C2 = [&](D x, D y) {
    x = (x / EXT) * W + W / 2;
    y = (y / EXT) * W + W / 2;
    if (x < 0 || y < 0 || x >= W - 1 || y >= W - 1)
      return -1.f;
    int a = x, b = y;
    float f = x - a, g = y - b;
    const float *q = &cov[b * W + a];
    return (q[0] * (1 - f) + q[1] * f) * (1 - g) + (q[W] * (1 - f) + q[W + 1] * f) * g;
  };
  auto N3 = [&](V p) {
    D x = p.x * Q, y = p.y * Q, z = p.z * Q;
    int a = floor(x), b = floor(y), c = floor(z);
    float f = x - a, g = y - b, h = z - c;
    auto at = [&](int i, int j, int k) {
      return ns[((size_t)(k & (Q - 1)) * Q + (j & (Q - 1))) * Q + (i & (Q - 1))];
    };
    return ((at(a, b, c) * (1 - f) + at(a + 1, b, c) * f) * (1 - g) +
            (at(a, b + 1, c) * (1 - f) + at(a + 1, b + 1, c) * f) * g) *
               (1 - h) +
           ((at(a, b, c + 1) * (1 - f) + at(a + 1, b, c + 1) * f) * (1 - g) +
            (at(a, b + 1, c + 1) * (1 - f) + at(a + 1, b + 1, c + 1) * f) * g) *
               h;
  };
  const D B = 1.1, TH = 1.1, SIG = 22; // base km, greatest depth km, extinction per km
  auto keep = [&](V p) {
    V d = norm(p);
    return smooth(cos(24 * M_PI / 180), cos(13 * M_PI / 180), dot(d, sunDir));
  }; // no cumulus in front of the sun
  auto dens = [&](V p, float c0) -> float {
    D h = (p.z - B) / TH;
    if (h < 0 || h > 1)
      return 0.f;
    float top = clampd(c0 * 1.5f, 0, 1);
    if (top <= 0)
      return 0.f;
    float n = N3(p * .95) * 1.0f + N3(p * 3.1) * .36f;
    float v = (top - (float)h * (.75f + .25f * (float)h)) * 1.5f + n * (.35f + 1.1f * min(1., h * 4)) * .75f;
    return clampd(v * 3.5f, 0, 1) * smooth(0, .05, h);
  };
  SK.cm.assign((size_t)M * M * 3, 0.f);
  par(M, [&](int y) {
    for (int x = 0; x < M; x++) {
      D a = (x + .5) / M * 2 - 1, b = (y + .5) / M * 2 - 1, r2 = a * a + b * b;
      if (r2 >= .96)
        continue;
      V d(2 * a / (1 + r2), 2 * b / (1 + r2), (1 - r2) / (1 + r2));
      if (d.z < .03)
        continue;
      float *o = &SK.cm[((size_t)y * M + x) * 3];
      float cs = dot(d, sunDir);
      D fade = smooth(.03, .09, d.z);
      D s0 = B / d.z, s1 = min((B + TH) / d.z, s0 + 7.);
      int ns_ = 20 + 10 * min(1., .3 / d.z);
      D ds = (s1 - s0) / ns_;
      D jit = h01(x, y, 77);
      float T = 1, sn = 0, am = 0;
      for (int k = 0; k < ns_ && T > .01f; k++) {
        V p = d * (s0 + (k + jit) * ds);
        float c0 = C2(p.x, p.y);
        if (c0 < -.25f)
          continue;
        c0 -= .8f * keep(p);
        float q = dens(p, c0);
        if (q <= 0)
          continue;
        float e = expf(-q * SIG * ds);
        float ts = 0, st = .05f;
        D at = .03;
        for (int j = 0; j < 5; j++) {
          V pp = p + sunDir * at;
          float c1 = C2(pp.x, pp.y);
          if (c1 > -.25f)
            ts += dens(pp, c1 - .8f * keep(pp)) * SIG * st;
          at += st * 1.2;
          st *= 1.6f;
        }
        float h = (p.z - B) / TH;
        float S = 0, A = .46f, Bk = 1, G = .75f;
        for (int j = 0; j < 4; j++) {
          S += A * expf(-ts * Bk) * (.6f + .4f * 4 * (float)M_PI * min(.6f, hg(cs, G)));
          A *= .62f;
          Bk *= .28f;
          G *= .5f;
        }
        sn += T * (1 - e) * S;
        am += T * (1 - e) * (.42f + .5f * sqrtf(max(0.f, h)));
        T *= e;
      }
      float al = (1 - T);
      // cirrus at 9 km: long combed streaks, optically thin
      V q = d * (9 / max(.12, d.z));
      D u = q.x * .88 + q.y * .47, v = -q.x * .47 + q.y * .88;
      D wv = fbm(V(u * .05, v * .05, 4), 2) * 9;
      D str = fbm(V(u * .055 + 2, (v + wv) * .33, 1), 5), pat = fbm(V(u * .045 + 7, v * .05 + 3, 6), 2);
      float ci =
          .34f * smooth(.42, .80, str * .62 + pat * .45) * smooth(.42, .62, pat) * min(1., cloudAmt * 2.2);
      float cb = .30f + .9f * min(1.5f, hg(cs, .80f));
      o[0] = (1 - (1 - al) * (1 - ci)) * fade;
      o[1] = (sn + T * ci * cb * 2) * fade;
      o[2] = (am + T * ci * .5f) * fade;
    }
  });
  {
    vector<float> t(SK.cm);
    par(M - 2, [&](int y) {
      y++;
      for (int x = 1; x < M - 1; x++)
        for (int k = 0; k < 3; k++) {
          float s = 0;
          for (int j = -1; j < 2; j++)
            for (int i = -1; i < 2; i++)
              s += t[((size_t)(y + j) * M + x + i) * 3 + k] * (2 - abs(i)) * (2 - abs(j));
          SK.cm[((size_t)y * M + x) * 3 + k] = s / 16;
        }
    });
  } // removes the march's jitter grain
  SK.cn = M;
  SK.cready = 1;
}
static void sky(V d, const float *l, float *o) {
  if (NOSKY) {
    for (int i = 0; i < N; i++)
      o[i] = 0;
    return;
  }
  if (!SK.ready)
    skyInit();
  float z = clampd(d.z, 0, 1), cs = clampd(dot(d, sunDir), -1, 1), pr = phRay(cs), pa = phAer(cs);
  float sh = sqrtf(max(1e-12f, (1 - z * z) * (1 - (float)(sunDir.z * sunDir.z))));
  float c1 = clampd((cs - z * (float)sunDir.z) / sh, -1, 1), c2 = 2 * c1 * c1 - 1, c3 = c1 * (2 * c2 - 1);
  float um = sqrtf(z) * (SKM - 1);
  int m = min((int)um, SKM - 2);
  um -= m;
  const SkyTab::Q *q0 = &SK.q[m * SKL], *q1 = q0 + SKL;
  const float *t0 = &SK.ms[m * SKC * SKH], *t1 = t0 + SKC * SKH;
  float al = 0, cS = 0, cA = 0;
  if (cloudAmt > 0 && d.z > .03) {
    if (!SK.cready)
      cloudInit();
    int M = SK.cn;
    float x = (d.x / (1 + d.z) * .5 + .5) * M - .5, y = (d.y / (1 + d.z) * .5 + .5) * M - .5;
    int a = clampd(x, 0, M - 2), b = clampd(y, 0, M - 2);
    x -= a;
    y -= b;
    const float *p = &SK.cm[((size_t)b * M + a) * 3], *r = p + M * 3;
    float w0 = (1 - x) * (1 - y), w1 = x * (1 - y), w2 = (1 - x) * y, w3 = x * y;
    al = p[0] * w0 + p[3] * w1 + r[0] * w2 + r[3] * w3;
    cS = p[1] * w0 + p[4] * w1 + r[1] * w2 + r[4] * w3;
    cA = p[2] * w0 + p[5] * w1 + r[2] * w2 + r[5] * w3;
  }
  float mv = 1 / (z + .50572f * powf(6.07995f + asinf(z) * 57.29578f, -1.6364f));
#pragma GCC ivdep
  for (int i = 0; i < N; i++) {
    float x = l[i], lx = logf(x), f = (lx - SK.lF0) * SK.sF;
    f = f < 0 ? 0 : f > SKL - 1.001f ? SKL - 1.001f : f;
    int k = (int)f;
    f -= k;
    float g = (lx - SK.lC0) * SK.sC;
    g = g < 0 ? 0 : g > SKC - 1.001f ? SKC - 1.001f : g;
    int c = (int)g;
    g -= c;
    float w0 = (1 - um) * (1 - f), w1 = (1 - um) * f, w2 = um * (1 - f), w3 = um * f;
    float r = q0[k].r * w0 + q0[k + 1].r * w1 + q1[k].r * w2 + q1[k + 1].r * w3,
          a = q0[k].a * w0 + q0[k + 1].a * w1 + q1[k].a * w2 + q1[k + 1].a * w3,
          th = q0[k].th * w0 + q0[k + 1].th * w1 + q1[k].th * w2 + q1[k + 1].th * w3;
    const float *A = t0 + c * SKH, *B = t1 + c * SKH;
    float v0 = (1 - um) * (1 - g), v1 = (1 - um) * g, v2 = um * (1 - g), v3 = um * g;
    auto h = [&](int j) { return A[j] * v0 + A[j + SKH] * v1 + B[j] * v2 + B[j + SKH] * v3; };
    float R = h(0) + h(1) * c1 + h(2) * c2 + h(3) * c3;
    if (R < 0)
      R = 0;
    float F0 = bb(x, 5778) * (SUN_R[k] + (SUN_R[k + 1] - SUN_R[k]) * f) *
               float(SUNOM); // same wavelength grid as the sky tables
    float n = F0 * (r * pr + a * pa + (r + a) * (1 / (4 * (float)M_PI)) * R) + th * bb(x, TAIR);
    if (al > 0) {
      const SkyTab::L1 &u = SK.l1[k], &w = SK.l1[k + 1];
      auto li = [&](float p, float q) { return p + (q - p) * f; };
      float tb = mv * li(u.tb, w.tb), T = expf(-tb), fb = (1 - T) / (1 - expf(-mv * li(u.ts, w.ts)) + 1e-6f);
      float cl =
          F0 * li(u.cld, w.cld) * (cS * li(u.sunC, w.sunC) * (float)(1 / M_PI) + cA * li(u.amb, w.amb)) +
          al * (1 - li(u.cld, w.cld)) * bb(x, 281.f);
      n = n * (1 - al) + cl * T + al * n * (fb < 1 ? fb : 1);
    }
    o[i] = n;
  }
}
