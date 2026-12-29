#pragma once
// Time-aware spectral path tracer for a world with an arbitrary light speed c.
// Radiance is carried as photon occupation number n(lambda) = L_lambda*lambda^5/(2 h c^2), which is
// invariant under Lorentz boosts and gravitational shifts; only directions and wavelengths change.
// Wavelengths (not frequencies) of light and materials are held at their everyday values.
// Time is stored as w = c*t in metres; rays are traced backwards along the past light cone.
#define _USE_MATH_DEFINES
#define NOMINMAX
#include <embree4/rtcore.h>
#include <OpenImageDenoise/oidn.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <map>
#include <thread>
#include <chrono>
#include <immintrin.h>
#include <atomic>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
using namespace std;
typedef double D;
struct V {
  D x = 0, y = 0, z = 0;
  V() {}
  V(D a, D b, D c) : x(a), y(b), z(c) {}
  V operator+(V b) const {
    return {x + b.x, y + b.y, z + b.z};
  }
  V operator-(V b) const {
    return {x - b.x, y - b.y, z - b.z};
  }
  V operator*(D s) const {
    return {x * s, y * s, z * s};
  }
  V operator-() const {
    return {-x, -y, -z};
  }
};
static inline D dot(V a, V b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
static inline V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline D len(V a) {
  return sqrt(dot(a, a));
}
static inline V norm(V a) {
  return a * (1 / len(a));
}
static inline D clampd(D x, D a, D b) {
  return x < a ? a : x > b ? b : x;
}
static inline D smooth(D a, D b, D x) {
  x = clampd((x - a) / (b - a), 0, 1);
  return x * x * (3 - 2 * x);
}
const int N = 8;
struct S {
  float v[N];
};
static inline S mk(float a) {
  S s;
  for (int i = 0; i < N; i++)
    s.v[i] = a;
  return s;
}
// Random numbers. u() gives the next coordinate of an Owen-scrambled Sobol point (pairs of dimensions,
// independently shuffled); at(k) jumps to coordinate k, so that each bounce uses the same coordinates in
// every sample. Beyond QMCD coordinates, or if start() was never called, u() is an ordinary pseudo-random
// stream. All samples of a pixel form one well-spread point set, whatever their number.
static inline uint32_t rev32(uint32_t x) {
  x = (x << 16) | (x >> 16);
  x = ((x & 0x00ff00ffu) << 8) | ((x & 0xff00ff00u) >> 8);
  x = ((x & 0x0f0f0f0fu) << 4) | ((x & 0xf0f0f0f0u) >> 4);
  x = ((x & 0x33333333u) << 2) | ((x & 0xccccccccu) >> 2);
  return ((x & 0x55555555u) << 1) | ((x & 0xaaaaaaaau) >> 1);
}
static inline uint32_t owenR(uint32_t x, uint32_t s) {
  x ^= x * 0x3d20adeau;
  x += s;
  x *= (s >> 16) | 1;
  x ^= x * 0x05526c56u;
  x ^= x * 0x53a22864u;
  return x;
} // nested scramble of a bit-reversed number
static inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
struct Rng {
  static const int QMCD = 112;
  uint64_t s;
  uint32_t ix = 0, sd = 0, c1 = 0;
  int dim = 1 << 20, pair = -1;
  Rng(uint64_t a) {
    s = a * 0x9E3779B97F4A7C15ull + 0x1234567;
    for (int i = 0; i < 3; i++)
      pr();
  }
  double pr() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    uint64_t r = s * 2685821657736338717ull;
    return (r >> 11) * (1.0 / 9007199254740992.0);
  }
  void start(uint32_t seed, uint32_t k) {
    ix = rev32(k);
    sd = mix32(seed ^ 0x5bd1e995u);
    dim = 0;
    pair = -1;
  } // sample k of this pixel's point set
  void at(int k) {
    if (dim < QMCD || k >= QMCD)
      dim = max(k, 0);
  }
  double u() {
    if (dim >= QMCD)
      return pr();
    int p = dim >> 1, odd = dim & 1;
    dim++;
    uint32_t r;
    if (p != pair) {
      pair = p;
      uint32_t h = mix32(sd + 0x9E3779B9u * (p + 1));
      uint32_t i = rev32(owenR(ix, h));
      uint32_t b = i;
      b ^= (b & 0xaaaaaaaau) >> 1;
      b ^= (b & 0xccccccccu) >> 2;
      b ^= (b & 0xf0f0f0f0u) >> 4;
      b ^= (b & 0xff00ff00u) >> 8;
      b ^= b >> 16;
      c1 = rev32(owenR(b, mix32(h ^ 0xb5297a4du)));
      r = rev32(owenR(i, mix32(h ^ 0x68e31da4u)));
      if (!odd)
        return r * (1.0 / 4294967296.0);
    } else if (!odd) {
      pair = -1;
      dim--;
      return u();
    }
    return c1 * (1.0 / 4294967296.0);
  }
};
// ---------- noise
static inline uint32_t hashi(int x, int y, int z) {
  uint32_t h = x * 374761393u + y * 668265263u + z * 2147483647u * 3u + z * 1274126177u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h ^= h >> 16;
  h *= 2246822519u;
  return h ^ (h >> 13);
}
static inline D h01(int x, int y, int z = 0) {
  return hashi(x, y, z) / 4294967296.0;
}
static D vnoise(V p) {
  int x = floor(p.x), y = floor(p.y), z = floor(p.z);
  D fx = p.x - x, fy = p.y - y, fz = p.z - z;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  fz = fz * fz * (3 - 2 * fz);
  D r = 0;
  for (int i = 0; i < 8; i++) {
    int a = i & 1, b = i >> 1 & 1, c = i >> 2;
    r += h01(x + a, y + b, z + c) * (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (c ? fz : 1 - fz);
  }
  return r;
}
static D fbm(V p, int o) {
  D a = .5, s = 0, t = 0;
  for (int i = 0; i < o; i++) {
    s += a * vnoise(p);
    t += a;
    a *= .5;
    p = p * 2.03 + V(17.1, 3.7, 9.2);
  }
  return s / t;
}
// ---------- physics globals
D C = 5, G = 0, Z0 = 0, HZ = 0, ZE = 1.6;
bool grav = false;
bool noDopplerG = false;
V sunDir;
const D SUNR = 0.004652;
const D SUNOM = 2 * M_PI * (1 - cos(SUNR));
D cloudAmt = 0.0, GTOL = .003, GTOL2 = .012, GCAP = .3,
  MTOL = .002; // MTOL: the same in the coordinates of a moving body, near it. GCAP: longest chord, as the
               // angle it spans in radians. GTOL: how far a chord may stray from the curved light path, in m,
               // for rays from the camera; GTOL2: for shadow rays and scattered light, reached only some way
               // from their start, because a wrong direction at the start matters most
static inline float bb(float lam, float T) {
  float x = 14387.77f / (lam * T);
  return x > 80 ? 0.f : 1.f / (expf(x) - 1.f);
}
static inline float band(float l, float c, float w) {
  float x = logf(l / c) / w;
  return expf(-x * x);
}
