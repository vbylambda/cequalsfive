#pragma once
#include "sky.h"
// ---------- visible spectrum handling
static float gs(float x, float m, float a, float b) {
  float t = (x - m) * (x < m ? a : b);
  return expf(-.5f * t * t);
}
static void cmf(float um, float *xyz) {
  float l = um * 1000;
  xyz[0] = 1.056f * gs(l, 599.8f, .0264f, .0323f) + .362f * gs(l, 442.f, .0624f, .0374f) -
           .065f * gs(l, 501.1f, .0490f, .0382f);
  xyz[1] = .821f * gs(l, 568.8f, .0213f, .0247f) + .286f * gs(l, 530.9f, .0613f, .0322f);
  xyz[2] = 1.217f * gs(l, 437.f, .0845f, .0278f) + .681f * gs(l, 459.f, .0385f, .0725f);
}
static void x2r(const D *x, D *r) {
  r[0] = 3.2406 * x[0] - 1.5372 * x[1] - .4986 * x[2];
  r[1] = -.9689 * x[0] + 1.8758 * x[1] + .0415 * x[2];
  r[2] = .0557 * x[0] - .2040 * x[1] + 1.0570 * x[2];
}
const D LMIN = .38, LMAX = .73;
const D LK = 1.191043e8;
D WB[3] = {1, 1, 1}, R2S[3][3], whiteY = 1;
static inline float sg(float x) {
  return 1 / (1 + expf(-x));
}
static inline void basis(float l, float &b, float &g, float &r) {
  float s1 = sg((l - .492f) / .011f), s2 = sg((l - .588f) / .010f);
  b = 1 - s1;
  r = s2;
  g = s1 * (1 - s2);
}
static void inv3(D m[3][3], D o[3][3]) {
  D d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      int a = (j + 1) % 3, b = (j + 2) % 3, c = (i + 1) % 3, e = (i + 2) % 3;
      o[i][j] = (m[a][c] * m[b][e] - m[a][e] * m[b][c]) / d;
    }
}
static void initColor() {
  D cs_ = cloudAmt;
  cloudAmt = 0;
  D W[3] = {0, 0, 0}, B[3][3] = {};
  for (D l = LMIN; l < LMAX; l += .001) {
    float c[3];
    cmf(l, c);
    D L = nSun(l) * sunDir.z * SUNOM * LK / pow(l, 5) / M_PI;
    // add skylight so that white is sun+sky lit
    float ll[N], o[N];
    for (int i = 0; i < N; i++)
      ll[i] = l;
    V d = norm(V(-.3, .5, .8));
    sky(d, ll, o);
    L += o[0] * LK / pow(l, 5);
    float b[3];
    basis(l, b[0], b[1], b[2]);
    for (int k = 0; k < 3; k++) {
      W[k] += 683 * c[k] * L * .001;
      for (int j = 0; j < 3; j++)
        B[k][j] += 683 * c[k] * L * b[j] * .001;
    }
  }
  whiteY = W[1];
  D r[3];
  x2r(W, r);
  for (int k = 0; k < 3; k++)
    WB[k] = W[1] / r[k];
  D M[3][3];
  for (int j = 0; j < 3; j++) {
    D x[3] = {B[0][j], B[1][j], B[2][j]}, q[3];
    x2r(x, q);
    for (int k = 0; k < 3; k++)
      M[k][j] = q[k] * WB[k] / W[1];
  }
  inv3(M, R2S);
  cloudAmt = cs_;
}
