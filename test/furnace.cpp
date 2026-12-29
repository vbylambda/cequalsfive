// White-furnace check of every BSDF lobe: reflected + transmitted + absorbed must be 1 at each wavelength, by
// sampling and by uniform integration. Build like src/build.sh with this file instead of render.cpp, run
// without arguments.
#include "../src/shade.h"
int main() {
  sunDir = norm(V(.6, 0, .8));
  initColor();
  struct T {
    const char *n;
    int type, cls;
    float al, rough, thin, sheen, flake;
  };
  T t[] = {{"diffuse", DIFF, 7, 1, .3f, 0, 0, 0},
           {"leaf (diffuse, thin .5)", DIFF, 3, .1f, .3f, .5f, 0, 0},
           {"leaf (coat .45, thin .5)", COAT, 3, .1f, .45f, .5f, 0, 0},
           {"curtain thin .3", DIFF, 1, .6f, .3f, .3f, 0, 0},
           {"white sheet thin .4, albedo 1", DIFF, 7, 1, .3f, .4f, 0, 0},
           {"cloth sheen 1, albedo 1", DIFF, 7, 1, .3f, 0, 1, 0},
           {"cloth sheen .5", DIFF, 1, .05f, .3f, 0, .5f, 0},
           {"lacquer .05, albedo 1", COAT, 7, 1, .05f, 0, 0, 0},
           {"coat .3, albedo 1", COAT, 7, 1, .3f, 0, 0, 0},
           {"coat .8, albedo 1", COAT, 7, 1, .8f, 0, 0, 0},
           {"metallic paint .05", COAT, 4, .2f, .05f, 0, 0, .6f},
           {"metallic paint, albedo 1", COAT, 7, 1, .05f, 0, 0, 1},
           {"metal .1", METAL, 7, 1, .1f, 0, 0, 0},
           {"metal .55", METAL, 7, 1, .55f, 0, 0, 0},
           {"skin gloss .4", COAT, 2, .4f, .4f, 0, 0, 0}};
  float lm[N] = {.3f, .45f, .55f, .65f, .8f, 1.1f, 2.2f, 10.f};
  Rng r(5);
  double worst = 0;
  for (auto &q : t)
    for (int bump = 0; bump < 2; bump++) {
      Mat m;
      m.type = q.type;
      m.cls = q.cls;
      m.thin = q.thin;
      m.sheen = q.sheen;
      m.flake = q.flake;
      Rgb c{q.al, q.al, q.al};
      printf("%-32s %s", q.n, bump ? "relief 25deg" : "smooth      ");
      for (D th : {0., 45., 75.}) {
        V wo(sin(th * M_PI / 180), 0, cos(th * M_PI / 180));
        Bs b;
        b.m = &m;
        b.ng = V(0, 0, 1);
        b.n = bump ? norm(V(.42, .2, 1)) : b.ng;
        b.a = max(.012f, q.rough * q.rough);
        bsPrep(b, wo, c, lm);
        D s[N] = {}, u[N] = {}, pi = 0;
        const int K = 400000;
        S f;
        D pdf;
        for (int k = 0; k < K; k++) {
          V w = bsSample(b, wo, r);
          bsEval(b, wo, w, f, pdf);
          if (pdf > 1e-12)
            for (int i = 0; i < N; i++)
              s[i] += f.v[i] / pdf / K;
          D z = 2 * r.u() - 1, p = 2 * M_PI * r.u(), x = sqrt(1 - z * z);
          bsEval(b, wo, V(x * cos(p), x * sin(p), z), f, pdf);
          pi += pdf * 4 * M_PI / K;
          for (int i = 0; i < N; i++)
            u[i] += f.v[i] * 4 * M_PI / K;
        }
        D lo = 9, hi = 0, d = 0;
        for (int i = 0; i < N; i++) {
          D e = s[i] + b.ab.v[i];
          lo = min(lo, e);
          hi = max(hi, e);
          if (b.a > .05)
            d = max(d, fabs(s[i] - u[i]));
        }
        worst = max(worst, max(1 - lo, hi - 1));
        printf(" | %2.0f: %.3f..%.3f pdf %.2f d%.3f", th, lo, hi, pi, d);
      }
      puts("");
    }
  printf("largest departure from 1: %.3f\n", worst);
  // subsurface weights: mean over the profile must be 1 for each wavelength
  double sm[N] = {};
  const int K = 2000000;
  for (int k = 0; k < K; k++) {
    float d[N];
    for (int i = 0; i < N; i++)
      d[i] = sssLen(lm[i]);
    int j = min(N - 1, (int)(r.u() * N));
    D u = r.u(), rr = -d[j] * log(max(1e-12, r.u())) * (u < .25 ? 1 : 3), q = 0;
    D w[N];
    for (int i = 0; i < N; i++) {
      w[i] = (exp(-rr / d[i]) + exp(-rr / (3 * d[i]))) / d[i];
      q += w[i] / N;
    }
    for (int i = 0; i < N; i++)
      sm[i] += w[i] / q / K;
  }
  printf("subsurface mean weights");
  for (D x : sm)
    printf(" %.3f", x);
  puts("");
}
