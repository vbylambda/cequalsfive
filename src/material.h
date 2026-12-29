#pragma once
#include "color.h"
// Material classes, parameters and the materials.txt parser.
struct Rgb {
  D r, g, b;
};
// Material classes. Their reflectance outside the visible is in spectra.h (REF_A, REF_M, REF_C), one row per
// class in this order.
struct Cls {
  const char *n;
};
static const Cls CLS[NCLS] = {{"mineral"}, {"fabric"}, {"skin"},  {"plant"}, {"paint"},   {"metal"},
                              {"chrome"},  {"unit"},   {"black"}, {"dark"},  {"asphalt"}, {"hair"}};
enum { CL_PLANT = 3 };
enum { DIFF, COAT, METAL, GLASS, EMIT };
enum {
  T_NONE,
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
struct Img {
  int w = 0, h = 0;
  vector<uint8_t> d;
};
struct Mat {
  string name;
  int type = DIFF, cls = 0, tex = 0;
  Rgb c{.5, .5, .5}, c2{.1, .1, .1};
  float rough = .3f, ior = 1.5f, T = 295, scale = 1, amp = .3f, emT = 0, power = 0, exp_ = 0;
  int led = 0;
  float ledL = .6f, ledW = .012f;
  int wheel = 0;
  int nsp = 0;
  float sw = .01f, hub = .05f, rim = .2f, trans = .9f;
  float clockOff = 0;
  int img = -1;
  float sss = 0, thin = 0, sheen = 0, flake = 0, dirt = 0, wavy = 0, relief = -1, from = -1e9f, until = 1e9f;
}; // from, until: street time in s during which a lamp glows
vector<Mat> mats;
map<string, int> matId;
vector<Img> imgs;
string root = ".";
static int loadImg(string f) {
  FILE *p = fopen(f.c_str(), "rb");
  if (!p) {
    fprintf(stderr, "no img %s\n", f.c_str());
    exit(1);
  }
  Img m;
  int mx;
  if (fscanf(p, "P6 %d %d %d", &m.w, &m.h, &mx) != 3)
    exit(1);
  fgetc(p);
  m.d.resize(m.w * m.h * 3);
  if (fread(m.d.data(), 1, m.d.size(), p) != m.d.size())
    exit(1);
  fclose(p);
  imgs.push_back(m);
  return imgs.size() - 1;
}
static void loadMats(string f) {
  ifstream in(f);
  if (!in) {
    fprintf(stderr, "no material file %s\n", f.c_str());
    exit(1);
  }
  string line;
  while (getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    stringstream s(line);
    Mat m;
    string ty, cl;
    if (!(s >> m.name >> ty >> m.c.r >> m.c.g >> m.c.b >> cl))
      continue;
    m.type = ty == "diffuse" ? DIFF
             : ty == "coat"  ? COAT
             : ty == "metal" ? METAL
             : ty == "glass" ? GLASS
             : ty == "emit"  ? EMIT
                             : -1;
    if (m.type < 0) {
      fprintf(stderr, "bad type %s\n", line.c_str());
      exit(1);
    }
    bool ok = false;
    for (int i = 0; i < (int)(sizeof(CLS) / sizeof(Cls)); i++)
      if (cl == CLS[i].n) {
        m.cls = i;
        ok = true;
      }
    if (!ok) {
      fprintf(stderr, "bad class %s\n", line.c_str());
      exit(1);
    }
    string kv;
    while (s >> kv) {
      size_t e = kv.find('=');
      string k = kv.substr(0, e), v = kv.substr(e + 1);
      float x = atof(v.c_str());
      if (k == "rough")
        m.rough = x;
      else if (k == "ior")
        m.ior = x;
      else if (k == "T")
        m.T = x;
      else if (k == "scale")
        m.scale = x;
      else if (k == "amp")
        m.amp = x;
      else if (k == "emT")
        m.emT = x;
      else if (k == "power")
        m.power = x;
      else if (k == "exp")
        m.exp_ = x;
      else if (k == "led") {
        m.led = 1;
        m.ledL = x;
      } else if (k == "ledw")
        m.ledW = x;
      else if (k == "wheel")
        m.wheel = x;
      else if (k == "nsp")
        m.nsp = x;
      else if (k == "sw")
        m.sw = x;
      else if (k == "hub")
        m.hub = x;
      else if (k == "rim")
        m.rim = x;
      else if (k == "trans")
        m.trans = x;
      else if (k == "off")
        m.clockOff = x;
      else if (k == "sss")
        m.sss = x;
      else if (k == "thin")
        m.thin = x;
      else if (k == "sheen")
        m.sheen = x;
      else if (k == "flake")
        m.flake = x;
      else if (k == "dirt")
        m.dirt = x;
      else if (k == "wavy")
        m.wavy = x;
      else if (k == "relief")
        m.relief = x;
      else if (k == "from")
        m.from = x;
      else if (k == "until")
        m.until = x;
      else if (k == "c2") {
        sscanf(v.c_str(), "%lf,%lf,%lf", &m.c2.r, &m.c2.g, &m.c2.b);
      } else if (k == "img") {
        m.img = loadImg(root + "/" + v);
        m.tex = T_IMG;
      } else if (k == "tex") {
        static const char *tn[] = {"none", "brick",  "pave",  "asphalt", "noise", "stucco", "tile", "clock",
                                   "img",  "spokes", "cloth", "leaf",    "wood",  "check",  "kerb", "streak"};
        bool f = false;
        for (int i = 0; i < 16; i++)
          if (v == tn[i]) {
            m.tex = i;
            f = true;
          }
        if (!f) {
          fprintf(stderr, "bad tex %s\n", v.c_str());
          exit(1);
        }
      } else {
        fprintf(stderr, "bad key %s\n", kv.c_str());
        exit(1);
      }
    }
    if (matId.count(m.name))
      mats[matId[m.name]] = m;
    else {
      matId[m.name] = mats.size();
      mats.push_back(m);
    }
  }
}
