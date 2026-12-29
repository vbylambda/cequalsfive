// Data layout shared by the C++ host (gpu.h) and the shader (render.slang). Pointers come first; everything
// else is 4 bytes wide.
#ifdef __cplusplus
#define PTR(T) uint64_t
typedef uint32_t uint;
#else
#define PTR(T) T *
#endif
static const int NSLAB = 16; // layers of the finer boxes around animated bodies
struct GMat {
  PTR(uint) img;
  int type, cls, tex, led;
  float c[3], c2[3];
  float rough, ior, T, scale, amp, emT, power, exp_, ledL, ledW, sw, hub, rim, trans, clockOff, sss, thin,
      sheen, flake, dirt, wavy, relief, from, until;
  int wheel, nsp, imgW, imgH;
};
struct GMesh {
  PTR(float) v;
  PTR(float) n;
  PTR(float) uv;
  PTR(uint) idx;
  PTR(uint) mat;
  PTR(uint) clus;
  PTR(uint64_t) tlas;
  PTR(float) segBox;
  int nT, nV, nO, whole;
  float lo[3], hi[3];
};
// Mover positions and clocks are given at the frame time, so that no large times enter 32-bit arithmetic.
struct GMover {
  int mesh;
  float px, py, pz, cy, sy, beta, gam, tauA, period, om, fr;
  float front[3];
  int anim;
  float blo[3], bhi[3];
};
struct GLamp {
  float p[3], a[3], b[3], n[3];
  float cum;
  int grp;
  float power, emT;
};
struct GLampGroup {
  float c[3], R, nn[6], ea, area;
  int a, b;
}; // see LampGroup in render.cpp; ea = brightness times area
// State of the light paths in flight. Queues: 0,1 rays to trace at even/odd steps; 2..5 surfaces to shade by
// kind; counts: 8 lengths, then 8 dispatch sizes (x,y,z). Shadow rays are queue 6, (ray, moving body) pairs
// queue 7. Further words: 32 pairs that did not fit, 33, 36, 37 totals, 34, 35 gravity, 40 to 43 length and
// dispatch size of the list of pose intervals, 44 to 47 of the animated pairs, 48 to 51 of the window light
// (queue 6 of the queues holds its shadow rays).
struct GPath {
  float p[3], w, d[3], u0;
  float thr[8];
  float litP[3], litPdf, litN[3];
  int litC;
  float dop, fpW, fpA;
  int flags;
  float litW;
};
struct GRes {
  float xyz[3], xyzI[3], alb[3], nrm[3];
};
struct GHit {
  float s;
  int mv, prim;
  float u, v;
};
// path: bit 31 direct light; bit 30: counts only if the next ray in the list, which has bit 29, gets through
// as well
struct GShadow {
  float p[3], w, d[3], smax;
  float thr[8];
  float dop;
  uint path;
};
struct GPair {
  uint ray;
  int mv;
  float s;
  int prim;
  float u, v;
};
// Light path in uniform gravity: an arc in the vertical plane of its first direction. p,w: end of the part
// done; s,c: horizontal and vertical part of the direction there.
struct GMarch {
  float p[3], w, s, c;
  int k;
}; // k: number of the next chord
// Gravity: a chord that may meet a moving body, to be tested in a step of its own. The list has two parts:
// animated bodies (word 44, up to pairN), then rigid ones (word 40, up to 3 pairN).
struct GArcPair {
  uint ray;
  int mv;
  float s;
  int prim;
  float u, v;
  GMarch m;
};
// What the search for such chords needs of a body, packed together because it is read for every chord.
struct GCull {
  float px, py, pz, cy, sy, beta, blo[3], bhi[3];
};
struct GScene {
  PTR(GMat) mats;
  PTR(GMesh) meshes;
  PTR(GMover) movers;
  PTR(float) cls;
  PTR(float) skq;
  PTR(float) skms;
  PTR(float) skl1;
  PTR(float) skcm;
  PTR(float) etab;
  PTR(float) glow;
  PTR(float) tau;
  PTR(uint) going;
  PTR(uint) goAnim;
  uint64_t street;
  PTR(GLamp) lamps;
  PTR(uint) lampStart;
  PTR(uint) lampList;
  PTR(GLampGroup) lampGroups;
  PTR(int) lampId;
  PTR(uint) bright;
  PTR(float4) accum;
  PTR(float) probeIn;
  PTR(float) probeOut;
  PTR(GPath) paths;
  PTR(GRes) res;
  PTR(GHit) hits;
  PTR(GShadow) shadows;
  PTR(uint) queues;
  PTR(uint) counts;
  PTR(GPair) pairs;
  int nMov, nGo, nBright, haveStatic, noSky, skcn, maxDepth, W, H, fish, seed, aov, ps;
  int lampLo[3], lampN[3], pairN;
  float C, cloudAmt, clampInd, pixA, sF, sC, lF0, lC0, tau0Static, shutW, lensR, focus, tx, ty, shy, fov,
      whiteY, aimK, headW, headP, rrK, winY, winTop, winSg;
  float sun[3], cam[3], fw[3], rt[3], up[3];
  float R2S[9];
  uint64_t idBase;
  PTR(GMarch) march;
  PTR(GArcPair) arcs;
  PTR(uint) keys;
  PTR(GCull) cull;
  float gZ0, gTop, gEye, gTol, gTol2, gCap, mTol, upK, gSky;
  int gNoShift;
}; // last line: uniform gravity only
struct GPush {
  PTR(GScene) sc;
  int x0, y0, x1, y1, s0, s1, dep, pool;
};
