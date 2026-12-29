"""PFM -> PNG/JPG: lens glare, then the display transform in prev.py. usage: post.py ev in.pfm out.png [in out ...]; ev may be 'auto'. The same ev is used for matched images."""

import sys, os, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshlib import read_pfm
from prev import tone
from PIL import Image

PUPIL, FOV = 4.3e-3, 75.0  # lens pupil in m and horizontal field of view in degrees, as rendered
_K = {}


def _kernel(H, W, w, lam):
    """transform of the point spread of a real lens, energy conserving. Two causes, both known from optics:
    diffraction at the round pupil: outside the Airy core the mean density is lam/(pi^3 D a^3) per steradian (a = angle), so red spreads more than blue;
    scatter by the polish and dust of the glass: 1.2 % of the light in a Harvey profile, 1/(a0^2+a^2)^1.1 with a0 = 3 mrad.
    """
    if (H, W, w, lam, FOV) in _K:
        return _K[H, W, w, lam, FOV]
    f = w / 2 / np.tan(np.radians(FOV / 2))
    y = np.minimum(np.arange(H), H - np.arange(H))[:, None]
    x = np.minimum(np.arange(W), W - np.arange(W))[None]
    a = np.sqrt(x * x + y * y) / f
    om = 1 / f**2
    core = 0.62 / f  # inside about half a pixel everything stays in the pixel
    d = np.where(a > core, lam / (np.pi**3 * PUPIL * np.maximum(a, core) ** 3) * om, 0)
    h = (9e-6 + a * a) ** -1.1
    h *= 0.012 / h.sum()
    k = d + h
    k[0, 0] = 0
    k[0, 0] = 1 - k.sum()
    _K[H, W, w, lam, FOV] = np.fft.rfft2(k).real.astype(np.float32)
    return _K[H, W, w, lam, FOV]


def glare(x):  # linear and signed: out-of-gamut colours (negative components) pass through unclipped
    h, w = x.shape[:2]
    p = int(w * 0.12)
    y = np.pad(x, ((p, p), (p, p), (0, 0)), mode='edge')
    H, W = y.shape[:2]
    return np.stack(
        [
            np.fft.irfft2(np.fft.rfft2(y[..., c]) * _kernel(H, W, w, l), s=(H, W))[p : p + h, p : p + w]
            for c, l in enumerate((0.61e-6, 0.55e-6, 0.465e-6))
        ],
        -1,
    ).astype(np.float32)


def picture(ev, a):
    x = glare(read_pfm(a).astype(np.float32))
    if ev == 'auto':
        ev = np.log2(0.45 / max(np.percentile(x[..., 1], 70), 1e-9))
        print('ev', ev)
    return (tone(x, float(ev)) * 255).astype(np.float32)


def save(x, b):
    r = np.random.default_rng(0).uniform(-0.5, 0.5, x.shape)
    im = np.clip(x + 0.5 + r * 0.9, 0, 255).astype('u1')
    Image.fromarray(im).save(b, **({'quality': 95} if b.endswith('jpg') else {}))


def run(ev, a, b):
    save(picture(ev, a), b)


if __name__ == '__main__':
    for i in range(2, len(sys.argv) - 1, 2):
        run(sys.argv[1], sys.argv[i], sys.argv[i + 1])
