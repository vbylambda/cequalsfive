# bakes sign images to signs.npz (needs PIL+fonts; only run once)
from PIL import Image, ImageDraw, ImageFont
import numpy as np, glob

F = {
    k: [f for f in glob.glob('/usr/share/fonts/**/*.ttf', recursive=True) if k in f]
    for k in (
        'Serif-Bold',
        'Sans-Bold',
        'SansCondensed-Bold',
        'Serif-BoldItalic',
        'Sans-Regular',
        'DejaVuSans.',
    )
}
print({k: v[:4] for k, v in F.items()})


def font(k, s):
    c = F.get(k) or F['Sans-Bold']
    return ImageFont.truetype(c[0], s)


S = [
    ("bakery", "Harbour Bakery", (240, 226, 190), (20, 42, 70), 'Serif-Bold'),
    ("books", "MARLOWE BOOKS", (235, 215, 150), (66, 14, 22), 'Serif-Bold'),
    ("coffee", "slow light coffee", (245, 240, 230), (28, 30, 32), 'Sans-Bold'),
    ("pharm", "PHARMACY", (255, 255, 255), (18, 110, 70), 'Sans-Bold'),
    ("groc", "Fenn & Daughters  Greengrocers", (245, 235, 200), (24, 66, 44), 'Serif-Bold'),
    ("bike", "CYCLE WORKSHOP", (20, 24, 28), (222, 214, 196), 'Sans-Bold'),
    ("hard", "T. ABBOTT  HARDWARE", (250, 210, 60), (30, 34, 40), 'Sans-Bold'),
    ("flor", "Juniper Florist", (60, 40, 50), (225, 205, 205), 'Serif-Bold'),
    ("bar", "THE LANTERN", (225, 180, 90), (16, 26, 26), 'Serif-Bold'),
    ("opt", "Meridian Opticians", (255, 255, 255), (24, 60, 110), 'Sans-Bold'),
    ("clea", "DRY CLEANERS", (255, 255, 255), (150, 24, 30), 'Sans-Bold'),
    ("toy", "PIP'S TOYS", (255, 235, 120), (36, 96, 140), 'Sans-Bold'),
    ("rec", "GROOVE RECORDS", (250, 120, 60), (24, 22, 28), 'Sans-Bold'),
]
o = {}
for k, t, fg, bg, f in S:
    W, H = 1024, 128
    im = Image.new('RGB', (W, H), bg)
    d = ImageDraw.Draw(im)
    s = 84
    while d.textlength(t, font=font(f, s)) > W * 0.86:
        s -= 2
    d.text((W / 2, H / 2), t, font=font(f, s), fill=fg, anchor='mm')
    o['sign_' + k] = np.array(im)
im = Image.new('RGB', (384, 576), (24, 26, 28))
d = ImageDraw.Draw(im)
for i, (t, s) in enumerate(
    (("TODAY", 70), ("Flat white  3.20", 38), ("Cinnamon bun  2.80", 38), ("Soup & bread  6.50", 38))
):
    d.text(
        (192, 90 + i * 100 + (20 if i else 0)),
        t,
        font=font('Serif-Bold', s),
        fill=(235, 235, 225),
        anchor='mm',
    )
o['sign_board'] = np.array(im)
im = Image.new('RGB', (512, 128), (245, 245, 245))
d = ImageDraw.Draw(im)
d.rectangle((4, 4, 507, 123), outline=(20, 20, 20), width=5)
d.text((256, 64), "MERCER STREET", font=font('Sans-Bold', 50), fill=(15, 15, 15), anchor='mm')
o['sign_street'] = np.array(im)
rng = np.random.default_rng(3)


def sh(name, draw, bg, rows=4, W=1024, H=512, board=(92, 66, 44)):
    im = Image.new('RGB', (W, H), bg)
    d = ImageDraw.Draw(im)
    h = H // rows
    for r in range(rows):
        y = (r + 1) * h - 10
        x = 8
        while x < W - 60:
            x += draw(d, x, y, h - 22)
        if board:
            d.rectangle((0, y, W, y + 9), fill=board)
    o['shelf_' + name] = np.array(im)


C = lambda L: tuple(int(v) for v in (np.array(L[rng.integers(len(L))]) * rng.uniform(0.65, 1.1)).clip(0, 255))
BK = [
    [150, 50, 44],
    [50, 80, 130],
    [205, 190, 150],
    [50, 105, 75],
    [225, 220, 210],
    [80, 52, 96],
    [205, 140, 50],
    [36, 38, 44],
    [120, 90, 60],
]


def book(d, x, y, h):
    w = int(rng.integers(9, 24))
    q = int(h * rng.uniform(0.62, 0.95))
    c = C(BK)
    t = int(rng.integers(0, 3))
    d.rectangle((x, y - q, x + w, y), fill=c)
    k = tuple(min(255, v + 70) for v in c)
    d.rectangle((x + 3, y - q + 8, x + w - 3, y - q + 10), fill=k)
    if w > 13:
        d.rectangle((x + w // 2 - 2, y - int(q * 0.75), x + w // 2 + 1, y - int(q * 0.35)), fill=k)
    return w + 1 + (int(rng.integers(8, 40)) if rng.random() < 0.05 else 0)


for j in range(4):
    sh('book%d' % j, book, (44, 32, 24))


def flower(d, x, y, h):
    w = int(rng.integers(44, 84))
    d.polygon(
        [(x + w * 0.3, y - h * 0.38), (x + w * 0.7, y - h * 0.38), (x + w * 0.64, y), (x + w * 0.36, y)],
        fill=C([[120, 125, 125], [60, 66, 66], [190, 185, 170]]),
    )
    c = C([[215, 70, 95], [235, 200, 80], [240, 235, 230], [180, 110, 190], [230, 130, 70]])
    for _ in range(60):
        a, b = x + w * (0.5 + rng.normal() * 0.2), y - h * (0.62 + rng.normal() * 0.12)
        s = rng.uniform(3, 7)
        d.ellipse(
            (a - s, b - s, a + s, b + s),
            fill=(
                (40 + int(rng.integers(40)), 85 + int(rng.integers(50)), 40)
                if rng.random() < 0.55
                else tuple(int(min(255, v * rng.uniform(0.8, 1.1))) for v in c)
            ),
        )
    return w + int(rng.integers(2, 16))


for j in range(2):
    sh('flor%d' % j, flower, (205, 200, 186), rows=3)


def crate(cols):
    def f(d, x, y, h):
        w = int(rng.integers(90, 130))
        c = C(cols)
        for _ in range(70):
            a, b = x + rng.uniform(8, w - 8), y - h * 0.32 - rng.uniform(0, h * 0.28)
            s = rng.uniform(6, 10)
            d.ellipse(
                (a - s, b - s, a + s, b + s),
                fill=tuple(int(min(255, v * rng.uniform(0.75, 1.12))) for v in c),
            )
        d.rectangle((x, y - h * 0.36, x + w, y), fill=(150, 110, 68))
        d.line((x, y - h * 0.18, x + w, y - h * 0.18), fill=(100, 72, 44), width=2)
        return w + 6

    return f


for j in range(2):
    sh(
        'veg%d' % j,
        crate([[190, 45, 40], [225, 130, 40], [110, 150, 60], [215, 190, 70], [90, 55, 85], [200, 170, 120]]),
        (120, 118, 104),
        rows=3,
    )


def jar(d, x, y, h):
    w = int(rng.integers(26, 44))
    q = h * rng.uniform(0.5, 0.85)
    c = C([[120, 70, 40], [190, 150, 90], [90, 50, 30], [200, 190, 170], [150, 60, 50]])
    d.rounded_rectangle((x, y - q, x + w, y), 5, fill=c)
    d.rectangle((x + 3, y - q - 6, x + w - 3, y - q), fill=(50, 48, 46))
    d.rectangle((x + 5, y - q * 0.65, x + w - 5, y - q * 0.3), fill=(232, 226, 208))
    return w + int(rng.integers(3, 12))


for j in range(2):
    sh('jar%d' % j, jar, (74, 56, 42))


def loaf(d, x, y, h):
    w = int(rng.integers(50, 105))
    q = h * rng.uniform(0.3, 0.55)
    c = C([[190, 130, 70], [150, 92, 46], [214, 164, 100]])
    d.ellipse((x, y - q * 1.5, x + w, y + q * 0.3), fill=c)
    [
        d.line(
            (x + w * k, y - q * 1.2, x + w * (k + 0.1), y - q * 0.6),
            fill=tuple(min(255, v + 40) for v in c),
            width=3,
        )
        for k in (0.25, 0.45, 0.65)
    ]
    return w + int(rng.integers(2, 12))


for j in range(2):
    sh('bread%d' % j, loaf, (196, 178, 146), rows=4)


def specs(d, x, y, h):
    c = C([[30, 30, 34], [110, 60, 36], [60, 70, 90], [150, 120, 70]])
    yy = y - h * 0.45
    for k in (0, 26):
        d.rounded_rectangle((x + k, yy - 8, x + k + 20, yy + 8), 6, outline=c, width=3)
    d.line((x + 20, yy, x + 26, yy), fill=c, width=3)
    return 74


for j in range(2):
    sh('glas%d' % j, specs, (232, 232, 228), rows=7, board=(200, 204, 206))


def pack(d, x, y, h):
    w = int(rng.integers(26, 64))
    q = h * rng.uniform(0.45, 0.92)
    c = C([[235, 235, 235], [80, 140, 190], [90, 170, 120], [210, 90, 90], [240, 200, 90], [150, 120, 180]])
    k = int(rng.integers(1, 4))
    for i in range(k):
        d.rectangle((x + i * (w + 1), y - q, x + i * (w + 1) + w, y), fill=c)
        d.rectangle(
            (x + i * (w + 1) + 4, y - q * 0.8, x + i * (w + 1) + w - 4, y - q * 0.5),
            fill=tuple(255 - int((255 - v) * 0.25) for v in c),
        )
    return k * (w + 1) + int(rng.integers(2, 10))


for j in range(2):
    sh('pack%d' % j, pack, (222, 224, 222), rows=5, board=(190, 192, 194))
sh('toy0', pack, (120, 150, 180), rows=3)


def tool(d, x, y, h):
    c = C([[170, 172, 176], [190, 60, 40], [50, 52, 58], [220, 170, 50]])
    L = h * rng.uniform(0.5, 0.9)
    w = int(rng.integers(6, 14))
    d.rectangle((x + 14, y - h, x + 14 + w, y - h + L), fill=c)
    d.ellipse((x + 8, y - h - 2, x + 22 + w, y - h + 18), outline=c, width=5)
    return int(rng.integers(38, 66))


for j in range(2):
    sh('tool%d' % j, tool, (128, 104, 78), rows=3, board=None)


def bottle(d, x, y, h):
    w = int(rng.integers(15, 24))
    q = h * rng.uniform(0.72, 0.95)
    c = C([[40, 70, 44], [110, 60, 24], [200, 205, 200], [70, 30, 34], [170, 120, 50]])
    d.rounded_rectangle((x, y - q * 0.62, x + w, y), 4, fill=c)
    d.rectangle((x + w * 0.32, y - q, x + w * 0.68, y - q * 0.6), fill=c)
    d.rectangle((x + 1, y - q * 0.42, x + w - 1, y - q * 0.18), fill=(222, 212, 186))
    return w + int(rng.integers(3, 9))


for j in range(2):
    sh('bott%d' % j, bottle, (58, 40, 28))


def sleeve(d, x, y, h):
    q = int(h * 0.92)
    c = C(BK)
    d.rectangle((x, y - q, x + q, y), fill=c)
    e = C(BK)
    s = q * rng.uniform(0.2, 0.4)
    a, b = x + q * 0.5, y - q * 0.5
    (d.ellipse if rng.random() < 0.6 else d.rectangle)((a - s, b - s, a + s, b + s), fill=e)
    return q + int(rng.integers(5, 14))


for j in range(2):
    sh('reco%d' % j, sleeve, (40, 40, 46))


def cloth(d, x, y, h):
    w = int(rng.integers(20, 46))
    c = C([[40, 48, 70], [210, 208, 200], [120, 40, 46], [70, 84, 70], [60, 60, 64], [160, 130, 100]])
    d.polygon(
        [
            (x + w * 0.3, y - h * 0.95),
            (x + w * 0.7, y - h * 0.95),
            (x + w, y - h * 0.8),
            (x + w * 0.95, y - h * 0.05),
            (x + w * 0.05, y - h * 0.05),
            (x, y - h * 0.8),
        ],
        fill=c,
    )
    d.line((x + w * 0.5, y - h, x + w * 0.5, y - h * 0.9), fill=(200, 200, 200), width=2)
    return w + int(rng.integers(0, 6))


for j in range(2):
    sh('clot%d' % j, cloth, (200, 198, 190), rows=2, board=None)


def panel(d, x, y, h):
    d.rectangle((x, y - h, x + 110, y), fill=(176, 166, 148))
    d.rectangle((x + 8, y - h + 8, x + 102, y - 8), outline=(140, 130, 112), width=3)
    return 118


for j in range(2):
    sh('wall%d' % j, panel, (150, 140, 124), rows=2, board=None)
old = list(o)
_font = font


def font(k, s):  # upright faces for the small print
    c = [
        f
        for f in glob.glob('/usr/share/fonts/**/*.ttf', recursive=True)
        if k.replace('Condensed', '') + '.ttf' in f and 'Mono' not in f
    ]
    return ImageFont.truetype(sorted(c)[-1], s) if c else _font(k, s)


# --- small print: notices, menus, covers, plates (materials for these are in materials_street2.txt)
r2 = np.random.default_rng(21)
R_ = lambda a, b: int(r2.integers(a, b))


def fit(d, xy, t, f, s, fill, w, anchor='mm'):
    while d.textlength(t, font=font(f, s)) > w and s > 7:
        s -= 1
    d.text(xy, t, font=font(f, s), fill=fill, anchor=anchor)


def atlas(n, cols, rows, w, h, fns):
    im = Image.new('RGB', (cols * w, rows * h), (230, 228, 222))
    for i in range(cols * rows):
        t = Image.new('RGB', (w, h))
        fns[i % len(fns)](ImageDraw.Draw(t), w, h, i)
        im.paste(t, ((i % cols) * w, (i // cols) * h))
    o[n] = np.array(im)


def bill(lines, bg, fg, art=None, border=None, f='Sans-Bold'):
    def g(d, w, h, i):
        d.rectangle((0, 0, w, h), fill=bg)
        y = h * 0.10
        if border:
            d.rectangle((6, 6, w - 7, h - 7), outline=border, width=4)
        if art:
            art(d, w, h)
            y = h * 0.60
        n = len(lines)
        for j, (t, s) in enumerate(lines):
            fit(
                d,
                (w / 2, y + (j + 0.5) * (h * 0.94 - y) / n),
                t,
                f if j == 0 else 'Sans-Bold',
                int(s * w / 256),
                fg,
                w * 0.88,
            )

    return g


def a_cat(d, w, h):
    c = (70, 60, 55)
    d.rectangle((w * 0.12, h * 0.08, w * 0.88, h * 0.56), fill=(196, 190, 178))
    d.ellipse((w * 0.32, h * 0.20, w * 0.68, h * 0.46), fill=c)
    d.polygon([(w * 0.34, h * 0.28), (w * 0.36, h * 0.12), (w * 0.48, h * 0.22)], fill=c)
    d.polygon([(w * 0.66, h * 0.28), (w * 0.64, h * 0.12), (w * 0.52, h * 0.22)], fill=c)
    for k in (0.43, 0.57):
        d.ellipse((w * k - 9, h * 0.30 - 7, w * k + 9, h * 0.30 + 7), fill=(210, 190, 60))


def a_sun(d, w, h):
    d.rectangle((0, 0, w, h * 0.58), fill=(120, 180, 210))
    d.ellipse((w * 0.55, h * 0.08, w * 0.85, h * 0.30), fill=(250, 210, 80))
    d.polygon([(0, h * 0.58), (w * 0.35, h * 0.25), (w * 0.7, h * 0.58)], fill=(70, 120, 70))
    d.polygon([(w * 0.4, h * 0.58), (w * 0.8, h * 0.33), (w, h * 0.58)], fill=(50, 95, 60))


def a_note(d, w, h):
    for k in range(5):
        d.line((w * 0.1, h * (0.18 + k * 0.06), w * 0.9, h * (0.18 + k * 0.06)), fill=(40, 40, 40), width=3)
    for k in range(7):
        x = w * (0.17 + k * 0.11)
        y = h * (0.2 + 0.05 * ((k * 3) % 5))
        d.ellipse((x - 11, y - 8, x + 11, y + 8), fill=(30, 30, 30))
        d.line((x + 10, y, x + 10, y - 46), fill=(30, 30, 30), width=4)


def a_disc(d, w, h):
    for k, c in enumerate(((20, 20, 24), (200, 70, 40), (240, 220, 180), (20, 20, 24))):
        q = w * (0.40 - 0.11 * k)
        d.ellipse((w / 2 - q, h * 0.32 - q, w / 2 + q, h * 0.32 + q), fill=c)


def a_cup(d, w, h):
    d.rectangle((0, 0, w, h * 0.58), fill=(214, 196, 166))
    d.ellipse((w * 0.14, h * 0.40, w * 0.86, h * 0.54), fill=(236, 232, 224))
    d.pieslice((w * 0.24, h * 0.10, w * 0.76, h * 0.62), 0, 180, fill=(250, 250, 248))
    d.ellipse((w * 0.24, h * 0.29, w * 0.76, h * 0.43), fill=(96, 58, 34))
    d.arc((w * 0.68, h * 0.36, w * 0.90, h * 0.50), -80, 120, fill=(250, 250, 248), width=10)


def a_bun(d, w, h):
    d.rectangle((0, 0, w, h * 0.58), fill=(240, 226, 196))
    for k in range(6):
        x = w * (0.24 + 0.26 * (k % 3))
        y = h * (0.2 + 0.2 * (k // 3))
        d.ellipse((x - 34, y - 26, x + 34, y + 26), fill=(186, 116, 54))
        d.arc((x - 20, y - 15, x + 20, y + 15), 0, 300, fill=(110, 60, 26), width=6)


def a_flow(d, w, h):
    d.rectangle((0, 0, w, h * 0.58), fill=(238, 232, 224))
    for _ in range(26):
        x, y = w * r2.uniform(0.12, 0.88), h * r2.uniform(0.08, 0.50)
        c = [(214, 80, 110), (240, 180, 60), (200, 150, 210), (250, 250, 246)][R_(0, 4)]
        for k in range(6):
            a = k * np.pi / 3
            d.ellipse(
                (
                    x + 13 * np.cos(a) - 9,
                    y + 13 * np.sin(a) - 9,
                    x + 13 * np.cos(a) + 9,
                    y + 13 * np.sin(a) + 9,
                ),
                fill=c,
            )
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(120, 90, 30))


def a_glass(d, w, h):
    d.rectangle((0, 0, w, h * 0.58), fill=(206, 220, 226))
    for k in (0.30, 0.70):
        d.rounded_rectangle(
            (w * k - 44, h * 0.22, w * k + 44, h * 0.42),
            26,
            outline=(40, 36, 34),
            width=9,
            fill=(226, 236, 240),
        )
    d.line((w * 0.47, h * 0.29, w * 0.53, h * 0.29), fill=(40, 36, 34), width=9)


def a_bike(d, w, h):
    for k in (0.28, 0.72):
        d.ellipse((w * k - 44, h * 0.40 - 44, w * k + 44, h * 0.40 + 44), outline=(30, 30, 34), width=6)
    p = lambda x, y: (w * x, h * y)
    d.line(
        [p(0.28, 0.40), p(0.42, 0.24), p(0.64, 0.24), p(0.47, 0.40), p(0.28, 0.40)],
        fill=(190, 60, 40),
        width=8,
    )
    d.line([p(0.72, 0.40), p(0.62, 0.18), p(0.70, 0.16)], fill=(190, 60, 40), width=8)
    d.line([p(0.47, 0.40), p(0.40, 0.19)], fill=(190, 60, 40), width=8)
    d.line([p(0.35, 0.19), p(0.45, 0.19)], fill=(30, 30, 34), width=10)


P = [
    bill(
        [("LOST CAT", 44), ("Answers to Biscuit", 24), ("Please check sheds", 22)],
        (250, 250, 246),
        (20, 20, 20),
        a_cat,
    ),
    bill(
        [("SUMMER FETE", 40), ("Sat 14th 11am-4pm", 24), ("Mercer Recreation Ground", 22)],
        (250, 240, 200),
        (40, 60, 90),
        a_sun,
    ),
    bill(
        [("OPEN MIC", 46), ("Thursdays from 8", 28), ("FREE ENTRY", 24)], (230, 200, 70), (24, 24, 24), a_note
    ),
    bill(
        [("SLOW GLASS", 46), ("live at The Lantern", 26), ("Friday 9pm", 28)],
        (190, 60, 40),
        (250, 240, 220),
        a_disc,
    ),
    bill([("FRESH ROAST", 40), ("ground to order", 26)], (60, 40, 30), (244, 232, 210), a_cup),
    bill([("BAKED TODAY", 40), ("buns 6 for 7.50", 26)], (150, 60, 40), (250, 240, 220), a_bun),
    bill([("SEASONAL BUNCHES", 34), ("from 8.00", 30)], (70, 90, 70), (250, 250, 244), a_flow),
    bill([("EYE TESTS", 44), ("book inside today", 26)], (24, 60, 110), (250, 250, 250), a_glass),
    bill([("SERVICE & REPAIR", 34), ("while you wait", 26)], (222, 214, 196), (30, 30, 34), a_bike),
    bill([("SALE", 92), ("UP TO", 34), ("HALF PRICE", 46)], (200, 26, 30), (255, 255, 255)),
    bill(
        [("YOGA", 70), ("Tuesdays 7pm", 32), ("Church Hall", 32), ("all welcome", 26)],
        (90, 60, 120),
        (250, 240, 250),
        f='Serif-BoldItalic',
    ),
    bill(
        [("STAFF WANTED", 38), ("Part time", 32), ("Apply within", 32)],
        (252, 252, 248),
        (20, 20, 20),
        border=(20, 20, 20),
    ),
    bill(
        [("JUMBLE SALE", 40), ("Saturday 10am", 32), ("Scout Hut", 32), ("teas & cakes", 26)],
        (170, 205, 150),
        (30, 40, 30),
        border=(30, 60, 30),
        f='Serif-Bold',
    ),
    bill([("GUITAR LESSONS", 34), ("all ages", 30), ("ask for Tom", 26)], (248, 232, 170), (30, 30, 30)),
    bill([("NEW IN", 70), ("this week", 36)], (30, 90, 100), (250, 250, 240), f='Serif-BoldItalic'),
    bill(
        [("CHOIR", 60), ("needs tenors", 32), ("Wed 7.30pm", 32)],
        (245, 245, 240),
        (120, 30, 40),
        border=(120, 30, 40),
        f='Serif-Bold',
    ),
]
atlas('sg_bills', 8, 2, 256, 352, P)
atlas(
    'sg_hours',
    2,
    1,
    256,
    256,
    [
        bill(
            [
                ("OPENING HOURS", 30),
                ("Mon - Fri  9.00 - 5.30", 22),
                ("Saturday  9.00 - 5.00", 22),
                ("Sunday  closed", 22),
            ],
            (24, 26, 30),
            (236, 232, 220),
            border=(236, 232, 220),
            f='Serif-Bold',
        ),
        bill(
            [("OPEN", 60), ("7 days", 30), ("8 till 6", 36)],
            (244, 240, 230),
            (24, 40, 60),
            border=(24, 40, 60),
            f='Serif-Bold',
        ),
    ],
)
atlas(
    'sg_door',
    2,
    2,
    256,
    128,
    [
        bill([("OPEN", 70)], (250, 250, 246), (20, 100, 50), border=(20, 100, 50)),
        bill([("CLOSED", 60)], (250, 250, 246), (160, 30, 30), border=(160, 30, 30)),
        bill([("PUSH", 60)], (196, 160, 70), (40, 30, 10)),
        bill([("CARDS WELCOME", 30), ("no cash held here overnight", 18)], (250, 250, 250), (30, 30, 30)),
    ],
)


def menu(L, t):
    def g(d, w, h, i):
        d.rectangle((0, 0, w, h), fill=(26, 28, 28))
        fit(d, (w / 2, h * 0.1), t, 'Serif-BoldItalic', 52, (240, 236, 220), w * 0.8)
        d.line((w * 0.2, h * 0.18, w * 0.8, h * 0.18), fill=(200, 190, 160), width=3)
        for j, (a, b) in enumerate(L):
            y = h * (0.27 + j * 0.095)
            d.text((w * 0.08, y), a, font=font('Serif-Bold', 30), fill=(232, 230, 218), anchor='lm')
            d.text((w * 0.92, y), b, font=font('Serif-Bold', 30), fill=(236, 200, 120), anchor='rm')

    return g


atlas(
    'sg_menu',
    3,
    1,
    512,
    512,
    [
        menu(
            [
                ("Espresso", "2.40"),
                ("Flat white", "3.20"),
                ("Cappuccino", "3.30"),
                ("Latte", "3.40"),
                ("Mocha", "3.70"),
                ("Filter", "2.60"),
                ("Hot chocolate", "3.50"),
            ],
            "Coffee",
        ),
        menu(
            [
                ("Cinnamon bun", "2.80"),
                ("Carrot cake", "3.40"),
                ("Flapjack", "2.50"),
                ("Soup & bread", "6.50"),
                ("Toastie", "5.80"),
                ("Porridge", "4.20"),
                ("Scone & jam", "3.20"),
            ],
            "Food",
        ),
        menu(
            [
                ("Best bitter", "4.80"),
                ("Pale ale", "5.10"),
                ("Dry cider", "4.90"),
                ("House red", "5.60"),
                ("House white", "5.60"),
                ("Pie & mash", "11.50"),
                ("Crisps", "1.20"),
            ],
            "Today",
        ),
    ],
)
atlas(
    'sg_price',
    4,
    3,
    160,
    112,
    [
        bill([(a, 40), (b, 64)], (250, 248, 236), (20, 20, 20), border=(30, 110, 50))
        for a, b in (
            ("Tomatoes", "2.40"),
            ("Bramleys", "1.80"),
            ("Carrots", "90p"),
            ("Oranges", "5 for 2.00"),
            ("Lemons", "40p"),
            ("Potatoes", "1.10"),
            ("Plums", "2.60"),
            ("Cabbage", "1.20"),
            ("Pears", "1.90"),
            ("Leeks", "1.60"),
            ("Onions", "85p"),
            ("Beetroot", "1.30"),
        )
    ],
)


def cover(d, w, h, i):
    c = C(BK)
    e = C([[240, 235, 220], [230, 190, 80], [30, 30, 36], [210, 90, 60], [120, 170, 190]])
    d.rectangle((0, 0, w, h), fill=c)
    k = R_(0, 5)
    if k == 0:
        q = w * 0.28
        d.ellipse((w / 2 - q, h * 0.55 - q, w / 2 + q, h * 0.55 + q), fill=e)
    if k == 1:
        [d.rectangle((0, h * (0.42 + 0.12 * j), w, h * (0.47 + 0.12 * j)), fill=e) for j in range(4)]
    if k == 2:
        d.polygon([(0, h), (w * 0.5, h * 0.4), (w, h)], fill=e)
    if k == 3:
        d.rectangle((w * 0.12, h * 0.36, w * 0.88, h * 0.9), outline=e, width=5)
        d.line((w * 0.12, h * 0.9, w * 0.88, h * 0.36), fill=e, width=5)
    if k == 4:
        [
            d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=e)
            for x, y in zip(r2.uniform(w * 0.1, w * 0.9, 16), r2.uniform(h * 0.4, h * 0.95, 16))
        ]
    t = [
        "TIDE",
        "The Long Now",
        "SALT",
        "Nine Clocks",
        "Orchard",
        "Low Light",
        "NORTH",
        "Marsh & Moor",
        "Bread",
        "The Ferry",
        "Red Shift",
        "Harbour",
        "Slow",
        "Ember",
        "Wren",
        "A Quiet Year",
    ][R_(0, 16)]
    fit(
        d,
        (w / 2, h * 0.15),
        t,
        ['Serif-Bold', 'Sans-Bold', 'Serif-BoldItalic'][R_(0, 3)],
        30,
        (250, 248, 236),
        w * 0.86,
    )
    d.rectangle((w * 0.3, h * 0.255, w * 0.7, h * 0.27), fill=(240, 236, 220))


atlas('sg_covers', 8, 4, 128, 192, [cover])


def sleeve2(d, w, h, i):
    c = C(BK)
    e = C(BK)
    g = C([[240, 235, 220], [230, 190, 80], [210, 90, 60]])
    d.rectangle((0, 0, w, h), fill=c)
    k = i % 4
    if k == 0:
        [
            d.ellipse((w / 2 - q, h / 2 - q, w / 2 + q, h / 2 + q), fill=[e, g][j % 2])
            for j, q in enumerate((52, 40, 28, 14))
        ]
    if k == 1:
        [
            d.polygon(
                [(0, h), (w * (j + 1) / 6, 0), (w * (j + 1.5) / 6, 0), (w * 0.2, h)], fill=[e, g][j % 2]
            )
            for j in range(5)
        ]
    if k == 2:
        d.rectangle((0, h * 0.55, w, h), fill=e)
        d.ellipse((w * 0.3, h * 0.2, w * 0.7, h * 0.6), fill=g)
    if k == 3:
        [
            d.rectangle(
                (w * 0.1 + j * 18, h * (0.2 + 0.1 * ((j * 7) % 5)), w * 0.1 + j * 18 + 11, h * 0.9),
                fill=[e, g][j % 2],
            )
            for j in range(6)
        ]
    if i % 3:
        fit(
            d,
            (w / 2, h * 0.1),
            ["SLOW GLASS", "BLUE SHIFT", "THE FERRYMEN", "OWL HOUR", "Marlowe Trio", "KITES"][R_(0, 6)],
            'Sans-Bold',
            18,
            (250, 248, 236),
            w * 0.9,
        )


atlas('sg_lps', 6, 4, 128, 128, [sleeve2])
im = Image.new('RGB', (256, 384), (252, 252, 250))
d = ImageDraw.Draw(im)
y = 20
for t, s in (
    ("E", 96),
    ("F P", 70),
    ("T O Z", 52),
    ("L P E D", 38),
    ("P E C F D", 28),
    ("E D F C Z P", 20),
    ("F E L O P Z D", 15),
):
    d.text((128, y + s * 0.45), t, font=font('Serif-Bold', s), fill=(12, 12, 12), anchor='mm')
    y += s * 0.95 + 8
o['sg_eye'] = np.array(im)


def rs_noparking(d, w, h, i):
    d.rectangle((0, 0, w, h), fill=(252, 220, 60))
    d.rectangle((4, 4, w - 5, h - 5), outline=(20, 20, 20), width=3)
    q = w * 0.30
    d.ellipse((w / 2 - q, h * 0.25 - q, w / 2 + q, h * 0.25 + q), fill=(190, 20, 30))
    q *= 0.8
    d.ellipse((w / 2 - q, h * 0.25 - q, w / 2 + q, h * 0.25 + q), fill=(20, 60, 150))
    d.line((w * 0.34, h * 0.17, w * 0.66, h * 0.33), fill=(190, 20, 30), width=11)
    fit(d, (w / 2, h * 0.56), "No waiting", 'Sans-Bold', 28, (15, 15, 15), w * 0.86)
    fit(d, (w / 2, h * 0.70), "at any time", 'Sans-Bold', 28, (15, 15, 15), w * 0.86)


def rs_park(d, w, h, i):
    d.rectangle((0, 0, w, h), fill=(250, 250, 250))
    d.rectangle((4, 4, w - 5, h - 5), outline=(20, 60, 150), width=3)
    d.rounded_rectangle((w * 0.28, h * 0.06, w * 0.72, h * 0.36), 8, fill=(20, 60, 150))
    d.text((w / 2, h * 0.21), "P", font=font('Sans-Bold', 64), fill=(255, 255, 255), anchor='mm')
    for j, t in enumerate(("Mon - Sat", "8 am - 6 pm", "1 hour", "No return", "within 2 hours")):
        fit(d, (w / 2, h * (0.45 + 0.11 * j)), t, 'Sans-Bold', 22, (15, 15, 15), w * 0.86)


def rs_load(d, w, h, i):
    d.rectangle((0, 0, w, h), fill=(250, 250, 250))
    d.rectangle((4, 4, w - 5, h - 5), outline=(20, 20, 20), width=3)
    for j, t in enumerate(("Loading", "only", "Mon - Sat", "7 - 10 am")):
        fit(d, (w / 2, h * (0.2 + 0.2 * j)), t, 'Sans-Bold', 28, (15, 15, 15), w * 0.86)


def rs_20(d, w, h, i):
    d.rectangle((0, 0, w, h), fill=(250, 250, 250))
    q = w * 0.46
    d.ellipse((w / 2 - q, h / 2 - q, w / 2 + q, h / 2 + q), fill=(190, 20, 30))
    q *= 0.80
    d.ellipse((w / 2 - q, h / 2 - q, w / 2 + q, h / 2 + q), fill=(250, 250, 250))
    d.text((w / 2, h / 2), "20", font=font('SansCondensed-Bold', 86), fill=(10, 10, 10), anchor='mm')


atlas('sg_road', 4, 1, 160, 224, [rs_noparking, rs_park, rs_load, rs_20])


def num(d, w, h, i):
    d.rectangle((0, 0, w, h), fill=(22, 24, 26))
    d.text((w / 2, h / 2), str(3 + 2 * i), font=font('Serif-Bold', 52), fill=(226, 190, 110), anchor='mm')


atlas('sg_num', 8, 4, 96, 64, [num])
np.savez_compressed('signs.npz', **o)
with open('materials_signs.txt', 'w') as f:
    for k in old:
        f.write(
            f"{k} {'diffuse' if k.startswith('shelf') else 'coat'} 1 1 1 paint rough=.3 img=mesh/{k}.ppm T=300\n"
        )
