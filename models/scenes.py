"""Writes scene_main.txt. Positions x are where things are at t=0 in the street frame."""

import os, trees

H = os.path.dirname(os.path.abspath(__file__))
o = [
    "materials models/materials_street.txt",
    "materials models/materials_street2.txt",
    "materials models/materials_signs.txt",
    "materials models/materials_cars.txt",
    "materials models/materials_people.txt",
    "static mesh/street.msh",
]
o += ["materials models/materials_trees.txt", "static mesh/trees.msh"] + [
    f"mover mesh/{k}.msh {x} {y} 0 {w} 0 {t} {trees.PERIOD} .3 0" for k, x, y, w, t in trees.TREES
]  # breeze-blown foliage
RW = dict(hatch_red=0.32, hatch_blue=0.32, suv_white=0.34, suv_grey=0.34, van_white=0.32)


def car(k, x, y, yaw, v, z=0, b=1):
    o.append(f"mover mesh/car_{k}.msh {x} {y} {z} {yaw} {v} 0 1 {RW[k]} {b if v else 0}")


LOOP = dict(
    ped_a=2.90, ped_b=1.34, ped_c=1.38, ped_d=1.40, ped_e=1.56, ped_f=2.36
)  # metres per loop, as in people.LOOP


def ped(k, x, y, yaw, v, tau):
    o.append(f"mover mesh/{k}.msh {x} {y} .12 {yaw} {v} {tau} {LOOP[k]/v if v else 8:.4f} .3 0")


def cyc(k, x, y, yaw, v, tau):
    o.append(f"mover mesh/{k}.msh {x} {y} 0 {yaw} {v} {tau} {5.34/v:.4f} .34 1")


for k, x in zip(
    [
        'suv_grey',
        'hatch_red',
        'van_white',
        'hatch_blue',
        'suv_white',
        'hatch_red',
        'suv_grey',
        'hatch_blue',
        'van_white',
        'suv_white',
    ],
    [-2, 5.5, 14, 20.8, 32, 39, 47, 54, 70, 80],
):
    car(k, x, -6.5, 180, 4.5)
for k, x in zip(['van_white', 'hatch_blue', 'suv_white', 'hatch_red'], [58, 27, -7, -40]):
    car(k, x, -4.0, 0, 4.5)  # the lights at x = 40 and 72 turn green at t = -4.2: nothing passes them on red
for k, x in (
    ('hatch_blue', 11.6),
    ('suv_grey', 17.2),
    ('hatch_red', 22.9),
    ('van_white', 47.6),
    ('suv_white', 53.6),
    ('hatch_blue', 59.0),
    ('suv_white', -11),
):
    car(k, x, -9.95, 180, 0)
cyc('cyc_a', 9, -2.2, 0, 3.5, 0.2)
cyc('cyc_b', -14, -2.2, 0, 3.5, 0.9)
cyc('cyc_a', -38, -2.2, 0, 3.5, 0.5)
cyc('cyc_b', 10, -8.25, 180, 3.5, 0.3)
cyc('cyc_a', 37, -8.25, 180, 3.5, 0.8)
cyc('cyc_b', 55, -8.25, 180, 3.5, 0.1)
# walkers keep to one side of the pavement for each direction, so that nobody walks through anyone; the near ones coming towards us are still ahead of the camera when the clip ends
for a in [
    ('ped_c', 5.2, 0.82, 0, 1.4, 0.1),
    ('ped_e', -6, 0.82, 0, 1.5, 0.2),
    ('ped_b', -15, 0.82, 0, 1.4, 0.4),
    # these three drift 2.5 to 4.7 degrees towards the kerb and pass the camera 1.3 to 1.5 m to its right, at 5.1, 9.8 and 13.6 s
    ('ped_d', 6.6, -0.95, 182.5, 1.3, 0.9),
    ('ped_a', 13.7, -0.285, 184.65, 1.4, 0.35),
    ('ped_f', 17, -0.016, 184.65, 1.25, 0.6),
    ('ped_b', 27, -0.3, 180, 1.4, 0.2),
    ('ped_e', 36, -0.4, 180, 1.45, 0.5),
    ('ped_a', 46, -0.5, 180, 1.4, 0.7),
    ('ped_b', 10.5, -11.7, 180, 1.4, 0.15),
    ('ped_e', 22, -11.75, 180, 1.45, 0.75),
    ('ped_c', 34, -11.7, 180, 1.4, 0.45),
    ('ped_b', 46, -11.7, 180, 1.4, 0.05),
    ('ped_d', 58, -11.6, 180, 1.3, 0.35),
    ('ped_d', 3, -12.65, 0, 1.35, 0.5),
    ('ped_f', 9, -12.75, 0, 1.25, 0.3),
    ('ped_a', -8, -12.6, 0, 1.4, 0.55),
]:
    ped(*a)
ped('stand_a', 7.9, -13.65, 60, 0, 0)
ped('stand_b', 13.6, 1.8, 200, 0, 0)
ped('stand_a', 29.5, -13.4, -80, 0, 0)
# people inside the shops: barista, browser, greengrocer, optician, a couple of customers
for k, x, y, yaw in (
    ('stand_b', 22.6, -18.45, 95),
    ('stand_a', 14.1, -15.75, -60),
    ('stand_a', 28.6, -19.0, 85),
    ('stand_b', 8.9, 6.0, -95),
    ('stand_b', 20.3, -15.6, -120),
    ('stand_a', 22.3, 4.7, -80),
):
    ped(k, x, y, yaw, 0, 0)
open(os.path.join(H, '..', 'scene_main.txt'), 'w').write('\n'.join(o) + '\n')
