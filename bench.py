"""Compares gpu=1 with the CPU on this machine: same scene, samples and settings, taking turns, with the power state noted.
python bench.py [w h spp [rounds]]"""

import subprocess, sys, os, re, ctypes

H = os.path.dirname(os.path.abspath(__file__))
os.chdir(H)
w, h, spp, n = (sys.argv[1:] + ['1280', '720', '16', '2'][len(sys.argv) - 1 :])[:4]


def power():
    class S(ctypes.Structure):
        _fields_ = [
            ('ac', ctypes.c_ubyte),
            ('f', ctypes.c_ubyte),
            ('pct', ctypes.c_ubyte),
            ('sf', ctypes.c_ubyte),
            ('t', ctypes.c_ulong),
            ('u', ctypes.c_ulong),
        ]

    if os.name != 'nt':
        return '?'
    s = S()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return f"{'mains' if s.ac==1 else 'battery'} {s.pct}%"


ROOT = '..' if os.path.exists('../scene_main.txt') else '.'
CAM = f'root={ROOT} scene=scene_main.txt cy=.1 yaw=-24 fov=75 sunaz=155 sunel=50 aperture=4.3 focus=7 t0=7.5 shutter=.0208333 aov=1 cleanaux=0'.split()
for k in range(int(n)):
    for m in ('gpu=1', 'gpu=0'):
        p = power()
        r = subprocess.run(
            [
                os.path.join('out', 'render.exe') if os.name == 'nt' else './render',
                *CAM,
                f'w={w}',
                f'h={h}',
                f'spp={spp}',
                m,
                'nf=2',
                'gpuprof=1',
                'out=out/b_' + m[-1],
            ],
            capture_output=True,
            text=True,
        )
        print(m, '|', p, '->', power(), '| exit', r.returncode)
        print(
            '\n'.join(
                l for l in r.stderr.split('\n') if ' ms' in l or 't=' in l or 'GB' in l or 'failed' in l
            ),
            flush=True,
        )
