"""Final renders. Safe to stop and re-run: finished pictures and frames are kept (delete a file to redo it).
python render_all.py stills [spp]        three stills of one instant, 2560x1440: c = 5 m/s, normal c, c = 5 m/s with gravity (default 256 samples)
python render_all.py clip [spp] [n] [first]   15 s at 24 fps, 1280x720 (default 16 samples, 360 frames), steadied across neighbouring frames
    add the word 1080p to either of these two for 1920x1080 (kept apart, in out/clip1080), and gravity for the clip with gravity (out/clip1080_gravity)
python render_all.py encode [first] [crf]              PNG frames -> out/street_c5_15s.mp4
Light is traced on the graphics chip (Vulkan ray queries), or on the CPU where there is no such chip. Add the word cpu to use the CPU anyway.
"""

import subprocess, sys, os, glob, time

H = os.path.dirname(os.path.abspath(__file__))
os.chdir(H)
sys.path.insert(0, 'models')
import post

EXE = os.path.join(H, 'out', 'render.exe') if os.name == 'nt' else os.path.join(H, 'render')
CAM = 'root=. scene=scene_main.txt cy=.1 yaw=-24 fov=75 sunaz=155 sunel=50 aperture=4.3 focus=7'.split()
T = 7.5  # 24 mm-equivalent lens at f/5.6
for k in ('gpu', 'cpu'):
    if k in sys.argv:
        sys.argv.remove(k)
        CAM.append("gpu=" + str(int(k == "gpu")))
HD = '1080p' in sys.argv
HD and sys.argv.remove('1080p')
GR = 'gravity' in sys.argv
GR and sys.argv.remove('gravity')
VW, VH, CL, MP4 = (
    (1920, 1080, 'out/clip1080', 'out/street_c5_15s_1080p.mp4')
    if HD
    else (1280, 720, 'out/clip', 'out/street_c5_15s.mp4')
)
if GR:
    CL += '_gravity'
    MP4 = MP4.replace('.mp4', '_gravity.mp4')
CL = os.environ.get('CLIPDIR', CL)  # test runs: another folder
GRAV = ['pitch=58', 'fov=112', 'g=9.81', 'top=36', 'gtol2=.003', 'gpuarc=262144']
EVG = (
    -0.5
)  # street clocks run at .372 of the eye's here, so the gravity clip starts at 21.5 s, when two walkers are about to pass; with gravity the street stands overhead, so the same camera looks up; the still and the clip share this view and exposure
EV = 1.2  # one exposure and one tone curve for the main still, the normal-c still and the clip; the gravity pair are exposed for themselves
R = 4  # clip: frames borrowed from each side
arg = lambda i, d: type(d)(sys.argv[i]) if len(sys.argv) > i else d


def still(name, *a, ev=EV):
    o = 'out/' + name
    if not os.path.exists(o + '.pfm'):
        subprocess.run(
            [EXE, *CAM, 'w=2560', 'h=1440', f't0={T}', 'shutter=.004', *a, 'out=' + o + '_tmp'], check=True
        )
        os.replace(o + '_tmp.pfm', o + '.pfm')
    post.FOV = float([x for x in [*CAM, *a] if x.startswith('fov=')][-1][4:])
    post.run(ev, o + '.pfm', o + '.png')


def stills(spp):
    still('still_c5_v2', f'spp={spp}')
    still('still_normal_c_v2', f'spp={spp}', 'c=299792458')
    still('still_gravity_v2', f'spp={max(1,spp//2)}', *GRAV, ev=EVG)


def clip(spp, n, first=0):
    import temporal

    post.FOV = 112.0 if GR else 75.0
    os.makedirs(CL, exist_ok=True)
    png = lambda i: f'{CL}/f{i:04d}.png'
    raw = lambda i: f'{CL}/r_{i:04d}'
    todo = [i for i in range(first, n) if not os.path.exists(png(i))]
    if not todo:
        return
    i0 = todo[0]
    b = max(0, i0 - 7)
    a = max(0, b - R)
    t0 = time.time()
    # one renderer process makes all frames, so the scene is loaded once; it skips frames already on disk
    p = subprocess.Popen(
        [
            EXE,
            *CAM,
            f'w={VW}',
            f'h={VH}',
            f'spp={spp}',
            *(GRAV + ['t0=21.5'] if GR else []),
            'shutter=.0208333',
            'aov=1',
            'cleanaux=0',
            'resume=1',
            f'f0={a}',
            f'nf={max(2,n-a)}',
            f'out={CL}/r',
        ]
    )
    fr = {}
    st = temporal.Steady()

    def out(done):
        for j, x in done:
            if not os.path.exists(png(j)):
                post.save(x, CL + '/m.png')
                os.replace(CL + '/m.png', png(j))

    try:
        for i in range(b, n):
            for j in range(max(0, i - R), min(n, i + R + 1)):
                while j not in fr and not os.path.exists(raw(j) + '.pfm'):
                    if p.poll() not in (None, 0):
                        sys.exit(f'renderer stopped with code {p.returncode}')
                    if p.poll() == 0 and not os.path.exists(raw(j) + '.pfm'):
                        sys.exit(f'frame {j} missing')
                    time.sleep(0.5)
                if j not in fr:
                    fr[j] = temporal.Frame(raw(j))
            for j in [j for j in fr if j < i - R]:
                del fr[j]
            if 1:
                C, A, Q, W = temporal.merge(fr, i, Kt=20.0 if GR else 400.0)
                m = CL + '/m'
                for x, e in ((C, '.raw'), (A, '.alb'), (Q, '.nrm')):
                    temporal.write_pfm(m + e, x)
                subprocess.run([EXE, 'dnfile=' + m, 'out=' + m], check=True)
                out(st.push(i, post.picture(EVG if GR else EV, m + '.pfm'), fr[i]))
                k = i + 1 - b
                print(
                    f'frame {i+1}/{n}, {W.mean():.1f} frames averaged, {(time.time()-t0)/k:.0f} s per frame, {(time.time()-t0)/k*(n-i-1)/3600:.1f} h left',
                    flush=True,
                )
            for f in glob.glob(raw(i - R) + '.pfm*') if i >= R else []:
                os.remove(f)
        out(st.flush())
        p.wait()
    finally:
        if p.poll() is None:
            p.terminate()
    for f in glob.glob(CL + '/r_*') + glob.glob(CL + '/m.*'):
        os.remove(f)


def encode(first=0, crf=14):
    ff = (glob.glob('ext/**/ffmpeg.exe', recursive=True) + ['ffmpeg'])[0]
    subprocess.run(
        [
            ff,
            '-y',
            '-framerate',
            '24',
            '-start_number',
            str(first),
            '-i',
            CL + '/f%04d.png',
            '-vf',
            'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
            '-colorspace',
            'bt709',
            '-color_primaries',
            'bt709',
            '-color_trc',
            'iec61966-2-1',
            '-color_range',
            'tv',
            '-c:v',
            'libx264',
            '-crf',
            str(crf),
            '-preset',
            'slow',
            '-movflags',
            '+faststart',
            MP4,
        ],
        check=True,
    )


if __name__ == '__main__':
    k = sys.argv[1] if len(sys.argv) > 1 else ''
    if k == 'stills':
        stills(arg(2, 256))
    elif k == 'clip':
        clip(arg(2, 16), arg(3, 360), arg(4, 0))
    elif k == 'encode':
        encode(arg(2, 0), arg(3, 14))
    else:
        print(__doc__)
