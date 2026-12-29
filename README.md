# cequalsfive

**A high street where the speed of light is 5 m/s.**

A spectral path tracer that shows an ordinary, sunlit street as a person standing on the pavement would see it if light travelled at $`c = 5\ \mathrm{m\,s^{-1}}`$. Walkers move at up to $`0.3c`$, cyclists at $`0.7c`$ and cars at $`0.9c`$, so relativity is visible everywhere.

![The street at c = 5 m/s, in motion](docs/media/preview.webp)

[Watch the full 15 second clip (1080p, 10 MB)](docs/media/street_c5_15s.mp4)

| $`c = 5\ \mathrm{m\,s^{-1}}`$ | Same instant, normal $`c`$ |
|---|---|
| ![Street at c = 5 m/s](docs/media/still_c5.jpg) | ![Street at normal c](docs/media/still_normal_c.jpg) |

Nothing is painted on. Every effect comes from tracing light through space and time and Lorentz-transforming it into the rest frame of whatever it meets.

## What you are seeing

- **Rainbow colours:** the Doppler effect shifts infrared from approaching objects into view. Gases in the air remove bands of it from sunlight, which adds to the stripes.
- **Dark figures:** these are moving away. From cyclists and cars, all the light you could see started out as ultraviolet below 0.3 µm, and hardly any of that reaches the street, so they look black. Walkers are slower: their light started out between about 0.30 and 0.52 µm, partly ordinary visible light, so they look dark brown.
- **Clocks that disagree:** you see a clock at distance $`d`$ as it was $`d/c`$ ago. The far tower lags the near clock by many seconds.
- **Misplaced cars and people:** you see each one where it was when the light left it, so the two pictures above differ even though they show the same instant.
- **Odd shapes and shadows:** bodies are contracted by $`1/\gamma`$ and look rotated, and shadows trail behind their owners.

## With gravity

The pictures above leave gravity out so that the street can be seen. With ordinary gravity and light this slow, light falls noticeably as it travels: a level gaze meets only paving, and the street appears overhead.

![The same instant with gravity, looking up](docs/media/still_c5_gravity.jpg)

[Watch the gravity clip (1080p, 6 MB)](docs/media/street_c5_15s_gravity.mp4)

This is the same place and compass direction as the main picture, but tilted up by 58° with a wider lens and its own exposure. Light from above gains energy as it falls towards you, so the infrared of the upper storeys shifts into view. Clocks at street level run at only 0.37 of your rate. The clip starts at 21.5 s on the camera's clock, so that two walkers pass by.

## Speeds

| | Speed | $`\gamma`$ | Doppler factor, head-on | Doppler factor, receding |
|---|---|---|---|---|
| Walker | 1.4 m/s | 1.04 | 1.33 | 0.75 |
| Cyclist | 3.5 m/s | 1.40 | 2.38 | 0.42 |
| Car | 4.5 m/s | 2.29 | 4.36 | 0.23 |

[docs/PHYSICS.md](docs/PHYSICS.md) explains the model, its assumptions and what it leaves out.

## Run it

You need Python 3.12 or newer and about 3 GB of free disk space. The Windows build targets processors with AVX-512; for others, change `/arch:AVX512` to `/arch:AVX2` in `build.bat`. A graphics chip with Vulkan ray queries makes rendering faster but is optional.

**Linux**

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_dependencies.py    # Embree and Open Image Denoise, into ext/
bash src/build.sh                       # needs g++ with C++17
python setup.py                         # builds the street, cars and people into mesh/
```

**Windows** (needs [Visual Studio or its Build Tools](https://visualstudio.microsoft.com/downloads/) with the C++ workload)

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts\fetch_dependencies.py
build.bat
python setup.py
```

`setup.py` is a plain script that generates the scene, not a package installer, so don't run `pip install .`.

**A quick picture** (Linux; on Windows use `out\render.exe`)

```bash
mkdir -p out
./render root=. scene=scene_main.txt cy=.1 yaw=-24 fov=75 sunaz=155 sunel=50 t0=7.5 w=640 h=360 spp=16 out=out/test
python models/post.py 1.2 out/test.pfm out/test.png
```

Add `c=299792458` for ordinary light. `./render help` lists every option, as does [docs/OPTIONS.md](docs/OPTIONS.md).

**The full set**

```bash
python render_all.py stills           # 2560x1440: c = 5 m/s, normal c, c = 5 m/s with gravity
python render_all.py clip 1080p       # 360 frames, resumes if interrupted
python render_all.py encode 1080p     # needs ffmpeg on the PATH
python render_all.py clip 1080p gravity
python render_all.py encode 1080p gravity
```

Add the word `cpu` to use the processor instead of the graphics chip. The 1080p clip took about 13 s a frame, or 80 minutes, on a laptop's integrated Radeon 860M at 16 samples per pixel.

## Checks

```bash
python test/validate.py               # renderer against independently computed answers
python test/clearance.py              # lists the closest gaps between moving bodies and the street
```

`validate.py` makes 22 comparisons covering light delay, contraction, Doppler shift, moving limbs, shadow lag, brightness and light bent by gravity. Add `gpu=1` or `gpu=0` to pick which version is tested. Details are in [docs/PHYSICS.md](docs/PHYSICS.md#checks).

## Layout

| Path | Contents |
|---|---|
| `src/` | The renderer in C++. `src/gpu/` holds the Vulkan version |
| `models/` | Python that builds the scene, the material tables, denoising across frames and the display transform |
| `test/` | Physics and scene checks |
| `scripts/` | Dependency download |
| `docs/` | Physics, options, code guide and media |
| `render_all.py` | Stills, clip and video encoding |
| `bench.py` | Times the graphics chip against the processor |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the code for anyone changing it.

## Status

- The main scene is finished. At 16 samples per pixel, the light that fast cars throw on the road ahead of them is blotchy in a few frames.
- The gravity still and clip are finished. A few thin dark slits remain in one walker's hair near the end of the clip.

## Licence

The code is released under the [GNU General Public License v3.0](LICENSE). Third-party components keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
