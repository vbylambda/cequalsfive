# Options of the renderer

`./render scene=<file> [option=value ...]` writes a `.pfm` file, which `models/post.py` turns into a `.png`. This list matches `./render help`.

## Scene and picture

| Option | Default | Meaning |
|---|---|---|
| `scene` | (required) | scene file, relative to root |
| `root` | . | folder that the paths in the scene file start from |
| `out` | out | output name without the .pfm ending |
| `w` | 640 | width in pixels |
| `h` | 360 | height in pixels |
| `spp` | 16 | light paths per pixel |
| `depth` | 7 | most bounces per light path |
| `seed` | 0 | random seed; it is added to the frame number, so keep seeds 1000 apart |
| `threads` | all | processor threads |
| `denoise` | 1 | 0 leaves the picture noisy |
| `raw` | 0 | 1 also writes the picture before denoising, as .raw |
| `aov` | 0 | 1 also writes .raw, .alb (albedo), .nrm (normal) and .msk (movement masks) |
| `cleanaux` | 1 | 0 tells the denoiser that albedo and normals are noisy |

## Time

| Option | Default | Meaning |
|---|---|---|
| `t0` | 0 | time at the camera, in s |
| `dt` | 1/24 | time between frames, in s |
| `f0` | 0 | number of the first frame |
| `nf` | 1 | number of frames; with more than one, _0000 and so on is added to the name |
| `resume` | 0 | 1 skips frames that are already on disk |
| `shutter` | 0 | exposure time in s, centred on the frame time |
| `subframes` | auto | time steps across the exposure (1 to 64), processor only |

## Physics

| Option | Default | Meaning |
|---|---|---|
| `c` | 5 | speed of light in m/s; 299792458 for the everyday world |
| `g` | 0 | uniform gravity in m/s^2; 0 is off |
| `top` | 40 | with gravity: height in m above which only sky is left |
| `gnoshift` | 0 | 1 leaves out the colour shift caused by gravity |
| `speed` | 1 | multiplies the speed of everything that moves |

## Camera

| Option | Default | Meaning |
|---|---|---|
| `cx` | 0 | position along the street in m |
| `cy` | 0 | position across the street in m |
| `cz` | 1.6 | eye height in m |
| `yaw` | 0 | direction in degrees: 0 looks along +x, positive turns left |
| `pitch` | 0 | upward tilt in degrees |
| `fov` | 70 | horizontal field of view in degrees |
| `shift` | 0 | vertical lens shift, as a share of half the picture height |
| `fish` | 0 | 1 for a fisheye lens, for views wider than 180 degrees |
| `aperture` | 0 | lens diameter in mm; 0 keeps everything sharp |
| `focus` | 7 | distance in m that is in focus |

## Sun and sky

| Option | Default | Meaning |
|---|---|---|
| `sunaz` | 0 | direction of the sun in degrees, counted like yaw |
| `sunel` | 50 | height of the sun in degrees |
| `clouds` | .45 | amount of cloud |
| `nosky` | 0 | 1 makes the sky black, leaving only the sun |

## Graphics chip

| Option | Default | Meaning |
|---|---|---|
| `gpu` | auto | 0 uses the processor, 1 insists on a graphics chip, even one emulated in software |
| `gpudev` | auto | number of the graphics chip to use |
| `gpums` | 60 | longest time in ms that one piece of work may keep the chip busy |
| `gpupool` | 1048576 | light paths in flight |
| `gpuarc` | 65536 | light paths in flight with gravity |
| `gpucl` | 4 | triangles per box on animated bodies |
| `gpuwave` | 0 | 32 or 64 sets the vector width; 0 leaves it to the driver |
| `gpuwhole` | 0 | 1 keeps one tree for the whole cycle of slow bodies |
| `gpucache` | gpu_shaders.cache | file that keeps compiled shaders |
| `gpuprof` | 0 | 1 prints the time per stage |

## Accuracy with gravity

| Option | Default | Meaning |
|---|---|---|
| `gtol` | .003 | how far in m a straight step may stray from the curved path, for camera rays |
| `gtol2` | 4*gtol | the same for shadows and scattered light |
| `gcap` | .3 | longest step, as the angle it spans in radians |
| `mtol` | .002 | how far in m a step may stray in the coordinates of a nearby moving body |

## Sampling (affects noise, not the expected picture, except clamp)

| Option | Default | Meaning |
|---|---|---|
| `clamp` | 0 | limits the brightness of single samples; 0 is off. Loses light |
| `hp` | 5 | how strongly directions on moving bodies favour their direction of motion |
| `hw` | .35 | share of samples drawn that way |
| `aimk` | .003 | how readily samples are aimed at bright vehicles |
| `upk` | .5 | share of samples sent upwards with gravity |
| `rrk` | 20 | how reluctantly dim light paths are ended early |

## Testing and single steps

| Option | Default | Meaning |
|---|---|---|
| `probe` | - | file of rays (time and direction, 4 numbers a line); prints what each one hits |
| `cones` | 1 | 0 follows camera rays by the slower general method, processor only |
| `lx` | 0 | with probe: point on the lens, -1 to 1 |
| `ly` | 0 | with probe: point on the lens, -1 to 1 |
| `wbinfo` | 0 | 1 prints the white balance |
| `dnfile` | - | only denoise files saved with aov=1, given without their endings |
| `dncolor` | dnfile.raw | with dnfile: another file to denoise |
