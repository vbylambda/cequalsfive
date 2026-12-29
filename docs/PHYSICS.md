# Physics

## The question

What would a person standing still on a pavement see if light travelled at $`c = 5\ \mathrm{m\,s^{-1}}`$ and everything else looked and moved as normally as possible?

A literal answer isn't possible: with such a low $`c`$, atoms, chemistry and the Earth itself would not exist in their present form. The renderer therefore simulates how light travels and leaves matter alone.

## How light is traced

Each ray starts at the eye and runs backwards in time, carrying a position, a time and a set of wavelengths.

1. After a distance $`d`$ the ray is $`d/c`$ further in the past. Moving bodies are met where they were then.
2. At a body moving at speed $`\beta c`$, the ray is Lorentz-transformed into that body's rest frame. The hit, the surface pose and the reflection are worked out there, at the body's own proper time.
3. Transforming back changes the ray's direction and wavelength. The photon occupation number $`n = I_\lambda \lambda^5 / 2hc^2`$ is the same in every frame, so brightness needs no separate rule.
4. This repeats at each bounce until the ray reaches the sun, the sky, a lamp or a warm surface.

Light delay, contraction, apparent rotation, Doppler shift, beaming, time dilation and lagging shadows all follow from these steps. For a body with Doppler factor

```math
D = \frac{1}{\gamma\,(1 - \beta\cos\theta)}
```

where $`\theta`$ is the angle between its motion and the direction of the light travelling to the eye, a wavelength emitted at $`\lambda`$ arrives at $`\lambda/D`$, and total radiance scales as $`D^4`$.

Because $`D`$ reaches 4.4 one way and 0.23 the other, materials, sunlight and heat are modelled from 0.05 to 30 µm rather than over visible light alone.

## Gravity

Gravity is optional (`g=9.81`) and is treated as a uniform field: the street is held at rest while free-falling frames accelerate past it. The horizon lies

```math
\frac{c^2}{g} \approx 2.5\ \mathrm{m}
```

below the eye. Light from the street curves so strongly that a level camera sees only paving, and the street appears overhead. Clocks on the ground run at about 0.37 of the eye's rate. Two effects are missing when gravity is on: light scattered inside skin, and sunlight thrown back onto the street by windows. Indoor lamps are still included but look noisier.

The main pictures leave gravity out so that the street can be seen, not because it would be negligible.

## Assumptions

- **Wavelengths, not frequencies, keep their everyday values** when $`c`$ changes. Stationary objects therefore keep their usual colours.
- **The observer is at rest** relative to the street.
- **Bodies move at constant velocity.** Limbs, wheels and leaves move within the body's rest frame.
- **One exposure and one tone curve** are used for the main still, the normal-$`c`$ still and the clip.

## Left out

- Changes to atoms, chemistry, materials or the human eye
- The Earth's rotation, orbit and curvature
- Sound
- Gravity from the objects in the scene

## Measured and estimated data

Material and sunlight spectra mix tabulated measurements, published models and estimates. The *kind* of colour shift shown is well founded, but exact hues depend partly on estimates, most of all for ultraviolet and infrared reflectance of brick, paint, cloth and rubber. [models/SPECTRA.md](../models/SPECTRA.md) labels every table as measured, computed, digitised or estimated and gives its source.

## Checks

`python test/validate.py` compares the renderer with answers worked out separately in Python.

| Check | Compared with |
|---|---|
| Light delay and contraction | Retarded positions found by bisection |
| Emission time and proper time | The same solution |
| Doppler factor | The formula above |
| Animated limbs at up to 0.86c | The pose at the limb's own proper time |
| Outline of a moving sphere | An exact circle (Penrose) |
| Glowing body at 0, 0.5c and 0.9c | A black body at temperature $`DT`$ |
| Mirror approaching at 0.5c | A reflection at $`T(1+\beta)/(1-\beta)`$ |
| Shadow of a moving plate | Edges computed with light delay |
| Sunlit moving surface | An independent spectral integral |
| Rays in gravity | The light cone in free-fall coordinates |
| Car-sized box at 0.9c in gravity | Light paths followed in 3000 short steps |
| Limb swinging at up to 0.88c in gravity | The same |

The checks don't cover the animated people or the timed traffic lights. `test/furnace.cpp` is a separate energy-conservation test of the surface models.
