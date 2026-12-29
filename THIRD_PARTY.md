# Third-party components

## Included in this repository

| Component | Used for | Licence |
|---|---|---|
| [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh, body shapes and rig, processed into `models/people_data.npz` | Bodies and faces of the people | CC0 1.0 |
| [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers), in `src/gpu/vulkan/` | Access to the graphics chip | [Apache-2.0](LICENSES/Apache-2.0.txt), © The Khronos Group Inc. |

`models/signs.npz` holds pictures of invented shop signs. Their lettering was drawn with system fonts; no font files are included. Shop names, vehicles and number plates are made up.

## Downloaded by `scripts/fetch_dependencies.py`

| Component | Used for | Licence |
|---|---|---|
| [Embree 4.4.0](https://github.com/RenderKit/embree) | Ray tracing on the processor | Apache-2.0 |
| [Open Image Denoise 2.3.3](https://github.com/RenderKit/oidn) | Denoising | Apache-2.0 |

Both packages bundle oneTBB (Apache-2.0). Their full notices are in `ext/*/doc` after the download.

## Data behind the spectra

The numbers in `src/spectra.h` were computed from published data, listed table by table in [models/SPECTRA.md](models/SPECTRA.md). The data came from the `pvlib`, `lowtran`, `pyspectral`, `prosail` and `refractiveindex` Python packages, none of which is included here.
