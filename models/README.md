# Modelling guide
- Python and numpy only (no scipy or skimage). Use `meshlib.py` (read it). Metres, z up.
- File format of `.msh`, all little-endian: the bytes `MSH1`; four int32 (poses T, vertices V, faces F, material names M); M names of 64 bytes, padded with zeros; float32 positions (T,V,3), normals (T,V,3) and uv (V,2); int32 faces (F,3) and, for each face, the number of its material name.
- Movers: +x forward, +y left, z=0 is the ground, origin at body centre. `Mesh.save(fn)`; vertices may be (T,N,3) for a looping animation (first frame == last frame).
- Materials: one text file per modeller, `materials_<who>.txt`, lines: `name type r g b class key=val ...` (rgb = LINEAR albedo).
  types diffuse|coat|metal|glass|emit. classes (reflectance outside the visible) mineral fabric skin plant paint metal chrome dark asphalt hair.
  coat = clear dielectric gloss (rough=0.05 car paint .. 0.5) over colour; metal rough=..; glass is a thin pane (single layer, two-sided); emit: emT=<K> power=<fraction of blackbody radiance> exp=<beam exponent>, or led=<peak um> ledw=<um> power=.
  T=<kelvin> is the real surface temperature: thermal infrared matters because Doppler shifts it into view (skin 306, clothing 300, engine grille ~330, tyres 310, default 295).
  tex= noise|cloth|wood|streak|img... (see surf() in ../src/shade.h).
- Wheels: every rotating part uses a material with `wheel=1` and uv = (dx,dz) offset from the axle in METRES. The renderer supplies rotation (speed/Rw). Do not animate wheels.
  Spokes: flat disc (meshlib.disc(..., axis='y', wheel=True)) with material `tex=spokes wheel=1 nsp=<count> sw=<half width m> hub=<solid inside this radius> rim=<solid outside this radius>`; gaps are see-through. Put a dark/brake disc behind it. Tyres/rims are surfaces of revolution about the axle (give them wheel=1 and proper uvs too).
- Preview (scene file lines: `materials f`, `static f.msh`, `mover f.msh x y z yaw_deg speed_mps tau0 period Rw bright01`):
  `./render root=. scene=scene_x.txt out=out/x w=640 h=400 spp=32 cx=.. cy=.. cz=.. yaw=.. pitch=.. fov=40 sunaz=200 sunel=45 c=3e8`, run from the top folder, writes out/x.pfm (linear sRGB, 1.0 = sunlit white). Turn it into a picture with `python models/post.py 1.2 out/x.pfm out/x.png`. Include a ground quad.
