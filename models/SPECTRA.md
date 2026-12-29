# Where the spectra come from
All tables are in `src/spectra.h`, written by `models/mkspectra.py DATADIR`. DATADIR holds these unpacked PyPI wheels: `pvlib` 0.16.2, `lowtran` 3.1.0, `pyspectral` 0.14.4, `prosail` 2.0.5, `refractiveindex` 1.3.1 (copy of the refractiveindex.info database, CC0). The renderer reads no files.

Labels: **measured** = tabulated measured (or reference-standard) data; **computed** = published formula or model fed with measured coefficients; **digitised** = numbers read from the text of a source; **estimated** = our judgement, no data behind the number. No curve was read off a figure.

## Sun and air (`SUN_R`, `AIR_H2O`, `AIR_O3`, `AIR_GAS`)
| Part | Label | Source |
|---|---|---|
| Sun above the atmosphere, 0.28-4 um | measured (standard) | ASTM G173-03 extraterrestrial column, `pvlib/data/ASTMG173.csv`; https://pvlib-python.readthedocs.io |
| Sun, 0.12-0.28 and 4-10 um | measured (standard) | ASTM E490-00a, `e490_00a.dat` in pyspectral; https://github.com/pytroll/pyspectral |
| Sun beyond 10 um; below 0.1195 um | blended into, then plain, 5778 K black body | no data used |
| Gas absorption 0.28-4 um | measured/standard | -ln(G173 direct / extraterrestrial)/1.5 less Rayleigh and a fitted aerosol (0.0389 l^-0.996). Total from G173; the split into water, ozone and other gases follows LOWTRAN 7. 0.34-0.56 um: LOWTRAN ozone only, so NO2 is left out |
| Gas absorption 4-32 um and 0.19-0.28 um | computed | LOWTRAN 7 band model (Kneizys et al. 1988, AFGL-TR-88-0177; https://apps.dtic.mil/sti/pdfs/ADA206773.pdf), re-coded in mkspectra.py from the DATA statements of `lowtran7.f` (https://github.com/space-physics/lowtran). US Standard Atmosphere 1976, 1.416 cm water, 344 DU ozone, 370 ppm CO2 as in G173; includes N2O, CO, CH4, O2, N2 and the water continuum; leaves out NO2, SO2, NH3, HNO3 |
| Ozone cross-sections in it | measured | Molina & Molina 1986 (185-245 nm), Bass 1985 (245-340 nm), as tabulated in LOWTRAN 7 |
| Below 0.19 um | estimated | set opaque (optical depth 60 for O2); true values are far higher |
| Rayleigh, aerosol | formula, unchanged | aerosol 0.085 l^-1.3 is the scene's own hazier town air, not G173's |

Saturated bands: absorption by many narrow lines does not grow in proportion to the path. The tables hold *effective* vertical depths, -ln(mean transmission)/1.5 at air mass 1.5. They are right at 1.5 and drift away from it: against LOWTRAN itself, band-mean transmission is off by up to 0.014 at air mass 1.3 (the scene's sun), up to 0.05 at 1.0, up to 0.05 too dark at 2, and much too dark inside bands near the horizon (4.4-5.2 um at air mass 5: 0.04 instead of 0.09). Windows are little affected.

## Materials (`REF_A`, `REF_M`, `REF_C`)
Reflectance outside 0.38-0.70 um = A + M r + C chroma (1-r), where r is the colour's own red (infrared) or blue (ultraviolet) reflectance and chroma = (max-min)/max. 0.36-0.38 and 0.70-0.76 um blend into the visible colour, which is unchanged. For lacquered or skin materials the gloss is added by the renderer, so the tables hold the part beneath it.

| Class | Range | Label | Source |
|---|---|---|---|
| skin | 0.25-0.34 um | digitised | First three subjects' averages in the NIST set (Cooksey, Allen, Tsai 2017, https://doi.org/10.6028/jres.122.026; data https://opendata.nist.gov/1832_Data_JResNIST_skinrefl%20v3.txt), less 0.028 surface gloss. The available copy stopped at 349 nm. Scaling with skin colour: estimated |
| skin | 0.72-16 um | computed | Diffusion theory (Farrell, Patterson & Wilson 1992) with reduced scattering 2.45 to 1.15 /mm from 0.65 to 1.35 um and in-vivo absorption 0.013 /mm at 0.76, 0.027 at 0.95 um (review, https://pmc.ncbi.nlm.nih.gov/articles/PMC10368038/); water k from Segelstein 1981. The effective water share 0.30 was chosen to agree with 0.027 /mm at 0.95 um and the in-vivo 1.45 um peak. Melanin 6.6e11 nm^-3.33 /cm, volume share 3% (light) and 25% (dark) (Jacques, https://omlc.org/news/jan98/skinoptics.html) over an assumed 60 um epidermis; other shades interpolated. Not checked against NIST above 0.35 um |
| skin `SSS_L` | above 0.72 um | computed | same coefficients; below: estimated (previous values) |
| plant | 0.40-2.5 um | computed from measured coefficients | PROSPECT-D (Feret et al. 2017, Remote Sens. Environ. 193) from `prosail` (https://github.com/jgomezdans/prosail): N 1.5, chlorophyll 45, carotenoids 10 ug/cm2, water 0.012, dry matter 0.006 g/cm2. `TH_PLANT` = its transmittance/reflectance, also in the visible (capped at 2) |
| plant | below 0.40, above 2.5 um | estimated | |
| fabric | 0.76-1.7 um level | digitised | cotton and polyester 0.5-0.7 at 0.9-1.7 um; black samples under 0.05 in the visible rise to about 0.7 near 0.7 um (thesis, https://core.ac.uk/download/71422927.pdf). We use the low end, 0.5-0.57, for black dye |
| fabric | band positions 1.196, 1.492, 1.93, 2.106, 2.328 um | digitised | same thesis (cotton); band depths: estimated |
| fabric | 8-14 um | digitised | black cloth emissivity 0.98 (https://optris.com/us/technology/emissivity-table/); table has 0.03 reflectance |
| fabric | ultraviolet, 2.5-8 um, passed-on light of curtains | estimated | also applies to leather and wool; no wool data found |
| hair | 0.7-2.5 um | computed, crude | Kubelka-Munk with melanin's nm^-3.33 law anchored to the colour; keratin and water band depths estimated |
| hair | rest | estimated | |
| mineral (brick, stone, concrete, plaster, also wood) | 0.2-7 um | estimated | no tabulated brick, stone or concrete data could be read here (USGS and ECOSTRESS sites blocked by the network; the Zenodo copy was rate-limited or came back as binary) |
| mineral | 7.2-16 um | shape computed from measured n,k; level digitised | 60% illite (Querry 1987), 40% silica (Popova 1972); scaled to mean 0.065, red brick emissivity 0.93 (optris table) |
| asphalt | positions and trends | digitised | Herold & Roberts 2005 (https://cielobuio.org/dmdocuments/Spectral%20characteristics%20of%20asphalt%20herold_roberts_appoptics05.pdf): steady rise with wavelength, dips at 1.72 and 2.31 um; levels and depths estimated. Thermal: emissivity 0.967 (optris) |
| paint | ultraviolet edge | digitised | TiO2 absorbs strongly below 0.40 um (LBNL pigment notes, https://coolcolors.lbl.gov/LBNL-Pigment-Database/assets/LBNL-commentary/white.pdf). The renderer keeps the visible colour down to 0.38 um |
| paint | infrared | estimated | LBNL (Levinson, Berdahl & Akbari 2005) says organic pigments turn transparent in the infrared and carbon black does not: hence the chroma term. Its size, and the binder bands, are estimated |
| dark (rubber, black plastic) | all | estimated | carbon black "strongly absorbing" across the solar range (LBNL, black+brown.pdf); rubber emissivity 0.95 (optris) |
| metal | 0.2-16 um | computed from measured n,k | aluminium, Rakic 1995 (https://doi.org/10.1364/AO.34.004755). Loss relative to 0.65 um times the material's own loss. The 0.82 um dip is cut to a third, because this class also covers steel |
| chrome | 0.25-16 um | computed from measured n,k | chromium, Rakic et al. 1998 (https://doi.org/10.1364/AO.37.005271), same scaling; below 0.25 um held constant |
| unit, black | | test materials | 1 and 0 |

## Others
| Table | Label | Source |
|---|---|---|
| `GL_T` glass, 0.31-4.6 um | computed from measured n,k | clear soda-lime glass, Rubin 1985 (https://doi.org/10.1016/0165-1633(85)90052-8), assumed 5 mm. Below 0.30 and above 4.6 um: zero. The ultraviolet cut of laminated windscreens is left out |
| `CLOUD_R` | computed | similarity theory (van de Hulst) for 10 um droplets with Segelstein's water absorption; 0.02 beyond 5 um estimated |
| `GROUND_A` | from the tables above | 60% asphalt, 40% masonry (mix estimated) |

Kirchhoff: emissivity is 1 - reflected - transmitted, taken from these same tables in `bsPrep`.
