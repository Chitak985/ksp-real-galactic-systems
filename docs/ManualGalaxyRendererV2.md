# Bespoke galaxy visuals with renderer V2

Andromeda, Triangulum, the Large and Small Magellanic Clouds, GN-z11 and JADES-GS-z14-0 explicitly select `renderMode = Volumetric` and `rendererVersion = 2`. These six manual definitions are tuned individually; the generated catalog and its templates keep their existing renderer. The Milky Way's existing V2 definition and MGC1's particle definition are unchanged.

## Appearance choices

| Object | Structure represented | Remaining approximation |
| --- | --- | --- |
| Andromeda | Compact warm bulge, tightly wound dusty arms, subdued blue young populations concentrated in an approximately 8-13 kpc annulus | The annulus suggests the prominent 10-kpc star-forming ring; it is not an eccentric ring fit. Outer warp, arm phase, near side and individual dust clouds are uncertain. |
| Triangulum | Two patchy branching arms, weak central concentration, widespread luminous star-forming complexes | Branches and knots are procedural, not a map of named HII regions. There is no prominent old bulge. |
| Large Magellanic Cloud | Dominant bar, patchy blue diffuse population, weak disturbed spur, scattered dust and luminous knots | The renderer centers its bar and cannot reproduce the actual offset, tidal distortions or full population-dependent structure. |
| Small Magellanic Cloud | Deep elongated stellar cloud with a bar-like concentration, sparse dust and scattered luminous knots; no spiral arms | A Gaussian ellipsoid approximates a complex three-dimensional system. Its depth and clump positions remain estimates. |
| GN-z11 | Measured compact host ellipse with subtle unresolved stellar texture; existing nuclear effect retained separately | Gaussian rather than fitted Sersic light profile; no resolved arms, dust lanes or stars are inferred. Nuclear brightness is not fitted to the host. |
| JADES-GS-z14-0 | Measured compact elongated image with subtle unresolved stellar texture | Gaussian profile and unknown depth. The observed image-plane size and elongation include any lensing already present in the measurement. |

M31's ring-like structure is motivated by [HELGA imaging](https://doi.org/10.1088/0004-637x/756/1/40) and [resolved dust modeling](https://doi.org/10.1088/0004-637x/780/2/172). M33's weak center and active patchy arms follow [Hubble imaging](https://science.nasa.gov/missions/hubble/hubble-peers-into-the-center-of-a-star-forming-powerhouse/). The Clouds' geometry is documented in [MagellanicCloudsAndMGC1.md](MagellanicCloudsAndMGC1.md), and the high-redshift hosts' measurements and angular-size conversion in [HighRedshiftDisks.md](HighRedshiftDisks.md).

All six use independent V2 light multipliers and grain. Arm variation/branching applies to the spirals and the LMC's weak spur; the SMC and high-redshift hosts have no spiral-arm enhancement. Dust filament controls refine existing dust in the four nearby galaxies; they remain disabled for the two distant hosts. Exposure, relative light weights, RGBA colors, procedural clump placement and grain frequencies are visual estimates, not measured photometry. For the high-redshift hosts, infrared/rest-UV light is mapped into visible display colors at the observed emission epoch.

## Detail and geometry

All six request the renderer's full supported `volumeSteps = 256`, `cloudResolution = 256` and `starDustSamples = 24`. M31, M33, LMC and SMC have 120,000, 100,000, 80,000 and 50,000 mesh light samples respectively. These sample counts do not describe their real star populations. The two high-redshift hosts use continuous light plus subtle V2 grain, with no artificial individually resolved point stars. Their maximum-quality volume settings are retained even though they have no dust to sample.

The existing positions, Sun-parent frozen orbits, SOIs, body properties, central effects, overall radius scales and sky rotations are preserved. `inheritBodyRotation = false`, `alignRotationToOrbit = false` and `rotationPeriod = 0` fix each observed-epoch image in space. The high-redshift Gaussian axis scales and comoving-to-angular-distance correction are preserved. Rebuilding manual orbits leaves these disk definitions intact.

Complete parameter snapshots and the scientific geometry remain in [data/legacy_disk_orientations.json](../data/legacy_disk_orientations.json). These are manually maintained definitions, not additional bulk-importer families. Future edits should update the corresponding registry snapshot as well as the disk node.

## Renderer compatibility and verification

Use the GalacticDisk release/source and shader bundle that support V2. Omitting `rendererVersion` selects V1; disabling V2 strengths alone does not restore V1's underlying disk light distribution. The supplied `ExampleRendererV2.txt`, `GalaxySettings.cs` validation and `GalaxyVolumeV2.shader` define the controls used here. The referenced `RendererV2.md` was absent from the renderer checkout when these settings were prepared.

Appearance checks use the current GalacticDisk source and packaged V2 shader in an isolated Unity project, with a north-up camera along the Sol sightline and an enlarged normalized scale. This verifies parameter loading and the actual renderer, while substitute KSP APIs mean it does not constitute a live-game test. Runtime exposure, game background and atmospheric visibility can still affect the final appearance.

The orientation regression check accepts case-insensitive boolean spellings, matching the renderer's `bool.TryParse`. The Milky Way example's existing `alignRotationToOrbit = False` is valid and is preserved.
