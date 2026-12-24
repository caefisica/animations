# animations

Vertical physics reels. Each one is a 9:16 video. The attractor and pulsar
reels are drawn with [PyVista](https://pyvista.org/), the argon and solid-state
reels with NumPy. The diffusion-limited aggregation (DLA) reel opens with
[Blender](https://www.blender.org/) frames. [Typst](https://typst.app/) sets
the text in all of them.

## Run

```sh
mise install
mise run setup
mise run attractors lorenz --out reels   # one or more names
mise run pulsar --out reels
mise run argon --out reels             # add --stills 0 90 600 to look at single frames
mise run electron-gas --out reels      # takes --stills too
mise run hall --out reels              # takes --stills too
mise run fermi --out reels             # takes --stills too
mise run dla-shots                     # copper frames, needed once before dla
mise run dla --out reels               # takes --stills too
mise run bands --out reels             # takes --stills too
mise run periodic --out reels          # takes --stills too
mise run bravais --out reels           # takes --stills too
mise run bonding --out reels           # takes --stills too
mise run molecule --out reels          # takes --stills too
mise run heteronuclear --out reels     # takes --stills too
mise run dos --out reels               # takes --stills too
mise run silicon-shots                 # crystal frames, needed once before silicon
mise run silicon --out reels           # takes --stills too
mise run dft --out reels               # takes --stills too
mise run phonons-data                  # the simulation, needed once before phonons
mise run phonons --out reels           # takes --stills too
mise run cluster-data                  # the simulation, needed once before cluster
mise run cluster --out reels           # takes --stills too
mise run packet --out reels            # takes --stills too
mise run cascade-data                  # the simulations, needed once before cascade
mise run cascade-shots                 # vortex frames, needed once before cascade
mise run cascade --out reels           # takes --stills too
mise run pinn-data                     # trains both networks, needed once before pinn
mise run pinn-shots                    # pendulum frames, needed once before pinn
mise run pinn --out reels              # takes --stills too
mise run tracer-data                   # the simulation, needed once before tracer
mise run tracer-shots                  # argon frames, needed once before tracer
mise run tracer --out reels            # takes --stills too
mise run ice-data                      # four simulations, needed once before ice-growth
mise run ice-growth                    # needed once before ice and ice-shots
mise run ice --out reels               # takes --stills too
mise run ice-shots                     # water frames, needed once before ice-film
mise run ice-film --out reels          # takes --stills too
mise run salt-data                     # the simulation, needed once before salt
mise run salt --out reels              # takes --stills too
mise run salt-data --film              # another run, needed once before salt-shots
mise run salt-shots                    # Blender frames, needed once before salt-film
mise run salt-film --out reels         # takes --stills too
mise run dppc-data --forcefield FOLDER # needs GROMACS, once before dppc-shots
mise run dppc-shots                    # Blender frames, needed once before dppc
mise run dppc --out reels              # takes --stills too
mise run membrane-data                 # on a GPU, once before membrane-shots
mise run membrane-shots                # Blender frames, needed once before membrane
mise run membrane --out reels          # takes --stills too
mise run trpcage-data --pdb 1L2Y.pdb   # needs GROMACS, once before trpcage-shots
mise run trpcage-shots                 # PyMOL frames, needed once before trpcage
mise run trpcage --out reels           # takes --stills too
mise run duplex-data --system hybrid   # on a GPU; also dna and soft, once before duplex-*
mise run duplex-sugar --out reels      # takes --stills too
mise run duplex-turn --out reels       # takes --stills too
mise run duplex-ions --out reels       # takes --stills too
mise run surface-data                  # eleven runs on a GPU, once before surface
mise run surface --out reels           # takes --stills too
mise run drop-data                     # six runs on a GPU, needed once before drop
mise run drop --out reels              # takes --stills too
mise run tube-data                     # six simulations, needed once before tube
mise run tube --out reels              # takes --stills too
mise run maghemite-data                # the simulation, needed once before maghemite
mise run maghemite --out reels         # takes --stills too
mise run hysteresis-data               # the simulation, needed once before hysteresis
mise run hysteresis --out reels        # takes --stills too
mise run graphene-data                 # fetches 190 MB, needed once before graphene
mise run graphene --out reels          # takes --stills too
mise run alanine-data                  # about 5 minutes, needed once before alanine
mise run alanine --out reels           # takes --stills too
mise run learner-data                  # about 13 minutes, after alanine-data
mise run learner-shots                 # Blender frames, needed once before learner
mise run learner --out reels           # takes --stills too
mise run helix-data                    # fetches two crystal structures
mise run helix-shots                   # Blender frames, needed once before helix
mise run helix --out reels             # takes --stills too
mise run exon-data TOP.psf RUN.dcd     # needed once before exon and hinge
mise run exon-shots catalysis          # PyMOL frames, needed once before exon
mise run exon --out reels              # takes --stills too
mise run exon-shots hinge              # PyMOL frames, needed once before hinge
mise run hinge --out reels             # takes --stills too
mise run protease-data 6LU7_dimer_2N3  # needed once before protease-shots
mise run protease-shots                # PyMOL frames, needed once before protease
mise run protease --out reels          # takes --stills too
mise run spike-data FOLDER             # needed once before spike-shots
mise run spike-shots wt                # also alpha, beta and delta, before spike
mise run spike --out reels             # takes --stills too
mise run lipase-data FOLDER            # needed once before lipase-shots
mise run lipase-shots                  # PyMOL frames, needed once before lipase
mise run lipase --out reels            # takes --stills too
mise run c2-data FOLDER                # needed once before c2-shots
mise run c2-shots                      # PyMOL frames, needed once before c2
mise run c2 --out reels                # takes --stills too
mise run modes-data FOLDER             # needed once before modes-shots
mise run modes-shots                   # PyMOL frames, needed once before modes
mise run modes --out reels             # takes --stills too
```

They need `ffmpeg` on the path. The first argon render also runs the
simulation, about 6 minutes, and keeps it in `argon_traj.npy` beside the video.

`dla-shots` and `silicon-shots` need `blender` 5.3 on the path. They render on
the CPU: 272 frames of 30 to 60 seconds each on 8 cores into `media/dla-shots`,
and 546 frames of about 15 seconds into `media/silicon-shots`. They skip the
frames already there, so a stopped run resumes.

`cascade-shots` renders 480 frames into `media/cascade-shots` in the same way.
They take 15 to 40 seconds each on 8 cores. With `--gpu` at the end of the
command they take about 3 seconds each on an RTX 4070 Ti SUPER. `pinn-shots`
renders 360 frames into `media/pinn-shots` and takes `--gpu` too. `tracer-shots`
renders 800 frames into `media/tracer-shots`, about one second each with `--gpu`.
`ice-shots` renders 960 frames into `media/ice-shots`: 106 seconds each on 8
cores, 6 to 14 with `--gpu` on a card shared with other work. `learner-shots`
renders 583 frames into `media/learner/shots`, about 3 seconds each with `--gpu`.
`helix-shots` renders 300 frames into `media/helix-shots`, about 10 seconds
each on 8 cores.

`exon-data` reads two files of the
[Amaro Lab data sets](https://amarolab.ucsd.edu/data.php), unpacked: the nsp14
topology with segment names and the NAMD trajectory (2.7 GB to download).
`exon-shots` renders 750 or 840 frames into `media/exon`. `protease-data`,
`spike-data` and `lipase-data` read three more archives of that page, each named
at the top of its module. `lipase-data` takes the first replica of
`05_withCal_withPIP2`; `c2-data` and `modes-data` take the whole archive.

`docs/process.md` holds the steps from brief to publish and the review
checklist. After a render, run `mise run review path/to/video.mp4` and read the
sheet it writes.

## Layout

| Path | Holds |
| --- | --- |
| `src/animations/attractors/reels.py` | One entry per attractor: start, time span, camera and text |
| `src/animations/attractors/` | Their page, turning camera and lit tube |
| `src/animations/pulsar*.py` | The binary pulsar: wave field, lit surface, page |
| `src/animations/argon*.py` | Liquid argon: molecular dynamics, box of translucent balls, page and charts |
| `src/animations/electron_gas*.py` | The electron gas, from Drude to Sommerfeld: scenes, page and charts |
| `src/animations/hall*.py` | The Hall effect, from the Lorentz force to positive carriers: scenes, page and charts |
| `src/animations/fermi*.py` | The Fermi sphere: its scale, its blur with temperature and the heat it stores |
| `src/animations/dla*.py` | Diffusion-limited aggregation: growth on a lattice, copper frames for Blender, page and chart |
| `src/animations/bands*.py` | Band theory: the bands of aluminium and silicon, the Brillouin zone and the charts |
| `src/animations/periodic*.py` | An electron in a periodic potential: the central equation, its gaps and the standing waves |
| `src/animations/bravais*.py` | The Bravais lattices, the reciprocal lattice, and what NaCl, silicon and magnesium diffract |
| `src/animations/bonding*.py` | Bond types: the Madelung sum of NaCl, solid argon and the cohesive energies |
| `src/animations/molecule*.py` | The diatomic molecule: bonding and antibonding orbitals, their charge and the energy curves |
| `src/animations/heteronuclear*.py` | Two unequal atoms: covalent and polar bonds, HeH⁺, and the bond order up to He₂ |
| `src/animations/dos*.py` | The density of states of aluminium and silicon, their carriers and effective masses |
| `src/animations/silicon*.py` | The bands of silicon from a pseudopotential, and the charge of its bonds: crystal frames for Blender, page and charts |
| `src/animations/dft*.py` | Density functional theory: a Kohn-Sham solver for atoms, page and charts |
| `src/animations/phonon*.py` | Phonons of a 2D argon crystal: molecular dynamics, the fits of their lines, page and charts |
| `src/animations/cluster*.py` | One hundred argon atoms heated from a crystal to a gas: molecular dynamics and page |
| `src/animations/fonts/` | Inter, New Computer Modern Sans and a DejaVu Sans cut to the letters in use, with their licences |
| `src/animations/packet*.py` | The free wave packet: its sum of waves, its two velocities, how it spreads, and the Airy packet |
| `src/animations/cascade*.py` | The energy cascade: a vortex that breaks, solved from Navier-Stokes, its frames for Blender, the Sabra shell model, page and charts |
| `src/animations/pinn*.py` | The physics-informed network: a pendulum learned from twelve points, with and without its equation, its frames for Blender, page and charts |
| `src/animations/tracer*.py` | A copper ball adrift in a thin layer of liquid argon: molecular dynamics, frames for Blender, page |
| `src/animations/ice*.py` | Ice growing into supercooled water: molecular dynamics, the test that tells ice from liquid, a page on its speed at four temperatures, and a second reel with frames for Blender |
| `src/animations/surface*.py` | The surface tension of water: slabs in five water models and from 250 to 550 K, density, pressure, page and charts |
| `src/animations/drop*.py` | A drop of water on graphite: its contact angle as the wall attracts more, page and charts |
| `src/animations/water.py` | Rigid water models for OpenMM |
| `src/animations/salt*.py` | A crystal of salt that dissolves: molecular dynamics, when each ion leaves, page and charts, and a second reel with frames for Blender |
| `src/animations/dppc*.py` | A membrane of DPPC that freezes and melts in [Martini 3](https://github.com/marrink-lab/martini-forcefields): molecular dynamics, its area and heat capacity, frames for Blender, page and charts |
| `src/animations/membrane*.py` | A potassium channel, [4WFE](https://www.rcsb.org/structure/4WFE), in a POPC membrane: molecular dynamics, frames for Blender and page |
| `src/animations/trpcage*.py` | A small protein, [1L2Y](https://www.rcsb.org/structure/1L2Y), at 300 K and after a jump to 500 K: molecular dynamics, its folds and bonds, frames for PyMOL, page and charts |
| `src/animations/duplex*.py` | An RNA and DNA hybrid, [1RRD](https://www.rcsb.org/structure/1RRD), and its DNA twin: molecular dynamics, sugar pucker, twist and groove, the potassium around them, page and charts |
| `src/animations/gromacs.py` | Runs of GROMACS, their paths and energies as arrays |
| `src/animations/tube*.py` | Water in carbon nanotubes: a sheet that rolls up, molecular dynamics, how the row turns over and empties, page and charts |
| `src/animations/maghemite*.py` | A maghemite nanoparticle that loses its magnetism as it warms: Monte Carlo of its spins, page and charts |
| `src/animations/hysteresis*.py` | The same particle in a field that turns around: spin dynamics at four sweep speeds, page and loops |
| `src/animations/graphene*.py` | A false gap in graphene and the real ones on boron carbides: the [published bands](https://github.com/Photonico/Graphene-BC_20230622) (MIT) of [Nanomaterials 14, 1659](https://doi.org/10.3390/nano14201659), page and charts |
| `src/animations/alanine*.py` | The energy of alanine dipeptide over its two torsions: relaxed scan, wells, passes and a run at 300 K, page and charts |
| `src/animations/learner*.py` | Five neural networks that learn that energy from the run: where they fail, how they give it away and what 200 new shapes mend; frames for Blender, page and charts |
| `src/animations/helix*.py` | A hybrid of RNA and DNA beside a DNA duplex, from the crystal structures [1FIX](https://www.rcsb.org/structure/1FIX) and [1D23](https://www.rcsb.org/structure/1D23): frames for Blender and page |
| `src/animations/exon*.py`, `src/animations/hinge.py` | The enzyme that corrects the RNA of SARS-CoV-2, from the simulations of [Moeller et al.](https://doi.org/10.1073/pnas.2106379119): how it cuts and how it bends; frames for PyMOL, pages and charts |
| `src/animations/protease*.py` | The main protease of SARS-CoV-2 with an inhibitor for 200 ns, from the run of [Sztain et al.](https://doi.org/10.1021/acs.jcim.1c00140): reader, frames for PyMOL and page |
| `src/animations/spike*.py` | The electric potential on the spike of SARS-CoV-2 and three variants, from the grids of [Kim et al.](https://doi.org/10.1021/acscentsci.1c01080): surface, frames and page |
| `src/animations/lipase*.py` | Cytosolic phospholipase A2 under a membrane for 500 ns, from the run of [Braza et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12183713): reader, frames for PyMOL and page |
| `src/animations/c2*.py` | The C2 domain of phospholipase A2 in five conditions, from the 15 runs of the same authors: RMSF over replicas, frames for PyMOL and page |
| `src/animations/modes*.py` | The first mode of phospholipase A2: principal components of the same 15 runs, frames for PyMOL and page |
| `src/animations/raytrace.py` | Ray traced pictures of molecules with PyMOL, placed on the page |
| `src/animations/lab_page.py` | The page, texts and drawings shared by the reels about simulated matter |
| `src/animations/orbital_view.py` | Translucent surfaces of atomic orbitals and densities |
| `src/animations/cloud.py` | Translucent surface of an orbital shared by two atoms |
| `src/animations/kspace.py` | Allowed states, axes and spheres of k-space |
| `src/animations/canvas.py` | Solid balls, rods and cones with a depth buffer |
| `src/animations/film.py` | Captions, cards and render loop the solid-state reels share |
| `src/animations/marks.py` | Curves, rules and circles as Typst code, and the easing of a beat |
| `src/animations/typeset.py`, `video.py` | Typst page and encoder |
| `src/animations/*_sim.py`, `metals.py` | The systems and the numbers printed on screen |

## Decisions

- **Typst, not LaTeX.** The `typst` wheel ships the compiler. TinyTeX weighs
  612 MB and its `tlmgr` failed on first use. Output matches closely, but
  fraction bars come out thin.
- **VTK for the attractors and the pulsar.** A curve that crosses itself, or a
  crest that hides the trough behind it, needs a depth buffer, and both need
  light to read as solid. VTK draws both without a window.
- **NumPy balls and Typst charts for argon.** A ball seen without perspective
  is a disc, so 864 translucent ones are painted back to front with no 3D
  engine. Its charts are flat curves, and Typst sets a whole page in 0.1 s, so
  it draws them again on every frame.
- **A NumPy depth buffer for the solid-state reels.** Seen without
  perspective, their balls, rods and cones have exact equations, so each pixel
  is solved with no mesh. The dark outline is a slightly larger copy of each
  shape set behind it.
- **Blender for the copper aggregate.** Its look is a window mirrored in a
  glossy plate, soft shadows and a shallow focus, which need a path tracer.
  Cycles draws the 12 000 balls as one point cloud.

## Site

`site/` is a Vite + Solid 2 page that shows the rendered animations in an
Instagram-style grid. Styles come from the culqi360 web app tokens. It deploys
to https://caefisica.github.io/animations/ with `.github/workflows/pages.yml`.

```sh
cd site
bun install
bun run dev        # local server
bun run typecheck && bun run test && bun run build
```

Add an animation by putting `<slug>.mp4` and `<slug>.png` in `site/public/media/`
and a row in `site/src/catalog.ts`.

The deploy also publishes a light copy of each one, 720 pixels wide, for other
pages to embed: `media/light/<slug>.mp4` and its poster
`media/light/<slug>.webp`. `bun run light` makes them with ffmpeg; git ignores
them.
