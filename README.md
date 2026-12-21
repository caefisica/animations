# animations

Vertical physics reels. Each one is a 9:16 video. The attractor and pulsar
reels are drawn with [PyVista](https://pyvista.org/), the argon reel with NumPy
and the electron reels with [Manim](https://www.manim.community/).
[Typst](https://typst.app/) sets the text in all of them.

## Run

```sh
mise install
mise run setup
mise run attractors lorenz --out reels   # one or more names
mise run pulsar --out reels
mise run argon --out reels             # add --stills 0 90 600 to look at single frames
uv run manim render -r 540,960 --frame_rate 15 src/animations/scenes/drude.py DrudeGas   # preview
uv run manim render -r 1080,1920 --frame_rate 30 src/animations/scenes/drude.py DrudeGas   # final
```

The attractor, pulsar and argon reels do not need Manim: `uv sync --no-group manim` is
enough on a machine that cannot build it. They need `ffmpeg` on the path. The
first argon render also runs the simulation, about 6 minutes, and keeps it in
`argon_traj.npy` beside the video.

`manim.cfg` sets the 1080×1920 page. Do not pass `-ql`, `-qm` or `-qh` when
previewing: they override the page with a 16:9 size. Use `-r WIDTH,HEIGHT`.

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
| `src/animations/typeset.py`, `video.py` | Typst page and encoder of the reels without Manim |
| `src/animations/*_sim.py` | The systems and the numbers printed on screen |
| `src/animations/theme.py` | Palette and layout of the electron reels: title, scene, formula, note |
| `src/animations/balls.py` | `BallCloud`, shaded spheres drawn as 2D circles |
| `src/animations/scenes/` | One module per Manim animation |

## Decisions

- **Typst, not LaTeX.** `manim[typst]` ships the compiler in a wheel. TinyTeX
  weighs 612 MB and its `tlmgr` failed on first use. Output matches closely, but
  fraction bars come out thin. Formulas go in `$ ... $` through `theme.formula`.
- **VTK for the attractors and the pulsar.** A curve that crosses itself, or a
  crest that hides the trough behind it, needs a depth buffer, and both need
  light to read as solid. VTK draws both without a
  window. The text is a still page, so Manim had nothing left to animate.
- **NumPy balls and Typst charts for argon.** A ball seen without perspective
  is a disc, so 864 translucent ones are painted back to front with no 3D
  engine. Its charts are flat curves, and Typst sets a whole page in 0.1 s, so
  it draws them again on every frame.
- **No 3D engine in Manim.** Manim's Cairo 3D meshes each sphere and took about 2 s per
  frame for 64 spheres. Its OpenGL renderer fails on Typst text
  (`set_stroke() got an unexpected keyword argument 'family'`, manim 0.22.1).
  `BallCloud` projects points itself and sorts them back to front.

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
