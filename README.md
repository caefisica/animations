# animations

Vertical physics reels. Each one is a 9:16 video. The attractor reels are drawn
with [PyVista](https://pyvista.org/) and the others with
[Manim](https://www.manim.community/). [Typst](https://typst.app/) sets the text
in both.

## Run

```sh
mise install
mise run setup
mise run attractors lorenz --out reels   # one or more names
uv run manim render -r 540,960 --frame_rate 15 src/animations/scenes/drude.py DrudeGas   # preview
uv run manim render -r 1080,1920 --frame_rate 30 src/animations/scenes/drude.py DrudeGas   # final
```

The attractor reels do not need Manim: `uv sync --no-group manim` is enough on
a machine that cannot build it. They need `ffmpeg` on the path.

`manim.cfg` sets the 1080×1920 page. Do not pass `-ql`, `-qm` or `-qh` when
previewing: they override the page with a 16:9 size. Use `-r WIDTH,HEIGHT`.

`docs/process.md` holds the steps from brief to publish and the review
checklist. After a render, run `mise run review path/to/video.mp4` and read the
sheet it writes.

## Layout

| Path | Holds |
| --- | --- |
| `src/animations/attractors/reels.py` | One entry per attractor: start, time span, camera and text |
| `src/animations/attractors/` | Their page, turning camera, lit tube and encoder |
| `src/animations/*_sim.py` | The systems and the numbers printed on screen |
| `src/animations/theme.py` | Palette and layout of the electron reels: title, scene, formula, note |
| `src/animations/balls.py` | `BallCloud`, shaded spheres drawn as 2D circles |
| `src/animations/scenes/` | One module per Manim animation |

## Decisions

- **Typst, not LaTeX.** `manim[typst]` ships the compiler in a wheel. TinyTeX
  weighs 612 MB and its `tlmgr` failed on first use. Output matches closely, but
  fraction bars come out thin. Formulas go in `$ ... $` through `theme.formula`.
- **VTK for the attractors.** A curve that crosses itself in depth needs a depth
  buffer, and the tube needs light to read as solid. VTK draws both without a
  window. The text is a still page, so Manim had nothing left to animate.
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
