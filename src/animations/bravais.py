"""Render the Bravais lattices reel: `python -m animations.bravais [--out DIR]`."""

from collections.abc import Iterator, Sequence

import numpy as np

from animations import bravais_sim as sim
from animations import bravais_view as view
from animations import film
from animations.canvas import between
from animations.film import INK, NOTE, RED, on_page
from animations.marks import band, circle, faded, rule
from animations.typeset import formula, level
from animations.video import FPS, paint_all

PURPLE, OCHRE, BLUE = "#54268C", "#B87D12", "#2C5CB0"
CARD = 5.75, 6.95
TABLE_GOES = 17.35
# Words over a scene that fills the page; a white band keeps them legible.
OVER = [(1.1, 3.3), (3.5, 5.6), (30.75, 33.2), (35.7, 38.3), (40.75, 43.25)]
MIDDLE, INDEX = (540, 1507.5), 47.25  # the chart's centre and page pixels per index
REACH = 4.6  # indices from the centre to the frame

ROWS = [
    (7.77, 915, 255, "cúbico", "$a = b = c, quad 90 degree$"),
    (8.47, 790, 487, "tetragonal", "$a = b eq.not c, quad 90 degree$"),
    (9.17, 915, 600, "ortorrómbico", "$a eq.not b eq.not c, quad 90 degree$"),
    (9.87, 664, 951, "hexagonal", "$a = b eq.not c, quad gamma = 120 degree$"),
    (
        10.57,
        664,
        1183,
        "trigonal",
        "$a = b = c, quad alpha = beta = gamma eq.not 90 degree$",
    ),
    (11.27, 540, 1416, "monoclínico", "$beta eq.not 90 degree$"),
    (11.97, 664, 1648, "triclínico", "todo distinto"),
]


def under(equation: str, size: float, note: str, note_size: float, colour=RED) -> str:
    """A formula and its note under the scene."""
    return formula(1616, size, colour, equation) + level(1703, note_size, NOTE, note)


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    return [
        (*OVER[0], level(1630, 49, INK, "*un punto y tres traslaciones*")),
        (*OVER[1], under("bold(upright(R)) = m_1 bold(upright(a))_1 + m_2 bold(upright(a))_2 + m_3 bold(upright(a))_3, quad m_i in bb(Z)", 60,
                         "$bold(upright(r)) equiv bold(upright(r)) + bold(upright(R))$: #h(5pt) desde cualquier punto, la red se ve igual", 33)),
        (*CARD, level(945, 111.6, INK, "*Redes de Bravais*")
         + level(1027, 65.7, RED, "y el espacio recíproco")),
        (7.16, TABLE_GOES, heads()),
        *((start, TABLE_GOES, row(x, y, name, condition)) for start, x, y, name, condition in ROWS),
        (19.3, 21.45, under("bold(upright(a))_1 = inline(a/2) (0, 1, 1), quad bold(upright(a))_2 = inline(a/2) (1, 0, 1), quad bold(upright(a))_3 = inline(a/2) (1, 1, 0)", 45.5,
                            "la cúbica F: sus vectores primitivos y su celda primitiva", 32)),
        (21.6, 23.6, formula(1580, 54, RED, "bold(upright(b))_1 = 2 pi (bold(upright(a))_2 times bold(upright(a))_3) / (bold(upright(a))_1 dot (bold(upright(a))_2 times bold(upright(a))_3))")
         + level(1720, 36, NOTE, "$bold(upright(a))_i dot bold(upright(b))_j = 2 pi delta_(i j) arrow.r.double upright(e)^(upright(i) bold(upright(G)) dot bold(upright(R))) = 1$: #h(6pt) $bold(upright(G))$ respeta la periodicidad")),
        (23.7, 25.5, under("bold(upright(b))_1 = inline((2 pi)/a) (overline(1), 1, 1), quad bold(upright(b))_2 = inline((2 pi)/a) (1, overline(1), 1), quad bold(upright(b))_3 = inline((2 pi)/a) (1, 1, overline(1))", 41.4,
                           "$bold(upright(G))_(h k l) = h bold(upright(b))_1 + k bold(upright(b))_2 + l bold(upright(b))_3$: #h(6pt) la recíproca de una cúbica F es una cúbica I", 31.7)),
        (25.6, 27.7, level(1632, 54, INK, "*primera zona de Brillouin*")
         + level(1703, 26.3, NOTE, "la celda de Wigner-Seitz de la red recíproca: #h(4pt) planos bisectores hacia los vecinos de $Gamma$")),
        (27.85, 29.75, under('"octaedro truncado: " V_(1 B Z) = (2 pi)^3 \\/ V_c = 4 thin (2 pi \\/ a)^3', 45,
                             "$X$: centro de un cuadrado, #h(6pt) $L$: de un hexágono, #h(6pt) $K$: mitad de una arista", 31)),
        (*OVER[2], under('"red F" + "base" \\{"Na" (0,0,0)\",\" #h(38pt) "Cl" \\(inline(1/2),0,0\\) \\} = "NaCl"', 40.5,
                         "halita: $a = 5\",\"64$ Å, cuatro NaCl por celda", 30)),
        (OVER[2][0] + 0.15, 35, legend(view.CRYSTALS["NaCl"], "Na", "Cl")),
        (33.7, 35, structure("red F: $h, k, l$ todos pares o todos impares; #h(6pt) en $h k 0$: pares $arrow.r 4 (f_\"Na\" + f_\"Cl\")$")),
        (33.65, 35, chart("NaCl", {(2, 2): "220", (2, 0): "200", (4, 0): "400"})),
        (*OVER[3], under('"red F" + "base" \\{"Si" (0,0,0)\",\" #h(38pt) "Si" \\(inline(1/4),inline(1/4),inline(1/4)\\) \\} = "diamante"', 39.5,
                         "silicio: $a = 5\",\"43$ Å, cada átomo con cuatro vecinos", 30)),
        (OVER[3][0], 39.9, legend(view.CRYSTALS["Si"], "Si")),
        (38.6, 39.9, structure("diamante: reglas de la F y, si son pares, $h + k + l = 4 n$: #h(6pt) la 200 se apaga")),
        (38.65, 39.9, chart("Si", {(2, 2): "220", (2, 0): "200 = 0", (4, 0): "400"})),
        (*OVER[4], under('"red hexagonal" + "base" \\{(0,0,0)\",\" #h(36pt) \\(inline(1/3),inline(2/3),inline(1/2)\\) \\} = "hcp"', 39.5,
                         "magnesio: $a = 3\",\"21$ Å, $c = 5\",\"21$ Å; #h(6pt) capas A B A B", 30)),
        (OVER[4][0] + 0.15, np.inf, legend(view.CRYSTALS["Mg"], "Mg, capa A", "Mg, capa B")),
        (43.65, np.inf, structure("plano basal: #h(6pt) $|S|^2 = 4 f^2$ si $h + 2 k = 3 n$, si no $f^2$")),
        (43.6, np.inf, chart("Mg", {(1, 1): "110", (2, 0): "200", (1, 0): "100"})),
    ]  # fmt: skip


def heads() -> str:
    """The columns' names, and what the letters and the rotations mean."""
    names = "".join(
        level(161, 48, INK, f"*{name}*", x) for name, x in view.COLUMNS.items()
    )
    return (
        level(123, 30, "#A2A2A2", "Bravais, 1850")
        + names
        + level(1832, 24.6, NOTE, "P primitiva · I centrada en el cuerpo · F en las caras · C en dos caras · R romboédrica")
        + level(1868, 25.3, NOTE, "en una red solo caben ejes de rotación $C_n$ con $n = 1, 2, 3, 4, 6$: #h(4pt) "
                "no hay simetría pentagonal")
    )  # fmt: skip


def row(x: float, y: float, name: str, condition: str) -> str:
    marks = level(y + 11, 33, INK, f"*{name}*", x)
    marks += level(y + 52, 26.4, NOTE, condition, x)
    if name == "trigonal":
        marks += level(1303, 34, RED, "*R*", 270)
    return marks


def legend(crystal: view.Crystal, *names: str) -> str:
    """Which colour is which atom."""
    marks = band(45, 139, 247, 141 + 39 * len(names), 0.86)
    for y, colour, name in zip((160, 199), crystal.colours, names, strict=False):
        dot = "#{:02X}{:02X}{:02X}".format(*colour)
        marks += circle((67, y), 10, f'fill: rgb("{dot}"), stroke: 1pt + rgb("{INK}")')
        marks += level(y + 9, 28, NOTE, f"*{name}*", 87, "left")
    return marks


def structure(note: str) -> str:
    return (
        formula(1122, 43, RED, "S_(h k l) = scripts(#text(0.62em, $sum$))_alpha f_alpha thin upright(e)^(-upright(i) bold(upright(G))_(h k l) dot bold(upright(r))_alpha)")
        + level(1187, 30.5, NOTE, note)
    )  # fmt: skip


def chart(crystal: str, names: dict[tuple[int, int], str]) -> str:
    """The spots of the hk0 plane: filled where the crystal diffracts."""
    x0, y0 = MIDDLE
    left, top = x0 - REACH * INDEX, y0 - REACH * INDEX
    right, bottom = x0 + REACH * INDEX, y0 + REACH * INDEX
    marks = [
        level(1254, 32, INK, "*difracción: el plano $bold(h k 0)$ de la red recíproca*"),
        rule(left, top, right, top, "#D2D2D2", 2),
        rule(left, bottom, right, bottom, "#D2D2D2", 2),
        rule(left, top, left, bottom, "#D2D2D2", 2),
        rule(right, top, right, bottom, "#D2D2D2", 2),
        rule(x0 - 8, y0, x0 + 8, y0, INK, 2),
        rule(x0, y0 - 8, x0, y0 + 8, INK, 2),
        level(1773, 25.3, NOTE, "$Delta bold(upright(k)) = bold(upright(k))_f - bold(upright(k))_i = bold(upright(G))$: #h(5pt) "
              "la difracción es un mapa del espacio recíproco"),
    ]  # fmt: skip
    basis = np.eye(2)
    if crystal == "Mg":
        basis = sim.reciprocal(sim.HEXAGONAL)[:2, :2] / (2 * np.pi)
        basis = basis * 1.15
    strongest = sim.intensity(crystal, (0, 0, 0))
    for h in range(-6, 7):
        for k in range(-6, 7):
            x, y = np.array([h, k]) @ basis * INDEX
            if not (h or k) or max(abs(x), abs(y)) > 4.3 * INDEX:
                continue
            at = x0 + x, y0 - y
            strength = sim.intensity(crystal, (h, k, 0)) / strongest
            if strength > 1e-6:
                marks.append(circle(at, 17 * strength**0.35, f'fill: rgb("{PURPLE}")'))
            else:
                marks.append(
                    circle(at, 5, 'fill: none, stroke: 1.4pt + rgb("#A8A8A8")')
                )
            if (h, k) in names:
                name = names[h, k]
                colour = RED if "=" in name else INK
                marks.append(level(at[1] + 50, 30, colour, f"*{name}*", at[0]))
    return "".join(marks)


def title(second: float) -> str:
    """The name of the scene, which changes with it."""
    if second < 18:
        return "7 sistemas, 14 redes"
    if second < view.CUTS[2] / FPS:
        return "El espacio recíproco"
    return "De la red al cristal"


LOOKS = {
    "a1": ("$bold(upright(a))_1$", RED, 47),
    "a2": ("$bold(upright(a))_2$", OCHRE, 47),
    "a3": ("$bold(upright(a))_3$", BLUE, 47),
    "b1": ("$bold(upright(b))_1$", PURPLE, 43),
    "b2": ("$bold(upright(b))_2$", PURPLE, 43),
    "b3": ("$bold(upright(b))_3$", PURPLE, 43),
    "G": ("$bold(Gamma)$", RED, 47),
    "X": ("$bold(X)$", RED, 47),
    "L": ("$bold(L)$", RED, 47),
    "K": ("$bold(K)$", RED, 47),
}


def moving(second: float) -> list[tuple[float, str]]:
    """The names that follow the scene, as (opacity, marks)."""
    marks = ""
    for key, (x, y), grown in view.labels(second):
        if grown:
            name, colour, full = LOOKS[key]
            size = full * grown
            halo = f'#text(stroke: 9pt + rgb("#FDFDFD"))[{name}]'
            marks += level(y + size / 3, size, faded(colour, grown), halo, x)
            marks += level(y + size / 3, size, faded(colour, grown), name, x)
    pale = 0.27 * between(second, 16.93, 17.3) * (1 - between(second, 18, 18.5))
    table = heads() + "".join(row(*rest) for _, *rest in ROWS) if pale else ""
    return [(1, marks), (pale, table)]


def render(frames: Sequence[int]) -> list[np.ndarray]:
    cues = words()
    images = []
    for frame in frames:
        second = frame / FPS
        scene = view.picture(second)
        if cover := max(on_page(second, *cue) for cue in OVER):
            film.veil(scene, cover, 1490, 1785)
        images.append(
            film.compose(
                second, scene, title(second), cues, moving(second),
                top=0, card=CARD, titled=7.05,
            )
        )  # fmt: skip
    return images


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("bravais", reel, __doc__)
