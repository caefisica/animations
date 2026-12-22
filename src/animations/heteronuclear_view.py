"""The clouds of the heteronuclear reel.

Times in this module are frames, lengths on the page are pixels and distances
between nuclei are Bohr radii.
"""

import numpy as np

from animations import cloud
from animations import heteronuclear_sim as sim
from animations.bravais_view import path
from animations.canvas import PAPER, between
from animations.molecule_view import RISE, along

LEVEL = 0.13
APART = 2.2  # atoms A and B
NUCLEUS = 0.087  # of the distance between nuclei

# The nuclei on the page: x and y of the upper one, then of the lower.

AT = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 350, 355, 360, 365, 370, 375, 380, 390, 400, 420, 440, 460, 480, 500, 520, 540, 550, 555, 560, 565, 570, 575, 590, 610, 630, 650, 655, 660, 665, 670, 675, 680, 690, 720, 740, 780, 820, 840, 860, 880, 890, 920, 940, 960, 980, 1000, 1020, 1040, 1060, 1080, 1100, 1120, 1140, 1180, 1220, 1250, 1280, 1310, 1340, 1360]  # fmt: skip
NUCLEI = np.array([
    [539, 603, 540, 911], [537, 603, 543, 911], [534, 603, 545, 911], [531, 603, 548, 911],
    [529, 603, 551, 911], [526, 603, 553, 911], [524, 603, 555, 911], [522, 603, 557, 911],
    [521, 604, 558, 910], [520, 604, 560, 910], [519, 604, 561, 910], [518, 604, 561, 910],
    [518, 604, 561, 910], [518, 604, 561, 910], [519, 604, 560, 910], [520, 604, 559, 910],
    [522, 604, 558, 910], [523, 604, 556, 910], [524, 604, 555, 910], [525, 606, 554, 897],
    [527, 606, 552, 863], [530, 591, 549, 807], [532, 562, 547, 740], [533, 533, 547, 689],
    [534, 522, 545, 662], [534.5, 522, 544.5, 662], [535, 522, 544, 662], [536, 522, 543, 662],
    [538, 522, 542, 662], [539, 522, 540, 662], [540, 522, 539, 662], [541, 522, 538, 662],
    [543, 522, 536, 662], [544, 522, 535, 662], [545, 522, 535, 662], [546, 535, 534, 708],
    [548, 574, 532, 757], [549, 616, 530, 848], [552, 634, 528, 910], [552, 634, 527, 914],
    [554, 634, 526, 914], [555, 634, 524, 914], [557, 634, 522, 914], [558, 634, 521, 914],
    [557, 632, 522, 899], [556, 622, 523, 865], [553, 599, 525, 810], [552, 567, 527, 742],
    [550, 535, 529, 690], [549, 522, 530, 662], [549, 522, 530, 662], [548, 522, 531, 662],
    [547, 522, 532, 662], [546, 522, 533, 662], [546, 522, 533, 662], [546, 522, 533, 662],
    [545, 522, 535, 662], [544, 522, 536, 662], [543, 522, 536, 662], [541, 522, 538, 662],
    [540, 522, 540, 662], [539, 522, 541, 662], [537, 522, 542, 662], [536, 522, 543, 662],
    [535, 522, 545, 662], [534, 522, 546, 662], [533, 522, 547, 662], [532, 522, 547, 662],
    [531, 522, 548, 662], [531, 522, 549, 662], [530, 522, 549, 662], [529.5, 522, 549.5, 662],
    [528, 522, 551, 662], [530, 522, 549, 662], [532, 522, 547, 662], [533, 522, 546, 662],
    [535, 522, 544, 662], [536, 522, 543, 662],
])  # fmt: skip
HYDRIDE_Y = 541, 643
HYDRIDE_TURN = 0.06  # pixels per frame that each nucleus moves sideways

# x, half the gap between the levels of A and B over their coupling.

GAP = (
    [115, 120, 150, 185, 220, 245, 255, 380, 385, 400, 415, 430, 440, 460, 480, 500, 520, 540, 555, 565, 588, 592, 600, 608, 616, 624, 632, 640, 646, 684, 688, 696, 700, 704, 708, 712, 716, 720, 724, 728, 732, 738, 822, 828, 832, 836, 840, 844, 848, 852, 856, 860, 864, 868, 872, 876, 880, 890],
    [0, 0, 0.09, 0.3, 0.52, 0.6, 0.6, 0.6, 0.6, 0.63, 0.77, 1.03, 1.23, 1.7, 2.17, 2.59, 2.89, 2.98, 3, 3, 3, 2.9, 2.2, 1.45, 0.85, 0.42, 0.14, 0, 0, 0, 0.02, 0.05, 0.095, 0.163, 0.24, 0.323, 0.39, 0.459, 0.508, 0.535, 0.54, 0.54, 0.54, 0.54, 0.56, 0.695, 0.93, 1.238, 1.608, 2.01, 2.425, 2.826, 3.2, 3.531, 3.793, 3.941, 4, 4],
)  # fmt: skip

SWITCH = (722, 740), (818, 837)

# The four clouds of the last scene, each with the frames it grows and shrinks in.

ORDERS = (
    (902, 920, 981, 990, cloud.Density(2.3, 0.31, 0.31, 0.31, ends=(0.48, 0.84))),
    (990, 1008, 1051, 1060, cloud.Density(2.24, 0.63, 0.63, 0.63, ends=(0.48, 0.84))),
    (1060, 1076, 1127, 1137, cloud.Density(2.7, 1.58, 1.58, -0.24, strength=0.3)),
    (1137, 1152, 1400, 1410, cloud.Density(2.7, 2.2, 2.2, -1.01, ends=(0.56, 1.33), strength=0.55, blue=True)),
)  # fmt: skip


def gap(frame: float) -> float:
    return path(frame, *GAP)


def swell(frame: float, start: float, stop: float) -> float:
    """The part of a cloud's density that is there as it grows from its nuclei."""
    return 0.001 ** (1 - between(frame, start, stop))


def draw(page: np.ndarray, nuclei: np.ndarray, shape: cloud.Density, part: float = 1):
    x0, y0, x1, y1 = nuclei
    scale = np.hypot(x1 - x0, y1 - y0) / (shape.apart * np.cos(RISE))
    centre = (x0 + x1) / 2, (y0 + y1) / 2
    lean = np.arctan2(x0 - x1, y1 - y0)
    level = LEVEL / np.sqrt(part)
    cloud.paint(page, shape, level, centre, lean, scale, NUCLEUS * shape.apart, RISE)


def bond(x: float) -> cloud.Density:
    """The bonding cloud of A and B."""
    covalency = float(sim.covalency(x))
    share = float(sim.share(x))
    size = 0.95 + 0.4 * (1 - covalency**2)
    return cloud.Density(
        APART,
        size * share,
        size * (1 - share),
        size * covalency / 2,
        ends=(0.42, 1.03),
        strength=0.9 * covalency**0.5,
        tilt=1.22,
    )


HYDRIDE = cloud.Density(
    1.55, 0.22, 0.85, 0.43, (1.24, 2.09), (0.4, 0.9), 0.95, tilt=1.0
)


def picture(second: float) -> np.ndarray:
    frame = 30 * second
    page = np.broadcast_to(PAPER, (1920, 1080, 3)).copy()
    nuclei = along(frame, AT, NUCLEI)
    if frame >= 899:
        for start, grown, shrinks, stop, shape in ORDERS:
            if start <= frame < stop or (start == 902 and frame < 902):
                part = swell(frame, start, grown) * swell(-frame, -stop, -shrinks)
                draw(page, nuclei, shape, part)
        return page
    (into, there), (leaves, back) = SWITCH
    hydride = between(frame, into, there) * (1 - between(frame, leaves, back))
    if hydride > 0:
        x0, _, x1, _ = nuclei
        turn = HYDRIDE_TURN * (frame - 780)
        places = np.array([x0 - turn, HYDRIDE_Y[0], x1 + turn, HYDRIDE_Y[1]])
        draw(page, places, HYDRIDE, hydride**1.25)
    if hydride < 1:
        whole = np.broadcast_to(PAPER, page.shape).copy()
        draw(whole, nuclei, bond(gap(frame)))
        inside = np.any(page != PAPER, axis=2, keepdims=True)
        seen = (1 - 0.5 * inside) * (1 - hydride**60)
        page += seen * between(frame, -1, 9) * (whole - page)
    return page
