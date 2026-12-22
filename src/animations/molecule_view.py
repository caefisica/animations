"""The clouds of the molecule reel.

Times in this module are frames, lengths on the page are pixels and distances
between nuclei are angstroms.
"""

import numpy as np

from animations import cloud
from animations.bravais_view import path
from animations.canvas import PAPER, between
from animations.molecule_sim import BOHR

CUTS = 241, 566, 900  # between the scenes
NUCLEUS = 0.094  # angstroms
APART = 1.32
RISE = np.radians(22)  # the lean of the upper nucleus towards the viewer

# The first atom alone, then the second one.

LONE_SIZE = [0, 15, 25, 35, 45, 60, 75, 98], [6, 14, 34, 180, 260, 295, 300, 306]
FIRST_AT = [98, 105, 115, 125, 130, 140, 150, 170, 262], np.array([
    [540, 690], [540, 718], [555, 870], [570, 1042], [577, 1115], [588, 1215],
    [595, 1249], [597, 1251], [602, 1247],
])  # fmt: skip
FIRST_SIZE = [98, 105, 115, 125, 130, 140, 150, 170], [306, 296, 264, 229, 215, 195, 190.5, 190]  # fmt: skip
SECOND_AT = np.array([478, 332])
SECOND_SIZE = (
    [146, 150, 155, 160, 165, 170, 175, 180, 185],
    [0, 6, 32, 94, 135, 163, 182, 190, 191],
)
LONE = 1.69 * BOHR  # radius of the surface around one atom

# Both nuclei as the atoms meet: upper and lower, then the distance between them.

MEET = [262, 280, 300, 325, 345, 365, 380, 395, 410, 425, 440, 460, 480, 500, 540, 553]
MEET_AT = np.array([
    [477, 333, 602, 1247], [480, 340, 600, 1238], [485, 350, 595, 1220],
    [492, 372, 587, 1190], [500, 392, 580, 1158], [517, 440, 563, 960],
    [527, 430, 552, 755], [530, 441, 550, 744], [532, 456, 547, 728],
    [535, 468, 545, 716], [537, 480, 543, 703], [538, 495, 540, 690],
    [540, 503, 539, 680], [541.5, 506.5, 536.5, 677], [544, 507, 534, 677],
    [545, 508, 533, 678],
])  # fmt: skip
MEET_APART = [4.85, 4.62, 4.33, 3.92, 3.58, 3.18, 2.88, 2.62, 2.33, 2.05, 1.81, 1.55, 1.38, 1.32, 1.32, 1.32]  # fmt: skip

LEVEL = 0.13  # of the normalised orbital, on the surface
SWITCH = (  # the weight of the upper atom's wave
    [684, 690, 695, 700, 706, 712, 717],
    [1, 0.84, 0.5, -0.03, -0.59, -0.95, -1],
)

# The large cloud, and how it goes to its place beside the bonding one.

LARGE = [553, 556, 560, 565, 570, 574, 690, 712, 752, 760, 764, 768, 772, 776, 780, 784, 789, 794, 800, 893, 903, 908, 913, 918, 923, 927]  # fmt: skip
LARGE_AT = np.array([
    [540, 592, 139.1], [540, 603, 144.2], [540, 659, 181.3], [540, 722.6, 247.2],
    [540, 735, 276.0], [540, 735, 278.1], [540, 735, 278.1], [540, 735, 278.0], [540, 735, 278.0], [540, 736, 276.9],
    [566, 740, 254.4], [612, 746, 212.8], [650, 734, 167.8], [670, 704, 129.4],
    [675, 658, 101.5], [672, 610, 80.1], [672, 592, 74.0], [672, 592, 73.4],
    [672, 592, 73.4], [672, 592, 73.4], [672, 592, 73.4], [678, 590, 82.9], [692, 591, 89.3], [708, 591, 98.9],
    [724, 592, 105.3], [727, 592, 108.5],
])  # fmt: skip
CROSSING = [-1, -0.59, 0, 0.5, 1], [LEVEL, 0.151, 0.183, 0.145, LEVEL]
LEAVING = [903, 908, 913, 918, 922], [LEVEL, 0.14, 0.195, 0.455, 0.96]

SMALL = [
    760,
    764,
    768,
    772,
    776,
    780,
    784,
    789,
    794,
    800,
    893,
    903,
    908,
    913,
    918,
    923,
    928,
    934,
]
SMALL_AT = np.array([
    [30, 975, 279.0], [84, 936, 256.5], [156, 886, 214.4], [236, 820, 170.2],
    [303, 747, 130.4], [354, 677, 102.3], [396, 614, 80.8], [407, 592, 74.9],
    [409, 592, 74.6], [409, 592, 74.6], [409, 592, 74.6], [411, 592, 75.4], [426, 590, 79.8], [448, 591, 86.2],
    [480, 591, 95.9], [516, 592, 104.5], [536, 592, 109.9], [540, 592, 112.0],
])  # fmt: skip
ARRIVING = [768, 772, 776, 780, 785, 789], [0.52, 0.34, 0.208, 0.145, 0.131, LEVEL]

TURN = (  # degrees, of the axis
    [553, 570, 610, 675, 750, 800, 880, 950, 970, 1010, 1050, 1090, 1110, 1130, 1150, 1200, 1240, 1290, 1330, 1350],
    [4.2, 5.2, 6.5, 7.8, 7.7, 6.6, 3.4, -0.3, -1.3, -3.6, -5.3, -6.7, -7.4, -7.7, -7.8, -7.5, -7.2, -5.7, -4.3, -3.4],
)  # fmt: skip

STRETCH = (
    [945, 955, 970, 990, 1010, 1030, 1050, 1070, 1090, 1110, 1130, 1150, 1170, 1184, 1200, 1218, 1230, 1238],
    [1.32, 1.34, 1.49, 1.89, 2.39, 2.85, 3.14, 3.18, 3.02, 2.48, 1.75, 1.06, 0.62, 0.55, 0.66, 1.1, 1.29, 1.32],
)  # fmt: skip


def along(frame: float, frames: list[float], values: np.ndarray) -> np.ndarray:
    return np.array([path(frame, frames, column) for column in values.T])


def first_atom(frame: float) -> tuple[np.ndarray, float]:
    size = path(frame, *(LONE_SIZE if frame < 98 else FIRST_SIZE))
    return along(frame, *FIRST_AT), size


def second_size(frame: float) -> float:
    return path(frame, *SECOND_SIZE)


def distance(frame: float) -> float:
    """Between the nuclei, through the whole reel."""
    if frame < CUTS[1]:
        return path(frame, MEET, MEET_APART)
    return path(frame, *STRETCH)


def turn(frame: float) -> float:
    return np.radians(path(frame, *TURN))


def draw(page, centre, scale, lean, apart, level=LEVEL, weights=(1, 1), nucleus=1.0):
    if nucleus > 0:
        cloud.paint(
            page,
            cloud.Orbital(apart / BOHR, weights),
            level,
            centre,
            lean,
            scale * BOHR,
            nucleus * NUCLEUS / BOHR,
            RISE,
        )


def lone(page: np.ndarray, at: np.ndarray, size: float) -> None:
    if size > 1:
        draw(
            page, at, size / LONE, 0, 0, np.exp(-LONE / BOHR), (1, 0), min(1, size / 25)
        )


def meeting(page: np.ndarray, frame: float) -> None:
    x0, y0, x1, y1 = along(frame, MEET, MEET_AT)
    apart = distance(frame)
    scale = np.hypot(x1 - x0, y1 - y0) / (apart * np.cos(RISE))
    centre = (x0 + x1) / 2, (y0 + y1) / 2
    lean = np.arctan2(x0 - x1, y1 - y0)
    draw(page, centre, scale, lean, apart)


def upper_weight(frame: float) -> float:
    """From the sum of the two orbitals to their difference."""
    return path(frame, *SWITCH)


def large(page: np.ndarray, frame: float) -> None:
    x, y, scale = along(frame, LARGE, LARGE_AT)
    weight = upper_weight(frame)
    level = path(frame, *LEAVING)
    if frame < CUTS[2]:
        level = np.interp(weight, *CROSSING)
    nucleus = 1 - between(frame, 919, 926)
    draw(page, (x, y), scale, turn(frame), APART, level, (weight, 1), nucleus)


def small(page: np.ndarray, frame: float) -> None:
    x, y, scale = along(frame, SMALL, SMALL_AT)
    apart = distance(frame)
    level = path(frame, *ARRIVING)
    scale *= np.interp(apart, (0.6, 1.1), (0.95, 1))
    nucleus = between(frame, 761, 769)
    draw(page, (x, y), scale, turn(frame), apart, level, nucleus=nucleus)


def picture(second: float) -> np.ndarray:
    frame = 30 * second
    page = np.broadcast_to(PAPER, (1920, 1080, 3)).copy()
    if frame < 255:
        lone(page, *first_atom(frame))
        lone(page, SECOND_AT, second_size(frame))
    elif frame < 553:
        meeting(page, frame)
    else:
        if frame < 927:
            large(page, frame)
        if frame > 761:
            small(page, frame)
    return page
