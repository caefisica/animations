"""The five reels: each system, its orbit, its camera and its page."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from animations import chua_sim, lorenz_sim, rossler_sim, sprott_sim, thomas_sim
from animations.attractors.camera import Turntable
from animations.attractors.page import Copy


@dataclass(frozen=True)
class Reel:
    flow: Callable[[np.ndarray], np.ndarray]
    exponents: Callable[[], np.ndarray]
    start: tuple[float, float, float]
    drawn: float  # simulated time already on the page at the first frame
    rate: float  # simulated time per second of video
    step: float  # largest integration step; keeps the tube smooth
    camera: Turntable
    copy: Copy


REELS = {
    "lorenz": Reel(
        flow=lorenz_sim.flow,
        exponents=lambda: lorenz_sim.lyapunov(np.ones(3), 1000.0, 0.005),
        start=(-1.2296, -4.0537, 9.5326),
        drawn=2.327,
        rate=7.38,
        step=0.001,
        camera=Turntable(
            center=(0.197, 0.371, 24.867),
            size=25.221,
            pose=(-0.194, 0.261, -0.023),
            turn=(0.122, 1.207, -0.005),
            scale=391.4,
            origin=(493.7, 916.4),
            zoom=-0.049,
        ),
        copy=Copy(
            title="Atractor de Lorenz",
            citation="E. N. Lorenz, _J. Atmos.#h(.12em) Sci._ *20*, 130 (1963)",
            equations=(
                "dot(x) = sigma thin (y - x)",
                "dot(y) = x thin (rho - z) - y",
                "dot(z) = x y - beta z",
            ),
            parameters='sigma = 10, #h(1.38em) rho = 28, #h(1.38em) beta = 8\\/3',
        ),
    ),
    "thomas": Reel(
        flow=thomas_sim.flow,
        exponents=lambda: thomas_sim.lyapunov(np.array([0.1, 0.0, 0.0]), 6000.0, 0.05),
        start=(2.3796, 2.6218, 2.4206),
        drawn=57.9,
        rate=229.2,
        step=0.02,
        camera=Turntable(
            center=(1.312, 1.307, 1.31),
            size=2.639,
            pose=(1.0582, 1.4749, 0.8329),
            turn=(1.2227, 0.0315, 0.0301),
            scale=355.8,
            origin=(566.8, 878.3),
        ),
        copy=Copy(
            title="Atractor de Thomas",
            citation="R. Thomas, _Int.#h(.12em) J. Bifurcation Chaos_ *9*, 1889 (1999)",
            equations=(
                'dot(x) = op("sen") y - b thin x',
                'dot(y) = op("sen") z - b thin y',
                'dot(z) = op("sen") x - b thin z',
            ),
            parameters='b = "0,1998"',
        ),
    ),
    "rossler": Reel(
        flow=rossler_sim.flow,
        exponents=lambda: rossler_sim.lyapunov(np.array([1.0, 1.0, 0.1]), 3000.0, 0.01),
        start=(3.4056, 0.9434, 0.0724),
        drawn=12.6,
        rate=53.1,
        step=0.003,
        camera=Turntable(
            center=(1.163, -1.475, 11.414),
            size=11.4,
            pose=(-0.96, 0.192, 0.1222),
            turn=(0.1687, 1.1165, -0.8007),
            scale=334.9,
            origin=(573.7, 849.6),
            zoom=0.073,
        ),
        copy=Copy(
            title="Atractor de Rössler",
            citation="O. E. Rössler, _Phys.#h(.12em) Lett.#h(.12em) A_ *57*, 397 (1976)",
            equations=(
                "dot(x) = -y - z",
                "dot(y) = x + a thin y",
                "dot(z) = b + z thin (x - c)",
            ),
            parameters='a = b = "0,2", #h(1.38em) c = "5,7"',
        ),
    ),
    "chua": Reel(
        flow=chua_sim.flow,
        exponents=lambda: chua_sim.lyapunov(
            np.array([1.1483, -0.0054, -0.2084]), 1500.0, 0.005
        ),
        start=(1.0854, 0.0125, -1.7732),
        drawn=3.755,
        rate=10.692,
        step=0.002,
        camera=Turntable(
            center=(0.0, 0.0, -0.004),
            size=3.631,
            pose=(0.0423, -1.5326, 2.7125),
            turn=(-0.0217, 0.4828, -0.0299),
            scale=429.3,
            origin=(539.4, 907.2),
            zoom=0.021,
        ),
        copy=Copy(
            title="Atractor de Chua",
            citation="T. Matsumoto, _IEEE Trans.#h(.12em) CAS_ *31*, 1055 (1984)",
            equations=(
                "dot(x) = alpha thin [thin y - x - g(x) thin]",
                "dot(y) = x - y + z",
                "dot(z) = -beta thin y",
                "g(x) = m_1 x + 1/2 (m_0 - m_1) thin (|x#h(0pt)+#h(0pt)1| - |x#h(0pt)-#h(0pt)1|)",
            ),
            parameters='alpha = "15,6", #h(.68em) beta = 28, #h(.68em) m_0 = -8\\/7, #h(.68em) m_1 = -5\\/7',
        ),
    ),
    "sprott": Reel(
        flow=sprott_sim.flow,
        exponents=lambda: sprott_sim.lyapunov(np.array([0.05, 0.0, 0.0]), 3000.0, 0.01),
        start=(-0.8349, -0.2897, 0.4589),
        drawn=18.748,
        rate=73.857,
        step=0.008,
        camera=Turntable(
            center=(3.539, -0.477, -1.026),
            size=4.523,
            pose=(-0.3137, -0.0039, -0.0053),
            turn=(0.0682, 1.269, 0.0089),
            scale=458.7,
            origin=(550.1, 929.3),
            zoom=-0.024,
        ),
        copy=Copy(
            title="El flujo caótico más simple",
            citation="J. C. Sprott, _Phys.#h(.12em) Lett.#h(.12em) A_ *228*, 271 (1997)",
            equations=(
                "dot(x) = y",
                "dot(y) = z",
                "dot(z) = -A thin z + y^2 - x",
            ),
            parameters='A = "2,017"',
        ),
    ),
}
