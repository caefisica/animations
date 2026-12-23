import numpy as np

from animations.gromacs import energies

GMX = """#!/bin/sh
cat > ramp.xvg <<END
# a comment
@ s0 legend "Temperature"
@ s1 legend "Box-X"
@ s2 legend "Enthalpy"
0.0 300 7.5 -900
1.0 301 7.6 -800
END
"""


def test_energies_come_in_the_order_asked_for(tmp_path, monkeypatch):
    command = tmp_path / "gmx"
    command.write_text(GMX)
    command.chmod(0o755)
    monkeypatch.setenv("GMX", str(command))
    table = energies(tmp_path, "ramp", ("Enthalpy", "Box-X"))
    np.testing.assert_array_equal(table, [[0, -900, 7.5], [1, -800, 7.6]])
