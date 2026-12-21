"""Colours and number format the physics pages share."""

TITLE = "#1A0F4D"
TEXT = "#2A2255"
SOFT = "#8E87AC"
CITE = "#7F79A0"
PAPER = "#FDFDFD"

# The speed scale, dark to light.
SCALE = [
    "#2B106C", "#4D157E", "#6F1390", "#921687", "#B51D7A",
    "#CE2F65", "#E4454B", "#F6602F", "#FA861E", "#FCAD26", "#F9D542",
]  # fmt: skip

# The same scale, paler, for a surface that light then shades.
TUBE = [
    "#7F50A6", "#A656AF", "#AA5AAA", "#BE61A6", "#C8689F",
    "#D37896", "#E28788", "#EA966D", "#E8AC59", "#EBBC55", "#E9CF76",
]  # fmt: skip


def comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")
