"""Terminal-native Xiaozhun mascot, matching the approved CLI pixel preview."""

PIXELS = (
    "000DDDDDD000",
    "00DDGGGGDD00",
    "0DDGGGGGGDD0",
    "DDDDDDDDDDDD",
    "0HHHFFFFHHH0",
    "0HHFFFFFFHH0",
    "0HDFDFFDFDH0",
    "0HHDFFFFDHH0",
    "00DFFFFFFD00",
    "000DFFFFD000",
    "00DDGGGGDD00",
    "0DGGGDDGGGD0",
    "0DGGGAAGGGD0",
    "DDGGGDDGGGDD",
)

COLORS = {
    "D": "#b7dccd",  # outline
    "G": "#408b71",  # hat and robe
    "H": "#b07a50",  # curly hair
    "F": "#f5e5cb",  # face
    "A": "#e0a941",  # calibration dial
}


def render_rows():
    """Draw 12 columns × 7 terminal rows using colored half-block characters."""
    from rich.text import Text

    rows = []
    for upper, lower in zip(PIXELS[::2], PIXELS[1::2]):
        row = Text()
        for top, bottom in zip(upper, lower):
            if top == bottom == "0":
                row.append(" ")
            elif top == bottom:
                row.append("█", style=COLORS[top])
            elif top == "0":
                row.append("▄", style=COLORS[bottom])
            elif bottom == "0":
                row.append("▀", style=COLORS[top])
            else:
                row.append("▀", style=f"{COLORS[top]} on {COLORS[bottom]}")
        rows.append(row)
    return rows
