"""Shared pixel borders, striped fields and lettering for the Tower reports."""

import matplotlib.image as mpimg
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

NAVY = "#193254"
CREAM = "#fcf9df"
INK = "#203858"
PAPER = "#f5fbec"
GREEN = "#007961"
ORANGE = "#bd482a"
VIOLET = "#5846ab"
MINT = "#86e9bc"
GOLD = "#ffe67e"
# Seven five-bit rows per capital, drawn at integer steps in the background.
FONT = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
        [
            "0e11111f111111",
            "1e11111e11111e",
            "0f10101010100f",
            "1e11111111111e",
            "1f10101e10101f",
            "1f10101e101010",
            "0f10101711110f",
            "1111111f111111",
            "0e04040404040e",
            "0702020212120c",
            "11121418141211",
            "1010101010101f",
            "111b1515111111",
            "11191515131111",
            "0e11111111110e",
            "1e11111e101010",
            "0e11111115120d",
            "1e11111e141211",
            "0f10100e01011e",
            "1f040404040404",
            "1111111111110e",
            "11111111110a04",
            "1111111515150a",
            "11110a040a1111",
            "11110a04040404",
            "1f01020408101f",
            "0e11131519110e",
            "040c040404040e",
            "0e11010204081f",
            "1e01010e01011e",
            "02060a121f0202",
            "1f10101e01011e",
            "0e10101e11110e",
            "1f010204080808",
            "0e11110e11110e",
            "0e11110f01010e",
            "0000001f000000",
        ],
        strict=True,
    )
)


class Screen:
    def __init__(self, title, detail, height=920):
        self.h = height
        self.fig = Figure(figsize=(12, height / 100), facecolor=NAVY)
        self.bg = np.empty((height, 1200, 3), dtype=np.uint8)
        self.rect(0, 0, 1200, height, NAVY)
        for y in range(0, height, 6):
            self.rect(0, y, 1200, 2, "#203c60")
        self.rect(0, 0, 1200, 64, "#e7b958")
        self.rect(0, 0, 1200, 58, GOLD)
        self.rect(0, 0, 1200, 5, "#fff8ba")
        self.ball(23, 10, 3)
        self.pixel(80, 17, title, 4, NAVY)
        self.text(1170, 31, detail, 13, NAVY, "right")

    def rect(self, x, y, w, h, c):
        self.bg[y : y + h, x : x + w] = [round(v * 255) for v in to_rgb(c)]

    def panel(self, x, y, w, h, c=PAPER, edge="#597ab2"):
        for inset, color in [(0, "#101f3a"), (3, edge), (7, "#ffffff"), (9, c)]:
            a, b, u, v = x + inset, y + inset, w - 2 * inset, h - 2 * inset
            for d, e in ((0, 8), (4, 4), (8, 0)):
                self.rect(a + d, b + e, u - 2 * d, v - 2 * e, color)

    def pixel(self, x, y, value, scale, c):
        for char in value:
            for j, row in enumerate(bytes.fromhex(FONT.get(char, "00" * 7))):
                for i in range(5):
                    if row & (16 >> i):
                        self.rect(x + i * scale, y + j * scale, scale, scale, c)
            x += scale * 6

    def ball(self, x, y, r):
        for j, line in enumerate(
            (
                "    #####    ",
                "  ##rrrrr##  ",
                " #rwwrrrrrr# ",
                " #rwwrrrrrr# ",
                "#rrrr###rrrr#",
                "#rrr#www#rrr#",
                "#####wsw#####",
                "#sss#www#sss#",
                "#wwws###sssw#",
                " #wwwwwwsss# ",
                " #wwwwwssss# ",
                "  ##sssss##  ",
                "    #####    ",
            )
        ):
            for i, ch in enumerate(line):
                if ch != " ":
                    self.rect(
                        x + i * r,
                        y + j * r,
                        r,
                        r,
                        {"#": NAVY, "r": "#f25053", "w": "#fffdfa", "s": "#b5c1dd"}[ch],
                    )

    def text(self, x, y, value, size=11, color=INK, align="left", bold=True):
        self.fig.text(
            x / 1200,
            1 - y / self.h,
            str(value),
            ha=align,
            va="center",
            family="DejaVu Sans Mono",
            size=size,
            weight="bold" if bold else "normal",
            color=color,
        )

    def chart(self, x, y, w, h):
        ax = self.fig.add_axes(
            (x / 1200, 1 - (y + h) / self.h, w / 1200, h / self.h), facecolor=PAPER
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9, colors=INK)
        ax.grid(axis="y", color="#c3dacf", lw=0.85)
        ax.set_axisbelow(True)
        return ax

    def sprite(self, path, x, y, size):
        if path.is_file():
            ax = self.fig.add_axes((x / 1200, 1 - (y + size) / self.h, size / 1200, size / self.h))
            ax.imshow(mpimg.imread(path), interpolation="nearest")
            ax.set_axis_off()

    def finish(self):
        ax = self.fig.add_axes((0, 0, 1, 1), zorder=-10)
        ax.imshow(self.bg, interpolation="nearest", aspect="auto")
        ax.set_axis_off()
        return self.fig
