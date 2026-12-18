"""CIEDE2000 for the shelf sensitivity check, with all three viewing factors set to one.

Equations 2–22 of Sharma, Wu and Dalal (2005), doi:10.1002/col.20070.
The sRGB matrix and D65 white follow the W3C CSS Color 4 sample conversions.
This is D65-relative CIELAB, with no adaptation to the D50 used by CSS lab().
"""

import math
from collections.abc import Sequence

import numpy as np

from maps import colors, portable


def lab_d65(hexes: Sequence[str]) -> np.ndarray:
    """sRGB hex colors to CIELAB under their native D65 white."""
    m = np.array(
        [
            [506752 / 1228815, 87881 / 245763, 12673 / 70218],
            [87098 / 409605, 175762 / 245763, 12673 / 175545],
            [7918 / 409605, 87881 / 737289, 1001167 / 1053270],
        ]
    )
    white = np.array([0.3127 / 0.329, 1, (1 - 0.3127 - 0.329) / 0.329])
    rgb = colors.hex_to_rgb(hexes)
    xyz = colors.apply(m, colors.srgb_to_linear(rgb)) / white
    f = np.where(xyz > 216 / 24389, portable.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    lab = np.column_stack(
        [116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])]
    )
    # Equal sRGB channels lie on the D65 neutral axis. A rounding residue
    # would give gray a hue and bypass the zero-chroma case in CIEDE2000.
    gray = (rgb[:, 0] == rgb[:, 1]) & (rgb[:, 1] == rgb[:, 2])
    lab[gray, 1:] = 0
    return lab


def ciede2000(u: Sequence[float], v: Sequence[float]) -> float:
    """Color difference, including signed chroma and hue and the mean-hue boundary."""
    l1, a1, b1 = u
    l2, a2, b2 = v
    c = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = (1 - math.sqrt(c**7 / (c**7 + 25**7))) / 2
    a1 *= 1 + g
    a2 *= 1 + g
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    h1 = math.degrees(math.atan2(b1, a1)) % 360
    h2 = math.degrees(math.atan2(b2, a2)) % 360
    hd = h2 - h1
    delta = hd
    if c1 * c2 == 0:
        delta = 0
    elif hd > 180:
        delta -= 360
    elif hd < -180:
        delta += 360
    h = h1 + h2
    if c1 * c2 != 0:
        if abs(hd) > 180:
            h += 360 if h < 360 else -360
        h /= 2
    c = (c1 + c2) / 2
    lightness = (l1 + l2) / 2
    t = (
        1
        - 0.17 * math.cos(math.radians(h - 30))
        + 0.24 * math.cos(math.radians(2 * h))
        + 0.32 * math.cos(math.radians(3 * h + 6))
        - 0.2 * math.cos(math.radians(4 * h - 63))
    )
    sl = 1 + 0.015 * (lightness - 50) ** 2 / math.sqrt(20 + (lightness - 50) ** 2)
    dl = (l2 - l1) / sl
    dc = (c2 - c1) / (1 + 0.045 * c)
    dh = 2 * math.sqrt(c1 * c2) * math.sin(math.radians(delta / 2)) / (1 + 0.015 * c * t)
    rt = (
        -2
        * math.sqrt(c**7 / (c**7 + 25**7))
        * math.sin(math.radians(60 * math.exp(-(((h - 275) / 25) ** 2))))
    )
    return math.sqrt(dl * dl + dc * dc + dh * dh + rt * dc * dh)


def differences(hexes: Sequence[str]) -> np.ndarray:
    """Pairwise CIEDE2000 differences after conversion to D65-relative CIELAB."""
    lab = lab_d65(hexes)
    return np.array([[ciede2000(a, b) for b in lab] for a in lab])
