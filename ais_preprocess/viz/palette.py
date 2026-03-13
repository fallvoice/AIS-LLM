"""viz/palette.py — 调色板生成"""

import colorsys
from . import config as vc


def palette(n: int) -> list[str]:
    """生成 n 种均匀分布、低饱和度的 HEX 色值列表。"""
    colors = []
    for i in range(max(n, 1)):
        h = i / max(n, 1)
        r, g, b = colorsys.hls_to_rgb(h, vc.PALETTE_LIGHTNESS, vc.PALETTE_SATURATION)
        colors.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")
    return colors
