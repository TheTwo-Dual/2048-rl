"""Shared visual language for the Tkinter console and the pygame game window."""

from __future__ import annotations

APP_VERSION = "2.0.2.0"

BG = "#0b1220"
BG_ALT = "#0e1728"
SIDEBAR = "#0d1626"
CARD = "#131f33"
CARD_ALT = "#17253c"
CARD_HOVER = "#1b2c46"
BORDER = "#22344f"
BORDER_LIGHT = "#2d4462"

TEXT = "#e7eef8"
MUTED = "#8fa4c0"
FAINT = "#5f7592"

ACCENT = "#f2b179"
ACCENT_HOVER = "#f7c49a"
ACCENT_TEXT = "#2a1a10"
BLUE = "#38bdf8"
GREEN = "#34d399"
RED = "#f87171"
GOLD = "#fbbf24"

TILE_COLORS = {
    0: "#1a2940",
    2: "#eee4da",
    4: "#ede0c8",
    8: "#f2b179",
    16: "#f59563",
    32: "#f67c5f",
    64: "#f65e3b",
    128: "#edcf72",
    256: "#edcc61",
    512: "#edc850",
    1024: "#edc53f",
    2048: "#edc22e",
    4096: "#3b82f6",
    8192: "#8b5cf6",
    16384: "#ec4899",
    32768: "#14b8a6",
    65536: "#f43f5e",
}
TILE_TEXT_DARK = "#3b2f2a"
TILE_TEXT_LIGHT = "#f8fafc"

FONT_CANDIDATES = (
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "PingFang SC",
    "Noto Sans CJK SC",
    "Segoe UI",
    "Helvetica",
)
MONO_CANDIDATES = (
    "Cascadia Mono",
    "Consolas",
    "Menlo",
    "DejaVu Sans Mono",
    "Courier New",
)

MODE_LABELS = {
    "auto": "AUTO PLAY",
    "human": "HUMAN PLAY",
    "fill": "FILL MODE",
}
MODE_CAPTIONS = {
    "auto": "AI Auto Play",
    "human": "Human + AI Hint",
    "fill": "Manual Tile Fill",
}


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
