"""Pygame 2.0 game window: a dark, card-based 2048 board with live stats."""

from __future__ import annotations

import math
import os
import random
import time

import pygame

try:
    import core
except ImportError as exc:  # pragma: no cover - depends on the compiled extension
    raise SystemExit(
        "未找到 core 扩展，请先运行：python setup.py build_ext --inplace"
    ) from exc

from agent import Searcher, get_best_move
from engine import Board
from spawn import RandomSpawn, apply_spawn
from theme import (
    ACCENT,
    APP_VERSION,
    BG,
    BLUE,
    BORDER,
    BORDER_LIGHT,
    CARD,
    CARD_ALT,
    CARD_HOVER,
    FONT_CANDIDATES,
    GREEN,
    MODE_CAPTIONS,
    MODE_LABELS,
    MUTED,
    TEXT,
    TILE_COLORS,
    TILE_TEXT_DARK,
    TILE_TEXT_LIGHT,
    hex_to_rgb,
)
from value import NTupleNetwork

WIDTH = 600
HEIGHT = 760
BOARD_PAD = 20
GAP = 12
TILE = 104
BOARD_SIZE = 4 * TILE + 3 * GAP + 2 * BOARD_PAD
BOARD_X = (WIDTH - BOARD_SIZE) // 2
BOARD_Y = 184
GRID_X = BOARD_X + BOARD_PAD
GRID_Y = BOARD_Y + BOARD_PAD

TILE_RGB = {value: hex_to_rgb(color) for value, color in TILE_COLORS.items()}
C_BG = hex_to_rgb(BG)
C_CARD = hex_to_rgb(CARD)
C_CARD_ALT = hex_to_rgb(CARD_ALT)
C_CARD_HOVER = hex_to_rgb(CARD_HOVER)
C_BORDER = hex_to_rgb(BORDER)
C_BORDER_LIGHT = hex_to_rgb(BORDER_LIGHT)
C_TEXT = hex_to_rgb(TEXT)
C_MUTED = hex_to_rgb(MUTED)
C_ACCENT = hex_to_rgb(ACCENT)
C_BLUE = hex_to_rgb(BLUE)
C_GREEN = hex_to_rgb(GREEN)
C_SHADOW = (4, 8, 16)
C_CELL = hex_to_rgb(TILE_COLORS[0])
C_TILE_DARK = hex_to_rgb(TILE_TEXT_DARK)
C_TILE_LIGHT = hex_to_rgb(TILE_TEXT_LIGHT)

OP_ARROWS = {"up": "↑", "down": "↓", "left": "←", "right": "→"}
KEY_TO_DIRECTION = {
    pygame.K_UP: "up", pygame.K_w: "up",
    pygame.K_DOWN: "down", pygame.K_s: "down",
    pygame.K_LEFT: "left", pygame.K_a: "left",
    pygame.K_RIGHT: "right", pygame.K_d: "right",
}


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in FONT_CANDIDATES:
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def _text(
    surface: pygame.Surface,
    text: object,
    font: pygame.font.Font,
    color: tuple[int, int, int],
    pos: tuple[int, int],
    align: str = "left",
) -> pygame.Rect:
    image = font.render(str(text), True, color)
    if align == "center":
        rect = image.get_rect(center=pos)
    elif align == "right":
        rect = image.get_rect(topright=pos)
    elif align == "midright":
        rect = image.get_rect(midright=pos)
    elif align == "midleft":
        rect = image.get_rect(midleft=pos)
    else:
        rect = image.get_rect(topleft=pos)
    surface.blit(image, rect)
    return rect


def _panel(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    rect: pygame.Rect,
    radius: int = 14,
    border: tuple[int, int, int] | None = None,
) -> None:
    pygame.draw.rect(surface, C_SHADOW, rect.move(0, 4), border_radius=radius)
    pygame.draw.rect(surface, color, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)


class GameWindow:
    def __init__(self, mode: str, model_path: str, depth: int, show_op: bool):
        pygame.display.init()
        pygame.font.init()

        self.mode = mode
        self.model_path = model_path
        self.depth = depth
        self.show_op = show_op

        self.net = NTupleNetwork.load(model_path)
        try:
            self.searcher = Searcher(self.net) if hasattr(core, "Searcher") else None
        except RuntimeError:
            self.searcher = None
        self.spawner = RandomSpawn(p4_range=(0.05, 0.25), seed=None)

        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption(
            f"2048 AI Studio v{APP_VERSION} - {MODE_CAPTIONS.get(mode, mode)}"
        )
        self.clock = pygame.time.Clock()
        self.fonts = {
            "title": _font(58, bold=True),
            "subtitle": _font(14, bold=True),
            "label": _font(11, bold=True),
            "value": _font(25, bold=True),
            "body": _font(15),
            "small": _font(13),
            "tiny": _font(11, bold=True),
            "button": _font(12, bold=True),
            "overlay": _font(36, bold=True),
            "overlay_sub": _font(16),
            "tile_2": _font(44, bold=True),
            "tile_3": _font(38, bold=True),
            "tile_4": _font(31, bold=True),
            "tile_5": _font(25, bold=True),
        }
        self.background = self._make_background()

        self.board = Board()
        self.best_score = 0
        self.best_tile = 0
        self.moves = 0
        self.pop: dict[tuple[int, int], float] = {}
        self.last_op = ""
        self.auto_play = mode == "auto"
        self.need_player_input = mode == "fill"
        self.hint_enabled = mode == "human" and show_op
        self.hint_dir = None
        self.running = True

        self.new_rect = pygame.Rect(438, 696, 108, 38)
        self.pause_rect = pygame.Rect(330, 696, 96, 38)
        self.hint_rect = pygame.Rect(330, 696, 96, 38)
        self.overlay_button = pygame.Rect(220, 424, 160, 44)

        self._new_game()

    # ------------------------------------------------------------------
    # Board lifecycle
    # ------------------------------------------------------------------
    def _make_background(self) -> pygame.Surface:
        surface = pygame.Surface((WIDTH, HEIGHT))
        top = hex_to_rgb(BG)
        bottom = hex_to_rgb("#111e33")
        for y in range(HEIGHT):
            t = y / (HEIGHT - 1)
            color = tuple(
                int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)
            )
            pygame.draw.line(surface, color, (0, y), (WIDTH, y))

        glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*C_ACCENT, 16), (WIDTH - 60, 70), 170)
        pygame.draw.circle(glow, (*C_BLUE, 11), (40, HEIGHT - 80), 190)
        surface.blit(glow, (0, 0))
        return surface

    def _new_game(self) -> None:
        self.spawner.new_episode()
        cells = [(r, c) for r in range(4) for c in range(4)]
        random.shuffle(cells)
        board = Board().with_tile(*cells[0], 2).with_tile(*cells[1], 2)
        self.moves = 0
        self.last_op = ""
        self.auto_play = self.mode == "auto"
        self.need_player_input = self.mode == "fill"
        self.hint_enabled = self.mode == "human" and self.show_op
        self._set_board(board, reset=True)
        self._update_hint()

    def _set_board(self, board: Board, reset: bool = False) -> None:
        old = None if reset else self.board.grid
        self.board = board
        now = time.perf_counter()
        if reset:
            self.pop.clear()
        for r in range(4):
            for c in range(4):
                value = board.grid[r][c]
                if value and (old is None or old[r][c] != value):
                    self.pop[(r, c)] = now
        self.best_score = max(self.best_score, board.score)
        for row in board.grid:
            self.best_tile = max(self.best_tile, max(row))

    def _choose_move(self):
        if self.searcher is not None:
            return self.searcher.best_move(self.board, self.depth)
        return get_best_move(self.board, self.net, self.depth)

    def _update_hint(self) -> None:
        if self.hint_enabled and not self.board.is_game_over():
            self.hint_dir, _ = self._choose_move()
        else:
            self.hint_dir = None

    def _apply_direction(self, direction: str, spawn: bool = True) -> bool:
        afterstate, _, changed = self.board.move(direction)
        if not changed:
            return False
        self.last_op = direction
        self.board = apply_spawn(afterstate, self.spawner) if spawn else afterstate
        self.moves += 1
        self._set_board(self.board)
        self._update_hint()
        return True

    def _fill_cell(self, r: int, c: int, value: int) -> None:
        if not self.need_player_input or self.board.is_game_over():
            return
        if self.board.grid[r][c] != 0:
            return
        self.board = self.board.with_tile(r, c, value)
        self._set_board(self.board)
        best_dir, _ = self._choose_move()
        if best_dir is not None:
            self._apply_direction(best_dir, spawn=False)
        self.need_player_input = True

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_r:
            self._new_game()
        elif key == pygame.K_SPACE and self.mode == "auto":
            self.auto_play = not self.auto_play
        elif self.mode == "human":
            if key == pygame.K_h:
                self.hint_enabled = not self.hint_enabled
                self._update_hint()
            else:
                direction = KEY_TO_DIRECTION.get(key)
                if direction and not self.board.is_game_over():
                    self._apply_direction(direction)

    def _handle_click(self, pos: tuple[int, int], button: int) -> None:
        if self.board.is_game_over():
            if self.overlay_button.collidepoint(pos) or self.new_rect.collidepoint(pos):
                self._new_game()
            return

        if self.new_rect.collidepoint(pos):
            self._new_game()
            return
        if self.mode == "auto" and not self.auto_play:
            if (
                self.overlay_button.collidepoint(pos)
                or self.pause_rect.collidepoint(pos)
            ):
                self.auto_play = True
            return
        if self.mode == "auto" and self.pause_rect.collidepoint(pos):
            self.auto_play = not self.auto_play
            return
        if self.mode == "human" and self.hint_rect.collidepoint(pos):
            self.hint_enabled = not self.hint_enabled
            self._update_hint()
            return

        if self.mode == "fill" and self.need_player_input:
            x, y = pos
            if GRID_X <= x < GRID_X + 4 * TILE + 3 * GAP:
                if GRID_Y <= y < GRID_Y + 4 * TILE + 3 * GAP:
                    c = int((x - GRID_X) // (TILE + GAP))
                    r = int((y - GRID_Y) // (TILE + GAP))
                    cell_x = GRID_X + c * (TILE + GAP)
                    cell_y = GRID_Y + r * (TILE + GAP)
                    if x < cell_x + TILE and y < cell_y + TILE:
                        self._fill_cell(r, c, 2 if button == 1 else 4)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw_stat_card(
        self, rect: pygame.Rect, label: str, value: object, accent: bool = False
    ) -> None:
        _panel(self.screen, C_CARD, rect, radius=14, border=C_BORDER_LIGHT)
        if accent:
            pygame.draw.rect(self.screen, C_ACCENT, rect, width=1, border_radius=14)
        _text(
            self.screen, label, self.fonts["label"], C_MUTED,
            (rect.centerx, rect.y + 15), "center",
        )
        _text(
            self.screen, value, self.fonts["value"], C_TEXT,
            (rect.centerx, rect.y + 43), "center",
        )

    def _draw_pill(
        self,
        x: int,
        y: int,
        text: str,
        fg: tuple[int, int, int],
        bg: tuple[int, int, int] = C_CARD,
        border: tuple[int, int, int] = C_BORDER,
    ) -> pygame.Rect:
        image = self.fonts["tiny"].render(text, True, fg)
        rect = pygame.Rect(x, y, image.get_width() + 24, 26)
        pygame.draw.rect(self.screen, bg, rect, border_radius=13)
        pygame.draw.rect(self.screen, border, rect, width=1, border_radius=13)
        self.screen.blit(
            image,
            image.get_rect(center=(rect.centerx, rect.centery)),
        )
        return rect

    def _draw_button(self, rect: pygame.Rect, text: str) -> None:
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        color = C_CARD_HOVER if hovered else C_CARD_ALT
        pygame.draw.rect(self.screen, color, rect, border_radius=10)
        pygame.draw.rect(self.screen, C_BORDER_LIGHT, rect, width=1, border_radius=10)
        _text(
            self.screen, text, self.fonts["button"], C_TEXT,
            (rect.centerx, rect.centery), "center",
        )

    def _draw_header(self) -> None:
        _text(self.screen, "2048", self.fonts["title"], C_ACCENT, (54, 12))
        _text(
            self.screen, "AI STUDIO  ·  N-TUPLE TD",
            self.fonts["subtitle"], C_MUTED, (56, 84),
        )

        self._draw_stat_card(
            pygame.Rect(330, 22, 104, 70), "SCORE", self.board.score, accent=True
        )
        self._draw_stat_card(
            pygame.Rect(446, 22, 104, 70), "BEST", max(self.best_score, self.board.score)
        )

        self._draw_pill(
            54, 128, f"BEST TILE  {self.best_tile}", C_ACCENT, C_CARD, C_BORDER_LIGHT
        )
        self._draw_pill(186, 128, f"MOVES  {self.moves}", C_MUTED)
        self._draw_pill(292, 128, f"P4  {self.spawner.p4:.2f}", C_BLUE)

        mode_color = (
            C_GREEN if self.mode == "auto"
            else C_BLUE if self.mode == "human"
            else C_ACCENT
        )
        mode_text = MODE_LABELS.get(self.mode, self.mode.upper())
        self._draw_pill(434, 128, mode_text, mode_color, C_CARD, C_BORDER_LIGHT)

    def _draw_board(self) -> None:
        board_rect = pygame.Rect(BOARD_X, BOARD_Y, BOARD_SIZE, BOARD_SIZE)
        _panel(self.screen, C_CARD, board_rect, radius=18, border=C_BORDER_LIGHT)

        now = time.perf_counter()
        for r in range(4):
            for c in range(4):
                cell = pygame.Rect(
                    GRID_X + c * (TILE + GAP),
                    GRID_Y + r * (TILE + GAP),
                    TILE,
                    TILE,
                )
                pygame.draw.rect(self.screen, C_CELL, cell, border_radius=10)
                value = self.board.grid[r][c]
                if not value:
                    continue

                elapsed = now - self.pop.get((r, c), 0.0)
                if elapsed < 0.16:
                    t = max(0.0, elapsed / 0.16)
                    scale = 0.80 + 0.20 * (1 - (1 - t) ** 3)
                    scale += 0.04 * math.sin(math.pi * t)
                    size = max(12, int(TILE * scale))
                    tile_rect = pygame.Rect(0, 0, size, size)
                    tile_rect.center = cell.center
                else:
                    tile_rect = cell

                pygame.draw.rect(
                    self.screen, C_SHADOW, tile_rect.move(0, 3), border_radius=10
                )
                color = TILE_RGB.get(value, (60, 58, 50))
                pygame.draw.rect(self.screen, color, tile_rect, border_radius=10)

                text_color = C_TILE_DARK if value in (2, 4) else C_TILE_LIGHT
                digits = len(str(value))
                if digits <= 2:
                    font = self.fonts["tile_2"]
                elif digits == 3:
                    font = self.fonts["tile_3"]
                elif digits == 4:
                    font = self.fonts["tile_4"]
                else:
                    font = self.fonts["tile_5"]
                _text(
                    self.screen, value, font, text_color,
                    tile_rect.center, "center",
                )

    def _draw_status(self) -> None:
        if self.mode == "fill":
            text = "YOUR TURN  ·  CLICK A CELL"
            color = C_ACCENT
        elif self.mode == "human" and self.hint_enabled:
            arrow = OP_ARROWS.get(self.hint_dir, "—")
            text = f"HINT  {arrow}"
            color = C_GREEN
        elif self.mode == "auto" and self.show_op and self.last_op:
            arrow = OP_ARROWS.get(self.last_op, "")
            text = f"LAST MOVE  {arrow}"
            color = C_BLUE
        else:
            return
        self._draw_pill(54, 152, text, color, C_CARD, C_BORDER_LIGHT)

    def _draw_footer(self) -> None:
        if self.mode == "auto":
            controls = "SPACE pause   R new   ESC exit"
        elif self.mode == "human":
            controls = "ARROWS/WASD move   H hint   R new"
        else:
            controls = "LEFT CLICK 2   RIGHT CLICK 4   R new"
        _text(self.screen, controls, self.fonts["small"], C_MUTED, (54, 715), "midleft")

        if self.mode == "auto":
            self._draw_button(
                self.pause_rect, "RESUME" if not self.auto_play else "PAUSE"
            )
        elif self.mode == "human":
            self._draw_button(
                self.hint_rect, "HINT ON" if self.hint_enabled else "HINT OFF"
            )
        self._draw_button(self.new_rect, "NEW GAME")

    def _draw_overlay(self, title: str, subtitle: str, button: str) -> None:
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((4, 8, 18, 205))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(110, 258, 380, 232)
        _panel(self.screen, C_CARD, panel, radius=20, border=C_ACCENT)
        _text(
            self.screen, title, self.fonts["overlay"], C_TEXT,
            (WIDTH // 2, 312), "center",
        )
        _text(
            self.screen, subtitle, self.fonts["overlay_sub"], C_MUTED,
            (WIDTH // 2, 360), "center",
        )
        pygame.draw.rect(
            self.screen, C_ACCENT, self.overlay_button, border_radius=12
        )
        _text(
            self.screen, button, self.fonts["button"], hex_to_rgb("#2a1a10"),
            self.overlay_button.center, "center",
        )

    def _draw(self) -> None:
        self.screen.blit(self.background, (0, 0))
        self._draw_header()
        self._draw_status()
        self._draw_board()
        self._draw_footer()

        if self.board.is_game_over():
            self._draw_overlay(
                "GAME OVER",
                f"Score {self.board.score}   ·   Best tile {self.best_tile}",
                "NEW GAME  (R)",
            )
        elif self.mode == "auto" and not self.auto_play:
            self._draw_overlay(
                "PAUSED",
                "Press SPACE or click RESUME to continue",
                "RESUME",
            )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self._handle_key(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self._handle_click(event.pos, event.button)

            if (
                self.mode == "auto"
                and self.auto_play
                and not self.board.is_game_over()
            ):
                best_dir, _ = self._choose_move()
                if best_dir is not None:
                    self._apply_direction(best_dir)
                else:
                    self.auto_play = False
                pygame.time.wait(70)

            self._draw()
            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()


def run_game(
    mode: str,
    model_path: str,
    depth: int,
    show_op: bool,
    root_window=None,
) -> None:
    from tkinter import messagebox

    if not os.path.exists(model_path):
        messagebox.showerror("错误", f"找不到模型: {model_path}")
        return

    pygame.display.init()
    pygame.font.init()
    try:
        GameWindow(mode, model_path, depth, show_op).run()
    finally:
        pygame.quit()
