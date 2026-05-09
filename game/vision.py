"""Computer-vision input pipeline.

The agent in `train.py --use-vision` does NOT read the game's internal state.
Instead, the game is rendered to an RGB image and a CV extractor recovers
the features the NN consumes. This is a deliberately simple pipeline: HSV-
free color thresholding + connected-column scanning, no external CV libs
required (numpy only).

Pipeline:
    game state  →  render_frame(game)  →  RGB ndarray (H, W, 3) uint8
                                       →  VisionExtractor(image)  →  5 floats
                                       →  Neural Network          →  flap?
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .flappy import FlappyBirdGame, GameConfig

# Reference colors used by the renderer (must stay in sync with flappy.draw()).
SKY_RGB = (112, 197, 206)
GROUND_RGB = (222, 216, 149)
PIPE_RGB = (115, 191, 46)
BIRD_RGB = (241, 213, 71)


def render_frame(game: FlappyBirdGame) -> np.ndarray:
    """Render the current game state to an (H, W, 3) uint8 RGB image.

    Done with numpy directly (no pygame/display) so it works headless and
    is fast enough for GA evaluation.
    """
    c = game.config
    H, W = c.height, c.width
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = SKY_RGB

    for pipe in game.pipes:
        x = int(pipe.x)
        x0 = max(0, x)
        x1 = min(W, x + c.pipe_width)
        if x0 >= x1:
            continue
        top_h = int(pipe.gap_y - c.pipe_gap / 2)
        bot_y = int(pipe.gap_y + c.pipe_gap / 2)
        if top_h > 0:
            img[:top_h, x0:x1] = PIPE_RGB
        ground_top = H - c.ground_height
        if bot_y < ground_top:
            img[bot_y:ground_top, x0:x1] = PIPE_RGB

    img[H - c.ground_height:, :] = GROUND_RGB

    # Bird as filled circle.
    bx, by = c.bird_x, int(game.bird_y)
    r = c.bird_radius
    y0 = max(0, by - r)
    y1 = min(H, by + r + 1)
    x0 = max(0, bx - r)
    x1 = min(W, bx + r + 1)
    if y0 < y1 and x0 < x1:
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (yy - by) ** 2 + (xx - bx) ** 2 <= r * r
        img[y0:y1, x0:x1][mask] = BIRD_RGB

    return img


@dataclass
class VisionExtractor:
    """Extracts the 5-feature observation from an RGB frame.

    Bird velocity is not visible from a single frame, so it is estimated as
    the difference of bird_y between the current and the previous frame.
    Reset between episodes with `reset()`.
    """
    config: GameConfig = field(default_factory=GameConfig)
    _prev_bird_y: Optional[float] = None

    def reset(self) -> None:
        self._prev_bird_y = None

    # ---- color masks (numpy-only, no opencv dependency) ------------------
    @staticmethod
    def _bird_mask(image: np.ndarray) -> np.ndarray:
        # Yellow: high R, high G, low B
        return (image[:, :, 0] > 200) & (image[:, :, 1] > 180) & (image[:, :, 2] < 120)

    @staticmethod
    def _pipe_mask(image: np.ndarray) -> np.ndarray:
        # Green: low R, high G, low B
        return (image[:, :, 0] < 150) & (image[:, :, 1] > 150) & (image[:, :, 2] < 100)

    # ---------------------------------------------------------------- main
    def __call__(self, image: np.ndarray) -> List[float]:
        c = self.config
        H, W = image.shape[:2]

        # 1) Bird centroid (y).
        b_mask = self._bird_mask(image)
        b_rows = np.where(b_mask.any(axis=1))[0]
        if b_rows.size > 0:
            bird_y = float(b_rows.mean())
        else:
            bird_y = H / 2.0

        # 2) Bird velocity from finite difference.
        if self._prev_bird_y is None:
            bird_vy = 0.0
        else:
            bird_vy = bird_y - self._prev_bird_y
        self._prev_bird_y = bird_y

        # 3) Find next pipe to the right of (or overlapping) the bird column.
        p_mask = self._pipe_mask(image)
        col_has_pipe = p_mask.any(axis=0)
        bx = c.bird_x

        # Walk columns from bx to the right, find first contiguous green run.
        x = bx - c.bird_radius
        x = max(0, x)
        next_left = next_right = None
        while x < W:
            if col_has_pipe[x]:
                next_left = x
                while x < W and col_has_pipe[x]:
                    x += 1
                next_right = x  # exclusive
                # If the pipe is entirely to the left of the bird, skip it.
                if next_right < bx:
                    next_left = next_right = None
                    continue
                break
            x += 1

        if next_left is None:
            # No pipe visible — assume gap is the whole screen height.
            gap_top = 0.0
            gap_bot = H - c.ground_height
            dx = W
        else:
            # 4) Locate the gap in this pipe column.
            col_mid = (next_left + next_right) // 2
            col = p_mask[:, col_mid]
            ground_top = H - c.ground_height
            non_pipe = ~col
            non_pipe[ground_top:] = False  # ignore ground

            rows = np.where(non_pipe)[0]
            if rows.size == 0:
                gap_top = ground_top / 2 - c.pipe_gap / 2
                gap_bot = ground_top / 2 + c.pipe_gap / 2
            else:
                # Largest contiguous run of non-pipe rows = the gap.
                splits = np.where(np.diff(rows) > 1)[0]
                runs = []
                start = 0
                for s in splits:
                    runs.append((rows[start], rows[s]))
                    start = s + 1
                runs.append((rows[start], rows[-1]))
                gap_top, gap_bot = max(runs, key=lambda r: r[1] - r[0])
                gap_top = float(gap_top)
                gap_bot = float(gap_bot)
            dx = next_right - bx  # right edge minus bird column

        # 5) Same 5 features as the game-state path so weights are comparable.
        return [
            bird_y / H,
            bird_vy / c.max_fall_speed,
            dx / W,
            (bird_y - gap_top) / H,
            (gap_bot - bird_y) / H,
        ]
