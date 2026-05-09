"""Flappy Bird environment.

Two modes:
- Headless (render=False): fast, no pygame display, used during GA training.
- Visual (render=True): pygame window, used for evaluation / demos.

The environment exposes a step(action) interface where action is 0 (do nothing)
or 1 (flap). State features used by the agent are produced by `get_state()`.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# Allow headless training without a display.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy") if os.environ.get(
    "FLAPPY_HEADLESS"
) == "1" else None


@dataclass
class GameConfig:
    width: int = 400
    height: int = 600
    gravity: float = 0.5
    flap_velocity: float = -8.0
    max_fall_speed: float = 12.0
    pipe_width: int = 60
    pipe_gap: int = 150
    pipe_speed: float = 3.0
    pipe_spacing: int = 200  # horizontal distance between successive pipes
    bird_x: int = 80
    bird_radius: int = 14
    ground_height: int = 60
    fps: int = 60


@dataclass
class Pipe:
    x: float
    gap_y: float  # vertical center of the gap
    passed: bool = False


@dataclass
class FlappyBirdGame:
    config: GameConfig = field(default_factory=GameConfig)
    render: bool = False
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._screen = None
        self._clock = None
        self._font = None
        if self.render:
            self._init_pygame()
        self.reset()

    # ------------------------------------------------------------------ pygame
    def _init_pygame(self) -> None:
        import pygame

        pygame.init()
        self._screen = pygame.display.set_mode(
            (self.config.width, self.config.height)
        )
        pygame.display.set_caption("Flappy Bird — GA Agent")
        self._clock = pygame.time.Clock()
        self._font = pygame.font.SysFont("consolas", 18)

    # -------------------------------------------------------------- env logic
    def reset(self) -> "FlappyBirdGame":
        c = self.config
        self.bird_y = c.height / 2
        self.bird_vy = 0.0
        self.score = 0
        self.frames = 0
        self.alive = True
        self.pipes: List[Pipe] = []
        # Spawn first few pipes.
        first_x = c.width + 100
        for i in range(3):
            self._spawn_pipe(first_x + i * c.pipe_spacing)
        return self

    def _spawn_pipe(self, x: float) -> None:
        c = self.config
        margin = 60
        gap_y = self._rng.uniform(margin + c.pipe_gap / 2,
                                  c.height - c.ground_height - margin - c.pipe_gap / 2)
        self.pipes.append(Pipe(x=x, gap_y=gap_y))

    def step(self, action: int) -> Tuple[List[float], float, bool]:
        """Advance one frame.

        Returns (state, reward, done). Reward is +1 per frame survived and
        +5 per pipe passed; collision is terminal.
        """
        c = self.config
        if not self.alive:
            return self.get_state(), 0.0, True

        if action == 1:
            self.bird_vy = c.flap_velocity

        self.bird_vy = min(self.bird_vy + c.gravity, c.max_fall_speed)
        self.bird_y += self.bird_vy
        self.frames += 1

        reward = 0.1  # per-frame survival reward

        for pipe in self.pipes:
            pipe.x -= c.pipe_speed
            if not pipe.passed and pipe.x + c.pipe_width < c.bird_x:
                pipe.passed = True
                self.score += 1
                reward += 5.0

        # Recycle / spawn pipes.
        self.pipes = [p for p in self.pipes if p.x + c.pipe_width > 0]
        if not self.pipes or self.pipes[-1].x < c.width - c.pipe_spacing:
            new_x = (self.pipes[-1].x + c.pipe_spacing) if self.pipes else c.width
            self._spawn_pipe(new_x)

        # Collision checks.
        if self._collides():
            self.alive = False
            reward -= 1.0
            return self.get_state(), reward, True

        return self.get_state(), reward, False

    def _collides(self) -> bool:
        c = self.config
        if self.bird_y - c.bird_radius <= 0:
            return True
        if self.bird_y + c.bird_radius >= c.height - c.ground_height:
            return True
        bx = c.bird_x
        for pipe in self.pipes:
            if pipe.x - c.bird_radius <= bx <= pipe.x + c.pipe_width + c.bird_radius:
                top = pipe.gap_y - c.pipe_gap / 2
                bot = pipe.gap_y + c.pipe_gap / 2
                if self.bird_y - c.bird_radius < top or self.bird_y + c.bird_radius > bot:
                    return True
        return False

    # ----------------------------------------------------------------- state
    def _next_pipe(self) -> Pipe:
        c = self.config
        for pipe in self.pipes:
            if pipe.x + c.pipe_width >= c.bird_x:
                return pipe
        return self.pipes[-1]

    def get_state(self) -> List[float]:
        """Five normalized features used as the NN input.

        - bird_y_norm:        bird vertical position / height
        - bird_vy_norm:       bird velocity / max_fall_speed
        - dx_norm:            horizontal distance to next pipe / width
        - dy_top_norm:        bird_y - top of next gap (signed) / height
        - dy_bot_norm:        bottom of next gap - bird_y (signed) / height
        """
        c = self.config
        pipe = self._next_pipe()
        top = pipe.gap_y - c.pipe_gap / 2
        bot = pipe.gap_y + c.pipe_gap / 2
        dx = (pipe.x + c.pipe_width) - c.bird_x
        return [
            self.bird_y / c.height,
            self.bird_vy / c.max_fall_speed,
            dx / c.width,
            (self.bird_y - top) / c.height,
            (bot - self.bird_y) / c.height,
        ]

    # --------------------------------------------------------------- drawing
    def draw(self) -> None:
        if self._screen is None:
            return
        import pygame

        c = self.config
        sky = (112, 197, 206)
        ground = (222, 216, 149)
        pipe_color = (115, 191, 46)
        bird_color = (241, 213, 71)
        outline = (40, 40, 40)

        self._screen.fill(sky)
        for pipe in self.pipes:
            top_h = int(pipe.gap_y - c.pipe_gap / 2)
            bot_y = int(pipe.gap_y + c.pipe_gap / 2)
            bot_h = c.height - c.ground_height - bot_y
            pygame.draw.rect(self._screen, pipe_color,
                             (int(pipe.x), 0, c.pipe_width, top_h))
            pygame.draw.rect(self._screen, pipe_color,
                             (int(pipe.x), bot_y, c.pipe_width, bot_h))
            pygame.draw.rect(self._screen, outline,
                             (int(pipe.x), 0, c.pipe_width, top_h), 2)
            pygame.draw.rect(self._screen, outline,
                             (int(pipe.x), bot_y, c.pipe_width, bot_h), 2)

        pygame.draw.rect(self._screen, ground,
                         (0, c.height - c.ground_height, c.width, c.ground_height))
        pygame.draw.circle(self._screen, bird_color,
                           (c.bird_x, int(self.bird_y)), c.bird_radius)
        pygame.draw.circle(self._screen, outline,
                           (c.bird_x, int(self.bird_y)), c.bird_radius, 2)

        if self._font:
            text = self._font.render(f"Score: {self.score}", True, (20, 20, 20))
            self._screen.blit(text, (10, 10))

        pygame.display.flip()
        if self._clock:
            self._clock.tick(c.fps)

    def close(self) -> None:
        if self._screen is not None:
            import pygame

            pygame.quit()
            self._screen = None
