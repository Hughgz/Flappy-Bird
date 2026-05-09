"""Tiny feed-forward neural network used as the policy.

Architecture (default):  5 -> 8 -> 1
- Hidden activation: tanh
- Output activation: sigmoid; action = 1 (flap) if output > 0.5

The network is parameterised by a single flat numpy vector so GA/PSO can
manipulate it as one chromosome / particle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


@dataclass
class NeuralNetwork:
    layer_sizes: Sequence[int] = (5, 8, 1)

    def __post_init__(self) -> None:
        sizes = list(self.layer_sizes)
        self.shapes: List[tuple] = []
        for i in range(len(sizes) - 1):
            self.shapes.append((sizes[i], sizes[i + 1]))  # weight
            self.shapes.append((sizes[i + 1],))           # bias
        self.num_params = int(sum(int(np.prod(s)) for s in self.shapes))
        self._weights: List[np.ndarray] = []
        self._biases: List[np.ndarray] = []

    # -------------------------------------------------- parameter <-> vector
    def set_params(self, vector: np.ndarray) -> None:
        if vector.shape != (self.num_params,):
            raise ValueError(
                f"expected vector of length {self.num_params}, got {vector.shape}"
            )
        self._weights = []
        self._biases = []
        offset = 0
        for i in range(0, len(self.shapes), 2):
            w_shape = self.shapes[i]
            b_shape = self.shapes[i + 1]
            w_size = int(np.prod(w_shape))
            b_size = int(np.prod(b_shape))
            self._weights.append(
                vector[offset:offset + w_size].reshape(w_shape)
            )
            offset += w_size
            self._biases.append(vector[offset:offset + b_size])
            offset += b_size

    def get_params(self) -> np.ndarray:
        parts = []
        for w, b in zip(self._weights, self._biases):
            parts.append(w.ravel())
            parts.append(b.ravel())
        return np.concatenate(parts)

    # ---------------------------------------------------------------- forward
    def forward(self, x: Sequence[float]) -> float:
        a = np.asarray(x, dtype=np.float64)
        last = len(self._weights) - 1
        for i, (w, b) in enumerate(zip(self._weights, self._biases)):
            a = a @ w + b
            if i < last:
                a = np.tanh(a)
            else:
                a = _sigmoid(a)
        return float(a[0])

    def act(self, state: Sequence[float]) -> int:
        return 1 if self.forward(state) > 0.5 else 0

    # ----------------------------------------------------------------- I/O
    def save(self, path: str) -> None:
        np.save(path, self.get_params())

    def load(self, path: str) -> None:
        self.set_params(np.load(path))
