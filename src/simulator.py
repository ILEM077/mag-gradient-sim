"""两种物理模型对应的仿真器."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union

import numpy as np

from src.physics import GaussianMagneticField, UniformMagneticField

ModelName = Literal["gradient", "lorentz"]


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    mass: float = 1.0
    charge: float = 1.0


class GradientSimulator:
    """F = -∇U，半隐式欧拉。"""

    def __init__(self, field: GaussianMagneticField, dt: float = 0.02):
        self.field = field
        self.dt = dt
        self.particles: list[Particle] = []

    def add_particle(self, particle: Particle) -> None:
        self.particles.append(particle)

    def step(self) -> None:
        for p in self.particles:
            fx, fy = self.field.force_from_gradient(np.array(p.x), np.array(p.y))
            ax, ay = float(fx / p.mass), float(fy / p.mass)
            p.vx += ax * self.dt
            p.vy += ay * self.dt
            p.x += p.vx * self.dt
            p.y += p.vy * self.dt

    def positions(self) -> np.ndarray:
        if not self.particles:
            return np.empty((0, 2))
        return np.array([[p.x, p.y] for p in self.particles])


class LorentzSimulator:
    """F = q v × B；均匀 B_z 下速度精确旋转 + 半隐式位置更新。"""

    def __init__(self, field: UniformMagneticField, dt: float = 0.03):
        self.field = field
        self.dt = dt
        self.particles: list[Particle] = []

    def add_particle(self, particle: Particle) -> None:
        self.particles.append(particle)

    def _rotate_velocity(self, particle: Particle) -> None:
        omega = particle.charge * self.field.B0 / particle.mass
        angle = omega * self.dt
        c, s = np.cos(angle), np.sin(angle)
        vx, vy = particle.vx, particle.vy
        particle.vx = vx * c - vy * s
        particle.vy = vx * s + vy * c

    def step(self) -> None:
        for p in self.particles:
            self._rotate_velocity(p)
            p.x += p.vx * self.dt
            p.y += p.vy * self.dt

    def positions(self) -> np.ndarray:
        if not self.particles:
            return np.empty((0, 2))
        return np.array([[p.x, p.y] for p in self.particles])


Simulator = Union[GradientSimulator, LorentzSimulator]

MODEL_CHOICES: tuple[ModelName, ...] = ("gradient", "lorentz")


def create_simulator(model: ModelName) -> Simulator:
    if model == "gradient":
        return _build_gradient_simulator()
    if model == "lorentz":
        return _build_lorentz_simulator()
    raise ValueError(f"unknown model {model!r}; choose from {MODEL_CHOICES}")


def _build_gradient_simulator() -> GradientSimulator:
    field = GaussianMagneticField(B0=2.5, sigma=1.8, center=(0.0, 0.0), mu=1.2)
    sim = GradientSimulator(field, dt=0.02)
    seeds = [
        (-4.0, 2.0, 0.8, 0.3),
        (-3.5, -2.5, 0.5, -0.6),
        (3.0, 3.5, -0.7, -0.4),
        (4.5, -1.0, -0.9, 0.5),
        (0.5, 4.0, 0.2, -0.8),
    ]
    for x, y, vx, vy in seeds:
        sim.add_particle(Particle(x=x, y=y, vx=vx, vy=vy, mass=1.0))
    return sim


def _build_lorentz_simulator() -> LorentzSimulator:
    field = UniformMagneticField(B0=1.0)
    sim = LorentzSimulator(field, dt=0.03)
    seeds = [
        (2.0, 0.0, 0.0, 1.5),
        (0.0, 3.0, -2.0, 0.0),
        (-2.5, -1.0, 0.8, -0.6),
    ]
    for x, y, vx, vy in seeds:
        sim.add_particle(Particle(x=x, y=y, vx=vx, vy=vy, mass=1.0, charge=1.0))
    return sim
