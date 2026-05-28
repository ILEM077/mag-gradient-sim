"""磁场模型：高斯梯度场与均匀场洛伦兹力."""

import numpy as np


class GaussianMagneticField:
    """标量磁场 B(x,y) 为高斯分布，保守力 F = -∇U，U = -μ·B。"""

    def __init__(
        self,
        B0: float = 2.0,
        sigma: float = 1.5,
        center: tuple[float, float] = (0.0, 0.0),
        mu: float = 1.0,
    ):
        self.B0 = B0
        self.sigma = sigma
        self.center = np.asarray(center, dtype=float)
        self.mu = mu

    def magnitude(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - self.center[0]
        dy = y - self.center[1]
        r2 = dx * dx + dy * dy
        return self.B0 * np.exp(-r2 / (2.0 * self.sigma**2))

    def potential_energy(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return -self.mu * self.magnitude(x, y)

    def gradient_potential(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx = x - self.center[0]
        dy = y - self.center[1]
        B = self.magnitude(x, y)
        inv_sigma2 = 1.0 / (self.sigma**2)
        dB_dx = B * (-dx * inv_sigma2)
        dB_dy = B * (-dy * inv_sigma2)
        return -self.mu * dB_dx, -self.mu * dB_dy

    def force_from_gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dU_dx, dU_dy = self.gradient_potential(x, y)
        return -dU_dx, -dU_dy

    def field_on_grid(
        self,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        resolution: int = 80,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = np.linspace(xlim[0], xlim[1], resolution)
        ys = np.linspace(ylim[0], ylim[1], resolution)
        X, Y = np.meshgrid(xs, ys)
        return X, Y, self.magnitude(X, Y)


class UniformMagneticField:
    """恒定 B = B0 z_hat；带电粒子 F = q (v × B)。"""

    def __init__(self, B0: float = 1.0):
        self.B0 = float(B0)

    def lorentz_force_xy(
        self,
        vx: float | np.ndarray,
        vy: float | np.ndarray,
        q: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        fx = q * vy * self.B0
        fy = -q * vx * self.B0
        return np.asarray(fx, dtype=float), np.asarray(fy, dtype=float)

    def cyclotron_frequency(self, q: float, mass: float) -> float:
        return abs(q) * abs(self.B0) / mass

    def cyclotron_radius(self, vx: float, vy: float, q: float, mass: float) -> float:
        omega = self.cyclotron_frequency(q, mass)
        if omega == 0:
            return float("inf")
        return np.hypot(vx, vy) / omega

    def orbit_center(self, x: float, y: float, vx: float, vy: float, q: float, mass: float) -> tuple[float, float]:
        omega = self.cyclotron_frequency(q, mass)
        if omega == 0:
            return x, y
        sign = np.sign(q * self.B0) if q * self.B0 != 0 else 1.0
        return float(x - sign * vy / omega), float(y + sign * vx / omega)

    def field_on_grid(
        self,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        resolution: int = 80,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = np.linspace(xlim[0], xlim[1], resolution)
        ys = np.linspace(ylim[0], ylim[1], resolution)
        X, Y = np.meshgrid(xs, ys)
        return X, Y, np.full_like(X, abs(self.B0))
