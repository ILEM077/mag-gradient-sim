"""磁场粒子仿真：支持梯度力 / 洛伦兹力两种模型切换."""

from __future__ import annotations

import sys

try:
    import matplotlib
except ModuleNotFoundError:
    print(
        "缺少依赖：请用项目虚拟环境运行，不要直接用系统 python3。\n"
        "  source .venv/bin/activate && python main.py\n"
        "  或: .venv/bin/python main.py",
        file=sys.stderr,
    )
    raise SystemExit(1) from None

matplotlib.use("MacOSX")

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle

from src.config import DEFAULT_MODEL
from src.physics import GaussianMagneticField, UniformMagneticField
from src.simulator import (
    MODEL_CHOICES,
    GradientSimulator,
    LorentzSimulator,
    ModelName,
    create_simulator,
)

TRAIL_LEN = 200
N_FRAMES = 450

_NON_GUI_BACKENDS = frozenset({"agg", "pdf", "ps", "svg", "template", "webagg"})


def _has_gui_backend() -> bool:
    return matplotlib.get_backend().lower() not in _NON_GUI_BACKENDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D magnetic particle simulator")
    parser.add_argument(
        "--model",
        "-m",
        choices=MODEL_CHOICES,
        default=os.environ.get("MAG_SIM_MODEL", DEFAULT_MODEL),
        help=f"physics model (default: {DEFAULT_MODEL}, or env MAG_SIM_MODEL)",
    )
    return parser.parse_args()


def _plot_limits(model: ModelName) -> tuple[tuple[float, float], tuple[float, float]]:
    if model == "gradient":
        return (-6.0, 6.0), (-6.0, 6.0)
    return (-5.0, 5.0), (-5.0, 5.0)


def setup_background(ax: plt.Axes, sim: GradientSimulator | LorentzSimulator, model: ModelName) -> None:
    xlim, ylim = _plot_limits(model)
    field = sim.field
    X, Y, B = field.field_on_grid(xlim, ylim, resolution=100 if model == "gradient" else 60)

    if model == "gradient":
        contour = ax.contourf(X, Y, B, levels=20, cmap="viridis", alpha=0.85)
        ax.contour(X, Y, B, levels=12, colors="white", linewidths=0.4, alpha=0.5)
        ax.figure.colorbar(contour, ax=ax, label="|B| (a.u.)")
        ax.set_title("Gradient model: F = -grad U,  U = -mu B  (Gaussian |B|)")
        return

    assert isinstance(field, UniformMagneticField)
    assert isinstance(sim, LorentzSimulator)
    omega_c = field.cyclotron_frequency(1.0, 1.0)
    ax.contourf(X, Y, B, levels=1, cmap="Blues", alpha=0.35)
    ax.set_title(f"Lorentz model: F = q v x B   (omega_c = {omega_c:.2f} rad/s)")
    ax.text(
        0.02,
        0.98,
        r"$B$ along $+z$ (out of screen)" + "\n" + r"$\mathbf{F} = q\mathbf{v}\times\mathbf{B}$",
        transform=ax.transAxes,
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(sim.particles)))
    for i, p in enumerate(sim.particles):
        r_c = field.cyclotron_radius(p.vx, p.vy, p.charge, p.mass)
        cx, cy = field.orbit_center(p.x, p.y, p.vx, p.vy, p.charge, p.mass)
        ax.add_patch(
            Circle(
                (cx, cy),
                r_c,
                fill=False,
                linestyle="--",
                linewidth=1.2,
                edgecolor=colors[i],
                alpha=0.55,
                zorder=3,
            )
        )


def _show(fig: plt.Figure, anim: animation.FuncAnimation) -> None:
    """仅在 GUI 后端下阻塞 show；否则保存静态图，避免无窗口时卡死。"""
    _ = anim

    if not _has_gui_backend():
        out = "sim_snapshot.png"
        fig.savefig(out, dpi=150)
        print(
            f"当前后端 {matplotlib.get_backend()} 无交互窗口，已保存 {out}。"
            "请使用: source .venv/bin/activate && python main.py",
            flush=True,
        )
        return

    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.show(block=True)


def main() -> None:
    args = parse_args()
    model: ModelName = args.model
    sim = create_simulator(model)

    if _has_gui_backend():
        plt.ion()

    xlim, ylim = _plot_limits(model)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    print("网格等高线背景正在渲染...", flush=True)
    setup_background(ax, sim, model)
    print("背景渲染完成，启动动画...", flush=True)

    n_particles = len(sim.particles)
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, max(n_particles, 1)))
    pos0 = sim.positions()

    scatter = ax.scatter(
        pos0[:, 0],
        pos0[:, 1],
        s=60 if model == "gradient" else 70,
        c=colors,
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
    )
    trails: list[list[tuple[float, float]]] = [[] for _ in range(n_particles)]
    trail_lines = [
        ax.plot([], [], color=colors[i], alpha=0.75, linewidth=1.3, zorder=4)[0]
        for i in range(n_particles)
    ]

    def init():
        scatter.set_offsets(pos0)
        for trail in trails:
            trail.clear()
        for line in trail_lines:
            line.set_data([], [])
        return [scatter, *trail_lines]

    def update(_frame: int):
        sim.step()
        pos = sim.positions()
        for i, (px, py) in enumerate(pos):
            trails[i].append((px, py))
            if len(trails[i]) > TRAIL_LEN:
                trails[i].pop(0)
            xs, ys = zip(*trails[i]) if trails[i] else ([], [])
            trail_lines[i].set_data(xs, ys)
        scatter.set_offsets(pos)
        return [scatter, *trail_lines]

    fig.tight_layout()

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=N_FRAMES,
        interval=28,
        blit=False,
        repeat=True,
        cache_frame_data=False,
    )

    if _has_gui_backend():
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.05)

    _show(fig, anim)


if __name__ == "__main__":
    main()
