"""Record an MP4 video of a single open-loop CMA-ES robot using the GLFW viewer."""

import argparse
import ast
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", str(REPO_ROOT / "data"))

for p in (
    REPO_ROOT / "build/examples/python_bindings",
    REPO_ROOT / "scripts/benchmark",
    REPO_ROOT,
    REPO_ROOT / "examples",
    REPO_ROOT / "examples/design_search",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import imageio
import numpy as np
import pyrobotdesign as rd
from OpenGL.GL import (
    GL_PACK_ALIGNMENT,
    GL_RGB,
    GL_UNSIGNED_BYTE,
    GL_VIEWPORT,
    glGetIntegerv,
    glPixelStorei,
    glReadPixels,
)

import design_search as ds
import tasks
from eval_gait_openloop import simulate_openloop

DEFAULT_GRAMMAR = REPO_ROOT / "data/designs/grammar_apr30.dot"
DEFAULT_OUT_FILE = REPO_ROOT / "videos/champion_flat.mp4"
DEFAULT_RULES = [0, 6, 2, 7, 4, 16, 4, 9, 4, 4, 5, 16, 16, 16, 14, 9, 9, 9, 9]
DEFAULT_OPT_SEED = 3791154435

TASK_MAP = {
    "LowTunnel": tasks.LowTunnelTerrainTask,
    "Wall": tasks.WallTerrainTask,
    "Step": tasks.NewSteppedTerrainTask2,
    "Gap": tasks.GapTerrainTask,
    "NarrowTrench": tasks.NarrowTrenchTerrainTask,
    "Flat": tasks.FlatTerrainTask,
}


def capture_gl_frame() -> np.ndarray:
    """Read the current OpenGL viewport into an even-dimension RGB frame."""
    glPixelStorei(GL_PACK_ALIGNMENT, 1)
    _, _, width, height = glGetIntegerv(GL_VIEWPORT)
    w_even, h_even = width - (width % 2), height - (height % 2)
    buf = glReadPixels(0, 0, w_even, h_even, GL_RGB, GL_UNSIGNED_BYTE)
    frame = np.frombuffer(buf, dtype=np.uint8).reshape(h_even, w_even, 3)
    return np.flipud(frame)


def build_robot(grammar_path: Path, rule_sequence: list[int]):
    graphs = rd.load_graphs(str(grammar_path))
    rules = [rd.create_rule_from_graph(g) for g in graphs]
    graph = ds.make_initial_graph()
    for r in rule_sequence:
        matches = rd.find_matches(rules[r].lhs, graph)
        if matches:
            graph = rd.apply_rule(rules[r], graph, matches[0])
    return ds.build_normalized_robot(graph)


def main():
    parser = argparse.ArgumentParser(
        description="Optimize an open-loop CMA-ES gait for one robot and save an MP4 recording."
    )
    parser.add_argument("--task", choices=sorted(TASK_MAP.keys()), default="Flat", help="Evaluation terrain.")
    parser.add_argument(
        "--rules",
        default=str(DEFAULT_RULES),
        help="Python list literal of grammar rule indices.",
    )
    parser.add_argument("--grammar", type=Path, default=DEFAULT_GRAMMAR, help="Path to grammar .dot file.")
    parser.add_argument("--opt-seed", type=int, default=DEFAULT_OPT_SEED, help="CMA-ES random seed.")
    parser.add_argument("--threads", type=int, default=4, help="Number of simulation threads.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_FILE, help="Output MP4 file path.")
    args = parser.parse_args()

    if not hasattr(rd.MPPIOptimizer, "last_sim_returns"):
        raise RuntimeError(
            "Patched pyrobotdesign build required (missing MPPIOptimizer.last_sim_returns)."
        )

    rule_sequence = ast.literal_eval(args.rules)
    task = TASK_MAP[args.task]()
    robot = build_robot(args.grammar, rule_sequence)

    seq, reward = simulate_openloop(robot, task, opt_seed=args.opt_seed, thread_count=args.threads)
    if seq is None or reward is None:
        raise RuntimeError("Robot failed evaluation (self-collision or invalid simulation).")
    print(f"Task={args.task} | Reward={float(reward):.4f} | Recording video...")

    robot_init_pos, _ = ds.presimulate(robot)
    sim = rd.BulletSimulation(task.time_step)
    task.add_terrain(sim)
    sim.add_robot(robot, robot_init_pos, rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
    robot_idx = sim.find_robot_index(robot)

    viewer = rd.GLFWViewer()
    episode_len = int(task.episode_len)
    interval = int(task.interval)
    dt = task.time_step * interval
    frames = []

    for j in range(episode_len):
        for k in range(interval):
            sim.set_joint_targets(robot_idx, seq[:, j].reshape(-1, 1))
            task.add_noise(sim, j * interval + k)
            sim.step()
        viewer.update(dt)
        viewer.render(sim)
        frames.append(capture_gl_frame())

    fps = int(round(1.0 / dt))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(args.out), frames, fps=fps)
    print(f"Saved {args.out} ({len(frames)} frames @ {fps} fps).")


if __name__ == "__main__":
    main()
