"""Exploratory dual-environment MCTS search with discrete two-state joints (open-loop CMA-ES)."""

import argparse
import ast
import csv
import datetime
import math
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", str(REPO_ROOT / "data"))

# Import pyrobotdesign first from the active environment (requires last_sim_returns).
import pyrobotdesign as rd

assert hasattr(rd.MPPIOptimizer, "last_sim_returns"), (
    "Loaded pyrobotdesign build lacks MPPIOptimizer.last_sim_returns."
)

for p in (
    REPO_ROOT / "scripts/benchmark",
    REPO_ROOT,
    REPO_ROOT / "examples/design_search",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import design_search as ds
import env as rd_env
import mcts
import tasks
from eval_gait_openloop import simulate_openloop

# Two-state joint edge label format: dual_{yaw|pitch}_{angA}_to_{angB}
# Example: dual_yaw_0_to_90, dual_yaw_neg90_to_0, dual_pitch_0_to_60
DUAL_LABEL_RE = re.compile(
    r"^dual_(yaw|pitch)_(neg)?(\d+(?:\.\d+)?)_to_(neg)?(\d+(?:\.\d+)?)$"
)
MOTION_AXIS = {
    "yaw": (0.0, 1.0, 0.0),    # Horizontal sweep (lateral width Z)
    "pitch": (0.0, 0.0, 1.0),  # Vertical tilt (height Y)
}


def decode_dual_label(label: str):
    """Parse a two-state edge label into (axis_tuple, angle_a_deg, angle_b_deg), or None."""
    if not label:
        return None
    m = DUAL_LABEL_RE.match(label.strip().lower())
    if not m:
        return None
    motion, neg_a, val_a, neg_b, val_b = m.groups()
    ang_a = -float(val_a) if neg_a else float(val_a)
    ang_b = -float(val_b) if neg_b else float(val_b)
    return MOTION_AXIS[motion], ang_a, ang_b


def make_axis_angle_quat(axis, angle_deg: float):
    ax, ay, az = axis
    half_rad = math.radians(angle_deg) * 0.5
    s = math.sin(half_rad)
    return rd.Quaterniond(math.cos(half_rad), ax * s, ay * s, az * s)


def get_dual_edge_labels(graph):
    labels = []
    for edge in graph.edges:
        lbl = getattr(edge.attrs, "label", "") or ""
        if decode_dual_label(lbl) is not None:
            labels.append(lbl)
    return labels


def apply_dual_state(graph, state_idx: int):
    """Set two-state edges in-place to state 0 (Env A) or state 1 (Env B)."""
    for edge in graph.edges:
        lbl = getattr(edge.attrs, "label", "") or ""
        decoded = decode_dual_label(lbl)
        if decoded is None:
            continue
        axis, ang_a, ang_b = decoded
        ang = ang_a if state_idx == 0 else ang_b
        edge.attrs.joint_rot = make_axis_angle_quat(axis, ang)
        edge.attrs.joint_lower_limit = 0.0
        edge.attrs.joint_upper_limit = 0.0


def build_dual_robots(rules, rule_indices):
    """Build (robot_a, robot_b, dual_labels) from a rule sequence."""
    graph_a = ds.make_graph(rules, rule_indices)
    dual_labels = get_dual_edge_labels(graph_a)

    if not dual_labels:
        robot_rigid = ds.build_normalized_robot(graph_a)
        return robot_rigid, robot_rigid, []

    apply_dual_state(graph_a, state_idx=0)
    robot_a = ds.build_normalized_robot(graph_a)

    graph_b = ds.make_graph(rules, rule_indices)
    apply_dual_state(graph_b, state_idx=1)
    robot_b = ds.build_normalized_robot(graph_b)

    return robot_a, robot_b, dual_labels


def measure_collision_and_bbox(robot):
    """Check initial self-collision and return 3D AABB dimensions (length X, height Y, width Z)."""
    sim = rd.BulletSimulation()
    sim.add_robot(robot, np.zeros(3), rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
    sim.step()
    ridx = sim.find_robot_index(robot)
    lo, hi = np.zeros(3), np.zeros(3)
    sim.get_robot_world_aabb(ridx, lo, hi)
    has_coll = bool(sim.robot_has_collision(ridx))
    return has_coll, float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])


def aggregate_scores(rew_a: float, rew_b: float, mode: str, weight_a: float) -> float:
    if mode == "mean":
        return weight_a * rew_a + (1.0 - weight_a) * rew_b
    if mode == "min":
        return min(rew_a, rew_b)
    raise ValueError(f"Unknown aggregation mode: {mode}")


class DualEnvOpenLoopMCTS(rd_env.Env):
    """Dual-terrain MCTS environment with discrete two-state joints and open-loop evaluation."""

    def __init__(self, task_a, task_b, rules, seed, thread_count, max_depth,
                 agg_mode="mean", weight_a=0.5):
        self.task_a = task_a
        self.task_b = task_b
        self.rules = rules
        self.rule_to_idx = {r: idx for idx, r in enumerate(rules)}
        self.rng = random.Random(seed)
        self.thread_count = thread_count
        self.max_depth = max_depth
        self.agg_mode = agg_mode
        self.weight_a = float(weight_a)
        self.initial_graph = ds.make_initial_graph()

        self.result_cache = {}
        self.result_cache_hit_count = 0
        self.latest_record = {}

    @property
    def initial_state(self):
        return (self.initial_graph, [])

    def get_available_actions(self, state):
        graph, rule_seq = state
        if len(rule_seq) >= self.max_depth:
            return
        for rule in self.rules:
            if list(ds.get_applicable_matches(rule, graph)):
                yield rule

    def get_next_state(self, state, rule):
        graph, rule_seq = state
        matches = list(ds.get_applicable_matches(rule, graph))
        return (rd.apply_rule(rule, graph, matches[0]), rule_seq + [rule])

    def get_key(self, state):
        graph = state[0]
        sig = tuple((getattr(e.attrs, "label", "") or "", int(e.attrs.joint_type)) for e in graph.edges)
        return (hash(graph), sig)

    def get_result(self, state):
        graph, rule_seq = state
        if ds.has_nonterminals(graph):
            return None

        rule_indices = tuple(self.rule_to_idx[r] for r in rule_seq)
        opt_seed_a = self.rng.getrandbits(32)
        opt_seed_b = self.rng.getrandbits(32)

        cache_key = (rule_indices, opt_seed_a, opt_seed_b)
        if cache_key in self.result_cache:
            cached = self.result_cache[cache_key]
            self.result_cache_hit_count += 1
            self.latest_record = cached
            return cached["result"]

        robot_a, robot_b, dual_labels = build_dual_robots(self.rules, list(rule_indices))

        coll_a, len_a, height_a, width_a = measure_collision_and_bbox(robot_a)
        if coll_a:
            return None

        if dual_labels:
            coll_b, len_b, height_b, width_b = measure_collision_and_bbox(robot_b)
            if coll_b:
                return None
        else:
            len_b, height_b, width_b = len_a, height_a, width_a

        _, rew_a = simulate_openloop(robot_a, self.task_a, opt_seed_a, self.thread_count)
        if rew_a is None or rew_a > self.task_a.result_bound:
            return None

        _, rew_b = simulate_openloop(robot_b, self.task_b, opt_seed_b, self.thread_count)
        if rew_b is None or rew_b > self.task_b.result_bound:
            return None

        rew_a, rew_b = float(rew_a), float(rew_b)
        score = aggregate_scores(rew_a, rew_b, self.agg_mode, self.weight_a)
        dof_count = sum(1 for link in robot_a.links if link.joint_type == rd.JointType.HINGE)

        self.latest_record = {
            "opt_seed_a": opt_seed_a,
            "opt_seed_b": opt_seed_b,
            "reward_a": rew_a,
            "reward_b": rew_b,
            "min_reward": min(rew_a, rew_b),
            "result": score,
            "n_dual_joints": len(dual_labels),
            "dual_labels": ";".join(dual_labels),
            "dof_count": dof_count,
            "width_a_z": round(width_a, 4),
            "width_b_z": round(width_b, 4),
            "height_a_y": round(height_a, 4),
            "height_b_y": round(height_b, 4),
        }
        return score


def set_pdb_trace(sig, frame):
    import pdb
    pdb.Pdb().set_trace(frame)


def main():
    signal.signal(signal.SIGUSR1, set_pdb_trace)

    parser = argparse.ArgumentParser(
        description="Dual-environment MCTS search with discrete two-state joints and open-loop CMA-ES."
    )
    parser.add_argument("--task-a", type=str, required=True, help="Environment A task class")
    parser.add_argument("--task-b", type=str, required=True, help="Environment B task class")
    parser.add_argument("--grammar", type=str, required=True, help="Grammar .dot file path")
    parser.add_argument("-s", "--seed", type=int, default=1, help="MCTS RNG seed (default: 1)")
    parser.add_argument("-j", "--jobs", type=int, required=True, help="CPU thread count")
    parser.add_argument("-i", "--iterations", type=int, default=3000, help="MCTS iterations (default: 3000)")
    parser.add_argument("-d", "--depth", type=int, default=20, help="Max derivation depth (default: 20)")
    parser.add_argument("--agg", choices=["mean", "min"], default="mean", help="Score aggregation (default: mean)")
    parser.add_argument("--weight-a", type=float, default=0.5, help="Weight on task A for mean aggregation")
    parser.add_argument("-l", "--log-dir", type=str, default="logs_dual_mcts", help="Output log directory")
    parser.add_argument("-f", "--log-file", type=str, default=None, help="Existing CSV log to resume from")
    args = parser.parse_args()

    random.seed(args.seed)

    task_a = getattr(tasks, args.task_a)()
    task_b = getattr(tasks, args.task_b)()
    grammar_path = Path(args.grammar)
    if not grammar_path.is_absolute():
        grammar_path = REPO_ROOT / grammar_path
    rules = [rd.create_rule_from_graph(g) for g in rd.load_graphs(str(grammar_path))]

    env = DualEnvOpenLoopMCTS(
        task_a, task_b, rules, args.seed, args.jobs, args.depth,
        agg_mode=args.agg, weight_a=args.weight_a,
    )
    search = mcts.TreeSearch(env, max_tries=1000)

    if args.log_file:
        log_path = args.log_file
    else:
        os.makedirs(args.log_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(args.log_dir, f"mcts_dual_{stamp}.csv")

    fieldnames = [
        "iteration", "rule_seq", "opt_seed_a", "opt_seed_b",
        "reward_a", "reward_b", "min_reward", "result",
        "n_dual_joints", "dual_labels", "dof_count",
        "width_a_z", "width_b_z", "height_a_y", "height_b_y",
    ]

    result_cache = {}
    log_exists = False
    if os.path.isfile(log_path):
        with open(log_path, "r") as lf:
            for row in csv.DictReader(lf):
                key = (
                    tuple(ast.literal_eval(row["rule_seq"])),
                    int(row["opt_seed_a"]),
                    int(row["opt_seed_b"]),
                )
                result_cache[key] = {
                    "opt_seed_a": int(row["opt_seed_a"]),
                    "opt_seed_b": int(row["opt_seed_b"]),
                    "reward_a": float(row["reward_a"]),
                    "reward_b": float(row["reward_b"]),
                    "min_reward": float(row["min_reward"]),
                    "result": float(row["result"]),
                    "n_dual_joints": int(row["n_dual_joints"]),
                    "dual_labels": row["dual_labels"],
                    "dof_count": int(row["dof_count"]),
                    "width_a_z": float(row["width_a_z"]),
                    "width_b_z": float(row["width_b_z"]),
                    "height_a_y": float(row["height_a_y"]),
                    "height_b_y": float(row["height_b_y"]),
                }
        log_exists = True
    env.result_cache = result_cache

    print(f"Dual-Env MCTS (open-loop) | A={args.task_a} | B={args.task_b}")
    print(f"  grammar={grammar_path.name} ({len(rules)} rules) | seed={args.seed} | iters={args.iterations} | depth={args.depth} | agg={args.agg}")
    print(f"  csv={log_path} (cached={len(result_cache)} iters)")

    best_score = max((v["result"] for v in result_cache.values()), default=-1e9)
    t_start = time.time()

    with open(log_path, "a", newline="") as lf:
        writer = csv.DictWriter(lf, fieldnames=fieldnames)
        if not log_exists:
            writer.writeheader()
            lf.flush()

        for i in range(args.iterations):
            t0 = time.time()
            _, actions, result = search.run_iteration()

            if i >= len(env.result_cache):
                rule_seq = [env.rule_to_idx[r] for r in actions]
                rec = env.latest_record
                writer.writerow({"iteration": i, "rule_seq": rule_seq, **rec})
                lf.flush()

                is_new_best = result is not None and result > best_score
                if is_new_best:
                    best_score = result

                if i < 5 or (i + 1) % 25 == 0 or is_new_best:
                    dt = time.time() - t0
                    tag = f"DUAL({rec['n_dual_joints']})" if rec["n_dual_joints"] > 0 else "RIGID"
                    print(
                        f"[it {i + 1:4d}/{args.iterations}] {tag:8s} | "
                        f"A={rec['reward_a']:.3f} B={rec['reward_b']:.3f} score={rec['result']:.3f} "
                        f"(best={best_score:.3f}) | W_z={rec['width_a_z']:.2f}->{rec['width_b_z']:.2f}m | "
                        f"DOF={rec['dof_count']} | {dt:.1f}s",
                        flush=True,
                    )
            else:
                if i + 1 != env.result_cache_hit_count:
                    print("Error: cache replay mismatch against existing CSV log.", file=sys.stderr)
                    sys.exit(1)

    print(f"Finished in {(time.time() - t_start) / 3600:.2f} h | best_score={best_score:.4f}")


if __name__ == "__main__":
    main()
