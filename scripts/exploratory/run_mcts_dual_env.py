import os
import re
import sys
import ast
import csv
import math
import time
import random
import signal
import datetime
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", os.path.join(BASE_DIR, "data"))

# Importer pyrobotdesign en premier depuis le venv (moteur avec support Open-Loop)
import pyrobotdesign as rd
assert hasattr(rd.MPPIOptimizer, "last_sim_returns"), (
    "ERREUR : active ton venv contenant pyrobotdesign avec MPPIOptimizer.last_sim_returns."
)

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "examples/design_search"))

import design_search as ds
import env as rd_env
import mcts
import tasks
from openloop_eval import simulate_openloop

# Syntaxe des labels 2-états : dual_{yaw|pitch}_{angA}_to_{angB}
# Exemple : dual_yaw_0_to_90, dual_yaw_neg90_to_0, dual_pitch_0_to_60
DUAL_LABEL_RE = re.compile(
    r"^dual_(yaw|pitch)_(neg)?(\d+(?:\.\d+)?)_to_(neg)?(\d+(?:\.\d+)?)$"
)
MOTION_AXIS = {
    "yaw":   (0.0, 1.0, 0.0),  # Balayage horizontal (largeur latérale Z)
    "pitch": (0.0, 0.0, 1.0),  # Inclinaison verticale (hauteur Y)
}


def decode_dual_label(label: str):
    """Décode un label 2-états en (axis_tuple, angle_a_deg, angle_b_deg), ou None."""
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
    """
    Configure en place les arêtes 2-états du graphe pour l'état 0 (Env A) ou 1 (Env B).
    Chaque articulation 2-états est verrouillée (FIXED) à son angle d'état sans ajouter de DOF.
    """
    for edge in graph.edges:
        lbl = getattr(edge.attrs, "label", "") or ""
        decoded = decode_dual_label(lbl)
        if decoded is None:
            continue
        axis, ang_a, ang_b = decoded
        ang = ang_a if state_idx == 0 else ang_b
        # Conserve le joint_type du .dot (FIXED ou HINGE)
        edge.attrs.joint_rot = make_axis_angle_quat(axis, ang)
        edge.attrs.joint_lower_limit = 0.0
        edge.attrs.joint_upper_limit = 0.0


def build_dual_robots(rules, rule_indices):
    """
    Reconstruit le robot pour l'Env A et l'Env B depuis rule_indices.
    Si aucune règle 2-états n'est présente, retourne le même robot pour les deux environnements.
    """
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
    """
    Vérifie l'auto-collision initiale et mesure la boîte englobante 3D (longueur X, hauteur Y, largeur Z).
    """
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
    raise ValueError(f"Mode d'agrégation inconnu : {mode}")


class DualEnvOpenLoopMCTS(rd_env.Env):
    """Environnement MCTS multi-terrain (Env A + Env B) avec articulations 2-états en Open-Loop."""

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

        # Validation géométrique sur les deux configurations avant de lancer CMA-ES
        coll_a, len_a, height_a, width_a = measure_collision_and_bbox(robot_a)
        if coll_a:
            return None

        if dual_labels:
            coll_b, len_b, height_b, width_b = measure_collision_and_bbox(robot_b)
            if coll_b:
                return None
        else:
            len_b, height_b, width_b = len_a, height_a, width_a

        # Simulation Open-Loop (CMA-ES 256 générations) dans Env A puis Env B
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
        description="Recherche MCTS + Open-Loop bi-environnement avec joints 2-états."
    )
    parser.add_argument("--task-a", type=str, required=True, help="Environnement A (ex: NarrowTrenchTerrainTask)")
    parser.add_argument("--task-b", type=str, required=True, help="Environnement B (ex: LowTunnelTerrainTask)")
    parser.add_argument("--grammar", type=str, required=True, help="Fichier grammaire (.dot)")
    parser.add_argument("-s", "--seed", type=int, default=1, help="Seed MCTS (défaut: 1)")
    parser.add_argument("-j", "--jobs", type=int, required=True, help="Nombre de threads CPU")
    parser.add_argument("-i", "--iterations", type=int, default=3000, help="Nombre d'itérations MCTS (défaut: 3000)")
    parser.add_argument("-d", "--depth", type=int, default=20, help="Profondeur max de dérivation (défaut: 20)")
    parser.add_argument("--agg", choices=["mean", "min"], default="mean", help="Combinaison des scores (défaut: mean)")
    parser.add_argument("--weight-a", type=float, default=0.5, help="Poids de task-a si --agg mean (défaut: 0.5)")
    parser.add_argument("-l", "--log-dir", type=str, default="logs_dual_mcts", help="Dossier de logs")
    parser.add_argument("-f", "--log-file", type=str, default=None, help="CSV existant pour reprendre un run")
    args = parser.parse_args()

    random.seed(args.seed)

    task_a = getattr(tasks, args.task_a)()
    task_b = getattr(tasks, args.task_b)()
    rules = [rd.create_rule_from_graph(g) for g in rd.load_graphs(args.grammar)]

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

    print(f"🚀 MCTS Dual-Env Open-Loop | A={args.task_a} | B={args.task_b}")
    print(f"   Grammar={args.grammar} ({len(rules)} règles) | Seed={args.seed} | Iter={args.iterations} | Depth={args.depth} | Agg={args.agg}")
    print(f"   CSV -> {log_path} (reprise: {len(result_cache)} iters)")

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
                        f"[It {i+1:4d}/{args.iterations}] {tag:8s} | "
                        f"A={rec['reward_a']:.3f} B={rec['reward_b']:.3f} Score={rec['result']:.3f} "
                        f"(Best={best_score:.3f}) | W_z: {rec['width_a_z']:.2f}m->{rec['width_b_z']:.2f}m | "
                        f"DOF={rec['dof_count']} | {dt:.1f}s",
                        flush=True,
                    )
            else:
                if i + 1 != env.result_cache_hit_count:
                    print("❌ Échec du replay des logs existants, arrêt.")
                    sys.exit(1)

    print(f"🏁 Terminé en {(time.time() - t_start)/3600:.2f} h | Meilleur score = {best_score:.4f}")


if __name__ == "__main__":
    main()