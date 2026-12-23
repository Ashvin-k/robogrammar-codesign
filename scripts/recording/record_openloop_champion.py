"""Batch-record open-loop CMA-ES champions with one interactive camera setup per terrain."""

import argparse
import ast
import gc
import glob
import os
import select
import sys
import time
from collections import OrderedDict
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
import pandas as pd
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
from openloop_eval import simulate_openloop

GRAMMAR_FILE = REPO_ROOT / "data/designs/grammar_apr30.dot"
LOGS_DIR = REPO_ROOT / "results/logs/openloop"
CROSS_CSV = REPO_ROOT / "results/summaries/results_cross_terrain_transfer_openloop.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "videos/openloop_all30"
DEFAULT_THREADS = min(16, os.cpu_count() or 8)

TASK_MAP = {
    "LowTunnel": tasks.LowTunnelTerrainTask,
    "Wall": tasks.WallTerrainTask,
    "Step": tasks.NewSteppedTerrainTask2,
    "Gap": tasks.GapTerrainTask,
    "NarrowTrench": tasks.NarrowTrenchTerrainTask,
    "Flat": tasks.FlatTerrainTask,
}

# Candidate folder names for the 30 open-loop benchmark runs (5 terrains x 2 algos x 3 seeds).
TRAINING_LOG_PATTERNS = {
    "LowTunnel": {
        "GHS": [["logs_ghs_openloop_lowtunnel_seed1"], ["logs_ghs_openloop_lowtunnel_seed2"], ["logs_ghs_openloop_lowtunnel_seed3"]],
        "MCTS": [["logs_mcts_openloop_lowtunnel_seed1"], ["logs_mcts_openloop_lowtunnel_seed2"], ["logs_mcts_openloop_lowtunnel_seed3"]],
    },
    "Wall": {
        "GHS": [["logs_ghs_openloop_wall_seed1"], ["logs_ghs_openloop_wall_seed2"], ["logs_ghs_openloop_wall_seed3"]],
        "MCTS": [["logs_mcts_openloop_wall_seed1"], ["logs_mcts_openloop_wall_seed2"], ["logs_mcts_openloop_wall_seed3"]],
    },
    "Step": {
        "GHS": [["logs_ghs_openloop_newstep2_seed1", "logs_ghs_openloop_newstep_seed1"], ["logs_ghs_openloop_newstep2_seed2"], ["logs_ghs_openloop_newstep2_seed3"]],
        "MCTS": [["logs_mcts_openloop_newstep2_seed1"], ["logs_mcts_openloop_newstep2_seed2"], ["logs_mcts_openloop_newstep2_seed3"]],
    },
    "Gap": {
        "GHS": [["logs_ghs_openloop_gap_seed1"], ["logs_ghs_openloop_gap_seed2"], ["logs_ghs_openloop_gap_seed3"]],
        "MCTS": [["logs_mcts_openloop_gap_seed1"], ["logs_mcts_openloop_gap_seed2"], ["logs_mcts_openloop_gap_seed3"]],
    },
    "NarrowTrench": {
        "GHS": [["logs_ghs_openloop_trench_seed1"], ["logs_ghs_openloop_trench_seed2"], ["logs_ghs_openloop_trench_seed3"]],
        "MCTS": [["logs_mcts_openloop_trench_seed1"], ["logs_mcts_openloop_trench_seed2"], ["logs_mcts_openloop_trench_seed3"]],
    },
}


def find_csv(logs_dir: Path, folder_candidates: list[str]):
    for folder in folder_candidates:
        full_p = logs_dir / folder
        if full_p.is_dir():
            csvs = [
                p for p in glob.glob(str(full_p / "**" / "*.csv"), recursive=True)
                if "all_top" not in p and "percentiles" not in p
            ]
            if csvs:
                return sorted(csvs)[-1]
    return None


def get_anatomy_label(rule_seq: list[int]) -> str:
    n_pairs = rule_seq.count(2)
    n_empty = rule_seq.count(3)
    if n_pairs == 0:
        return "0-Limb Snake"
    if n_pairs == 1 and n_empty == 0:
        return "2-Limb Biped"
    if n_pairs == 1 and n_empty >= 1:
        return "2-Limb + Tail"
    if n_pairs == 2:
        return "4-Limb Salamander"
    return f"{n_pairs * 2}-Limb Multi"


def load_best_eval_seeds(cross_csv: Path) -> dict:
    """Return the highest-scoring evaluation seed per (Champion_ID, Test_Terrain)."""
    best_map = {}
    if not cross_csv.is_file():
        return best_map
    df_c = pd.read_csv(cross_csv)
    for (cid, t_name), grp in df_c.groupby(["Champion_ID", "Test_Terrain"]):
        top_row = grp.loc[grp["Test_Reward"].idxmax()]
        best_map[(cid, t_name)] = (int(top_row["Eval_Seed"]), float(top_row["Test_Reward"]))
    return best_map


def discover_champions(logs_dir: Path) -> list[dict]:
    champs = []
    for terrain, algo_map in TRAINING_LOG_PATTERNS.items():
        for algo, seed_cands_list in algo_map.items():
            for s_idx, folder_cands in enumerate(seed_cands_list, start=1):
                csv_p = find_csv(logs_dir, folder_cands)
                if not csv_p:
                    print(f"[warn] Missing log folder: {logs_dir / folder_cands[0]}")
                    continue
                df = pd.read_csv(csv_p)
                df.columns = df.columns.str.strip()
                if "result" in df.columns:
                    df.rename(columns={"result": "reward"}, inplace=True)
                df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
                best_row = df.loc[df["reward"].idxmax()]
                r_seq = ast.literal_eval(str(best_row["rule_seq"]))
                opt_seed = (
                    int(best_row["opt_seed"])
                    if "opt_seed" in best_row and pd.notna(best_row["opt_seed"])
                    else 101
                )
                cid = f"{terrain}_{algo}_S{s_idx}"
                champs.append({
                    "id": cid,
                    "terrain": terrain,
                    "algo": algo,
                    "seed_idx": s_idx,
                    "rules": r_seq,
                    "opt_seed": opt_seed,
                    "train_max": float(best_row["reward"]),
                    "anatomy": get_anatomy_label(r_seq),
                })
    return champs


def compute_best_gait(
    robot, task, champ, test_terrain, best_eval_map, n_threads: int, strict_opt_seed: bool = False
):
    """Run CMA-ES with training opt_seed first, falling back to benchmark seeds if needed."""
    candidates = []
    if test_terrain == champ["terrain"]:
        candidates.append(("train opt_seed", champ["opt_seed"]))
    if not strict_opt_seed:
        if (champ["id"], test_terrain) in best_eval_map:
            es, er = best_eval_map[(champ["id"], test_terrain)]
            candidates.append((f"best cross-eval seed ({er:.2f})", es))
        for backup in (101, 102, 103):
            if all(s != backup for _, s in candidates):
                candidates.append((f"backup seed {backup}", backup))

    target_floor = champ["train_max"] - 0.30 if test_terrain == champ["terrain"] else 4.35
    best_seq, best_rew, best_seed = None, -1e9, None

    for label, s_val in candidates[:4]:
        print(f"  CMA-ES ({label} = {s_val}, {n_threads} threads)...")
        seq, rew = simulate_openloop(robot, task, opt_seed=int(s_val), thread_count=n_threads)
        if rew is None:
            continue
        print(f"    recomputed reward: {float(rew):.4f}")
        if rew > best_rew:
            best_seq, best_rew, best_seed = seq, float(rew), s_val
        if strict_opt_seed or best_rew >= target_floor:
            break

    return best_seq, best_rew, best_seed


def stdin_enter_pressed() -> bool:
    """Non-blocking check for Enter key pressed in the terminal."""
    try:
        rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
        if rlist:
            sys.stdin.readline()
            return True
    except Exception:
        pass
    return False


def capture_gl_frame() -> np.ndarray:
    glPixelStorei(GL_PACK_ALIGNMENT, 1)
    _, _, width, height = glGetIntegerv(GL_VIEWPORT)
    w_even, h_even = width - (width % 2), height - (height % 2)
    buf = glReadPixels(0, 0, w_even, h_even, GL_RGB, GL_UNSIGNED_BYTE)
    frame = np.frombuffer(buf, dtype=np.uint8).reshape(h_even, w_even, 3)
    return np.flipud(frame)


def record_terrain_batch(
    test_terrain: str,
    items: list,
    rules_lib,
    best_eval_map: dict,
    n_threads: int,
    fast_mode: bool = False,
    strict_opt_seed: bool = False,
):
    """Precompute CMA-ES gaits for one terrain, set camera once, then record all clips."""
    task = TASK_MAP[test_terrain]()
    episode_len = int(task.episode_len)
    interval = int(task.interval)
    dt = task.time_step * interval
    fps = int(round(1.0 / dt))

    print(f"\n[Terrain: {test_terrain}] Precomputing CMA-ES gaits for {len(items)} champion(s)")

    prepared = []
    for idx, (champ, out_path) in enumerate(items, start=1):
        print(f"[{idx}/{len(items)}] {champ['id']} ({champ['anatomy']}) | train={champ['train_max']:.2f}")
        graph = ds.make_graph(rules_lib, champ["rules"])
        robot = ds.build_normalized_robot(graph)
        seq, reward, used_seed = compute_best_gait(
            robot, task, champ, test_terrain, best_eval_map, n_threads, strict_opt_seed=strict_opt_seed
        )
        if seq is None:
            print(f"  [skip] Self-collision for {champ['id']}.")
            continue
        robot_init_pos, _ = ds.presimulate(robot)
        prepared.append({
            "champ": champ,
            "robot": robot,
            "init_pos": robot_init_pos,
            "seq": seq,
            "reward": reward,
            "used_seed": used_seed,
            "out_path": out_path,
        })

    if not prepared:
        print(f"[warn] No valid robots to record for {test_terrain}.")
        return

    viewer = rd.GLFWViewer()
    preview = prepared[0]
    print(f"\n[Camera setup - {test_terrain}] Looping preview: {preview['champ']['id']}")
    print("  1. Position the camera in the 3D viewer window.")
    print(f"  2. Focus this terminal and press Enter to record all {len(prepared)} clip(s).")
    print("  (Close the viewer window to skip this terrain.)\n")

    while stdin_enter_pressed():
        pass

    camera_ready = False
    while not viewer.should_close() and not camera_ready:
        sim = rd.BulletSimulation(task.time_step)
        task.add_terrain(sim)
        sim.add_robot(preview["robot"], preview["init_pos"], rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
        r_idx = sim.find_robot_index(preview["robot"])

        for j in range(episode_len):
            if viewer.should_close():
                break
            if stdin_enter_pressed():
                camera_ready = True
                break
            for k in range(interval):
                sim.set_joint_targets(r_idx, preview["seq"][:, j].reshape(-1, 1))
                task.add_noise(sim, j * interval + k)
                sim.step()
            viewer.update(dt)
            viewer.render(sim)
            time.sleep(dt)

    if not camera_ready or viewer.should_close():
        print(f"[skip] Recording cancelled for {test_terrain}.\n")
        del viewer
        gc.collect()
        return

    print(f"Recording {len(prepared)} clip(s) on {test_terrain} (keep camera fixed)...\n")

    for idx, item in enumerate(prepared, start=1):
        if viewer.should_close():
            print("[warn] Viewer closed during recording; stopping terrain batch.")
            break

        champ = item["champ"]
        print(
            f"  [{idx}/{len(prepared)}] Recording {champ['id']} "
            f"({champ['anatomy']}, R={item['reward']:.3f}, seed={item['used_seed']})..."
        )
        frames = []

        sim = rd.BulletSimulation(task.time_step)
        task.add_terrain(sim)
        sim.add_robot(item["robot"], item["init_pos"], rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
        r_idx = sim.find_robot_index(item["robot"])

        completed = True
        for j in range(episode_len):
            if viewer.should_close():
                completed = False
                break
            for k in range(interval):
                sim.set_joint_targets(r_idx, item["seq"][:, j].reshape(-1, 1))
                task.add_noise(sim, j * interval + k)
                sim.step()
            viewer.update(dt)
            viewer.render(sim)
            frames.append(capture_gl_frame())
            if not fast_mode:
                time.sleep(dt * 0.5)

        if completed and len(frames) == episode_len:
            item["out_path"].parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(item["out_path"]), frames, fps=fps)
            print(f"    saved: {item['out_path']} ({len(frames)} frames @ {fps} fps)")
        else:
            print(f"    [warn] Interrupted before completion; skipped {champ['id']}")

    del viewer
    gc.collect()
    print(f"Finished terrain {test_terrain}.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Record MP4 videos of the 30 open-loop CMA-ES champions (one camera setup per terrain)."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["list"],
        help="'list', 'all' (30), 'best' (10), 'best5' (5), a terrain name (e.g. Wall), or champion IDs (e.g. Wall_GHS_S2).",
    )
    parser.add_argument("--logs-dir", type=Path, default=LOGS_DIR, help="Open-loop training logs directory.")
    parser.add_argument("--cross-csv", type=Path, default=CROSS_CSV, help="Cross-terrain transfer CSV for backup seeds.")
    parser.add_argument("--terrain", default=None, help="Override evaluation terrain (e.g. Flat, Wall, NarrowTrench).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for MP4 files.")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CMA-ES evaluation thread count.")
    parser.add_argument("--overwrite", action="store_true", help="Re-record even if the MP4 already exists.")
    parser.add_argument("--fast", action="store_true", help="Record at full rendering speed without display sleep.")
    parser.add_argument("--strict-opt-seed", action="store_true", help="Use only the training opt_seed without fallback.")
    args = parser.parse_args()

    champs = discover_champions(args.logs_dir)
    best_eval_map = load_best_eval_seeds(args.cross_csv)

    if len(args.targets) == 1 and args.targets[0].lower() == "list":
        print(f"\nDetected {len(champs)} open-loop champions (output dir: {args.out_dir}):\n")
        for c in champs:
            out_f = args.out_dir / f"{c['id']}_on_{c['terrain']}.mp4"
            status = "[done]" if out_f.is_file() else "[todo]"
            ev_info = (
                f" | best_eval={best_eval_map[(c['id'], c['terrain'])][1]:.2f}"
                if (c["id"], c["terrain"]) in best_eval_map
                else ""
            )
            print(f"  {status}  {c['id']:22s} | {c['anatomy']:17s} | train={c['train_max']:.2f}{ev_info}")
        print("\nExamples:")
        print("  python3 scripts/recording/record_openloop_champion.py all --fast")
        print("  python3 scripts/recording/record_openloop_champion.py Wall")
        print("  python3 scripts/recording/record_openloop_champion.py best --terrain NarrowTrench")
        return

    if not hasattr(rd.MPPIOptimizer, "last_sim_returns"):
        raise RuntimeError(
            "Patched pyrobotdesign build required (missing MPPIOptimizer.last_sim_returns)."
        )

    t0 = args.targets[0].lower()
    if len(args.targets) == 1 and t0 == "all":
        selected = champs
    elif len(args.targets) == 1 and t0 == "best":
        df_tmp = pd.DataFrame(champs)
        idx_best = df_tmp.groupby(["terrain", "algo"])["train_max"].idxmax()
        selected = [champs[i] for i in sorted(idx_best)]
    elif len(args.targets) == 1 and t0 == "best5":
        df_tmp = pd.DataFrame(champs)
        idx_best = df_tmp.groupby(["terrain"])["train_max"].idxmax()
        selected = [champs[i] for i in sorted(idx_best)]
    else:
        selected = []
        for q in args.targets:
            q_low = q.lower()
            for c in champs:
                if (q_low in c["id"].lower() or q_low == c["terrain"].lower()) and c not in selected:
                    selected.append(c)

    if not selected:
        print("[error] No champions matched selection. Run with 'list' to inspect IDs.")
        return

    batches = OrderedDict()
    skipped = 0
    for ch in selected:
        test_t = args.terrain if args.terrain else ch["terrain"]
        if test_t not in TASK_MAP:
            print(f"[error] Unknown terrain '{test_t}'. Valid choices: {list(TASK_MAP.keys())}")
            return
        out_path = args.out_dir / f"{ch['id']}_on_{test_t}.mp4"
        if out_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        batches.setdefault(test_t, []).append((ch, out_path))

    total_to_record = sum(len(v) for v in batches.values())
    if skipped:
        print(f"[skip] {skipped} clip(s) already present in {args.out_dir}.")
    if total_to_record == 0:
        print(f"All requested clips already exist in {args.out_dir} (use --overwrite to re-record).")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    graphs = rd.load_graphs(str(GRAMMAR_FILE))
    rules_lib = [rd.create_rule_from_graph(g) for g in graphs]

    print(f"\nRecording {total_to_record} clip(s) across {len(batches)} terrain(s) (threads={args.threads})")
    for test_t, items in batches.items():
        record_terrain_batch(
            test_t,
            items,
            rules_lib,
            best_eval_map,
            n_threads=args.threads,
            fast_mode=args.fast,
            strict_opt_seed=args.strict_opt_seed,
        )

    print(f"Done. Output directory: {args.out_dir}")


if __name__ == "__main__":
    main()
