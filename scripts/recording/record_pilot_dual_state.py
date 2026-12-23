"""Batch-record top dual-state and rigid pilot robots (V1, V2, V3) with optional freeze/swap clips."""

import argparse
import ast
import gc
import glob
import inspect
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
    REPO_ROOT / "scripts/exploratory",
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
import eval_gait_openloop
import tasks
from eval_gait_openloop import simulate_openloop
from run_pilot_dual_state import build_dual_robots

PILOTS_LOGS_DIR = REPO_ROOT / "results/logs/pilots"
DEFAULT_OUT_DIR = REPO_ROOT / "videos/dual_pilots"
DEFAULT_THREADS = min(16, os.cpu_count() or 8)
DEFAULT_OFFSET_MAX = float(getattr(eval_gait_openloop, "OFFSET_MAX", np.pi / 2.0))

TASK_MAP = {
    "NarrowTrench": tasks.NarrowTrenchTerrainTask,
    "LowTunnel": tasks.LowTunnelTerrainTask,
    "Wall": tasks.WallTerrainTask,
}
if hasattr(tasks, "TwinRailsTerrainTask"):
    TASK_MAP["TwinRails"] = tasks.TwinRailsTerrainTask

# Discrete two-state pilot configurations (V1-V3) archived under results/logs/pilots/.
RUN_CONFIGS = [
    {
        "version": "V1",
        "version_dir": "V1_Fixed_Offset90",
        "run_dir": "01_Trench_LowTunnel_DUAL",
        "run_id": "V1_Trench_LowTunnel_DUAL",
        "log_dir": "logs_dual_fold90_trench_lowtunnel_s1",
        "grammars": ["data/designs/grammar_dual_fold90.dot"],
        "task_a": "NarrowTrench",
        "task_b": "LowTunnel",
        "is_dual_run": True,
        "offset_max": DEFAULT_OFFSET_MAX,
        "include_morph_dual": True,
    },
    {
        "version": "V1",
        "version_dir": "V1_Fixed_Offset90",
        "run_dir": "02_Trench_LowTunnel_RIGID",
        "run_id": "V1_Trench_LowTunnel_RIGID",
        "log_dir": "logs_dual_rigid_trench_lowtunnel_s1",
        "grammars": ["data/designs/grammar_dual_rigid.dot", "data/designs/grammar_apr30.dot"],
        "task_a": "NarrowTrench",
        "task_b": "LowTunnel",
        "is_dual_run": False,
        "offset_max": DEFAULT_OFFSET_MAX,
        "include_morph_dual": False,
    },
    {
        "version": "V1",
        "version_dir": "V1_Fixed_Offset90",
        "run_dir": "03_Wall_LowTunnel_DUAL",
        "run_id": "V1_Wall_LowTunnel_DUAL",
        "log_dir": "logs_dual_fold90_wall_lowtunnel_s1",
        "grammars": ["data/designs/grammar_dual_fold90.dot"],
        "task_a": "Wall",
        "task_b": "LowTunnel",
        "is_dual_run": True,
        "offset_max": DEFAULT_OFFSET_MAX,
        "include_morph_dual": False,
        "include_rigid_top2": True,
    },
    {
        "version": "V2",
        "version_dir": "V2_NoYaw_Hinge_Offset90",
        "run_dir": "01_Trench_LowTunnel_DUAL",
        "run_id": "V2_Trench_LowTunnel_DUAL",
        "log_dir": "logs_noyaw_hinge_fold90_trench_lowtunnel_s1",
        "grammars": [
            "data/designs/grammar_noyaw_hinge_fold90.dot",
            "data/designs/grammar_noyaw_dual_fold90.dot",
        ],
        "task_a": "NarrowTrench",
        "task_b": "LowTunnel",
        "is_dual_run": True,
        "offset_max": DEFAULT_OFFSET_MAX,
        "include_morph_dual": True,
    },
    {
        "version": "V2",
        "version_dir": "V2_NoYaw_Hinge_Offset90",
        "run_dir": "02_Trench_LowTunnel_RIGID",
        "run_id": "V2_Trench_LowTunnel_RIGID",
        "log_dir": "logs_noyaw_rigid_trench_lowtunnel_s1",
        "grammars": ["data/designs/grammar_noyaw_rigid.dot"],
        "task_a": "NarrowTrench",
        "task_b": "LowTunnel",
        "is_dual_run": False,
        "offset_max": DEFAULT_OFFSET_MAX,
        "include_morph_dual": False,
    },
    {
        "version": "V3",
        "version_dir": "V3_HipLatch_Offset0.20",
        "run_dir": "01_Trench_TwinRails_DUAL",
        "run_id": "V3_Trench_TwinRails_DUAL",
        "log_dir": "logs_v3_fixed_dual_trench_rails_s1",
        "grammars": ["data/designs/grammar_v3_fixed_dual.dot"],
        "task_a": "NarrowTrench",
        "task_b": "TwinRails",
        "is_dual_run": True,
        "offset_max": 0.20,
        "include_morph_dual": True,
    },
    {
        "version": "V3",
        "version_dir": "V3_HipLatch_Offset0.20",
        "run_dir": "02_Trench_TwinRails_RIGID",
        "run_id": "V3_Trench_TwinRails_RIGID",
        "log_dir": "logs_v3_fixed_rigid_trench_rails_s1",
        "grammars": ["data/designs/grammar_v3_fixed_rigid.dot"],
        "task_a": "NarrowTrench",
        "task_b": "TwinRails",
        "is_dual_run": False,
        "offset_max": 0.20,
        "include_morph_dual": False,
    },
]

_RULES_CACHE = {}
_SIM_ACCEPTS_OFFSET = "offset_max" in inspect.signature(simulate_openloop).parameters


def find_main_csv(logs_dir: Path, log_subdir: str):
    full_p = logs_dir / log_subdir
    if not full_p.is_dir():
        return None
    csvs = [
        p for p in glob.glob(str(full_p / "**" / "*.csv"), recursive=True)
        if "all_top" not in os.path.basename(p)
        and "percentiles" not in os.path.basename(p)
        and "summary" not in os.path.basename(p)
    ]
    if not csvs:
        return None
    return max(csvs, key=os.path.getsize)


def resolve_grammar_path(candidates: list[str]):
    for rel in candidates:
        full_p = REPO_ROOT / rel
        if full_p.is_file():
            return str(full_p)
    return None


def load_rules(grammar_path: str):
    if grammar_path not in _RULES_CACHE:
        graphs = rd.load_graphs(grammar_path)
        _RULES_CACHE[grammar_path] = [rd.create_rule_from_graph(g) for g in graphs]
    return _RULES_CACHE[grammar_path]


def make_robot_pair(grammar_path: str, rule_seq: list[int], n_dual: int):
    rules_lib = load_rules(grammar_path)
    if n_dual > 0:
        res = build_dual_robots(rules_lib, rule_seq)
        if isinstance(res, tuple):
            robots = [x for x in res if isinstance(x, rd.Robot)]
            if len(robots) >= 2:
                return robots[0], robots[1]
    graph = ds.make_graph(rules_lib, rule_seq)
    robot = ds.build_normalized_robot(graph)
    return robot, robot


def safe_float(val, default: float = 0.0) -> float:
    try:
        v = float(val)
        return default if np.isnan(v) else v
    except Exception:
        return default


def safe_int(val, default: int = 101) -> int:
    try:
        if pd.isna(val):
            return default
        return int(float(val))
    except Exception:
        return default


def row_to_entry(row, cfg: dict, tag: str, grammar_path: str) -> dict:
    r_seq = ast.literal_eval(str(row["rule_seq"]))
    n_dual = safe_int(row.get("n_dual_joints", 0), 0)
    it_num = safe_int(row.get("iteration", -1), -1)
    rew_a = safe_float(row.get("reward_a", 0.0))
    rew_b = safe_float(row.get("reward_b", 0.0))
    res_val = safe_float(row.get("result", (rew_a + rew_b) / 2.0))
    wa = safe_float(row.get("width_a_z", 0.0))
    wb = safe_float(row.get("width_b_z", 0.0))
    dof = safe_int(row.get("dof_count", 0), 0)
    opt_a = safe_int(row.get("opt_seed_a", row.get("opt_seed", 101)), 101)
    opt_b = safe_int(row.get("opt_seed_b", row.get("opt_seed", 101)), 101)
    kind = f"DUAL{n_dual}" if n_dual > 0 else "RIGID"

    folder_name = (
        f"{tag}_{kind}_It{it_num:04d}"
        f"_Mean{res_val:.3f}_A{rew_a:.2f}_B{rew_b:.2f}"
        f"_W{wa:.2f}to{wb:.2f}_DOF{dof}"
    )

    return {
        "version": cfg["version"],
        "version_dir": cfg["version_dir"],
        "run_dir": cfg["run_dir"],
        "run_id": cfg["run_id"],
        "tag": tag,
        "kind": kind,
        "n_dual": n_dual,
        "iter": it_num,
        "rules": r_seq,
        "rule_key": str(r_seq),
        "grammar_path": grammar_path,
        "task_a": cfg["task_a"],
        "task_b": cfg["task_b"],
        "offset_max": cfg["offset_max"],
        "train_mean": res_val,
        "train_a": rew_a,
        "train_b": rew_b,
        "width_a": wa,
        "width_b": wb,
        "dof": dof,
        "opt_seed_a": opt_a,
        "opt_seed_b": opt_b,
        "robot_folder": folder_name,
    }


def discover_all_entries(logs_dir: Path, top_k: int = 2, include_morph: bool = True) -> list[dict]:
    all_entries = []
    for cfg in RUN_CONFIGS:
        csv_p = find_main_csv(logs_dir, cfg["log_dir"])
        if not csv_p:
            print(f"[warn] Missing CSV for {cfg['run_id']} ({logs_dir / cfg['log_dir']})")
            continue
        gram_p = resolve_grammar_path(cfg["grammars"])
        if not gram_p:
            print(f"[warn] Missing grammar for {cfg['run_id']} ({cfg['grammars']})")
            continue

        df = pd.read_csv(csv_p)
        df.columns = df.columns.str.strip()
        for col in ("result", "reward_a", "reward_b", "n_dual_joints", "width_a_z", "width_b_z"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "n_dual_joints" not in df.columns:
            df["n_dual_joints"] = 0
        df = df.dropna(subset=["result", "rule_seq"]).copy()
        df = df.sort_values("result", ascending=False)
        df_uniq = df.drop_duplicates(subset=["rule_seq"], keep="first")

        seen_keys = set()
        picked = []

        if not cfg["is_dual_run"]:
            for r_i, (_, row) in enumerate(df_uniq.head(top_k).iterrows(), start=1):
                entry = row_to_entry(row, cfg, f"Top{r_i}", gram_p)
                seen_keys.add(entry["rule_key"])
                picked.append(entry)
        else:
            for r_i, (_, row) in enumerate(df_uniq.head(top_k).iterrows(), start=1):
                is_d = safe_int(row.get("n_dual_joints", 0), 0) > 0
                tag = f"Top{r_i}_Overall" if not is_d else f"Top{r_i}"
                entry = row_to_entry(row, cfg, tag, gram_p)
                if entry["rule_key"] not in seen_keys:
                    seen_keys.add(entry["rule_key"])
                    picked.append(entry)

            df_dual = df_uniq[df_uniq["n_dual_joints"] > 0]
            dual_count = sum(1 for e in picked if e["n_dual"] > 0)
            dual_rank = 1
            for _, row in df_dual.iterrows():
                if dual_count >= top_k:
                    break
                key = str(ast.literal_eval(str(row["rule_seq"])))
                if key in seen_keys:
                    dual_rank += 1
                    continue
                entry = row_to_entry(row, cfg, f"Top{dual_rank}_BestDUAL", gram_p)
                seen_keys.add(entry["rule_key"])
                picked.append(entry)
                dual_count += 1
                dual_rank += 1

            if include_morph and cfg.get("include_morph_dual", False) and "width_a_z" in df_dual.columns:
                if cfg["task_b"] == "TwinRails":
                    df_morph = df_dual[(df_dual["width_b_z"] - df_dual["width_a_z"]) >= 0.08]
                else:
                    df_morph = df_dual[(df_dual["width_b_z"] - df_dual["width_a_z"]).abs() >= 0.08]

                morph_added = 0
                for _, row in df_morph.iterrows():
                    if morph_added >= top_k:
                        break
                    key = str(ast.literal_eval(str(row["rule_seq"])))
                    if key in seen_keys:
                        morph_added += 1
                        continue
                    morph_added += 1
                    entry = row_to_entry(row, cfg, f"Morph{morph_added}_DUAL", gram_p)
                    seen_keys.add(entry["rule_key"])
                    picked.append(entry)

            if cfg.get("include_rigid_top2", False):
                df_rig = df_uniq[df_uniq["n_dual_joints"] == 0]
                rig_count = sum(1 for e in picked if e["n_dual"] == 0)
                for r_i, (_, row) in enumerate(df_rig.iterrows(), start=1):
                    if rig_count >= top_k:
                        break
                    key = str(ast.literal_eval(str(row["rule_seq"])))
                    if key in seen_keys:
                        continue
                    entry = row_to_entry(row, cfg, f"Top{r_i}_RIGIDinDual", gram_p)
                    seen_keys.add(entry["rule_key"])
                    picked.append(entry)
                    rig_count += 1

        all_entries.extend(picked)

    return all_entries


def run_cmaes_gait(
    robot,
    task,
    primary_seed: int,
    target_score,
    offset_max: float,
    n_threads: int,
    strict_seed: bool = False,
):
    eval_gait_openloop.OFFSET_MAX = float(offset_max)

    def _call(seed_val: int):
        if _SIM_ACCEPTS_OFFSET:
            return simulate_openloop(
                robot,
                task,
                opt_seed=int(seed_val),
                thread_count=n_threads,
                offset_max=float(offset_max),
            )
        return simulate_openloop(robot, task, opt_seed=int(seed_val), thread_count=n_threads)

    candidates = [("opt_seed", int(primary_seed))]
    if not strict_seed:
        for b in (101, 102):
            if b != int(primary_seed):
                candidates.append((f"backup {b}", b))

    # Freeze/swap evaluations run once with the native seed; matched runs retry if score drops sharply.
    max_tries = 1 if (strict_seed or target_score is None) else len(candidates)
    floor = (target_score - 0.35) if target_score is not None else -1e9

    best_seq, best_rew, best_seed = None, -1e9, None
    for label, s_val in candidates[:max_tries]:
        print(f"    CMA-ES ({label}={s_val}, offset_max={offset_max:.2f} rad, {n_threads} threads)...")
        seq, rew = _call(s_val)
        if seq is None or rew is None:
            print("      self-collision / failed evaluation")
            continue
        rew = float(rew)
        print(f"      recomputed reward: {rew:.4f}")
        if rew > best_rew:
            best_seq, best_rew, best_seed = seq, rew, s_val
        if best_rew >= floor:
            break

    return best_seq, best_rew, best_seed


def stdin_enter_pressed() -> bool:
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


def build_video_jobs(entries: list[dict], out_dir: Path, include_freeze: bool = True, overwrite: bool = False):
    """Group recording jobs by evaluation terrain so camera setup runs once per terrain."""
    batches = OrderedDict()
    skipped = 0

    for e in entries:
        robot_dir = out_dir / e["version_dir"] / e["run_dir"] / e["robot_folder"]
        ta, tb = e["task_a"], e["task_b"]

        if e["n_dual"] > 0:
            modes = [
                ("01_StateA_on_" + ta, 0, ta, e["opt_seed_a"], e["train_a"], "A_on_A"),
                ("02_StateB_on_" + tb, 1, tb, e["opt_seed_b"], e["train_b"], "B_on_B"),
            ]
            if include_freeze:
                modes.extend([
                    ("03_FreezeA_on_" + tb, 0, tb, e["opt_seed_b"], None, "A_on_B"),
                    ("04_FreezeB_on_" + ta, 1, ta, e["opt_seed_a"], None, "B_on_A"),
                ])
        else:
            modes = [
                ("01_RIGID_on_" + ta, 0, ta, e["opt_seed_a"], e["train_a"], "RIGID_on_A"),
                ("02_RIGID_on_" + tb, 0, tb, e["opt_seed_b"], e["train_b"], "RIGID_on_B"),
            ]

        for prefix, state_idx, test_t, seed_val, target_r, mode_code in modes:
            if test_t not in TASK_MAP:
                print(f"[warn] Terrain {test_t} not available in tasks.py; skipped.")
                continue
            existing = glob.glob(str(robot_dir / f"{prefix}_R*.mp4"))
            if existing and not overwrite:
                skipped += 1
                continue
            batches.setdefault(test_t, []).append({
                "entry": e,
                "robot_dir": robot_dir,
                "prefix": prefix,
                "state_idx": state_idx,
                "test_terrain": test_t,
                "seed_val": seed_val,
                "target_r": target_r,
                "mode_code": mode_code,
            })

    return batches, skipped


def append_summary_rows(summary_csv: Path, rows: list[dict]):
    if not rows:
        return
    df_new = pd.DataFrame(rows)
    if summary_csv.is_file():
        df_old = pd.read_csv(summary_csv)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all = df_all.drop_duplicates(
            subset=["run_id", "robot_folder", "mode_code", "test_terrain"], keep="last"
        )
    else:
        df_all = df_new
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(summary_csv, index=False)


def record_terrain_batch(
    test_terrain: str,
    jobs: list[dict],
    n_threads: int,
    summary_csv: Path,
    fast_mode: bool = False,
    strict_seed: bool = False,
):
    task = TASK_MAP[test_terrain]()
    episode_len = int(task.episode_len)
    interval = int(task.interval)
    dt = task.time_step * interval
    fps = int(round(1.0 / dt))

    print(f"\n[Terrain: {test_terrain}] Precomputing CMA-ES gaits for {len(jobs)} clip(s)")

    prepared = []
    summary_rows = []
    robot_cache = {}

    for idx, job in enumerate(jobs, start=1):
        e = job["entry"]
        cache_key = (e["grammar_path"], e["rule_key"], e["n_dual"])
        if cache_key not in robot_cache:
            robot_cache[cache_key] = make_robot_pair(e["grammar_path"], e["rules"], e["n_dual"])
        robot_a, robot_b = robot_cache[cache_key]
        robot = robot_a if job["state_idx"] == 0 else robot_b

        print(
            f"[{idx}/{len(jobs)}] {e['run_id']} | {e['tag']} {e['kind']} It{e['iter']} "
            f"| {job['mode_code']} (W={e['width_a']:.2f}->{e['width_b']:.2f} m)"
        )
        seq, rew, used_seed = run_cmaes_gait(
            robot,
            task,
            job["seed_val"],
            job["target_r"],
            e["offset_max"],
            n_threads,
            strict_seed=strict_seed,
        )

        if seq is None:
            summary_rows.append({
                "version": e["version"],
                "run_id": e["run_id"],
                "robot_folder": e["robot_folder"],
                "iter": e["iter"],
                "kind": e["kind"],
                "mode_code": job["mode_code"],
                "test_terrain": test_terrain,
                "offset_max": e["offset_max"],
                "train_mean": e["train_mean"],
                "recomputed_score": np.nan,
                "used_seed": used_seed,
                "video_path": "FAILED_COLLISION",
            })
            continue

        init_pos, _ = ds.presimulate(robot)
        out_path = job["robot_dir"] / f"{job['prefix']}_R{rew:.3f}.mp4"

        prepared.append({
            "job": job,
            "robot": robot,
            "init_pos": init_pos,
            "seq": seq,
            "reward": rew,
            "used_seed": used_seed,
            "out_path": out_path,
        })

    if not prepared:
        append_summary_rows(summary_csv, summary_rows)
        print(f"[warn] No valid robots to record for {test_terrain}.")
        return

    viewer = rd.GLFWViewer()
    preview = max(prepared, key=lambda x: x["reward"])
    pe = preview["job"]["entry"]

    print(
        f"\n[Camera setup - {test_terrain}] Preview: {pe['run_id']} / {pe['robot_folder']} "
        f"({preview['job']['mode_code']}, R={preview['reward']:.3f})"
    )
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
                if preview["seq"].shape[0] > 0:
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

        job = item["job"]
        e = job["entry"]
        print(
            f"  [{idx}/{len(prepared)}] {e['version']}/{e['run_dir']} | "
            f"{e['tag']} {e['kind']} It{e['iter']} | {job['mode_code']} -> R={item['reward']:.3f}"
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
                if item["seq"].shape[0] > 0:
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
            for old_f in glob.glob(str(job["robot_dir"] / f"{job['prefix']}_R*.mp4")):
                if Path(old_f) != item["out_path"]:
                    try:
                        os.remove(old_f)
                    except OSError:
                        pass
            imageio.mimsave(str(item["out_path"]), frames, fps=fps)
            rel_out = os.path.relpath(str(item["out_path"]), str(REPO_ROOT))
            print(f"    saved: {rel_out} ({len(frames)} frames @ {fps} fps)")
            summary_rows.append({
                "version": e["version"],
                "run_id": e["run_id"],
                "robot_folder": e["robot_folder"],
                "iter": e["iter"],
                "kind": e["kind"],
                "mode_code": job["mode_code"],
                "test_terrain": test_terrain,
                "offset_max": e["offset_max"],
                "train_mean": e["train_mean"],
                "recomputed_score": round(item["reward"], 4),
                "used_seed": item["used_seed"],
                "video_path": rel_out,
            })
        else:
            print(f"    [warn] Interrupted before completion: {e['robot_folder']} ({job['mode_code']})")

    append_summary_rows(summary_csv, summary_rows)
    del viewer
    gc.collect()
    print(f"Finished terrain {test_terrain}.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Record top V1/V2/V3 discrete two-state and rigid pilot robots (one camera setup per terrain)."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["list"],
        help="'list', 'all', or filter substrings such as V1, V2, V3, DUAL, RIGID, TwinRails, Wall.",
    )
    parser.add_argument("--logs-dir", type=Path, default=PILOTS_LOGS_DIR, help="Pilot logs directory.")
    parser.add_argument("--top", type=int, default=2, help="Top-K robots selected per run (default: 2).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for MP4 clips.")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CMA-ES evaluation thread count.")
    parser.add_argument("--no-freeze", action="store_true", help="Record only matched A_on_A and B_on_B clips.")
    parser.add_argument("--no-morph-extra", action="store_true", help="Skip extra width-changing dual entries.")
    parser.add_argument("--overwrite", action="store_true", help="Re-record even if MP4 files already exist.")
    parser.add_argument("--fast", action="store_true", help="Record at full rendering speed without display sleep.")
    parser.add_argument("--strict-opt-seed", action="store_true", help="Use only the logged opt_seed without fallback.")
    args = parser.parse_args()

    entries = discover_all_entries(args.logs_dir, top_k=args.top, include_morph=not args.no_morph_extra)
    summary_csv = args.out_dir / "summary_recorded_scores.csv"

    if len(args.targets) == 1 and args.targets[0].lower() == "list":
        print(f"\nSelected {len(entries)} pilot robot(s) across V1/V2/V3 (output dir: {args.out_dir}):\n")
        cur_run = None
        for e in entries:
            if e["run_id"] != cur_run:
                cur_run = e["run_id"]
                print(f"\n  [{e['version_dir']} / {e['run_dir']} | offset_max={e['offset_max']:.2f} rad]")
            r_dir = args.out_dir / e["version_dir"] / e["run_dir"] / e["robot_folder"]
            n_done = len(glob.glob(str(r_dir / "*.mp4")))
            n_exp = (4 if not args.no_freeze else 2) if e["n_dual"] > 0 else 2
            status = f"[{n_done}/{n_exp}]"
            print(
                f"    {status:6s} | {e['tag']:15s} | {e['kind']:6s} | It {e['iter']:4d} "
                f"| Mean={e['train_mean']:.3f} (A={e['train_a']:.2f}, B={e['train_b']:.2f}) "
                f"| W={e['width_a']:.2f}->{e['width_b']:.2f}m | DOF={e['dof']}"
            )
        batches, skipped = build_video_jobs(
            entries, args.out_dir, include_freeze=not args.no_freeze, overwrite=args.overwrite
        )
        total_v = sum(len(v) for v in batches.values())
        print(f"\nPending clips: {total_v} across {len(batches)} terrain(s): {list(batches.keys())}")
        if skipped:
            print(f"Already recorded: {skipped}")
        print("\nExamples:")
        print("  python3 scripts/recording/record_pilot_dual_state.py all --fast")
        print("  python3 scripts/recording/record_pilot_dual_state.py V3 --fast")
        print("  python3 scripts/recording/record_pilot_dual_state.py all --no-freeze --fast")
        return

    if not hasattr(rd.MPPIOptimizer, "last_sim_returns"):
        raise RuntimeError(
            "Patched pyrobotdesign build required (missing MPPIOptimizer.last_sim_returns)."
        )

    t0 = args.targets[0].lower()
    if len(args.targets) == 1 and t0 == "all":
        selected = entries
    else:
        selected = []
        for q in args.targets:
            ql = q.lower()
            for e in entries:
                haystack = f"{e['version']} {e['run_id']} {e['robot_folder']} {e['task_a']} {e['task_b']}".lower()
                if ql in haystack and e not in selected:
                    selected.append(e)

    if not selected:
        print("[error] No pilot robots matched selection. Run with 'list' to inspect targets.")
        return

    batches, skipped = build_video_jobs(
        selected, args.out_dir, include_freeze=not args.no_freeze, overwrite=args.overwrite
    )
    total_v = sum(len(v) for v in batches.values())

    if skipped:
        print(f"[skip] {skipped} clip(s) already present in {args.out_dir}.")
    if total_v == 0:
        print(f"All requested clips already exist in {args.out_dir} (use --overwrite to re-record).")
        return

    print(f"\nRecording {total_v} clip(s) across {len(batches)} terrain(s): {list(batches.keys())}")
    print(f"Output dir: {args.out_dir} | threads={args.threads}")

    for test_t, jobs in batches.items():
        record_terrain_batch(
            test_t,
            jobs,
            n_threads=args.threads,
            summary_csv=summary_csv,
            fast_mode=args.fast,
            strict_seed=args.strict_opt_seed,
        )

    print(f"Done. Videos saved under: {args.out_dir}")
    print(f"Summary table: {summary_csv}")


if __name__ == "__main__":
    main()
