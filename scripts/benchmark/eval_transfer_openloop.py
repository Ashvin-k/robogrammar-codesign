"""Cross-terrain transfer evaluation (8 unseen seeds) for open-loop CMA-ES champions."""

import argparse
import ast
import glob
import os
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", str(REPO_ROOT / "data"))

for p in (
    SCRIPT_DIR,
    REPO_ROOT,
    REPO_ROOT / "examples",
    REPO_ROOT / "examples/design_search",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pyrobotdesign as rd
import tasks

try:
    from design_search import build_normalized_robot, make_graph
except ImportError:
    from design_search.design_search import build_normalized_robot, make_graph

from eval_gait_openloop import simulate_openloop

GRAMMAR_FILE = REPO_ROOT / "data/designs/grammar_apr30.dot"
LOGS_DIR = REPO_ROOT / "results/logs/openloop"
DEFAULT_CSV_OUT = REPO_ROOT / "results/summaries/results_cross_terrain_transfer_openloop.csv"

EVAL_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108]
ACTIVE_ORIGIN_TERRAINS = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench"]
ACTIVE_TEST_TERRAINS = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench", "Flat"]

TRAINING_LOG_FOLDERS = {
    "LowTunnel": {
        "GHS": ["logs_ghs_openloop_lowtunnel_seed1", "logs_ghs_openloop_lowtunnel_seed2", "logs_ghs_openloop_lowtunnel_seed3"],
        "MCTS": ["logs_mcts_openloop_lowtunnel_seed1", "logs_mcts_openloop_lowtunnel_seed2", "logs_mcts_openloop_lowtunnel_seed3"],
    },
    "Wall": {
        "GHS": ["logs_ghs_openloop_wall_seed1", "logs_ghs_openloop_wall_seed2", "logs_ghs_openloop_wall_seed3"],
        "MCTS": ["logs_mcts_openloop_wall_seed1", "logs_mcts_openloop_wall_seed2", "logs_mcts_openloop_wall_seed3"],
    },
    "Step": {
        "GHS": ["logs_ghs_openloop_newstep2_seed1", "logs_ghs_openloop_newstep2_seed2", "logs_ghs_openloop_newstep2_seed3"],
        "MCTS": ["logs_mcts_openloop_newstep2_seed1", "logs_mcts_openloop_newstep2_seed2", "logs_mcts_openloop_newstep2_seed3"],
    },
    "Gap": {
        "GHS": ["logs_ghs_openloop_gap_seed1", "logs_ghs_openloop_gap_seed2", "logs_ghs_openloop_gap_seed3"],
        "MCTS": ["logs_mcts_openloop_gap_seed1", "logs_mcts_openloop_gap_seed2", "logs_mcts_openloop_gap_seed3"],
    },
    "NarrowTrench": {
        "GHS": ["logs_ghs_openloop_trench_seed1", "logs_ghs_openloop_trench_seed2", "logs_ghs_openloop_trench_seed3"],
        "MCTS": ["logs_mcts_openloop_trench_seed1", "logs_mcts_openloop_trench_seed2", "logs_mcts_openloop_trench_seed3"],
    },
}


def build_test_terrains():
    mapping = {
        "LowTunnel": getattr(tasks, "LowTunnelTerrainTask", None),
        "Wall": getattr(tasks, "WallTerrainTask", None),
        "Step": (
            getattr(tasks, "NewSteppedTerrainTask2", None)
            or getattr(tasks, "UpwardSteppedTerrainTask", None)
            or getattr(tasks, "SteppedTerrainTask", None)
        ),
        "Gap": getattr(tasks, "GapTerrainTask", None),
        "NarrowTrench": getattr(tasks, "NarrowTrenchTerrainTask", None),
        "Flat": getattr(tasks, "FlatTerrainTask", None),
    }
    return {k: v for k, v in mapping.items() if k in ACTIVE_TEST_TERRAINS and v is not None}


def find_csv_in_folder(logs_dir: Path, folder_name: str):
    full_path = logs_dir / folder_name
    if not full_path.exists():
        return None
    csvs = [
        p for p in glob.glob(str(full_path / "**" / "*.csv"), recursive=True)
        if "all_top" not in p and "percentiles" not in p
    ]
    return sorted(csvs)[-1] if csvs else None


def get_anatomy_label(rule_seq):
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


def discover_champions(logs_dir: Path, rules):
    champions = []
    for terrain_orig in ACTIVE_ORIGIN_TERRAINS:
        for algo_name, folder_list in TRAINING_LOG_FOLDERS[terrain_orig].items():
            min_rows = 1990 if algo_name == "GHS" else 2990
            for s_idx, folder in enumerate(folder_list):
                csv_path = find_csv_in_folder(logs_dir, folder)
                if not csv_path:
                    print(f"[warn] Missing log folder: {logs_dir / folder}")
                    continue
                df = pd.read_csv(csv_path)
                df.columns = df.columns.str.strip()
                if "result" in df.columns:
                    df.rename(columns={"result": "reward"}, inplace=True)
                df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
                if len(df) < min_rows:
                    print(f"[warn] Incomplete run ({len(df)}/{min_rows} rows) skipped: {csv_path}")
                    continue
                best_row = df.loc[df["reward"].idxmax()]
                rule_seq = ast.literal_eval(str(best_row["rule_seq"]))
                opt_seed = int(best_row["opt_seed"]) if "opt_seed" in best_row and pd.notna(best_row["opt_seed"]) else 0
                graph = make_graph(rules, rule_seq)
                robot = build_normalized_robot(graph)
                champions.append({
                    "Champion_ID": f"{terrain_orig}_{algo_name}_S{s_idx + 1}",
                    "Origin_Terrain": terrain_orig,
                    "Origin_Group": f"{terrain_orig} ({algo_name})",
                    "Algo": algo_name,
                    "Seed": f"Seed {s_idx + 1}",
                    "Rule_Seq": rule_seq,
                    "Robot_Obj": robot,
                    "Opt_Seed": opt_seed,
                    "Train_Max_Reward": float(best_row["reward"]),
                    "Anatomy": get_anatomy_label(rule_seq),
                    "CSV_Source": csv_path,
                })
    return champions


def main():
    parser = argparse.ArgumentParser(description="Evaluate open-loop CMA-ES champions across 6 terrains and 8 unseen seeds.")
    parser.add_argument("--logs-dir", type=Path, default=LOGS_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV_OUT)
    parser.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8))
    args = parser.parse_args()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    rules = [rd.create_rule_from_graph(g) for g in rd.load_graphs(str(GRAMMAR_FILE))]
    champions = discover_champions(args.logs_dir, rules)
    task_objects = {name: cls() for name, cls in build_test_terrains().items()}

    print(f"Loaded {len(champions)} open-loop champions (threads={args.threads}).")
    if args.out_csv.exists():
        df_cache = pd.read_csv(args.out_csv)
        completed = set(zip(df_cache["Champion_ID"], df_cache["Test_Terrain"], df_cache["Eval_Seed"].astype(int)))
        print(f"Resuming from {args.out_csv}: {len(completed)} evaluations already cached.")
    else:
        completed = set()

    total_new = 0
    for pass_idx, seed_val in enumerate(EVAL_SEEDS, start=1):
        print(f"[Pass {pass_idx}/{len(EVAL_SEEDS)}] Eval_Seed={seed_val} (open-loop)")
        for champ in champions:
            for test_name, task_obj in task_objects.items():
                key = (champ["Champion_ID"], test_name, int(seed_val))
                if key in completed:
                    continue
                _, score = simulate_openloop(champ["Robot_Obj"], task_obj, int(seed_val), args.threads)
                if score is None:
                    print(f"  [skip] Self-collision: {champ['Champion_ID']} on {test_name}")
                    continue
                row = pd.DataFrame([{
                    "Champion_ID": champ["Champion_ID"],
                    "Origin_Terrain": champ["Origin_Terrain"],
                    "Origin_Group": champ["Origin_Group"],
                    "Algo": champ["Algo"],
                    "Seed": champ["Seed"],
                    "Anatomy": champ["Anatomy"],
                    "Train_Max_Reward": champ["Train_Max_Reward"],
                    "Test_Terrain": test_name,
                    "Seed_Type": "RandomEval",
                    "Eval_Seed": int(seed_val),
                    "Test_Reward": float(score),
                    "Transfer_Status": "Home (Native)" if champ["Origin_Terrain"] == test_name else "Foreign (Transfer)",
                    "Rule_Seq": str(champ["Rule_Seq"]),
                }])
                row.to_csv(args.out_csv, mode="a", header=not args.out_csv.exists(), index=False)
                completed.add(key)
                total_new += 1
                print(f"  {champ['Champion_ID']} -> {test_name}: {float(score):.3f}")

    print(f"Finished open-loop transfer evaluation ({total_new} new rows written to {args.out_csv}).")
    print("Run scripts/make_paper_figures.py to regenerate figures from the updated summary CSV.")


if __name__ == "__main__":
    main()
