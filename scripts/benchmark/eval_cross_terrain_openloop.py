import os
import sys
import glob
import ast

# Configuration automatique des chemins RoboGrammar (plus besoin de PYTHONPATH !)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", os.path.join(BASE_DIR, "data"))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "examples"))
sys.path.insert(0, os.path.join(BASE_DIR, "examples/design_search"))

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import pyrobotdesign as rd
import tasks
try:
    from design_search import make_graph, build_normalized_robot
except ImportError:
    try:
        from viewer import make_graph, build_normalized_robot
    except ImportError:
        from design_search.design_search import make_graph, build_normalized_robot

from openloop_eval import simulate_openloop

# ==============================================================================
# 1. CONFIGURATION GLOBALE (MATRICE 5 TERRAINS D'ORIGINE x 6 TERRAINS DE TEST)
# ==============================================================================
GRAMMAR_FILE = "data/designs/grammar_apr30.dot"
OUT_DIR = "plots_supervisor_analysis_openloop"
CSV_CACHE_FILE = "results_cross_terrain_transfer_openloop.csv"

# 1 tour complet = 30 champions x 6 terrains = 180 évaluations (~1h05 par tour sur infinity).
# Les graphiques sont mis à jour automatiquement à la fin de chaque seed !
EVAL_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108]

# 32 threads = 1 seule vague exacte pour DEFAULT_POP = 32 dans sep-CMA-ES
N_THREADS = min(32, os.cpu_count() or 8)

ACTIVE_ORIGIN_TERRAINS = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench"]
ACTIVE_TEST_TERRAINS   = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench", "Flat"]

TRAINING_LOG_PATTERNS = {
    "LowTunnel": {
        "GHS":  ["logs_ghs_openloop_lowtunnel_seed1", "logs_ghs_openloop_lowtunnel_seed2", "logs_ghs_openloop_lowtunnel_seed3"],
        "MCTS": ["logs_mcts_openloop_lowtunnel_seed1", "logs_mcts_openloop_lowtunnel_seed2", "logs_mcts_openloop_lowtunnel_seed3"],
    },
    "Wall": {
        "GHS":  ["logs_ghs_openloop_wall_seed1", "logs_ghs_openloop_wall_seed2", "logs_ghs_openloop_wall_seed3"],
        "MCTS": ["logs_mcts_openloop_wall_seed1", "logs_mcts_openloop_wall_seed2", "logs_mcts_openloop_wall_seed3"],
    },
    "Step": {
        "GHS":  ["logs_ghs_openloop_newstep2_seed1", "logs_ghs_openloop_newstep2_seed2", "logs_ghs_openloop_newstep2_seed3"],
        "MCTS": ["logs_mcts_openloop_newstep2_seed1", "logs_mcts_openloop_newstep2_seed2", "logs_mcts_openloop_newstep2_seed3"],
    },
    "Gap": {
        "GHS":  ["logs_ghs_openloop_gap_seed1", "logs_ghs_openloop_gap_seed2", "logs_ghs_openloop_gap_seed3"],
        "MCTS": ["logs_mcts_openloop_gap_seed1", "logs_mcts_openloop_gap_seed2", "logs_mcts_openloop_gap_seed3"],
    },
    "NarrowTrench": {
        "GHS":  ["logs_ghs_openloop_trench_seed1", "logs_ghs_openloop_trench_seed2", "logs_ghs_openloop_trench_seed3"],
        "MCTS": ["logs_mcts_openloop_trench_seed1", "logs_mcts_openloop_trench_seed2", "logs_mcts_openloop_trench_seed3"],
    },
}


def build_test_terrains():
    all_t = {}
    if hasattr(tasks, "LowTunnelTerrainTask"):
        all_t["LowTunnel"] = tasks.LowTunnelTerrainTask
    if hasattr(tasks, "WallTerrainTask"):
        all_t["Wall"] = tasks.WallTerrainTask
    if hasattr(tasks, "NewSteppedTerrainTask2"):
        all_t["Step"] = tasks.NewSteppedTerrainTask2
    elif hasattr(tasks, "UpwardSteppedTerrainTask"):
        all_t["Step"] = tasks.UpwardSteppedTerrainTask
    elif hasattr(tasks, "SteppedTerrainTask"):
        all_t["Step"] = tasks.SteppedTerrainTask
    if hasattr(tasks, "GapTerrainTask"):
        all_t["Gap"] = tasks.GapTerrainTask
    if hasattr(tasks, "NarrowTrenchTerrainTask"):
        all_t["NarrowTrench"] = tasks.NarrowTrenchTerrainTask
    if hasattr(tasks, "FlatTerrainTask"):
        all_t["Flat"] = tasks.FlatTerrainTask
    return {k: v for k, v in all_t.items() if k in ACTIVE_TEST_TERRAINS}


os.makedirs(OUT_DIR, exist_ok=True)
graphs = rd.load_graphs(GRAMMAR_FILE)
rules = [rd.create_rule_from_graph(g) for g in graphs]

# ==============================================================================
# 2. DÉTECTION AUTOMATIQUE DES CHAMPIONS TERMINÉS
# ==============================================================================
def find_csv_in_folder(folder_name):
    base_dirs = [".", os.path.expanduser("~/RoboGrammar"), "/home/ashvin/RoboGrammar"]
    for b in base_dirs:
        full_p = os.path.join(b, folder_name)
        if os.path.exists(full_p):
            csvs = [
                p for p in glob.glob(os.path.join(full_p, "**", "*.csv"), recursive=True)
                if "all_top" not in p and "percentiles" not in p
            ]
            if csvs:
                return sorted(csvs)[-1]
    return None


def get_anatomy_label(rule_seq):
    n_pairs = rule_seq.count(2)
    n_empty = rule_seq.count(3)
    if n_pairs == 0:
        return "0-Limb Snake"
    elif n_pairs == 1 and n_empty == 0:
        return "2-Limb Biped"
    elif n_pairs == 1 and n_empty >= 1:
        return "2-Limb + Tail"
    elif n_pairs == 2:
        return "4-Limb Salamander"
    else:
        return f"{n_pairs * 2}-Limb Multi"


def discover_active_champions():
    champions = []
    for terrain_orig in ACTIVE_ORIGIN_TERRAINS:
        if terrain_orig not in TRAINING_LOG_PATTERNS:
            continue
        algo_map = TRAINING_LOG_PATTERNS[terrain_orig]
        for algo_name, folder_list in algo_map.items():
            for s_idx, folder in enumerate(folder_list):
                csv_path = find_csv_in_folder(folder)
                if not csv_path:
                    print(f"⚠️ Dossier absent pour l'instant : {folder}")
                    continue
                try:
                    df = pd.read_csv(csv_path)
                    df.columns = df.columns.str.strip()
                    if "result" in df.columns:
                        df.rename(columns={"result": "reward"}, inplace=True)
                    df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
                    min_rows = 1990 if algo_name == "GHS" else 2990
                    if len(df) < min_rows:
                        print(f"⏳ Run incomplet ({len(df)}/{min_rows} lignes) ignoré : {csv_path}")
                        continue
                    best_row = df.loc[df["reward"].idxmax()]
                    rule_seq = ast.literal_eval(str(best_row["rule_seq"]))
                    opt_seed = int(best_row["opt_seed"]) if "opt_seed" in best_row and pd.notna(best_row["opt_seed"]) else 0
                    train_rew = float(best_row["reward"])

                    champ_id = f"{terrain_orig}_{algo_name}_S{s_idx + 1}"
                    graph = make_graph(rules, rule_seq)
                    robot = build_normalized_robot(graph)
                    champions.append({
                        "Champion_ID": champ_id,
                        "Origin_Terrain": terrain_orig,
                        "Origin_Group": f"{terrain_orig} ({algo_name})",
                        "Algo": algo_name,
                        "Seed": f"Seed {s_idx + 1}",
                        "Rule_Seq": rule_seq,
                        "Robot_Obj": robot,
                        "Opt_Seed": opt_seed,
                        "Train_Max_Reward": train_rew,
                        "Anatomy": get_anatomy_label(rule_seq),
                        "CSV_Source": csv_path,
                    })
                except Exception as e:
                    print(f"⚠️ Erreur sur {csv_path}: {e}")
    return champions

# ==============================================================================
# 3. GÉNÉRATION DES PLOTS (MISE À JOUR APRÈS CHAQUE SEED)
# ==============================================================================
def generate_all_plots():
    if not os.path.exists(CSV_CACHE_FILE):
        return
    df_all = pd.read_csv(CSV_CACHE_FILE)
    df_rand = df_all[df_all["Seed_Type"] == "RandomEval"].copy()
    if df_rand.empty:
        return

    df_summary = df_rand.groupby(["Origin_Terrain", "Algo", "Test_Terrain"])["Test_Reward"].agg(["count", "mean", "std"]).reset_index()
    df_summary.to_csv(f"{OUT_DIR}/summary_cross_terrain_matrix_openloop.csv", index=False)

    sns.set_theme(style="whitegrid", context="talk")

    fig, axes = plt.subplots(1, 2, figsize=(24, 9))
    pivot_raw = df_rand.pivot_table(index="Origin_Group", columns="Test_Terrain", values="Test_Reward", aggfunc="mean")
    cols_order = [c for c in ACTIVE_TEST_TERRAINS if c in pivot_raw.columns]
    pivot_raw = pivot_raw[cols_order]

    sns.heatmap(pivot_raw, annot=True, fmt=".2f", cmap="YlGnBu", cbar_kws={"label": "Mean Reward (Open-Loop)"}, ax=axes[0], linewidths=1, linecolor="black")
    axes[0].set_title("1A. Cross-Terrain Transfer Matrix — Open-Loop (Mean Reward)\n(Row = Where Trained | Col = Where Tested)", fontweight="bold", fontsize=14)
    axes[0].set_xlabel("Test Terrain", fontweight="bold")
    axes[0].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold")

    pivot_norm = pivot_raw.apply(lambda col: (col / col.max()) * 100.0 if col.max() > 0 else col, axis=0)
    sns.heatmap(pivot_norm, annot=True, fmt=".1f", cmap="RdYlGn", vmin=50, vmax=100, cbar_kws={"label": "% of Terrain Best Score"}, ax=axes[1], linewidths=1, linecolor="black")
    axes[1].set_title("1B. Normalized Specialization — Open-Loop (% of Best Group per Terrain)\n(100% = Best Adapted Group on That Specific Terrain)", fontweight="bold", fontsize=14)
    axes[1].set_xlabel("Test Terrain", fontweight="bold")
    axes[1].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold")

    plt.suptitle("Cross-Terrain Specialization Matrix (Open-Loop CMA-ES): Are Champions Adapted to Their Environment?", fontsize=18, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/Transfer_1_Heatmaps_Raw_And_Normalized_OpenLoop.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(26, 7.5))

    sns.barplot(ax=axes[0], data=df_rand, x="Test_Terrain", y="Test_Reward", hue="Origin_Terrain", capsize=.06, edgecolor="black", palette="Set2")
    axes[0].set_title("2A. Score by Training Origin (Open-Loop)", fontweight="bold", fontsize=14)
    axes[0].set_xlabel("Test Terrain", fontweight="bold")
    axes[0].set_ylabel("Mean Reward", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(title="Trained On:", fontsize=9, frameon=True)

    sns.barplot(ax=axes[1], data=df_rand, x="Test_Terrain", y="Test_Reward", hue="Anatomy", capsize=.06, edgecolor="black", palette="Set1")
    axes[1].set_title("2B. Score by Physical Anatomy (Open-Loop)\n(Salamander vs Biped/Triped)", fontweight="bold", fontsize=14)
    axes[1].set_xlabel("Test Terrain", fontweight="bold")
    axes[1].set_ylabel("Mean Reward", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(title="Anatomy:", fontsize=9, frameon=True)

    df_non_flat = df_rand[df_rand["Test_Terrain"] != "Flat"]
    if not df_non_flat.empty:
        sns.barplot(
            ax=axes[2], data=df_non_flat, x="Test_Terrain", y="Test_Reward", hue="Transfer_Status",
            palette={"Home (Native)": "#27ae60", "Foreign (Transfer)": "#e74c3c"}, capsize=.08, edgecolor="black"
        )
        axes[2].set_title("2C. Native (Home) vs Foreign Champions (Open-Loop)\n(Gap = Degree of Environment Specialization)", fontweight="bold", fontsize=14)
        axes[2].set_xlabel("Test Terrain", fontweight="bold")
        axes[2].set_ylabel("Mean Reward", fontweight="bold")
        axes[2].tick_params(axis="x", rotation=20)
        axes[2].legend(title="Champion Status:", fontsize=9.5, frameon=True)

    plt.suptitle("Morphological Specialization (Open-Loop CMA-ES): Origin vs Anatomy vs Native Advantage", fontsize=18, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/Transfer_2_Barplots_By_Origin_And_Anatomy_OpenLoop.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Graphiques et CSV résumé mis à jour dans '{OUT_DIR}/' !")

# ==============================================================================
# 4. BOUCLE PRINCIPALE ORDONNÉE SEED PAR SEED
# ==============================================================================
champions_list = discover_active_champions()
test_terrains_cls = build_test_terrains()
task_objects = {t_name: t_cls() for t_name, t_cls in test_terrains_cls.items()}

print(f"\n✅ {len(champions_list)} Champions Open-Loop détectés et prêts (N_THREADS = {N_THREADS}) :")
for c in champions_list:
    print(f"   - {c['Champion_ID']:22s} | {c['Anatomy']:17s} | Train Max = {c['Train_Max_Reward']:.2f} | ({c['CSV_Source']})")

if os.path.exists(CSV_CACHE_FILE):
    df_cache = pd.read_csv(CSV_CACHE_FILE)
    completed_keys = set(zip(df_cache["Champion_ID"], df_cache["Test_Terrain"], df_cache["Eval_Seed"].astype(int)))
    print(f"📂 Cache '{CSV_CACHE_FILE}' trouvé : {len(completed_keys)} évaluations déjà enregistrées (seront sautées).")
else:
    completed_keys = set()

total_new = 0
for pass_idx, s_val in enumerate(EVAL_SEEDS, start=1):
    print("\n======================================================================")
    print(f"🔄 DÉBUT DU TOUR DE SEED {pass_idx}/{len(EVAL_SEEDS)} (Eval_Seed = {s_val} | Open-Loop)")
    print("======================================================================")

    for champ in champions_list:
        champ_id = champ["Champion_ID"]
        robot = champ["Robot_Obj"]

        for test_t_name, task_obj in task_objects.items():
            key = (champ_id, test_t_name, int(s_val))
            if key in completed_keys:
                continue

            print(f"⏳ [Tour {pass_idx}/{len(EVAL_SEEDS)} | Seed {s_val}] {champ_id} ({champ['Anatomy']}) -> [{test_t_name}]...")
            _, score = simulate_openloop(robot, task_obj, int(s_val), N_THREADS)

            if score is None:
                print(f"   ⚠️ Auto-collision détectée pour {champ_id} sur {test_t_name}, ignoré.")
                continue

            new_row = pd.DataFrame([{
                "Champion_ID": champ_id,
                "Origin_Terrain": champ["Origin_Terrain"],
                "Origin_Group": champ["Origin_Group"],
                "Algo": champ["Algo"],
                "Seed": champ["Seed"],
                "Anatomy": champ["Anatomy"],
                "Train_Max_Reward": champ["Train_Max_Reward"],
                "Test_Terrain": test_t_name,
                "Seed_Type": "RandomEval",
                "Eval_Seed": int(s_val),
                "Test_Reward": float(score),
                "Transfer_Status": "Home (Native)" if champ["Origin_Terrain"] == test_t_name else "Foreign (Transfer)",
                "Rule_Seq": str(champ["Rule_Seq"]),
            }])

            write_header = not os.path.exists(CSV_CACHE_FILE)
            new_row.to_csv(CSV_CACHE_FILE, mode="a", header=write_header, index=False)
            completed_keys.add(key)
            total_new += 1
            print(f"   ✔️ Score = {float(score):.3f} (Total ajoutés : {total_new})")

    generate_all_plots()

print(f"\n🎉 Toutes les passes Open-Loop sont terminées ({total_new} nouvelles évaluations ajoutées) !")
generate_all_plots()