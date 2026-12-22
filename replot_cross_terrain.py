import os
import sys
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns

# ==============================================================================
# CONFIGURATION (utilisable sur Open-Loop par défaut, ou en passant un autre CSV)
# ==============================================================================
CSV_FILE = sys.argv[1] if len(sys.argv) > 1 else "results_cross_terrain_transfer_openloop.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "plots_supervisor_analysis_openloop"
BASELINE = 4.0  # Score d'un robot quasi-stationnaire dans RoboGrammar

ORIGIN_ORDER = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench"]
TEST_ORDER   = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench", "Flat"]
ALGO_ORDER   = ["GHS", "MCTS"]

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_FILE)
if "Seed_Type" in df.columns:
    df = df[df["Seed_Type"] == "RandomEval"].copy()

n_seeds = df["Eval_Seed"].nunique()
print(f"📂 Chargé : {CSV_FILE} ({len(df)} lignes | {df['Champion_ID'].nunique()} champions | {n_seeds} eval seeds)")

desired_rows = [f"{t} ({a})" for t in ORIGIN_ORDER for a in ALGO_ORDER]


def align_pivot(pivot_df):
    rows = [r for r in desired_rows if r in pivot_df.index]
    cols = [c for c in TEST_ORDER if c in pivot_df.columns]
    return pivot_df.loc[rows, cols]


def add_native_boxes(ax, pivot_df, color="black", lw=2.8):
    """Encadre les cellules natives (Origin_Terrain == Test_Terrain) sur la diagonale."""
    row_labels = list(pivot_df.index)
    col_labels = list(pivot_df.columns)
    for c_idx, terrain in enumerate(col_labels):
        matching_rows = [r_idx for r_idx, r_lbl in enumerate(row_labels) if r_lbl.startswith(f"{terrain} (")]
        if matching_rows:
            r_start = min(matching_rows)
            r_height = max(matching_rows) - r_start + 1
            ax.add_patch(Rectangle((c_idx, r_start), 1, r_height, fill=False, edgecolor=color, lw=lw, zorder=10))


def compute_net_gain_pct(pivot_raw):
    """Normalise la progression nette (reward - BASELINE) en % du meilleur groupe par terrain."""
    net = (pivot_raw - BASELINE).clip(lower=0.0)
    return net.apply(lambda col: (col / col.max()) * 100.0 if col.max() > 0 else col, axis=0)


# ==============================================================================
# FIGURE 1 : HEATMAPS ALIGNÉES (SCORE BRUT + GAIN NET NORMALISÉ)
# ==============================================================================
sns.set_theme(style="whitegrid", context="talk")

pivot_raw = align_pivot(
    df.pivot_table(index="Origin_Group", columns="Test_Terrain", values="Test_Reward", aggfunc="mean")
)
pivot_net_pct = compute_net_gain_pct(pivot_raw)

fig, axes = plt.subplots(1, 2, figsize=(24, 9.5))

sns.heatmap(
    pivot_raw, annot=True, fmt=".2f", cmap="YlGnBu",
    cbar_kws={"label": "Mean Reward"}, ax=axes[0], linewidths=0.8, linecolor="#444444"
)
add_native_boxes(axes[0], pivot_raw, color="#e74c3c", lw=3.0)
axes[0].set_title(
    f"1A. Cross-Terrain Transfer Matrix — Mean Reward ({n_seeds} seeds)\n"
    "(Red boxes = Native terrain | Row = Trained | Col = Tested)",
    fontweight="bold", fontsize=14
)
axes[0].set_xlabel("Test Terrain", fontweight="bold")
axes[0].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold")

sns.heatmap(
    pivot_net_pct, annot=True, fmt=".0f", cmap="RdYlGn", vmin=0, vmax=100,
    cbar_kws={"label": f"% of Best Net Progress (Reward - {BASELINE:.1f})"},
    ax=axes[1], linewidths=0.8, linecolor="#444444"
)
add_native_boxes(axes[1], pivot_net_pct, color="black", lw=3.0)
axes[1].set_title(
    f"1B. Relative Net Progress Above Stationary Baseline ({BASELINE:.1f})\n"
    "(100% = Best Group on Terrain | Black boxes = Native terrain)",
    fontweight="bold", fontsize=14
)
axes[1].set_xlabel("Test Terrain", fontweight="bold")
axes[1].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold")

plt.suptitle("Cross-Terrain Specialization Matrix (Aligned Diagonal & Net Progress)", fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
out1 = os.path.join(OUT_DIR, "Transfer_1_Heatmaps_Aligned_NetGain.png")
plt.savefig(out1, dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 2 : MOYENNE vs POTENTIEL MAX (MEILLEURE SEED CMA-ES PAR CHAMPION)
# ==============================================================================
df_best = (
    df.groupby(["Champion_ID", "Origin_Terrain", "Origin_Group", "Algo", "Test_Terrain"], as_index=False)["Test_Reward"]
    .max()
)
pivot_best_raw = align_pivot(
    df_best.pivot_table(index="Origin_Group", columns="Test_Terrain", values="Test_Reward", aggfunc="mean")
)
pivot_best_pct = compute_net_gain_pct(pivot_best_raw)

fig, axes = plt.subplots(1, 2, figsize=(24, 9.5))

sns.heatmap(
    pivot_best_raw, annot=True, fmt=".2f", cmap="YlGnBu",
    cbar_kws={"label": f"Mean of Best-of-{n_seeds} Reward"}, ax=axes[0], linewidths=0.8, linecolor="#444444"
)
add_native_boxes(axes[0], pivot_best_raw, color="#e74c3c", lw=3.0)
axes[0].set_title(
    f"2A. Morphological Potential — Best-of-{n_seeds} Eval Seeds (Mean Reward)\n"
    "(Filters out unlucky CMA-ES local optima)",
    fontweight="bold", fontsize=14
)
axes[0].set_xlabel("Test Terrain", fontweight="bold")
axes[0].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold")

sns.heatmap(
    pivot_best_pct, annot=True, fmt=".0f", cmap="RdYlGn", vmin=0, vmax=100,
    cbar_kws={"label": f"% of Best Net Progress (Best-of-{n_seeds} - {BASELINE:.1f})"},
    ax=axes[1], linewidths=0.8, linecolor="#444444"
)
add_native_boxes(axes[1], pivot_best_pct, color="black", lw=3.0)
axes[1].set_title(
    f"2B. Relative Net Progress — Best-of-{n_seeds} Eval Seeds\n"
    "(100% = Best Group on Terrain | Black boxes = Native terrain)",
    fontweight="bold", fontsize=14
)
axes[1].set_xlabel("Test Terrain", fontweight="bold")
axes[1].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold")

plt.suptitle("True Morphological Potential (Removing CMA-ES Seed Variance)", fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
out2 = os.path.join(OUT_DIR, "Transfer_2_Heatmaps_BestOfSeeds.png")
plt.savefig(out2, dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 3 : BARPLOTS ZOOMÉS (ORIGINE, ANATOMIE, HOME VS FOREIGN)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(26, 7.5))
y_min = max(3.9, float(df["Test_Reward"].quantile(0.02)) - 0.08)
y_max = float(df["Test_Reward"].max()) + 0.08

sns.barplot(
    ax=axes[0], data=df, x="Test_Terrain", y="Test_Reward", hue="Origin_Terrain",
    order=TEST_ORDER, hue_order=ORIGIN_ORDER, capsize=.06, edgecolor="black", palette="Set2"
)
axes[0].set_ylim(y_min, y_max)
axes[0].set_title("3A. Score by Training Origin", fontweight="bold", fontsize=14)
axes[0].set_xlabel("Test Terrain", fontweight="bold")
axes[0].set_ylabel("Mean Reward", fontweight="bold")
axes[0].tick_params(axis="x", rotation=20)
axes[0].legend(title="Trained On:", fontsize=9, frameon=True)

sns.barplot(
    ax=axes[1], data=df, x="Test_Terrain", y="Test_Reward", hue="Anatomy",
    order=TEST_ORDER, capsize=.06, edgecolor="black", palette="Set1"
)
axes[1].set_ylim(y_min, y_max)
axes[1].set_title("3B. Score by Physical Anatomy", fontweight="bold", fontsize=14)
axes[1].set_xlabel("Test Terrain", fontweight="bold")
axes[1].set_ylabel("Mean Reward", fontweight="bold")
axes[1].tick_params(axis="x", rotation=20)
axes[1].legend(title="Anatomy:", fontsize=9, frameon=True)

df_non_flat = df[df["Test_Terrain"] != "Flat"]
sns.barplot(
    ax=axes[2], data=df_non_flat, x="Test_Terrain", y="Test_Reward", hue="Transfer_Status",
    order=ORIGIN_ORDER, hue_order=["Home (Native)", "Foreign (Transfer)"],
    palette={"Home (Native)": "#27ae60", "Foreign (Transfer)": "#e74c3c"}, capsize=.08, edgecolor="black"
)
axes[2].set_ylim(y_min, y_max)
axes[2].set_title("3C. Native (Home) vs Foreign Champions", fontweight="bold", fontsize=14)
axes[2].set_xlabel("Test Terrain", fontweight="bold")
axes[2].set_ylabel("Mean Reward", fontweight="bold")
axes[2].tick_params(axis="x", rotation=20)
axes[2].legend(title="Champion Status:", fontsize=9.5, frameon=True)

plt.suptitle(f"Morphological Specialization Summary ({n_seeds} Eval Seeds)", fontsize=18, fontweight="bold", y=1.03)
plt.tight_layout()
out3 = os.path.join(OUT_DIR, "Transfer_3_Barplots_Zoomed.png")
plt.savefig(out3, dpi=300, bbox_inches="tight")
plt.close()

# Résumé console Home vs Foreign
print("\n📊 Avantage Natif (Home vs Foreign) par terrain :")
for t in ORIGIN_ORDER:
    sub = df[df["Test_Terrain"] == t]
    h = sub[sub["Transfer_Status"] == "Home (Native)"]["Test_Reward"].mean()
    f = sub[sub["Transfer_Status"] == "Foreign (Transfer)"]["Test_Reward"].mean()
    print(f"   - {t:13s} : Home = {h:.3f} | Foreign = {f:.3f} | Delta = {h - f:+.3f}")

print(f"\n✅ Plots générés :\n   - {out1}\n   - {out2}\n   - {out3}")