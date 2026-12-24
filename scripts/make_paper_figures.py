#!/usr/bin/env python3
"""Generate all Part 1 (RoboGrammar) report figures as vector PDFs in unified Sans-Serif style."""

from __future__ import annotations

import argparse
import ast
import glob
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", str(REPO_ROOT / "data"))

for p in (
    REPO_ROOT / "build/examples/python_bindings",
    REPO_ROOT,
    REPO_ROOT / "examples",
    REPO_ROOT / "examples/design_search",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pyrobotdesign as rd

try:
    from design_search import build_normalized_robot, make_graph
except ImportError:
    from design_search.design_search import build_normalized_robot, make_graph

GRAMMAR_FILE = REPO_ROOT / "data/designs/grammar_apr30.dot"
LOGS_MPC = REPO_ROOT / "results/logs/mpc"
LOGS_OL = REPO_ROOT / "results/logs/openloop"
CROSS_MPC_CSV = REPO_ROOT / "results/summaries/results_cross_terrain_transfer.csv"
CROSS_OL_CSV = REPO_ROOT / "results/summaries/results_cross_terrain_transfer_openloop.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "results/figures"

TEXTWIDTH_IN = 6.50
FAIR_BUDGET = 2000
TERRAIN_ORDER = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench"]
TEST_TERRAIN_ORDER = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench", "Flat"]
OPEN_TERRAINS = ["LowTunnel", "Wall", "Gap", "Flat"]
ALGO_ORDER = ["GHS", "MCTS"]
GROUP_ORDER = [f"{t} ({a})" for t in TERRAIN_ORDER for a in ALGO_ORDER]
BIN_ORDER = ["0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000"]

# Unified colorblind-friendly semantic palette shared with Part 2 & Fig. 1
C_MPC = "#5B4B8A"       # Indigo (Closed-Loop MPPI-MPC)
C_OL = "#D9822B"        # Amber/Ochre (Open-Loop CMA-ES)
C_GHS = "#2A9D8F"       # Teal (GHS)
C_MCTS = "#356899"      # Slate Blue (MCTS)
C_CLONE = "#C44E52"     # Muted Red (Clones / warning)
C_GREY = "#8C8C8C"      # Neutral / reference
C_INK = "#222222"       # Primary text
C_SPINE = "#333333"     # Axis borders
C_GRID = "#CCCCCC"      # Light grid

PALETTE_ALGO = {"GHS": C_GHS, "MCTS": C_MCTS}
PAL_CTRL = {"Closed-Loop (MPC)": C_MPC, "Open-Loop (CMA-ES)": C_OL}
PALETTE_TERRAIN = {
    "LowTunnel": "#4E79A7",
    "Wall": "#D9822B",
    "Step": "#2A9D8F",
    "Gap": "#B5A642",
    "NarrowTrench": "#8E4B7A",
    "Flat": "#6C7A89",
}

MPC_FOLDERS = {
    "LowTunnel": {
        "GHS": ["logs_ghs_custom_seed1", "logs_ghs_custom_seed2", "logs_ghs_custom_seed3"],
        "MCTS": ["logs_mcts_custom_seed1", "logs_mcts_custom_seed2", "logs_mcts_custom_seed3"],
    },
    "Wall": {
        "GHS": ["logs_ghs_wall_seed1", "logs_ghs_wall_seed2", "logs_ghs_wall_seed3"],
        "MCTS": ["logs_mcts_wall_seed1", "logs_mcts_wall_seed2", "logs_mcts_wall_seed3"],
    },
    "Step": {
        "GHS": ["logs_ghs_step_seed1", "logs_ghs_step_seed2", "logs_ghs_step_seed3"],
        "MCTS": ["logs_mcts_step_seed1", "logs_mcts_step_seed2", "logs_mcts_step_seed3"],
    },
    "Gap": {
        "GHS": ["logs_ghs_gap_seed1", "logs_ghs_gap_seed2", "logs_ghs_gap_seed3"],
        "MCTS": ["logs_mcts_gap_seed1", "logs_mcts_gap_seed2", "logs_mcts_gap_seed3"],
    },
    "NarrowTrench": {
        "GHS": ["logs_ghs_trench_seed1", "logs_ghs_trench_seed2", "logs_ghs_trench_seed3"],
        "MCTS": ["logs_mcts_trench_seed1", "logs_mcts_trench_seed2", "logs_mcts_trench_seed3"],
    },
}

OPENLOOP_FOLDERS = {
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


def configure_style(base_pt: float = 7.5):
    """Apply the unified Sans-Serif publication style matching Part 2."""
    sns.reset_orig()
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": base_pt,
        "axes.titlesize": base_pt + 0.8,
        "axes.titleweight": "semibold",
        "axes.titlepad": 4.5,
        "axes.labelsize": base_pt + 0.3,
        "axes.labelweight": "normal",
        "axes.labelpad": 3.0,
        "xtick.labelsize": base_pt - 0.3,
        "ytick.labelsize": base_pt - 0.3,
        "legend.fontsize": base_pt - 0.4,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 0.9,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": C_GRID,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.22,
        "xtick.color": C_SPINE,
        "ytick.color": C_SPINE,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
    })


def clean_axes(axes, grid_axis: str = "y"):
    arr = np.atleast_1d(axes).ravel()
    for ax in arr:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(C_SPINE)
        ax.spines["bottom"].set_color(C_SPINE)
        ax.spines["left"].set_linewidth(0.7)
        ax.spines["bottom"].set_linewidth(0.7)
        if grid_axis == "none":
            ax.grid(False)
        else:
            ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.5, alpha=0.22)
        ax.set_axisbelow(True)


def quat_to_rotmat(q):
    if hasattr(q, "w") and hasattr(q, "x"):
        w = float(q.w() if callable(q.w) else q.w)
        x = float(q.x() if callable(q.x) else q.x)
        y = float(q.y() if callable(q.y) else q.y)
        z = float(q.z() if callable(q.z) else q.z)
    elif hasattr(q, "coeffs"):
        c = q.coeffs()
        x, y, z, w = float(c[0]), float(c[1]), float(c[2]), float(c[3])
    else:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-8:
        return np.eye(3)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def compute_3d_kinematics(robot):
    n_links = len(robot.links)
    p_start = np.zeros((n_links, 3))
    p_end = np.zeros((n_links, 3))
    r_world = [np.eye(3) for _ in range(n_links)]
    mirror_state = [False] * n_links
    m_reflect = np.diag([1.0, 1.0, -1.0])
    is_spine_arr = [abs(float(l.radius) - 0.045) < 1e-3 for l in robot.links]
    fk_links = []
    for i, link in enumerate(robot.links):
        p_idx = int(link.parent)
        r_loc = quat_to_rotmat(link.joint_rot)
        link_mirror_flag = bool(getattr(link, "mirror", False))
        if p_idx < 0:
            p_start[i], r_world[i], mirror_state[i] = np.zeros(3), r_loc, link_mirror_flag
        else:
            if mirror_state[p_idx]:
                r_loc = m_reflect @ r_loc @ m_reflect
            mirror_state[i] = mirror_state[p_idx] ^ link_mirror_flag
            parent_dir = r_world[p_idx] @ np.array([1.0, 0.0, 0.0])
            j_pos = float(link.joint_pos)
            if not is_spine_arr[i] and is_spine_arr[p_idx]:
                j_pos = np.clip(j_pos, 0.42, 0.62)
            p_start[i] = p_start[p_idx] + j_pos * float(robot.links[p_idx].length) * parent_dir
            r_world[i] = r_world[p_idx] @ r_loc
        my_len = float(link.length)
        p_end[i] = p_start[i] + my_len * (r_world[i] @ np.array([1.0, 0.0, 0.0]))
        loc_axis = np.array([float(link.joint_axis[0]), float(link.joint_axis[1]), float(link.joint_axis[2])])
        if p_idx >= 0 and mirror_state[p_idx]:
            loc_axis = m_reflect @ loc_axis
        fk_links.append({
            "idx": i,
            "parent": p_idx,
            "p_start": p_start[i].copy(),
            "p_end": p_end[i].copy(),
            "length": my_len,
            "radius": float(link.radius),
            "is_spine": is_spine_arr[i],
            "joint_type": str(link.joint_type).split(".")[-1],
            "world_axis": np.abs(r_world[i] @ loc_axis),
            "joint_rgb": (float(link.joint_color[0]), float(link.joint_color[1]), float(link.joint_color[2])),
        })
    return fk_links


def classify_anatomy(n_pairs: int, n_segs: int) -> str:
    if n_pairs == 0:
        return "0-Limb Snake"
    if n_pairs == 1 and n_segs == 1:
        return "2-Limb Biped"
    if n_pairs == 1:
        return "2-Limb + Tail"
    if n_pairs == 2:
        return "4-Limb Salamander"
    return f"{n_pairs * 2}-Limb Multi"


def classify_archetype(n_pairs: int, n_segs: int) -> str:
    if n_pairs == 0:
        return "0-Limb (Snake/Static)"
    if n_pairs == 1 and n_segs == 1:
        return "2-Limb Biped (1 Seg)"
    if n_pairs == 1:
        return "2-Limb + Tail (2+ Segs)"
    return "4+ Limbs (Salamander)"


def _extract_worker(rules, rule_seq, cache):
    t_seq = tuple(rule_seq)
    if t_seq in cache:
        return cache[t_seq]
    graph = make_graph(rules, list(rule_seq))
    robot = build_normalized_robot(graph)
    fk_links = compute_3d_kinematics(robot)

    children_map = {i: [] for i in range(len(robot.links))}
    for idx, link in enumerate(robot.links):
        if link.parent >= 0:
            children_map[link.parent].append(idx)

    spine_indices, curr = [], 0
    while curr is not None and curr < len(robot.links):
        spine_indices.append(curr)
        curr = next((ch for ch in children_map[curr] if abs(robot.links[ch].radius - 0.045) < 1e-3), None)

    body_plan_struct, world_dof, leg_lengths, leg_positions = [], np.zeros(3), [], []
    n_leg_pairs, n_segs = 0, len(spine_indices)
    for seg_pos_idx, s_idx in enumerate(spine_indices):
        fk_s = fk_links[s_idx]
        if s_idx == 0:
            sj_sig = "HEAD"
        else:
            wax = np.round(fk_s["world_axis"], 2)
            sj_sig = f"BJ({fk_s['joint_type']}:{wax[0]:.0f},{wax[1]:.0f},{wax[2]:.0f})"
            if fk_s["joint_type"] != "FIXED":
                world_dof += wax

        leg_branches = [ch for ch in children_map[s_idx] if abs(robot.links[ch].radius - 0.045) >= 1e-3]
        if not leg_branches:
            leg_chain = ()
        else:
            n_leg_pairs += 1
            leg_positions.append(seg_pos_idx / max(1, n_segs - 1) if n_segs > 1 else 0.5)
            chain_list, curr_l, this_leg_len = [], leg_branches[0], 0.0
            while curr_l is not None:
                fk_l = fk_links[curr_l]
                wax = np.round(fk_l["world_axis"], 2)
                if fk_l["joint_type"] != "FIXED":
                    world_dof += len(leg_branches) * wax
                    this_leg_len += round(fk_l["length"], 3)
                    chain_list.append((f"J({wax[0]:.0f},{wax[1]:.0f},{wax[2]:.0f})", round(fk_l["length"], 3)))
                curr_l = children_map[curr_l][0] if children_map[curr_l] else None
            leg_chain = tuple(chain_list)
            leg_lengths.append(this_leg_len)
        body_plan_struct.append((sj_sig, leg_chain))

    canonical_id = " | ".join(
        f"{sj}->Seg{k}[{'->'.join(f'{j}_L{int(round(l * 100))}cm' for j, l in lc) if lc else 'NoLegs'}]"
        for k, (sj, lc) in enumerate(body_plan_struct)
    )
    exact_dof = sum(1 for it in fk_links if it["idx"] > 0 and it["joint_type"] != "FIXED")
    desc = {
        "n_segments": n_segs,
        "n_leg_pairs": n_leg_pairs,
        "dof_x": float(world_dof[0]),
        "dof_y": float(world_dof[1]),
        "dof_z": float(world_dof[2]),
        "total_dof": int(exact_dof),
        "mean_leg_length": float(np.mean(leg_lengths)) if leg_lengths else 0.0,
        "leg_pos_mean": float(np.mean(leg_positions)) if leg_positions else -0.5,
        "anatomy": classify_anatomy(n_leg_pairs, n_segs),
        "archetype": classify_archetype(n_leg_pairs, n_segs),
    }
    cache[t_seq] = (canonical_id, desc, fk_links)
    return canonical_id, desc, fk_links


def _load_one_run(job):
    ctrl, root_str, terrain, algo, seed_idx, folder = job
    rules = [rd.create_rule_from_graph(g) for g in rd.load_graphs(str(GRAMMAR_FILE))]
    cache = {}
    csvs = [
        p for p in glob.glob(str(Path(root_str) / folder / "**" / "*.csv"), recursive=True)
        if "all_top" not in p and "percentiles" not in p
    ]
    if not csvs:
        raise FileNotFoundError(f"No CSV found under {Path(root_str) / folder}")
    csv_path = sorted(csvs)[-1]
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    if "result" in df.columns:
        df.rename(columns={"result": "reward"}, inplace=True)
    if "iteration" not in df.columns:
        df["iteration"] = np.arange(len(df))
    df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
    df = df.dropna(subset=["reward"]).reset_index(drop=True)

    run_id = f"{ctrl}_{terrain}_{algo}_S{seed_idx}"
    seen = set()
    rows = []
    best_rew = -1e9
    best_info = None
    best_so_far = -1e9
    rew_hist = []

    for _, r in df.iterrows():
        seq = ast.literal_eval(str(r["rule_seq"]))
        cid, desc, fk_links = _extract_worker(rules, seq, cache)
        is_new = cid not in seen
        seen.add(cid)
        it = int(r["iteration"])
        rew = float(r["reward"])
        if rew > best_so_far:
            best_so_far = rew
        rew_hist.append(rew)
        rolling = float(np.mean(rew_hist[-50:]))
        bin_idx = min(it // 500, len(BIN_ORDER) - 1)

        rows.append((
            ctrl, terrain, algo, f"{terrain} ({algo})", f"Seed {seed_idx}", seed_idx, run_id,
            f"{terrain} {algo} S{seed_idx}", it, rew, best_so_far, rolling, len(seq), BIN_ORDER[bin_idx],
            cid, "Unique Morphology (1st Eval)" if is_new else "Repeated Clone (Eval >= 2)", len(seen),
            desc["n_segments"], desc["n_leg_pairs"], desc["dof_x"], desc["dof_y"], desc["dof_z"],
            desc["total_dof"], desc["mean_leg_length"], desc["leg_pos_mean"],
            desc["anatomy"], desc["archetype"],
        ))
        if rew > best_rew:
            best_rew = rew
            best_info = {
                "ctrl": ctrl,
                "terrain": terrain,
                "algo": algo,
                "seed_idx": seed_idx,
                "seed_short": f"S{seed_idx}",
                "run_id": run_id,
                "champ_label": f"{terrain} {algo} S{seed_idx}",
                "reward": rew,
                "total_dof": desc["total_dof"],
                "mean_leg_length": desc["mean_leg_length"],
                "anatomy": desc["anatomy"],
                "fk_links": fk_links,
            }
    return rows, best_info


def draw_robot_2d(ax, fk_links, border_color=C_SPINE, title_text=None, size_mode="atlas"):
    """Render 3D FK robot skeleton using symmetric top-down cavalier projection (head pointing up)."""
    ax.set_facecolor("#F9FAFB")
    ax.grid(True, color="#E5E7EB", linestyle="-", linewidth=0.4, zorder=0)
    if size_mode == "thumb":
        lw_torso, lw_limb, joint_sz, f_sz = 2.6, 1.5, 7, 6.8
    elif size_mode == "mini":
        lw_torso, lw_limb, joint_sz, f_sz = 3.8, 2.2, 11, 6.2
    elif size_mode == "inset":
        lw_torso, lw_limb, joint_sz, f_sz = 4.4, 2.6, 14, 6.5
    else:
        lw_torso, lw_limb, joint_sz, f_sz = 6.2, 3.6, 24, 9.6

    def proj(p):
        wx, wy, wz = float(p[0]), float(p[1]), float(p[2])
        sign_z = 1.0 if wz >= 0 else -1.0
        return wz + sign_z * (-wy) * 0.22, -wx + wy * 0.72

    def draw_capsule(x0, y0, x1, y1, lw, fc, z):
        if size_mode != "thumb":
            ax.plot([x0 + 0.013, x1 + 0.013], [y0 - 0.013, y1 - 0.013],
                    color="#CBD5E1", lw=lw + 1.2, solid_capstyle="round", zorder=z - 1, alpha=0.65)
        ax.plot([x0, x1], [y0, y1], color="#1E293B", lw=lw + 1.1, solid_capstyle="round", zorder=z)
        ax.plot([x0, x1], [y0, y1], color=fc, lw=lw, solid_capstyle="round", zorder=z + 0.1)

    all_x, all_y = [-0.12, 0.12], [-0.12, 0.12]
    for it in fk_links:
        if not it["is_spine"]:
            x0, y0 = proj(it["p_start"])
            x1, y1 = proj(it["p_end"])
            all_x.extend([x0, x1])
            all_y.extend([y0, y1])
            draw_capsule(x0, y0, x1, y1, lw_limb, "#8A94A6", 4.0)

    for it in fk_links:
        if it["is_spine"]:
            x0, y0 = proj(it["p_start"])
            x1, y1 = proj(it["p_end"])
            all_x.extend([x0, x1])
            all_y.extend([y0, y1])
            dx, dy = x1 - x0, y1 - y0
            seg_l = np.hypot(dx, dy)
            if seg_l > 0.08:
                ux, uy = dx / seg_l, dy / seg_l
                x0_s, y0_s = x0 + ux * 0.020, y0 + uy * 0.020
                x1_s, y1_s = x1 - ux * 0.020, y1 - uy * 0.020
            else:
                x0_s, y0_s, x1_s, y1_s = x0, y0, x1, y1
            draw_capsule(x0_s, y0_s, x1_s, y1_s, lw_torso, "#5F6B7A", 5.5)
            if it["idx"] == 0:
                ax.scatter([x0], [y0 + 0.048], marker="^", color="#D64933",
                           s=joint_sz * 1.0, edgecolors="#1E293B", lw=0.55, zorder=11)

    for it in fk_links:
        if it["idx"] == 0 or it["joint_type"] == "FIXED":
            continue
        jx, jy = proj(it["p_start"])
        jc = "#2A9D8F" if it["joint_rgb"][1] > it["joint_rgb"][0] + 0.05 else "#D9822B"
        ax.scatter(
            [jx], [jy], color=jc, marker=("s" if it["is_spine"] else "o"),
            s=(joint_sz * 1.3 if it["is_spine"] else joint_sz * 0.9),
            edgecolors="#1E293B", lw=0.55, zorder=10,
        )

    min_x, max_x = min(all_x) - 0.08, max(all_x) + 0.08
    min_y, max_y = min(all_y) - 0.08, max(all_y) + 0.08
    span = max(max_x - min_x, max_y - min_y)
    mx, my = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    ax.set_xlim(mx - span * 0.54, mx + span * 0.54)
    ax.set_ylim(my - span * 0.54, my + span * 0.54)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(border_color)
        sp.set_linewidth(1.5 if size_mode == "atlas" else (1.0 if size_mode == "thumb" else 1.2))
    if title_text:
        ax.set_title(title_text, fontsize=f_sz, fontweight="semibold",
                     pad=(3.5 if size_mode == "atlas" else 2.2), color=border_color)


def _clip_violin_at_x(ax, b_idx: int, keep: str):
    for coll in ax.collections:
        for path in coll.get_paths():
            verts = path.vertices
            if len(verts) > 0 and (b_idx - 0.55 <= np.mean(verts[:, 0]) <= b_idx + 0.55):
                verts[:, 0] = np.minimum(verts[:, 0], float(b_idx)) if keep == "left" else np.maximum(verts[:, 0], float(b_idx))
    for line in ax.lines:
        xd = np.asarray(line.get_xdata(), dtype=float)
        if len(xd) > 0 and (b_idx - 0.55 <= np.mean(xd) <= b_idx + 0.55) and (np.max(xd) - np.min(xd) < 0.95):
            line.set_xdata(np.minimum(xd, float(b_idx)) if keep == "left" else np.maximum(xd, float(b_idx)))


def plot_half_split_violin(ax, df_in, x_col, y_col, hue_col, order_bins, palette):
    df_plot = df_in.dropna(subset=[x_col, y_col]).copy()
    sns.violinplot(
        ax=ax, data=df_plot, x=x_col, y=y_col, hue=hue_col, hue_order=ALGO_ORDER,
        order=order_bins, palette=palette, split=True, inner="quart",
        bw_adjust=0.85, cut=0.0, linewidth=1.0, density_norm="width",
    )
    for b_idx, b_label in enumerate(order_bins):
        sub_b = df_plot[df_plot[x_col] == b_label]
        has_g = not sub_b[sub_b[hue_col] == "GHS"].empty
        has_m = not sub_b[sub_b[hue_col] == "MCTS"].empty
        if has_g and not has_m:
            _clip_violin_at_x(ax, b_idx, keep="left")
        elif has_m and not has_g:
            _clip_violin_at_x(ax, b_idx, keep="right")
    if len(order_bins) == 6:
        ax.axvline(3.5, color=C_GREY, ls="--", lw=1.1, alpha=0.85)


def _unique_legend_handles():
    terrain_handles = [Line2D([0], [0], color=PALETTE_TERRAIN[t], lw=1.8, label=t) for t in TERRAIN_ORDER]
    style_handles = [
        Line2D([0], [0], color=C_SPINE, lw=1.8, ls="-", label="GHS (solid)"),
        Line2D([0], [0], color=C_SPINE, lw=1.8, ls="--", label="MCTS (dashed)"),
        Line2D([0], [0], color=C_GREY, lw=1.1, ls=":", label="Y = X (100% unique)"),
    ]
    return terrain_handles + style_handles


def save_pdf(fig, out_path: Path, pad_inches: float = 0.03):
    fig.savefig(out_path, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"Saved {out_path.name}")


# ======================================================================
# MAIN BODY FIGURE 2a: Clean non-redundant unique exploration curves (6.50 in)
# ======================================================================
def plot_p1_f2a_unique_curves(df_mpc: pd.DataFrame, out_dir: Path):
    configure_style(base_pt=7.5)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 1.48))

    # Plot per-terrain mean curves faintly + overall algorithm mean with +/- SD band
    for algo, col, ls in [("GHS", C_GHS, "-"), ("MCTS", C_MCTS, "-")]:
        sub_a = df_mpc[df_mpc["algo"] == algo]
        for t_name in TERRAIN_ORDER:
            sub_t = sub_a[sub_a["terrain"] == t_name].groupby("iteration")["cumulative_unique"].mean()
            ax.plot(sub_t.index, sub_t.values, color=col, lw=0.75, alpha=0.32, ls=ls, zorder=2)
        grp_it = sub_a.groupby("iteration")["cumulative_unique"]
        mean_y = grp_it.mean()
        sd_y = grp_it.std()
        ax.fill_between(mean_y.index, mean_y - sd_y, mean_y + sd_y, color=col, alpha=0.14, zorder=2)
        ax.plot(mean_y.index, mean_y.values, color=col, lw=2.0, zorder=4)

    # Reference lines: 100% unique diagonal and fair 2,000-eval budget cutoff
    ax.plot([0, 1950], [0, 1950], color=C_GREY, ls=":", lw=1.0, zorder=1)
    ax.text(800, 990, "Y = X (100% unique)", color=C_GREY, fontsize=7.0, rotation=24, ha="center", va="bottom")
    ax.axvline(FAIR_BUDGET, color=C_GREY, ls="--", lw=0.85, zorder=1)
    ax.text(FAIR_BUDGET + 45, 1820, "Fair cutoff (2,000 evals)", color=C_GREY, fontsize=6.9, ha="left", va="top")

    # Compute exact data-driven end ranges for direct end-of-curve annotations
    ghs_end = df_mpc[(df_mpc["algo"] == "GHS") & (df_mpc["iteration"] == 1999)].groupby("terrain")["cumulative_unique"].mean()
    mcts_2k = df_mpc[(df_mpc["algo"] == "MCTS") & (df_mpc["iteration"] == 1999)].groupby("terrain")["cumulative_unique"].mean()
    mcts_3k = df_mpc[(df_mpc["algo"] == "MCTS") & (df_mpc["iteration"] == 2999)].groupby("terrain")["cumulative_unique"].mean()

    ghs_mid = float(ghs_end.mean())
    mcts_mid = float(mcts_3k.mean())
    ax.scatter([2000], [ghs_mid], color=C_GHS, s=20, zorder=5)
    ax.scatter([3000], [mcts_mid], color=C_MCTS, s=20, zorder=5)

    ax.annotate(
        f"GHS (5 terrains): 77–82% clones\n({ghs_end.min():.0f}–{ghs_end.max():.0f} unique at 2,000 evals)",
        xy=(2000, ghs_mid), xytext=(2110, ghs_mid),
        ha="left", va="center", fontsize=7.3, color=C_GHS, fontweight="semibold",
        arrowprops=dict(arrowstyle="-", color=C_GHS, lw=0.8),
    )
    ax.annotate(
        f"MCTS (5 terrains): 53–57% unique\n({mcts_2k.min():.0f}–{mcts_2k.max():.0f} at 2k; {mcts_3k.min():.0f}–{mcts_3k.max():.0f} at 3k)",
        xy=(3000, mcts_mid), xytext=(3065, mcts_mid - 45),
        ha="left", va="center", fontsize=7.3, color=C_MCTS, fontweight="semibold",
        arrowprops=dict(arrowstyle="-", color=C_MCTS, lw=0.8),
    )

    ax.set_xlim(0, 4120)
    ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    ax.set_ylim(0, 1950)
    ax.set_yticks([0, 500, 1000, 1500])
    ax.set_xlabel("Search iteration (MPPI-MPC, 3 seeds × 5 terrains)", fontsize=7.8)
    ax.set_ylabel("Unique body plans", fontsize=7.8)
    clean_axes(ax, grid_axis="y")
    fig.subplots_adjust(left=0.095, right=0.992, bottom=0.25, top=0.96)
    save_pdf(fig, out_dir / "p1_f2a_exploration_waste.pdf", pad_inches=0.03)


# ======================================================================
# MAIN BODY FIGURE 2b: Converged descriptors + 2D FK silhouettes (6.50 in)
# ======================================================================
def plot_p1_f2b_morphology_shift(df_mpc: pd.DataFrame, df_ol: pd.DataFrame,
                                 champs_mpc: list[dict], champs_ol: list[dict], out_dir: Path):
    configure_style(base_pt=7.5)
    late_mpc = pd.concat([g.sort_values("iteration").tail(150) for _, g in df_mpc.groupby("run_id")], ignore_index=True)
    late_ol = pd.concat([g.sort_values("iteration").tail(150) for _, g in df_ol.groupby("run_id")], ignore_index=True)
    cols = ["terrain", "n_segments", "n_leg_pairs", "total_dof", "mean_leg_length"]
    df_cmp = pd.concat([
        late_mpc[cols].assign(Controller="Closed-Loop (MPC)"),
        late_ol[cols].assign(Controller="Open-Loop (CMA-ES)"),
    ], ignore_index=True)

    fig = plt.figure(figsize=(TEXTWIDTH_IN, 1.82))
    gs_main = gridspec.GridSpec(1, 5, figure=fig, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.92],
                                left=0.065, right=0.992, bottom=0.24, top=0.79, wspace=0.44)

    panels = [
        ("n_leg_pairs", "Limb pairs", "Count"),
        ("total_dof", "Active motors", "DOF (count)"),
        ("n_segments", "Spine segments", "Count"),
        ("mean_leg_length", "Mean limb length", "Length (m)"),
    ]
    short_t = ["LowT", "Wall", "Step", "Gap", "Tr."]
    bar_axes = []
    for idx, (cy, tit, yl) in enumerate(panels):
        ax = fig.add_subplot(gs_main[0, idx])
        bar_axes.append(ax)
        x = np.arange(len(TERRAIN_ORDER))
        w = 0.36
        for off, ctrl_lbl, col in [(-w / 2, "Closed-Loop (MPC)", C_MPC), (w / 2, "Open-Loop (CMA-ES)", C_OL)]:
            means, cis = [], []
            sub_c = df_cmp[df_cmp["Controller"] == ctrl_lbl]
            for t_n in TERRAIN_ORDER:
                vals = sub_c.loc[sub_c["terrain"] == t_n, cy].values
                means.append(float(np.mean(vals)))
                cis.append(1.96 * float(np.std(vals, ddof=1)) / np.sqrt(max(1, len(vals))))
            ax.bar(x + off, means, width=w, yerr=cis, color=col, edgecolor=C_SPINE, lw=0.45,
                   capsize=1.5, error_kw={"elinewidth": 0.75, "ecolor": C_SPINE}, zorder=3)
        ax.set_title(tit, fontsize=7.8, fontweight="semibold", pad=4)
        ax.set_ylabel(yl, fontsize=7.4, labelpad=2)
        ax.set_xticks(x)
        ax.set_xticklabels(short_t, rotation=32, ha="right", fontsize=7.0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    clean_axes(bar_axes, grid_axis="y")

    # 5th column: 2 stacked 2D FK champion silhouettes comparing MPC vs Open-Loop
    gs_sil = gs_main[0, 4].subgridspec(2, 1, hspace=0.40)
    mpc_sal = next(c for c in champs_mpc if c["terrain"] == "NarrowTrench" and c["algo"] == "MCTS" and c["seed_idx"] == 1)
    ol_wide = next(c for c in champs_ol if c["terrain"] == "Wall" and c["algo"] == "GHS" and c["seed_idx"] == 1)
    ax_s1 = fig.add_subplot(gs_sil[0, 0])
    draw_robot_2d(ax_s1, mpc_sal["fk_links"], border_color=C_MPC, title_text="MPC: 4-limb", size_mode="thumb")
    ax_s2 = fig.add_subplot(gs_sil[1, 0])
    draw_robot_2d(ax_s2, ol_wide["fk_links"], border_color=C_OL, title_text="Open-Loop: wide", size_mode="thumb")

    handles = [
        mpatches.Patch(facecolor=C_MPC, edgecolor=C_SPINE, lw=0.45, label="Closed-Loop (MPPI-MPC)"),
        mpatches.Patch(facecolor=C_OL, edgecolor=C_SPINE, lw=0.45, label="Open-Loop (CMA-ES)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.02), ncol=2, fontsize=7.4, frameon=False)
    save_pdf(fig, out_dir / "p1_f2b_morphology_shift.pdf", pad_inches=0.03)


# ======================================================================
# MAIN BODY FIGURE 3 (REDESIGNED): Rigid-body conflict plane + pass-rate breakdown (6.50 in)
# ======================================================================
def _nondominated_xy(xs, ys):
    pts = sorted(zip(xs, ys), key=lambda p: (-p[0], -p[1]))
    nd, best_y = [], -1e9
    for x, y in pts:
        if y > best_y + 1e-9:
            nd.append((x, y))
            best_y = y
    nd.sort(key=lambda p: p[0])
    return [p[0] for p in nd], [p[1] for p in nd]


def plot_p1_f3_rigid_conflict(champs_mpc: list[dict], champs_ol: list[dict], out_dir: Path):
    configure_style(base_pt=7.5)

    def _summarize(csv_path: Path):
        df = pd.read_csv(csv_path)
        if "Seed_Type" in df.columns:
            df = df[df["Seed_Type"] == "RandomEval"].copy()
        df["passed"] = (df["Test_Reward"] > 4.35).astype(float) * 100.0
        rows = []
        for g in GROUP_ORDER:
            sub = df[df["Origin_Group"] == g]
            op_pass = float(sub[sub["Test_Terrain"].isin(OPEN_TERRAINS)]["passed"].mean())
            tr_pass = float(sub[sub["Test_Terrain"] == "NarrowTrench"]["passed"].mean())
            rows.append({"group": g, "open_pass": op_pass, "trench_pass": tr_pass})
        piv_all = df.pivot_table(index="Origin_Group", columns="Test_Terrain", values="passed", aggfunc="mean")
        return pd.DataFrame(rows), piv_all

    sum_mpc, piv_mpc = _summarize(CROSS_MPC_CSV)
    sum_ol, piv_ol = _summarize(CROSS_OL_CSV)

    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.66))
    # Dedicated far-left strip keeps 2D silhouettes completely outside Panel (a)'s scatter points.
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[0.28, 1.12, 1.28],
        left=0.015, right=0.992, bottom=0.155, top=0.745, wspace=0.30,
    )

    # --- Far-left strip: Representative Open-Loop 2D silhouettes (outside plot points) ---
    gs_sil = gs[0, 0].subgridspec(2, 1, hspace=0.22)
    ol_tr_ch = next(c for c in champs_ol if c["terrain"] == "NarrowTrench" and c["algo"] == "MCTS" and c["seed_idx"] == 2)
    ol_wall_ch = next(c for c in champs_ol if c["terrain"] == "Wall" and c["algo"] == "GHS" and c["seed_idx"] == 1)
    ax_s1 = fig.add_subplot(gs_sil[0, 0])
    draw_robot_2d(ax_s1, ol_tr_ch["fk_links"], border_color=C_OL, title_text="Compact\n(Trench)", size_mode="thumb")
    ax_s2 = fig.add_subplot(gs_sil[1, 0])
    draw_robot_2d(ax_s2, ol_wall_ch["fk_links"], border_color=C_OL, title_text="Wide\n(Wall)", size_mode="thumb")

    # --- Panel (a): 2D Rigid-Body Trade-Off Plane (10 groups, zero clutter) ---
    ax_a = fig.add_subplot(gs[0, 1])

    # Highlight the empty Open-Loop upper-right conflict region
    ax_a.add_patch(Rectangle((52, 46), 54, 60, facecolor="#F5F3F9", edgecolor="none", alpha=0.60, zorder=0))

    # Pareto envelopes
    mx, my = _nondominated_xy(sum_mpc["open_pass"], sum_mpc["trench_pass"])
    ox, oy = _nondominated_xy(sum_ol["open_pass"], sum_ol["trench_pass"])
    ax_a.plot(mx, my, color=C_MPC, lw=1.45, ls="-", alpha=0.90, zorder=2)
    ax_a.plot(ox, oy, color=C_OL, lw=1.45, ls="-", alpha=0.90, zorder=2)

    ax_a.scatter(sum_mpc["open_pass"], sum_mpc["trench_pass"], color=C_MPC, marker="o", s=26,
                 edgecolors="white", lw=0.45, zorder=4)
    ax_a.scatter(sum_ol["open_pass"], sum_ol["trench_pass"], color=C_OL, marker="s", s=26,
                 edgecolors="white", lw=0.45, zorder=4)

    # Strictly 3 crisp landmark annotations with zero overlaps
    mpc_tr = sum_mpc[sum_mpc["group"] == "NarrowTrench (MCTS)"].iloc[0]
    ax_a.scatter([mpc_tr["open_pass"]], [mpc_tr["trench_pass"]], color=C_MPC, marker="*", s=76,
                 edgecolors=C_INK, lw=0.55, zorder=6)
    ax_a.annotate("MPC generalist:\nTrench MCTS", xy=(mpc_tr["open_pass"], mpc_tr["trench_pass"]),
                  xytext=(34, 91), ha="center", va="center", fontsize=6.7, color=C_MPC, fontweight="semibold",
                  arrowprops=dict(arrowstyle="->", color=C_MPC, lw=0.85, shrinkB=4))

    ol_tr = sum_ol[sum_ol["group"] == "NarrowTrench (MCTS)"].iloc[0]
    ax_a.annotate("OL compact:\nTrench", xy=(ol_tr["open_pass"], ol_tr["trench_pass"]),
                  xytext=(24, 57), ha="center", va="center", fontsize=6.7, color=C_OL, fontweight="semibold",
                  arrowprops=dict(arrowstyle="->", color=C_OL, lw=0.85, shrinkB=4))

    ol_wall = sum_ol[sum_ol["group"] == "Wall (GHS)"].iloc[0]
    ax_a.annotate("OL wide:\nWall GHS", xy=(ol_wall["open_pass"], ol_wall["trench_pass"]),
                  xytext=(24, 17), ha="center", va="center", fontsize=6.7, color=C_OL, fontweight="semibold",
                  arrowprops=dict(arrowstyle="->", color=C_OL, lw=0.85, shrinkB=4))

    ax_a.text(72, 65, "Empty under\nOpen-Loop", ha="center", va="center",
              fontsize=6.6, color="#7A5230", style="italic")

    ax_a.set_xlim(4, 106)
    ax_a.set_ylim(-6, 108)
    ax_a.set_xticks([25, 50, 75, 100])
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_title("(a) Rigid-body conflict plane (10 groups)", fontsize=7.9, fontweight="semibold", pad=26)
    ax_a.set_xlabel("Open-terrain pass rate (4 terrains, % > 4.35)", fontsize=7.2)
    ax_a.set_ylabel("NarrowTrench pass rate (% > 4.35)", fontsize=7.3)
    leg_a = [
        Line2D([0], [0], marker="o", color="none", mfc=C_MPC, mec="white", mew=0.45, ms=4.8, label="MPC (10 groups)"),
        Line2D([0], [0], marker="s", color="none", mfc=C_OL, mec="white", mew=0.45, ms=4.6, label="Open-Loop (10 groups)"),
        Line2D([0], [0], color=C_SPINE, lw=1.45, ls="-", label="Pareto envelope"),
        Line2D([0], [0], marker="*", color="none", mfc=C_MPC, mec=C_INK, mew=0.5, ms=6.8, label="MPC generalist"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
                fontsize=6.6, frameon=False, handlelength=1.25, handletextpad=0.35, columnspacing=0.85, labelspacing=0.22)
    clean_axes(ax_a, grid_axis="both")

    # --- Panel (b): Non-redundant per-terrain pass-rate profile (6 terrains x 3 key groups) ---
    ax_b = fig.add_subplot(gs[0, 2])
    terr_keys = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench", "Flat"]
    terr_lbls = ["LowT.", "Wall", "Step", "Gap", "Trench", "Flat"]
    x = np.arange(len(terr_keys))
    bw = 0.255

    v_mpc_tr = [float(piv_mpc.loc["NarrowTrench (MCTS)", t]) for t in terr_keys]
    v_ol_wall = [float(piv_ol.loc["Wall (GHS)", t]) for t in terr_keys]
    v_ol_tr = [float(piv_ol.loc["NarrowTrench (MCTS)", t]) for t in terr_keys]

    b1 = ax_b.bar(x - bw, v_mpc_tr, width=bw * 0.92, color=C_MPC, edgecolor=C_SPINE, lw=0.45, zorder=3)
    b2 = ax_b.bar(x, v_ol_wall, width=bw * 0.92, color=C_OL, edgecolor=C_SPINE, lw=0.45, zorder=3)
    b3 = ax_b.bar(x + bw, v_ol_tr, width=bw * 0.92, color="#F4CFA0", edgecolor="#B8651B", lw=0.65, hatch="///", zorder=3)

    # Direct numeric labels (readable 6.8-7.0 pt; stagger gently only when bars are close)
    for bars_grp, vals in ((b1, v_mpc_tr), (b2, v_ol_wall), (b3, v_ol_tr)):
        for rect, val in zip(bars_grp, vals):
            ax_b.text(
                rect.get_x() + rect.get_width() / 2,
                val + 2.2,
                f"{val:.0f}",
                ha="center", va="bottom", fontsize=6.6, color=C_INK,
            )

    # Subtle shaded callout highlighting NarrowTrench crossover
    ax_b.axvspan(3.55, 4.45, color="#FDF2E9", alpha=0.75, zorder=0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(terr_lbls, fontsize=7.2)
    ax_b.set_ylim(0, 114)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_title("(b) Per-terrain pass rate (3 key groups)", fontsize=7.9, fontweight="semibold", pad=26)
    ax_b.set_xlabel("Evaluation terrain (8 unseen seeds × 3 champions)", fontsize=7.2)
    ax_b.set_ylabel("Pass rate (% > 4.35)", fontsize=7.3)
    leg_b = [
        mpatches.Patch(facecolor=C_MPC, edgecolor=C_SPINE, lw=0.45, label="MPC: Trench MCTS"),
        mpatches.Patch(facecolor=C_OL, edgecolor=C_SPINE, lw=0.45, label="OL: Wall GHS"),
        mpatches.Patch(facecolor="#F4CFA0", edgecolor="#B8651B", lw=0.65, hatch="///", label="OL: Trench MCTS"),
    ]
    ax_b.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2,
                fontsize=6.6, frameon=False, handlelength=1.25, handletextpad=0.35, columnspacing=0.85, labelspacing=0.22)
    clean_axes(ax_b, grid_axis="y")

    save_pdf(fig, out_dir / "p1_f3_rigid_conflict.pdf", pad_inches=0.03)


# ======================================================================
# APPENDIX B FIGURES (Unified Sans-Serif DA, same semantic palette, RdBu_r heatmaps)
# ======================================================================
def plot_si_openloop_convergence(df_ol: pd.DataFrame, out_dir: Path):
    configure_style(base_pt=8.5)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.25), sharey=True)
    for idx_t, t_name in enumerate(TERRAIN_ORDER):
        ax = axes[idx_t // 3, idx_t % 3]
        sub_t = df_ol[df_ol["terrain"] == t_name]
        sns.lineplot(ax=ax, data=sub_t, x="iteration", y="best_so_far", hue="algo", hue_order=ALGO_ORDER,
                     palette=PALETTE_ALGO, lw=1.8, errorbar="sd", legend=False)
        sns.lineplot(ax=ax, data=sub_t, x="iteration", y="rolling_reward", hue="algo", hue_order=ALGO_ORDER,
                     palette=PALETTE_ALGO, lw=1.2, ls="--", alpha=0.75, errorbar=None, legend=False)
        ax.axvline(FAIR_BUDGET, color=C_GREY, ls=":", lw=1.1)
        ax.axhline(4.0, color=C_CLONE, ls=":", lw=1.0, alpha=0.7)
        ax.set_title(f"{t_name} (Best ± SD | Rolling)", fontsize=9.2, fontweight="semibold")
        ax.set_xlabel("Search iteration (count)", fontsize=8.5)
        ax.set_ylabel("Reward (dimensionless)", fontsize=8.5)
        ax.set_ylim(3.75, 5.10)

    ax_g = axes[1, 2]
    df_fair = df_ol[df_ol["iteration"] <= FAIR_BUDGET]
    sns.lineplot(ax=ax_g, data=df_fair, x="iteration", y="best_so_far", hue="terrain", hue_order=TERRAIN_ORDER,
                 palette=PALETTE_TERRAIN, lw=1.9, errorbar=None)
    ax_g.set_xlim(0, FAIR_BUDGET)
    ax_g.set_title("All terrains overview (0–2,000 iters)", fontsize=9.2, fontweight="semibold")
    ax_g.set_xlabel("Search iteration (GHS + MCTS mean)", fontsize=8.5)
    ax_g.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95)

    shared_h = [
        Line2D([0], [0], color=PALETTE_ALGO["GHS"], lw=1.9, label="GHS (best ± SD)"),
        Line2D([0], [0], color=PALETTE_ALGO["MCTS"], lw=1.9, label="MCTS (best ± SD)"),
        Line2D([0], [0], color=C_SPINE, lw=1.3, ls="--", label="Rolling mean"),
        Line2D([0], [0], color=C_GREY, lw=1.1, ls=":", label="2,000-eval cutoff"),
        Line2D([0], [0], color=C_CLONE, lw=1.1, ls=":", label="Static baseline (4.00)"),
    ]
    fig.legend(handles=shared_h, loc="upper center", bbox_to_anchor=(0.51, 0.995), ncol=5,
               fontsize=8.2, frameon=False, handlelength=1.5, columnspacing=1.1)

    clean_axes(axes, grid_axis="y")
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.10, top=0.87, wspace=0.12, hspace=0.34)
    save_pdf(fig, out_dir / "si_p1_openloop_convergence.pdf", pad_inches=0.05)


def plot_si_clone_farming_archetypes(df_ol: pd.DataFrame, out_dir: Path):
    configure_style(base_pt=8.5)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.90))
    df_fair = df_ol[df_ol["iteration"] < FAIR_BUDGET]
    clone_stats = []
    for (terrain, algo, seed), grp in df_fair.groupby(["terrain", "algo", "seed"]):
        _, top_cnt = Counter(grp["canonical_id"]).most_common(1)[0]
        clone_stats.append({"terrain": terrain, "algo": algo, "top_clone_pct": 100.0 * top_cnt / len(grp)})
    sns.barplot(ax=axes[0], data=pd.DataFrame(clone_stats), x="terrain", y="top_clone_pct", order=TERRAIN_ORDER,
                hue="algo", hue_order=ALGO_ORDER, palette=PALETTE_ALGO, capsize=0.08, edgecolor=C_SPINE, lw=0.6)
    axes[0].set_title(f"(a) Top-1 clone farming (first {FAIR_BUDGET:,} evals)", fontsize=9.2, fontweight="semibold", pad=26)
    axes[0].set_xlabel("Terrain", fontsize=8.5)
    axes[0].set_ylabel("Share on #1 body (%)", fontsize=8.5)
    axes[0].set_xticks(range(len(TERRAIN_ORDER)))
    axes[0].set_xticklabels(["LowT.", "Wall", "Step", "Gap", "Trench"], fontsize=8.0)
    axes[0].legend(title="", loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=False)

    plot_half_split_violin(axes[1], df_ol, "iter_bin", "derivation_steps", "algo", BIN_ORDER, PALETTE_ALGO)
    axes[1].axhline(20, color=C_CLONE, ls=":", lw=1.5)
    axes[1].set_title("(b) Derivation depth (500-step tranches)", fontsize=9.2, fontweight="semibold", pad=26)
    axes[1].set_xlabel("Iteration tranches (steps)", fontsize=8.5)
    axes[1].set_ylabel("Rule sequence length (max = 20)", fontsize=8.5)
    axes[1].set_ylim(4, 21.5)
    axes[1].tick_params(axis="x", rotation=24, labelsize=7.8)
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()
    legend_v = [
        mpatches.Patch(color=PALETTE_ALGO["GHS"], label="GHS (left)"),
        mpatches.Patch(color=PALETTE_ALGO["MCTS"], label="MCTS (right)"),
        Line2D([0], [0], color=C_CLONE, ls=":", lw=1.5, label="Max (20)"),
    ]
    axes[1].legend(handles=legend_v, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
                   fontsize=7.4, frameon=False, handlelength=1.2, columnspacing=0.65)

    late_500 = pd.concat([g.sort_values("iteration").tail(500) for _, g in df_ol.groupby("run_id")], ignore_index=True)
    ct = pd.crosstab(late_500["group"], late_500["archetype"], normalize="index") * 100.0
    arch_order = ["0-Limb (Snake/Static)", "2-Limb Biped (1 Seg)", "2-Limb + Tail (2+ Segs)", "4+ Limbs (Salamander)"]
    for col in arch_order:
        if col not in ct.columns:
            ct[col] = 0.0
    ct = ct.reindex([g for g in GROUP_ORDER if g in ct.index])[arch_order]
    ct.plot(kind="bar", stacked=True, ax=axes[2], color=[C_GREY, C_OL, C_MCTS, C_GHS], edgecolor=C_SPINE, lw=0.5, width=0.68)
    axes[2].set_title("(c) Converged archetype share (last 500 iters)", fontsize=9.2, fontweight="semibold", pad=26)
    axes[2].set_xlabel("Terrain & algorithm", fontsize=8.5)
    axes[2].set_ylabel("Share of evaluations (%)", fontsize=8.5)
    short_g = [g.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.") for g in ct.index]
    axes[2].set_xticks(range(len(short_g)))
    axes[2].set_xticklabels(short_g, rotation=32, ha="right", fontsize=7.6)
    axes[2].set_ylim(0, 102)
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=7.1, frameon=False, columnspacing=0.65)

    clean_axes(axes, grid_axis="y")
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.22, top=0.81, wspace=0.24)
    save_pdf(fig, out_dir / "si_p1_clone_farming_archetypes.pdf", pad_inches=0.06)


def plot_si_openloop_exploration_waste(df_ol: pd.DataFrame, out_dir: Path):
    configure_style(base_pt=8.5)
    df_fair = df_ol[df_ol["iteration"] < FAIR_BUDGET]
    ct = pd.crosstab(df_fair["group"], df_fair["eval_category"], normalize="index") * 100.0
    cat_order = ["Unique Morphology (1st Eval)", "Repeated Clone (Eval >= 2)"]
    ct = ct.reindex(GROUP_ORDER)[cat_order]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.95))
    ct.plot(kind="bar", stacked=True, ax=axes[0], color=[C_GHS, C_CLONE], edgecolor=C_SPINE, lw=0.5, width=0.68)
    axes[0].set_title(f"(a) Budget allocation (first {FAIR_BUDGET:,} evals)", fontsize=9.2, fontweight="semibold", pad=24)
    axes[0].set_xlabel("Terrain & algorithm", fontsize=8.5)
    axes[0].set_ylabel("Share of evaluations (%)", fontsize=8.5)
    short_g = [g.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.") for g in ct.index]
    axes[0].set_xticks(range(len(short_g)))
    axes[0].set_xticklabels(short_g, rotation=32, ha="right", fontsize=7.6)
    axes[0].set_ylim(0, 102)
    for r_idx, (_, r_vals) in enumerate(ct.iterrows()):
        u_p, c_p = r_vals["Unique Morphology (1st Eval)"], r_vals["Repeated Clone (Eval >= 2)"]
        axes[0].text(r_idx, u_p / 2, f"{u_p:.0f}%", ha="center", va="center", color="white", fontsize=7.4, fontweight="semibold")
        axes[0].text(r_idx, u_p + c_p / 2, f"{c_p:.0f}%", ha="center", va="center", color="white", fontsize=7.4, fontweight="semibold")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.3, frameon=False)

    sns.lineplot(
        ax=axes[1], data=df_ol, x="iteration", y="cumulative_unique",
        hue="terrain", hue_order=TERRAIN_ORDER, style="algo", style_order=ALGO_ORDER,
        palette=PALETTE_TERRAIN, lw=1.7, errorbar="sd", legend=False,
    )
    max_it = int(df_ol["iteration"].max())
    axes[1].plot([0, max_it], [0, max_it], color=C_GREY, ls=":", lw=1.1)
    axes[1].set_title("(b) Cumulative unique plans (mean ± SD)", fontsize=9.2, fontweight="semibold", pad=24)
    axes[1].set_xlabel("Search iteration (count)", fontsize=8.5)
    axes[1].set_ylabel("Unique body plans (count)", fontsize=8.5)
    axes[1].set_ylim(0, max(df_ol["cumulative_unique"]) * 1.15)
    axes[1].legend(handles=_unique_legend_handles(), loc="upper left", fontsize=7.0, ncol=2, frameon=False,
                   handlelength=1.3, columnspacing=0.65)

    df_x = pd.read_csv(CROSS_OL_CSV)
    if "Seed_Type" in df_x.columns:
        df_x = df_x[df_x["Seed_Type"] == "RandomEval"].copy()
    df_nat = df_x[df_x["Origin_Terrain"] == df_x["Test_Terrain"]].copy()
    df_nat["Group_Short"] = (
        df_nat["Origin_Group"]
        .str.replace("NarrowTrench", "Trench", regex=False)
        .str.replace("LowTunnel", "LowT.", regex=False)
    )
    g_short = [
        g.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.")
        for g in GROUP_ORDER if g in df_nat["Origin_Group"].unique()
    ]

    sns.violinplot(ax=axes[2], data=df_nat, x="Group_Short", y="Test_Reward", order=g_short,
                   hue="Algo", hue_order=ALGO_ORDER, palette=PALETTE_ALGO, inner=None, alpha=0.25, cut=0, dodge=False, legend=False)
    sns.stripplot(ax=axes[2], data=df_nat, x="Group_Short", y="Test_Reward", order=g_short,
                  hue="Algo", hue_order=ALGO_ORDER, palette=PALETTE_ALGO, size=3.4, jitter=0.20, alpha=0.72,
                  edgecolor=C_INK, linewidth=0.3, dodge=False, legend=False)
    means = df_nat.groupby("Group_Short")["Test_Reward"].mean()
    for x_i, g_lbl in enumerate(g_short):
        m_val = float(means[g_lbl])
        axes[2].hlines(m_val, x_i - 0.28, x_i + 0.28, colors=C_INK, lw=1.7, zorder=11)
        axes[2].scatter([x_i], [m_val], color="#E9C46A", s=44, marker="D", edgecolors=C_INK, linewidths=0.8,
                        zorder=12, label=("8-seed mean" if x_i == 0 else None))
    axes[2].axhline(4.00, color=C_CLONE, ls="--", lw=1.2, label="Static baseline (4.00)")
    axes[2].set_ylim(3.90, max(5.05, float(df_nat["Test_Reward"].max()) + 0.18))
    axes[2].set_title("(c) Eval-seed variance & mean (native)", fontsize=9.2, fontweight="semibold", pad=24)
    axes[2].set_xlabel("Champion group (3 × 8 unseen seeds)", fontsize=8.5)
    axes[2].set_ylabel("Eval reward (dimensionless)", fontsize=8.5)
    axes[2].set_xticks(range(len(g_short)))
    axes[2].set_xticklabels(g_short, rotation=34, ha="right", fontsize=7.4)
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.4, frameon=False)

    clean_axes(axes, grid_axis="y")
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.22, top=0.81, wspace=0.24)
    save_pdf(fig, out_dir / "si_p1_openloop_exploration_waste.pdf", pad_inches=0.06)


def plot_si_controller_and_seed_bias(out_dir: Path):
    configure_style(base_pt=8.2)
    df_mpc_x = pd.read_csv(CROSS_MPC_CSV)
    df_ol_x = pd.read_csv(CROSS_OL_CSV)
    if "Seed_Type" in df_mpc_x.columns:
        df_mpc_x = df_mpc_x[df_mpc_x["Seed_Type"] == "RandomEval"].copy()
    if "Seed_Type" in df_ol_x.columns:
        df_ol_x = df_ol_x[df_ol_x["Seed_Type"] == "RandomEval"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35), gridspec_kw={"wspace": 0.26})

    inv_rows = []
    for ctrl_lbl, df_c in [("Closed-Loop (MPC)", df_mpc_x), ("Open-Loop (CMA-ES)", df_ol_x)]:
        df_nat = df_c[df_c["Origin_Terrain"] == df_c["Test_Terrain"]]
        for t_n in TERRAIN_ORDER:
            sub = df_nat[df_nat["Test_Terrain"] == t_n]
            delta = float(sub[sub["Algo"] == "MCTS"]["Test_Reward"].mean() - sub[sub["Algo"] == "GHS"]["Test_Reward"].mean())
            inv_rows.append({"Terrain": t_n, "Controller": ctrl_lbl, "Delta": delta})
    df_inv = pd.DataFrame(inv_rows)

    sns.barplot(ax=axes[0], data=df_inv, x="Terrain", y="Delta", order=TERRAIN_ORDER,
                hue="Controller", palette=PAL_CTRL, edgecolor=C_SPINE, lw=0.6)
    axes[0].axhline(0.0, color=C_SPINE, lw=0.9)
    axes[0].set_ylim(-0.27, 0.49)
    for container in axes[0].containers:
        for bar in container:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + (0.015 if h >= 0 else -0.017),
                f"{h:+.2f}",
                ha="center", va=("bottom" if h >= 0 else "top"),
                fontsize=7.6, color=C_INK,
            )
    axes[0].set_title("(a) Native algorithm advantage: MCTS − GHS", fontsize=9.2, fontweight="semibold", pad=6)
    axes[0].set_xlabel("Native terrain", fontsize=8.5)
    axes[0].set_ylabel("Mean reward diff. (> 0 = MCTS)", fontsize=8.5)
    axes[0].set_xticks(range(len(TERRAIN_ORDER)))
    axes[0].set_xticklabels(["LowT.", "Wall", "Step", "Gap", "Trench"], fontsize=8.0)
    axes[0].legend(loc="upper left", fontsize=7.8, frameon=False)

    ol_nat = df_ol_x[df_ol_x["Origin_Terrain"] == df_ol_x["Test_Terrain"]]
    nat_stats = ol_nat.groupby(["Champion_ID", "Origin_Terrain"], as_index=False).agg(
        Train_Max=("Train_Max_Reward", "first"),
        Eval_Best8=("Test_Reward", "max"),
        Eval_Mean=("Test_Reward", "mean"),
    )
    nat_melt = nat_stats.melt(
        id_vars=["Champion_ID", "Origin_Terrain"],
        value_vars=["Train_Max", "Eval_Best8", "Eval_Mean"],
        var_name="Stage", value_name="Reward",
    )
    stage_map = {
        "Train_Max": "Training opt_seed (Winner's Curse)",
        "Eval_Best8": "Re-eval best-of-8",
        "Eval_Mean": "Re-eval mean (8 unseen seeds)",
    }
    nat_melt["Stage"] = nat_melt["Stage"].map(stage_map)
    pal_stage = {
        "Training opt_seed (Winner's Curse)": C_GHS,
        "Re-eval best-of-8": C_OL,
        "Re-eval mean (8 unseen seeds)": C_CLONE,
    }
    sns.barplot(
        ax=axes[1], data=nat_melt, x="Origin_Terrain", y="Reward", order=TERRAIN_ORDER,
        hue="Stage", hue_order=list(pal_stage.keys()), palette=pal_stage,
        capsize=0.06, edgecolor=C_SPINE, lw=0.6, err_kws={"linewidth": 0.9},
    )
    axes[1].axhline(4.00, color=C_GREY, ls=":", lw=1.0)
    axes[1].set_ylim(3.95, 5.14)
    axes[1].set_title("(b) Open-loop selection bias: train vs. 8 seeds", fontsize=9.2, fontweight="semibold", pad=6)
    axes[1].set_xlabel("Native terrain", fontsize=8.5)
    axes[1].set_ylabel("Reward (dim., ±95% CI)", fontsize=8.5)
    axes[1].set_xticks(range(len(TERRAIN_ORDER)))
    axes[1].set_xticklabels(["LowT.", "Wall", "Step", "Gap", "Trench"], fontsize=8.0)
    axes[1].legend(loc="upper right", fontsize=7.6, frameon=False)

    clean_axes(axes, grid_axis="y")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.89, wspace=0.26)
    save_pdf(fig, out_dir / "si_p1_controller_and_seed_bias.pdf")


def plot_si_transfer_full(cross_csv: Path, label_ctrl: str, out_path: Path):
    """Appendix B 10x6 transfer matrices using restrained diverging RdBu_r and sequential PuBu."""
    configure_style(base_pt=8.2)
    df_x = pd.read_csv(cross_csv)
    if "Seed_Type" in df_x.columns:
        df_x = df_x[df_x["Seed_Type"] == "RandomEval"].copy()
    piv_mean = df_x.pivot_table(index="Origin_Group", columns="Test_Terrain", values="Test_Reward", aggfunc="mean")
    piv_std = df_x.pivot_table(index="Origin_Group", columns="Test_Terrain", values="Test_Reward", aggfunc="std")
    piv_pass = df_x.assign(passed=(df_x["Test_Reward"] > 4.35).astype(float) * 100.0).pivot_table(
        index="Origin_Group", columns="Test_Terrain", values="passed", aggfunc="mean"
    )
    rows = [r for r in GROUP_ORDER if r in piv_mean.index]
    cols = [c for c in TEST_TERRAIN_ORDER if c in piv_mean.columns]
    piv_mean, piv_std, piv_pass = piv_mean.loc[rows, cols], piv_std.loc[rows, cols], piv_pass.loc[rows, cols]
    piv_rel = (piv_mean - piv_mean.mean(axis=0)) / piv_mean.mean(axis=0) * 100.0

    annot_l = np.empty(piv_mean.shape, dtype=object)
    annot_r = np.empty(piv_pass.shape, dtype=object)
    for i in range(piv_mean.shape[0]):
        for j in range(piv_mean.shape[1]):
            annot_l[i, j] = f"{piv_mean.iloc[i, j]:.2f}\n({piv_rel.iloc[i, j]:+.1f}%)"
            annot_r[i, j] = f"{piv_pass.iloc[i, j]:.0f}%\n(±{piv_std.iloc[i, j]:.2f})"

    short_cols = ["LowT.", "Wall", "Step", "Gap", "Trench", "Flat"]
    short_rows = [r.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.") for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    vlim = max(5.0, float(np.nanmax(np.abs(piv_rel.values))) + 0.5)
    hm0 = sns.heatmap(piv_rel, annot=annot_l, fmt="", cmap="RdBu_r", vmin=-vlim, vmax=vlim, center=0.0,
                      cbar_kws={"label": "Relative advantage (%)", "pad": 0.02}, ax=axes[0],
                      linewidths=0.6, linecolor="#E5E7EB", annot_kws={"fontsize": 8.0})
    hm0.collections[0].colorbar.ax.tick_params(labelsize=8.0)
    hm0.collections[0].colorbar.set_label("Relative advantage (%)", fontsize=8.5)
    for c_idx, col_t in enumerate(piv_mean.columns):
        axes[0].add_patch(Rectangle((c_idx, int(np.argmax(piv_mean[col_t].values))), 1, 1, fill=False, edgecolor="#D9822B", lw=2.4, zorder=12))
        for r_idx, row_lbl in enumerate(piv_mean.index):
            if row_lbl.startswith(f"{col_t} ("):
                axes[0].add_patch(Rectangle((c_idx, r_idx), 1, 1, fill=False, edgecolor=C_INK, lw=1.6, ls="--", zorder=11))
    axes[0].set_title(f"{label_ctrl}: mean reward & rel. advantage (%)\n(Amber = #1 | Dashed = native)", fontsize=9.2, fontweight="semibold")
    axes[0].set_xlabel("Test terrain", fontsize=8.6)
    axes[0].set_ylabel("Champion origin (terrain & algo)", fontsize=8.6)
    axes[0].set_xticklabels(short_cols, fontsize=8.2, rotation=0)
    axes[0].set_yticklabels(short_rows, fontsize=8.0, rotation=0)

    hm1 = sns.heatmap(piv_pass, annot=annot_r, fmt="", cmap="PuBu", vmin=0, vmax=100,
                      cbar_kws={"label": "Obstacle pass rate (% > 4.35)", "pad": 0.02}, ax=axes[1],
                      linewidths=0.6, linecolor="#E5E7EB", annot_kws={"fontsize": 8.0})
    hm1.collections[0].colorbar.ax.tick_params(labelsize=8.0)
    hm1.collections[0].colorbar.set_label("Obstacle pass rate (% > 4.35)", fontsize=8.5)
    axes[1].set_title(f"{label_ctrl}: obstacle clearing rate (% > 4.35)\n(Cell SD in reward units)", fontsize=9.2, fontweight="semibold")
    axes[1].set_xlabel("Test terrain", fontsize=8.6)
    axes[1].set_ylabel("Champion origin (terrain & algo)", fontsize=8.6)
    axes[1].set_xticklabels(short_cols, fontsize=8.2, rotation=0)
    axes[1].set_yticklabels(short_rows, fontsize=8.0, rotation=0)

    fig.subplots_adjust(left=0.09, right=0.96, top=0.89, bottom=0.13, wspace=0.34)
    save_pdf(fig, out_path, pad_inches=0.06)


def plot_si_dof_and_complexity(df_mpc: pd.DataFrame, df_ol: pd.DataFrame, out_dir: Path):
    configure_style(base_pt=8.2)
    max_rew = max(float(df_mpc["reward"].max()), float(df_ol["reward"].max()))
    y_top = max(6.05, np.ceil((max_rew + 0.12) * 10) / 10.0)
    max_dof = int(max(df_mpc["total_dof"].max(), df_ol["total_dof"].max()))

    fig, axes = plt.subplots(1, 5, figsize=(12.2, 2.95), sharey=True)
    for idx_t, t_name in enumerate(TERRAIN_ORDER):
        ax = axes[idx_t]
        for ctrl_lbl, df_c in [("Closed-Loop (MPC)", df_mpc), ("Open-Loop (CMA-ES)", df_ol)]:
            sub = df_c[(df_c["terrain"] == t_name) & (df_c["reward"] >= 3.85)]
            pts = sub.groupby("total_dof")["reward"].max().reset_index().sort_values("total_dof")
            pts["cum_max"] = pts["reward"].cummax()
            ax.plot(pts["total_dof"], pts["reward"], color=PAL_CTRL[ctrl_lbl], ls="--", alpha=0.45, lw=1.2)
            ax.plot(pts["total_dof"], pts["cum_max"], color=PAL_CTRL[ctrl_lbl], lw=1.9, marker="o", ms=4.0, label=ctrl_lbl)
        ax.set_title(t_name, fontsize=9.2, fontweight="semibold")
        ax.set_xlabel("Active motors (DOF)", fontsize=8.2)
        if idx_t == 0:
            ax.set_ylabel("Best reward (dim.; solid = Pareto)", fontsize=8.4)
        ax.set_xlim(-0.4, max_dof + 0.6)
        ax.set_xticks(range(0, max_dof + 1, 2))
        ax.set_ylim(3.92, y_top)
    handles_p = [Line2D([0], [0], color=PAL_CTRL[k], lw=1.9, marker="o", ms=4.0, label=k) for k in PAL_CTRL]
    fig.legend(handles=handles_p, loc="upper center", bbox_to_anchor=(0.52, 1.03), ncol=2, fontsize=8.4, frameon=False)
    clean_axes(axes, grid_axis="y")
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.18, top=0.80, wspace=0.14)
    save_pdf(fig, out_dir / "si_p1_dof_pareto_comparison.pdf", pad_inches=0.05)

    df_ub = df_ol.groupby(["terrain", "algo", "canonical_id"], as_index=False).agg({
        "reward": "max", "total_dof": "first", "mean_leg_length": "first",
    })
    df_uv = df_ub[df_ub["reward"] >= 3.85].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.95))
    axes[0].axvspan(9.5, max_dof + 0.5, color=C_CLONE, alpha=0.14, label="Diminishing returns (> 9 DOF)", zorder=0)
    sns.scatterplot(ax=axes[0], data=df_uv, x="total_dof", y="reward", hue="terrain", hue_order=TERRAIN_ORDER,
                    palette=PALETTE_TERRAIN, s=16, alpha=0.15, edgecolor=None, legend=False, zorder=2)
    for t_name in TERRAIN_ORDER:
        grp_t = df_uv[df_uv["terrain"] == t_name]
        pts = grp_t.groupby("total_dof")["reward"].max().reset_index().sort_values("total_dof")
        pts["cum_max"] = pts["reward"].cummax()
        front = pts.drop_duplicates(subset=["cum_max"])
        axes[0].plot(front["total_dof"], front["cum_max"], color=PALETTE_TERRAIN[t_name], lw=2.0, marker="o", ms=4.5, label=t_name, zorder=4)
    axes[0].set_title("(a) Best reward vs. active motors (Pareto front)", fontsize=9.2, fontweight="semibold")
    axes[0].set_xlabel("Total active motors (DOF, count)", fontsize=8.5)
    axes[0].set_ylabel("Max reward per unique body (dim.)", fontsize=8.5)
    axes[0].set_xlim(-0.5, max_dof + 0.8)
    axes[0].set_xticks(range(0, max_dof + 1, 2))
    axes[0].set_ylim(3.84, 5.12)
    axes[0].legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95)

    sns.scatterplot(ax=axes[1], data=df_uv, x="mean_leg_length", y="reward", hue="terrain", hue_order=TERRAIN_ORDER,
                    palette=PALETTE_TERRAIN, s=16, alpha=0.15, edgecolor=None, legend=False, zorder=2)
    box_xy = {
        "NarrowTrench": (0.145, 4.92), "Gap": (0.375, 4.80), "Step": (0.435, 4.46),
        "Wall": (0.575, 5.06), "LowTunnel": (0.680, 4.74),
    }
    for t_name in TERRAIN_ORDER:
        grp_t = df_uv[df_uv["terrain"] == t_name]
        best_r = grp_t.loc[grp_t["reward"].idxmax()]
        bx, by = float(best_r["mean_leg_length"]), float(best_r["reward"])
        axes[1].scatter([bx], [by], color=PALETTE_TERRAIN[t_name], s=140, marker="*", edgecolors=C_INK, lw=0.9, zorder=8)
        tx, ty = box_xy[t_name]
        short_tn = t_name.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.")
        axes[1].annotate(
            f"{short_tn} ({best_r['algo']}, {bx * 100:.0f} cm, R={by:.2f})",
            xy=(bx, by), xytext=(tx, ty), ha="center", va="center", fontsize=7.6, color=C_INK,
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PALETTE_TERRAIN[t_name], lw=1.1),
            arrowprops=dict(arrowstyle="-", color=C_SPINE, lw=0.85), zorder=9,
        )
    axes[1].set_title("(b) Best reward vs. mean limb length (stars = best)", fontsize=9.2, fontweight="semibold")
    axes[1].set_xlabel("Mean limb length (m)", fontsize=8.5)
    axes[1].set_ylabel("Max reward per unique body (dim.)", fontsize=8.5)
    axes[1].set_xlim(-0.04, 0.84)
    axes[1].set_ylim(3.84, 5.14)
    clean_axes(axes, grid_axis="y")
    fig.tight_layout()
    save_pdf(fig, out_dir / "si_p1_complexity_limb_pareto.pdf")


def plot_si_pca_morphospace(df_full: pd.DataFrame, champs: list[dict], label_ctrl: str, is_mpc: bool, out_path: Path):
    configure_style(base_pt=8.2)
    desc_cols = ["n_segments", "n_leg_pairs", "dof_x", "dof_y", "dof_z", "mean_leg_length", "leg_pos_mean"]
    x_desc = StandardScaler().fit_transform(df_full[desc_cols].values)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(x_desc)
    var_exp = pca.explained_variance_ratio_ * 100.0

    rng = np.random.RandomState(42)
    df_p = df_full.copy()
    df_p["PC1"] = coords[:, 0] + rng.normal(0, 0.08, size=len(df_p))
    df_p["PC2"] = coords[:, 1] + rng.normal(0, 0.08, size=len(df_p))

    late_150 = pd.concat([g.sort_values("iteration").tail(150) for _, g in df_p.groupby("run_id")], ignore_index=True)
    fk_by_run = {c["run_id"]: c["fk_links"] for c in champs}
    true_champs = df_p.loc[df_p.groupby("run_id")["reward"].idxmax()].copy()
    n_runs = len(true_champs)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.75), gridspec_kw={"wspace": 0.28})

    # Panel (a): PCA scatter + 6 champion skeletons (explicit Algorithm / Terrain markers)
    terr_markers = {"LowTunnel": "o", "Wall": "s", "Step": "X", "Gap": "P", "NarrowTrench": "D"}
    sns.scatterplot(ax=axes[0], data=late_150, x="PC1", y="PC2", hue="algo", hue_order=ALGO_ORDER,
                    style="terrain", style_order=TERRAIN_ORDER, markers=terr_markers,
                    palette=PALETTE_ALGO, s=20, alpha=0.42, legend=False)
    # Column-first ncol=2 layout (6 rows/col) places "Algorithm" atop col 1 and "Terrain" atop col 2.
    pca_leg_handles = [
        Line2D([0], [0], color="none", label="Algorithm"),
        Line2D([0], [0], marker="o", color="none", mfc=PALETTE_ALGO["GHS"], mec=C_SPINE, mew=0.4, ms=4.8, label="GHS"),
        Line2D([0], [0], marker="o", color="none", mfc=PALETTE_ALGO["MCTS"], mec=C_SPINE, mew=0.4, ms=4.8, label="MCTS"),
        Line2D([0], [0], color="none", label=""),
        Line2D([0], [0], color="none", label=""),
        Line2D([0], [0], color="none", label=""),
        Line2D([0], [0], color="none", label="Terrain"),
        Line2D([0], [0], marker=terr_markers["LowTunnel"], color="none", mfc="#4B5563", mec=C_SPINE, mew=0.4, ms=4.4, label="LowT."),
        Line2D([0], [0], marker=terr_markers["Wall"], color="none", mfc="#4B5563", mec=C_SPINE, mew=0.4, ms=4.4, label="Wall"),
        Line2D([0], [0], marker=terr_markers["Step"], color="none", mfc="#4B5563", mec=C_SPINE, mew=0.4, ms=4.6, label="Step"),
        Line2D([0], [0], marker=terr_markers["Gap"], color="none", mfc="#4B5563", mec=C_SPINE, mew=0.4, ms=4.6, label="Gap"),
        Line2D([0], [0], marker=terr_markers["NarrowTrench"], color="none", mfc="#4B5563", mec=C_SPINE, mew=0.4, ms=4.2, label="Trench"),
    ]
    leg_pca = axes[0].legend(
        handles=pca_leg_handles, loc="lower center", ncol=2, fontsize=6.8, frameon=True,
        facecolor="white", edgecolor="#D1D5DB", framealpha=0.96,
        handletextpad=0.35, columnspacing=0.80, labelspacing=0.18,
    )
    for txt in leg_pca.get_texts():
        if txt.get_text() in ("Algorithm", "Terrain"):
            txt.set_fontweight("semibold")
    axes[0].set_title(
        f"(a) Physical morphospace (last 150 iters × {n_runs} runs)\n"
        f"PC1 ({var_exp[0]:.1f}%) + PC2 ({var_exp[1]:.1f}%) = {sum(var_exp):.1f}% variance",
        fontsize=9.2, fontweight="semibold",
    )
    axes[0].set_xlabel(f"PC1 (standardized, {var_exp[0]:.1f}% var.)", fontsize=8.4)
    axes[0].set_ylabel(f"PC2 (standardized, {var_exp[1]:.1f}% var.)", fontsize=8.4)
    axes[0].set_xlim(-5.6, 5.6)
    axes[0].set_ylim(-4.8, 5.6)

    best_per_t = true_champs.loc[true_champs.groupby("terrain")["reward"].idxmax()].copy()
    extra_sal = true_champs[
        (true_champs["anatomy"] == "4-Limb Salamander") & (~true_champs["run_id"].isin(best_per_t["run_id"]))
    ].sort_values("reward", ascending=False).head(1)
    sub_champs = pd.concat([best_per_t, extra_sal], ignore_index=True).sort_values("PC1").head(6)
    boxes_pos = [
        [0.025, 0.69, 0.205, 0.26], [0.025, 0.36, 0.205, 0.26], [0.025, 0.03, 0.205, 0.26],
        [0.770, 0.69, 0.205, 0.26], [0.770, 0.36, 0.205, 0.26], [0.770, 0.03, 0.205, 0.26],
    ]
    for (_, ch_row), (bx, by, bw, bh) in zip(sub_champs.iterrows(), boxes_pos):
        cx, cy, b_col = float(ch_row["PC1"]), float(ch_row["PC2"]), PALETTE_ALGO[ch_row["algo"]]
        axes[0].scatter([cx], [cy], color=b_col, s=95, marker="*", edgecolors=C_INK, linewidth=0.85, zorder=11)
        box_c = axes[0].transData.inverted().transform(axes[0].transAxes.transform([bx + bw / 2, by + bh / 2]))
        axes[0].annotate("", xy=(cx, cy), xytext=(box_c[0], box_c[1]),
                         arrowprops=dict(arrowstyle="->", color=b_col, lw=1.1, ls="--"), zorder=8)
        short_t = ch_row["terrain"].replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.")
        draw_robot_2d(axes[0].inset_axes([bx, by, bw, bh]), fk_by_run[ch_row["run_id"]], b_col,
                      f"{short_t} {ch_row['algo']} ({ch_row['reward']:.2f})", size_mode="inset")

    # Panel (b): Non-overlapping feature loadings
    loadings = pca.components_.T
    feat_lbls = {
        "n_segments": "n_segments (Spine)",
        "n_leg_pairs": "n_leg_pairs",
        "dof_x": "dof_x (Elbow pitch)",
        "dof_y": "dof_y (Yaw)",
        "dof_z": "dof_z (Pitch)",
        "mean_leg_length": "mean_leg_length (m)",
        "leg_pos_mean": "leg_pos_mean (norm.)",
    }
    if is_mpc:
        label_pos = {
            "n_segments": (-0.65, 1.98), "n_leg_pairs": (1.42, 1.92),
            "dof_x": (1.68, 1.18), "leg_pos_mean": (1.76, 0.42),
            "dof_y": (1.66, -0.36), "mean_leg_length": (1.52, -1.58), "dof_z": (-0.42, -1.35),
        }
    else:
        label_pos = {
            "n_segments": (-0.65, 1.92), "n_leg_pairs": (1.35, 1.92),
            "dof_x": (1.68, 1.24), "leg_pos_mean": (1.75, 0.48),
            "mean_leg_length": (1.68, -0.34), "dof_y": (1.50, -1.42), "dof_z": (-0.30, -1.52),
        }

    for i, feat in enumerate(desc_cols):
        vx, vy = loadings[i, 0] * 2.6, loadings[i, 1] * 2.6
        axes[1].annotate("", xy=(vx, vy), xytext=(0, 0),
                         arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=C_CLONE, lw=1.7), zorder=5)
        lx, ly = label_pos[feat]
        axes[1].annotate(
            feat_lbls[feat], xy=(vx, vy), xytext=(lx, ly),
            ha="center", va="center", fontsize=8.4, color=C_INK,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", alpha=0.94, lw=0.65),
            arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.8, ls=":", shrinkA=4, shrinkB=4),
            zorder=7,
        )
    axes[1].set_xlim(-2.1, 2.85)
    axes[1].set_ylim(-2.1, 2.35)
    axes[1].axhline(0, color=C_GREY, ls="--", lw=0.8)
    axes[1].axvline(0, color=C_GREY, ls="--", lw=0.8)
    axes[1].set_title("(b) PCA feature loadings (world-frame DOF)", fontsize=9.2, fontweight="semibold")
    axes[1].set_xlabel("PC1 loading (dimensionless)", fontsize=8.4)
    axes[1].set_ylabel("PC2 loading (dimensionless)", fontsize=8.4)

    # Panel (c): Dual-Y-axis physical descriptors
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    count_cols = ["n_segments", "n_leg_pairs", "dof_z"]
    count_labels = ["Spine\nsegs", "Limb\npairs", "Pitch DOF\n(dof_z)", "Mean leg\nlen. (m)"]
    n_t = len(TERRAIN_ORDER)
    width = 0.145
    offsets = np.linspace(-width * (n_t - 1) / 2, width * (n_t - 1) / 2, n_t)

    for x_i, col in enumerate(count_cols):
        for t_i, t_name in enumerate(TERRAIN_ORDER):
            vals = late_150.loc[late_150["terrain"] == t_name, col].values
            m = float(np.mean(vals))
            ci = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(max(1, len(vals)))
            ax3.bar(x_i + offsets[t_i], m, width=width, yerr=ci, capsize=1.8,
                    color=PALETTE_TERRAIN[t_name], edgecolor=C_SPINE, lw=0.6,
                    label=(t_name if x_i == 0 else None), zorder=3)

    for t_i, t_name in enumerate(TERRAIN_ORDER):
        vals = late_150.loc[late_150["terrain"] == t_name, "mean_leg_length"].values
        m = float(np.mean(vals))
        ci = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(max(1, len(vals)))
        ax3_r.bar(3 + offsets[t_i], m, width=width, yerr=ci, capsize=1.8,
                  color=PALETTE_TERRAIN[t_name], edgecolor=C_SPINE, lw=0.6, hatch="//", alpha=0.90, zorder=3)

    ax3.axvline(2.5, color=C_GREY, ls="--", lw=1.1, zorder=4)
    ax3.set_xticks([0, 1, 2, 3])
    ax3.set_xticklabels(count_labels, fontsize=8.0)
    ax3.set_xlim(-0.55, 3.55)
    ax3.set_ylim(0, 4.9)
    ax3_r.set_ylim(0, 0.90)
    ax3_r.grid(False)
    ax3.set_xlabel("Physical descriptor", fontsize=8.4)
    ax3.set_ylabel("Counts (count, ±95% CI)", fontsize=8.4, color=C_INK)
    ax3_r.set_ylabel("Mean leg length (m, hatched)", fontsize=8.2, color="#7A4419")
    ax3_r.tick_params(axis="y", colors="#7A4419")
    ax3.legend(loc="upper left", title="", fontsize=7.1, frameon=False, handlelength=1.1, labelspacing=0.20)
    ax3.set_title("(c) Physical descriptors (last 150 iters)", fontsize=9.2, fontweight="semibold")

    for t_c, ic in zip(["Wall", "NarrowTrench"], [[0.32, 0.61, 0.28, 0.29], [0.68, 0.61, 0.28, 0.29]]):
        sub_tc = true_champs[true_champs["terrain"] == t_c]
        if not sub_tc.empty:
            r_ch = sub_tc.loc[sub_tc["reward"].idxmax()]
            short_t = t_c.replace("NarrowTrench", "Trench")
            short_a = r_ch["anatomy"].replace("4-Limb Salamander", "4-Limb Sal.").replace("2-Limb Biped", "2-Limb")
            draw_robot_2d(
                ax3.inset_axes(ic), fk_by_run[r_ch["run_id"]], PALETTE_TERRAIN[t_c],
                f"{short_t} ({r_ch['algo']} S{int(r_ch['seed_idx'])})\n{short_a} ({r_ch['reward']:.2f})",
                size_mode="mini",
            )

    clean_axes(axes[:2], grid_axis="both")
    ax3.spines["top"].set_visible(False)
    ax3_r.spines["top"].set_visible(False)
    fig.subplots_adjust(left=0.05, right=0.945, top=0.84, bottom=0.14, wspace=0.28)
    save_pdf(fig, out_path, pad_inches=0.04)


def plot_si_atlas_30runs(champs: list[dict], label_ctrl: str, out_path: Path):
    configure_style(base_pt=8.5)
    cmap = {(c["terrain"], c["algo"], c["seed_idx"]): c for c in champs}
    fig, axes = plt.subplots(
        len(TERRAIN_ORDER), 6, figsize=(13.2, 12.6), squeeze=False,
        gridspec_kw={"wspace": 0.08, "hspace": 0.30},
    )
    col_specs = [("GHS", 1), ("GHS", 2), ("GHS", 3), ("MCTS", 1), ("MCTS", 2), ("MCTS", 3)]

    for r_i, t_name in enumerate(TERRAIN_ORDER):
        for c_j, (algo_l, s_i) in enumerate(col_specs):
            ax_cur = axes[r_i, c_j]
            ch = cmap[(t_name, algo_l, s_i)]
            short_anat = ch["anatomy"].replace("4-Limb Salamander", "4-Limb Sal.").replace("2-Limb Biped", "2-Limb")
            draw_robot_2d(
                ax_cur, ch["fk_links"], border_color=PALETTE_ALGO[algo_l],
                title_text=f"{short_anat} | R={ch['reward']:.2f}\nLeg={ch['mean_leg_length'] * 100:.0f} cm | DOF={int(ch['total_dof'])}",
                size_mode="atlas",
            )
            if c_j == 0:
                ax_cur.set_ylabel(t_name, fontsize=12.5, fontweight="semibold", labelpad=8, color=C_INK)
            if r_i == 0:
                ax_cur.annotate(f"{algo_l} — S{s_i}", xy=(0.5, 1.22), xycoords="axes fraction",
                                ha="center", va="bottom", fontsize=11.5, fontweight="semibold", color=PALETTE_ALGO[algo_l])

    fig.subplots_adjust(left=0.055, right=0.992, top=0.915, bottom=0.055)
    x_sep = 0.5 * (axes[0, 2].get_position().x1 + axes[0, 3].get_position().x0)
    fig.add_artist(plt.Line2D([x_sep, x_sep], [0.05, 0.955], transform=fig.transFigure, color=C_SPINE, ls="--", lw=1.6))
    legend_atlas = [
        mpatches.Patch(color=C_GHS, label="Teal frame = GHS"),
        mpatches.Patch(color=C_MCTS, label="Slate frame = MCTS"),
        mpatches.Patch(color="#2A9D8F", label="Teal joint = Yaw"),
        mpatches.Patch(color="#D9822B", label="Amber joint = Pitch/Roll"),
        mpatches.Patch(color="#D64933", label="Head direction (▲)"),
    ]
    fig.legend(handles=legend_atlas, loc="lower center", ncol=5, fontsize=10.0, frameon=False,
               bbox_to_anchor=(0.52, 0.008), columnspacing=1.0, handlelength=1.4)
    save_pdf(fig, out_path, pad_inches=0.04)


def load_all_runs(workers: int):
    jobs = []
    for ctrl, root, fmap in [("MPC", LOGS_MPC, MPC_FOLDERS), ("OpenLoop", LOGS_OL, OPENLOOP_FOLDERS)]:
        for t in TERRAIN_ORDER:
            for a in ALGO_ORDER:
                for s_idx, folder in enumerate(fmap[t][a], start=1):
                    jobs.append((ctrl, str(root), t, a, s_idx, folder))

    all_rows, champs_mpc, champs_ol = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rows, best_info in ex.map(_load_one_run, jobs):
            all_rows.extend(rows)
            if best_info["ctrl"] == "MPC":
                champs_mpc.append(best_info)
            else:
                champs_ol.append(best_info)

    cols = [
        "ctrl", "terrain", "algo", "group", "seed", "seed_idx", "run_id", "champ_label",
        "iteration", "reward", "best_so_far", "rolling_reward", "derivation_steps", "iter_bin",
        "canonical_id", "eval_category", "cumulative_unique",
        "n_segments", "n_leg_pairs", "dof_x", "dof_y", "dof_z", "total_dof",
        "mean_leg_length", "leg_pos_mean", "anatomy", "archetype",
    ]
    df_all = pd.DataFrame(all_rows, columns=cols)
    df_mpc = df_all[df_all["ctrl"] == "MPC"].copy()
    df_ol = df_all[df_all["ctrl"] == "OpenLoop"].copy()
    print(f"Loaded {len(df_mpc):,} MPC rows and {len(df_ol):,} Open-Loop rows ({workers} workers).")
    return df_mpc, df_ol, champs_mpc, champs_ol


def main():
    parser = argparse.ArgumentParser(description="Generate all Part 1 report figures as vector PDFs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory (default: results/figures)")
    parser.add_argument("--report-dir", type=Path, default=None, help="Optional second directory to mirror PDFs (e.g. ../report/figures)")
    parser.add_argument("--only", choices=["all", "main", "si"], default="all", help="Subset of figures to generate")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4), help="Parallel worker processes")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    if args.only in ("all", "si"):
        plot_si_controller_and_seed_bias(args.out_dir)
        plot_si_transfer_full(CROSS_MPC_CSV, "Closed-Loop (MPPI-MPC)", args.out_dir / "si_p1_transfer_mpc_full.pdf")
        plot_si_transfer_full(CROSS_OL_CSV, "Open-Loop (CMA-ES)", args.out_dir / "si_p1_transfer_openloop_full.pdf")
        generated.extend([
            "si_p1_controller_and_seed_bias.pdf",
            "si_p1_transfer_mpc_full.pdf",
            "si_p1_transfer_openloop_full.pdf",
        ])

    df_mpc, df_ol, champs_mpc, champs_ol = load_all_runs(args.workers)

    if args.only in ("all", "main"):
        plot_p1_f2a_unique_curves(df_mpc, args.out_dir)
        plot_p1_f2b_morphology_shift(df_mpc, df_ol, champs_mpc, champs_ol, args.out_dir)
        plot_p1_f3_rigid_conflict(champs_mpc, champs_ol, args.out_dir)
        generated.extend([
            "p1_f2a_exploration_waste.pdf",
            "p1_f2b_morphology_shift.pdf",
            "p1_f3_rigid_conflict.pdf",
        ])

    if args.only in ("all", "si"):
        plot_si_openloop_convergence(df_ol, args.out_dir)
        plot_si_clone_farming_archetypes(df_ol, args.out_dir)
        plot_si_openloop_exploration_waste(df_ol, args.out_dir)
        plot_si_dof_and_complexity(df_mpc, df_ol, args.out_dir)
        plot_si_pca_morphospace(df_mpc, champs_mpc, "Closed-Loop (MPPI-MPC)", True, args.out_dir / "si_p1_pca_mpc.pdf")
        plot_si_pca_morphospace(df_ol, champs_ol, "Open-Loop (CMA-ES)", False, args.out_dir / "si_p1_pca_openloop.pdf")
        plot_si_atlas_30runs(champs_mpc, "Closed-Loop (MPPI-MPC)", args.out_dir / "si_p1_atlas_mpc_30runs.pdf")
        plot_si_atlas_30runs(champs_ol, "Open-Loop (CMA-ES)", args.out_dir / "si_p1_atlas_openloop_30runs.pdf")
        generated.extend([
            "si_p1_openloop_convergence.pdf",
            "si_p1_clone_farming_archetypes.pdf",
            "si_p1_openloop_exploration_waste.pdf",
            "si_p1_dof_pareto_comparison.pdf",
            "si_p1_complexity_limb_pareto.pdf",
            "si_p1_pca_mpc.pdf",
            "si_p1_pca_openloop.pdf",
            "si_p1_atlas_mpc_30runs.pdf",
            "si_p1_atlas_openloop_30runs.pdf",
        ])

    if args.report_dir is not None:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        for fname in generated:
            shutil.copy2(args.out_dir / fname, args.report_dir / fname)
        print(f"Mirrored {len(generated)} PDFs to {args.report_dir}")

    print(f"Done: generated {len(generated)} vector PDFs in {args.out_dir}")


if __name__ == "__main__":
    main()
