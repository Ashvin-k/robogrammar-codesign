#!/usr/bin/env python3
"""Generate all Part 1 (RoboGrammar) report figures as vector PDFs from archived logs and summaries."""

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

FAIR_BUDGET = 2000
TERRAIN_ORDER = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench"]
TEST_TERRAIN_ORDER = ["LowTunnel", "Wall", "Step", "Gap", "NarrowTrench", "Flat"]
ALGO_ORDER = ["GHS", "MCTS"]
GROUP_ORDER = [f"{t} ({a})" for t in TERRAIN_ORDER for a in ALGO_ORDER]
BIN_ORDER = ["0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000"]

PALETTE_ALGO = {"GHS": "#27ae60", "MCTS": "#2980b9"}
PALETTE_TERRAIN = {
    "LowTunnel": "#6c8ebf",
    "Wall": "#e67e22",
    "Step": "#16a085",
    "Gap": "#d4ac0d",
    "NarrowTrench": "#c0397b",
    "Flat": "#2980b9",
}
PAL_CTRL = {"Closed-Loop (MPC)": "#7d3c98", "Open-Loop (CMA-ES)": "#e67e22"}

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


def configure_style(context: str = "notebook"):
    sns.set_theme(style="whitegrid", context=context)
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
    })


def clean_axes(axes):
    arr = np.atleast_1d(axes).ravel()
    for ax in arr:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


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
    # Exact integer count of actuated non-FIXED HINGE joints (avoids L1 overcounting on tilted axes).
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


def draw_robot_2d(ax, fk_links, border_color="#334155", title_text=None, size_mode="atlas"):
    """Render 3D FK robot skeleton using symmetric top-down cavalier projection (head pointing up)."""
    ax.set_facecolor("#f8fafc")
    ax.grid(True, color="#e2e8f0", linestyle="-", linewidth=0.45, zorder=0)
    if size_mode == "mini":
        lw_torso, lw_limb, joint_sz, f_sz = 4.2, 2.5, 13, 6.0
    elif size_mode == "inset":
        lw_torso, lw_limb, joint_sz, f_sz = 4.8, 2.9, 16, 6.4
    else:
        lw_torso, lw_limb, joint_sz, f_sz = 6.4, 3.8, 26, 9.8

    def proj(p):
        wx, wy, wz = float(p[0]), float(p[1]), float(p[2])
        sign_z = 1.0 if wz >= 0 else -1.0
        return wz + sign_z * (-wy) * 0.22, -wx + wy * 0.72

    def draw_capsule(x0, y0, x1, y1, lw, fc, z):
        ax.plot([x0 + 0.013, x1 + 0.013], [y0 - 0.013, y1 - 0.013],
                color="#cbd5e1", lw=lw + 1.4, solid_capstyle="round", zorder=z - 1, alpha=0.70)
        ax.plot([x0, x1], [y0, y1], color="#1e293b", lw=lw + 1.6, solid_capstyle="round", zorder=z)
        ax.plot([x0, x1], [y0, y1], color=fc, lw=lw, solid_capstyle="round", zorder=z + 0.1)
        ax.plot([x0, x1], [y0, y1], color="#ffffff", lw=max(0.6, lw * 0.24),
                solid_capstyle="round", zorder=z + 0.2, alpha=0.35)

    all_x, all_y = [-0.12, 0.12], [-0.12, 0.12]
    for it in fk_links:
        if not it["is_spine"]:
            x0, y0 = proj(it["p_start"])
            x1, y1 = proj(it["p_end"])
            all_x.extend([x0, x1])
            all_y.extend([y0, y1])
            draw_capsule(x0, y0, x1, y1, lw_limb, "#7f8c8d", 4.0)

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
            draw_capsule(x0_s, y0_s, x1_s, y1_s, lw_torso, "#64748b", 5.5)
            if it["idx"] == 0:
                ax.scatter([x0], [y0 + 0.048], marker="^", color="#dc2626",
                           s=joint_sz * 0.95, edgecolors="#0f172a", lw=0.7, zorder=11)

    for it in fk_links:
        if it["idx"] == 0 or it["joint_type"] == "FIXED":
            continue
        jx, jy = proj(it["p_start"])
        jc = "#16a34a" if it["joint_rgb"][1] > it["joint_rgb"][0] + 0.05 else "#ea580c"
        ax.scatter(
            [jx], [jy], color=jc, marker=("s" if it["is_spine"] else "o"),
            s=(joint_sz * 1.35 if it["is_spine"] else joint_sz * 0.95),
            edgecolors="#0f172a", lw=0.8, zorder=10,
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
        sp.set_linewidth(1.8 if size_mode == "atlas" else (1.4 if size_mode == "inset" else 1.2))
    if title_text:
        ax.set_title(title_text, fontsize=f_sz, fontweight="bold",
                     pad=(3.8 if size_mode == "atlas" else 2.2), color=border_color)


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
        bw_adjust=0.85, cut=0.0, linewidth=1.1, density_norm="width",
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
        ax.axvline(3.5, color="#7f8c8d", ls="--", lw=1.2, alpha=0.85)


def _unique_legend_handles():
    terrain_handles = [
        Line2D([0], [0], color=PALETTE_TERRAIN[t], lw=2.0, label=t)
        for t in TERRAIN_ORDER
    ]
    style_handles = [
        Line2D([0], [0], color="#334155", lw=2.0, ls="-", label="GHS (solid)"),
        Line2D([0], [0], color="#334155", lw=2.0, ls="--", label="MCTS (dashed)"),
        Line2D([0], [0], color="#7f8c8d", lw=1.3, ls=":", label="Y = X (100% unique)"),
    ]
    return terrain_handles + style_handles


def save_pdf(fig, out_path: Path, pad_inches: float = 0.05):
    fig.savefig(out_path, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"Saved {out_path.name}")


# Main body Figure 2a: budget allocation and cumulative unique body plans (MPPI-MPC)
def plot_p1_f2a_exploration_waste(df_mpc: pd.DataFrame, out_dir: Path):
    configure_style("notebook")
    df_fair = df_mpc[df_mpc["iteration"] < FAIR_BUDGET]
    ct = pd.crosstab(df_fair["group"], df_fair["eval_category"], normalize="index") * 100.0
    cat_order = ["Unique Morphology (1st Eval)", "Repeated Clone (Eval >= 2)"]
    ct = ct.reindex(GROUP_ORDER)[cat_order]

    # Sized at 9.2 x 2.72 in -> at 0.99*textwidth (6.44 in), scale = 0.70 -> ~6.2-7.1 pt rendered.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.72), gridspec_kw={"wspace": 0.21, "width_ratios": [1.24, 1.0]})

    ct.plot(kind="bar", stacked=True, ax=axes[0], color=["#27ae60", "#e74c3c"], edgecolor="#1e293b", lw=0.7, width=0.68)
    axes[0].set_title("Budget Allocation (First 2,000 Evals, MPPI-MPC)", fontweight="bold", fontsize=9.8, pad=20)
    axes[0].set_xlabel("Terrain & Algorithm", fontweight="bold", fontsize=9.2, labelpad=2)
    axes[0].set_ylabel("Share of Evaluations (%)", fontweight="bold", fontsize=9.2)
    short_g = [g.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.").replace(" (", "\n").replace(")", "") for g in ct.index]
    axes[0].set_xticks(range(len(short_g)))
    axes[0].set_xticklabels(short_g, rotation=0, ha="center", fontsize=7.3, fontweight="bold")
    axes[0].set_ylim(0, 102)
    axes[0].tick_params(axis="y", labelsize=8.8)
    for r_idx, (_, r_vals) in enumerate(ct.iterrows()):
        u_p, c_p = r_vals["Unique Morphology (1st Eval)"], r_vals["Repeated Clone (Eval >= 2)"]
        axes[0].text(r_idx, u_p / 2, f"{u_p:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        axes[0].text(r_idx, u_p + c_p / 2, f"{c_p:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.3, frameon=True, handlelength=1.4, columnspacing=0.9)

    sns.lineplot(
        ax=axes[1], data=df_mpc, x="iteration", y="cumulative_unique",
        hue="terrain", hue_order=TERRAIN_ORDER, style="algo", style_order=ALGO_ORDER,
        palette=PALETTE_TERRAIN, lw=1.9, errorbar="sd", legend=False,
    )
    max_it = int(df_mpc["iteration"].max())
    axes[1].plot([0, max_it], [0, max_it], color="#7f8c8d", ls=":", lw=1.2)
    axes[1].set_title("Cumulative Unique Body Plans (Mean ± SD)", fontweight="bold", fontsize=9.8, pad=7)
    axes[1].set_xlabel("Search Iteration (count)", fontweight="bold", fontsize=9.2, labelpad=2)
    axes[1].set_ylabel("Unique Plans (count)", fontweight="bold", fontsize=9.2)
    axes[1].set_ylim(0, max(df_mpc["cumulative_unique"]) * 1.15)
    axes[1].tick_params(labelsize=8.8)
    axes[1].legend(handles=_unique_legend_handles(), loc="upper left", fontsize=7.6, ncol=2,
                   frameon=True, framealpha=0.94, handlelength=1.5, columnspacing=0.75, labelspacing=0.25)

    clean_axes(axes)
    save_pdf(fig, out_dir / "p1_f2a_exploration_waste.pdf", pad_inches=0.04)


# Main body Figure 2b: converged morphological shift (MPC vs Open-Loop)
def plot_p1_f2b_morphology_shift(df_mpc: pd.DataFrame, df_ol: pd.DataFrame, out_dir: Path):
    configure_style("notebook")
    late_mpc = pd.concat([g.sort_values("iteration").tail(150) for _, g in df_mpc.groupby("run_id")], ignore_index=True)
    late_ol = pd.concat([g.sort_values("iteration").tail(150) for _, g in df_ol.groupby("run_id")], ignore_index=True)
    cols = ["terrain", "n_segments", "n_leg_pairs", "total_dof", "mean_leg_length"]
    df_cmp = pd.concat([
        late_mpc[cols].assign(Controller="Closed-Loop (MPC)"),
        late_ol[cols].assign(Controller="Open-Loop (CMA-ES)"),
    ], ignore_index=True)

    # Sized at 9.6 x 2.28 in -> at 0.99*textwidth (6.44 in), scale = 0.67 -> ~6.1-7.0 pt rendered.
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.28), gridspec_kw={"wspace": 0.38})
    panels = [
        ("n_leg_pairs", "Limb Pairs", "Limb Pairs (count)"),
        ("total_dof", "Active Motors", "Active Motors (DOF)"),
        ("n_segments", "Spine Segments", "Spine Segs (count)"),
        ("mean_leg_length", "Mean Limb Length", "Limb Length (m)"),
    ]
    short_t = ["LowT.", "Wall", "Step", "Gap", "Trench"]
    for ax, (cy, tit, yl) in zip(axes, panels):
        sns.barplot(
            ax=ax, data=df_cmp, x="terrain", y=cy, order=TERRAIN_ORDER,
            hue="Controller", palette=PAL_CTRL, edgecolor="#1e293b", lw=0.7, capsize=0.08, err_kws={"linewidth": 1.0},
        )
        ax.set_title(tit, fontweight="bold", fontsize=10.2, pad=4)
        ax.set_xlabel("")
        ax.set_ylabel(yl, fontweight="bold", fontsize=9.2, labelpad=2)
        ax.set_xticks(range(len(short_t)))
        ax.set_xticklabels(short_t, rotation=28, ha="right", fontsize=8.1, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8.8)
        if ax.get_legend():
            ax.get_legend().remove()
    handles_c = [mpatches.Patch(facecolor=PAL_CTRL[k], edgecolor="#1e293b", lw=0.7, label=k) for k in PAL_CTRL]
    fig.legend(handles=handles_c, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, fontsize=9.5)
    clean_axes(axes)
    save_pdf(fig, out_dir / "p1_f2b_morphology_shift.pdf", pad_inches=0.04)


# Main body Figure 3: side-by-side compact cross-terrain transfer matrices
def plot_p1_f3_transfer_comparison(out_dir: Path):
    sns.set_theme(style="white", context="notebook")
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})
    # Sized at 8.6 x 3.72 in -> at 0.99*textwidth (6.44 in), scale = 0.75 -> ~6.3-7.8 pt rendered.
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.72), gridspec_kw={"wspace": 0.21})

    specs = [
        (axes[0], CROSS_MPC_CSV, "(a) Closed-Loop (MPPI-MPC)", True),
        (axes[1], CROSS_OL_CSV, "(b) Open-Loop (CMA-ES)", False),
    ]
    short_cols = ["LowT.", "Wall", "Step", "Gap", "Trench", "Flat"]

    for ax, csv_p, title, show_ylabel in specs:
        df_x = pd.read_csv(csv_p)
        if "Seed_Type" in df_x.columns:
            df_x = df_x[df_x["Seed_Type"] == "RandomEval"].copy()
        piv_mean = df_x.pivot_table(index="Origin_Group", columns="Test_Terrain", values="Test_Reward", aggfunc="mean")
        piv_pass = df_x.assign(passed=(df_x["Test_Reward"] > 4.35).astype(float) * 100.0).pivot_table(
            index="Origin_Group", columns="Test_Terrain", values="passed", aggfunc="mean"
        )
        rows = [r for r in GROUP_ORDER if r in piv_mean.index]
        cols = [c for c in TEST_TERRAIN_ORDER if c in piv_mean.columns]
        piv_mean, piv_pass = piv_mean.loc[rows, cols], piv_pass.loc[rows, cols]
        piv_rel = (piv_mean - piv_mean.mean(axis=0)) / piv_mean.mean(axis=0) * 100.0

        annot = np.empty(piv_mean.shape, dtype=object)
        for i in range(piv_mean.shape[0]):
            for j in range(piv_mean.shape[1]):
                annot[i, j] = f"{piv_rel.iloc[i, j]:+.1f}%\n({piv_pass.iloc[i, j]:.0f}%)"

        vlim = max(5.0, float(np.nanmax(np.abs(piv_rel.values))) + 0.4)
        hm = sns.heatmap(
            piv_rel, annot=annot, fmt="", cmap="RdYlGn", vmin=-vlim, vmax=vlim, center=0.0,
            ax=ax, linewidths=0.65, linecolor="#334155",
            annot_kws={"fontsize": 7.7, "fontweight": "bold", "linespacing": 0.98},
            cbar_kws={"label": "Rel. Adv. (%)", "pad": 0.02, "fraction": 0.048, "aspect": 26},
        )
        cbar = hm.collections[0].colorbar
        cbar.ax.tick_params(labelsize=8.2)
        cbar.set_label("Rel. Adv. (%)", fontsize=8.8, fontweight="bold")

        for c_idx, col_t in enumerate(piv_mean.columns):
            best_r = int(np.argmax(piv_mean[col_t].values))
            ax.add_patch(Rectangle((c_idx, best_r), 1, 1, fill=False, edgecolor="#f1c40f", lw=2.4, zorder=12))
            for r_idx, row_lbl in enumerate(piv_mean.index):
                if row_lbl.startswith(f"{col_t} ("):
                    ax.add_patch(Rectangle((c_idx, r_idx), 1, 1, fill=False, edgecolor="#1e293b", lw=1.6, ls="--", zorder=11))

        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=5)
        ax.set_xlabel("Test Terrain", fontsize=9.2, fontweight="bold", labelpad=3)
        ax.set_xticklabels(short_cols, fontsize=8.5, fontweight="bold", rotation=0)
        if show_ylabel:
            ax.set_ylabel("Champion Origin (Terrain & Algo)", fontsize=9.2, fontweight="bold", labelpad=3)
            short_rows = [r.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.") for r in rows]
            ax.set_yticklabels(short_rows, fontsize=8.5, fontweight="bold", rotation=0)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

    save_pdf(fig, out_dir / "p1_f3_transfer_comparison.pdf", pad_inches=0.05)


# Appendix B: Open-Loop 30-run convergence curves
def plot_si_openloop_convergence(df_ol: pd.DataFrame, out_dir: Path):
    configure_style("notebook")
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.4), sharey=True)
    for idx_t, t_name in enumerate(TERRAIN_ORDER):
        ax = axes[idx_t // 3, idx_t % 3]
        sub_t = df_ol[df_ol["terrain"] == t_name]
        sns.lineplot(ax=ax, data=sub_t, x="iteration", y="best_so_far", hue="algo", hue_order=ALGO_ORDER,
                     palette=PALETTE_ALGO, lw=2.1, errorbar="sd")
        sns.lineplot(ax=ax, data=sub_t, x="iteration", y="rolling_reward", hue="algo", hue_order=ALGO_ORDER,
                     palette=PALETTE_ALGO, lw=1.35, ls="--", alpha=0.80, errorbar=None, legend=False)
        ax.axvline(FAIR_BUDGET, color="#7f8c8d", ls=":", lw=1.3)
        ax.axhline(4.0, color="#c0392b", ls=":", lw=1.1, alpha=0.75)
        ax.set_title(f"{t_name} (Best-So-Far ± SD | Rolling Mean)", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Search Iteration (count)", fontweight="bold", fontsize=10.0)
        ax.set_ylabel("Reward (dimensionless)", fontweight="bold", fontsize=10.0)
        ax.set_ylim(3.75, 5.10)
        ax.tick_params(labelsize=9.2)
        ax.legend(loc="lower right", fontsize=9.0, frameon=True)

    ax_g = axes[1, 2]
    df_fair = df_ol[df_ol["iteration"] <= FAIR_BUDGET]
    sns.lineplot(ax=ax_g, data=df_fair, x="iteration", y="best_so_far", hue="terrain", hue_order=TERRAIN_ORDER,
                 palette=PALETTE_TERRAIN, lw=2.2, errorbar=None)
    ax_g.set_xlim(0, FAIR_BUDGET)
    ax_g.set_title("All Terrains Overview (0–2,000 Iters)", fontweight="bold", fontsize=10.5)
    ax_g.set_xlabel("Search Iteration (GHS + MCTS Mean)", fontweight="bold", fontsize=10.0)
    ax_g.tick_params(labelsize=9.2)
    ax_g.legend(loc="lower right", fontsize=8.8, frameon=True)

    clean_axes(axes)
    plt.suptitle("Optimization Convergence Across All 30 Runs — Open-Loop (CMA-ES)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_pdf(fig, out_dir / "si_p1_openloop_convergence.pdf")


# Appendix B: Open-Loop clone farming, derivation depth, and converged archetypes
def plot_si_clone_farming_archetypes(df_ol: pd.DataFrame, out_dir: Path):
    configure_style("notebook")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    df_fair = df_ol[df_ol["iteration"] < FAIR_BUDGET]
    clone_stats = []
    for (terrain, algo, seed), grp in df_fair.groupby(["terrain", "algo", "seed"]):
        _, top_cnt = Counter(grp["canonical_id"]).most_common(1)[0]
        clone_stats.append({"terrain": terrain, "algo": algo, "top_clone_pct": 100.0 * top_cnt / len(grp)})
    sns.barplot(ax=axes[0], data=pd.DataFrame(clone_stats), x="terrain", y="top_clone_pct", order=TERRAIN_ORDER,
                hue="algo", hue_order=ALGO_ORDER, palette=PALETTE_ALGO, capsize=0.08, edgecolor="#1e293b")
    axes[0].set_title(f"(a) Top-1 Clone Farming (First {FAIR_BUDGET:,} Evals)", fontweight="bold", fontsize=10.8)
    axes[0].set_xlabel("Terrain", fontweight="bold", fontsize=10.0)
    axes[0].set_ylabel("Share on #1 Body (%)", fontweight="bold", fontsize=10.0)
    axes[0].set_xticks(range(len(TERRAIN_ORDER)))
    axes[0].set_xticklabels(["LowT.", "Wall", "Step", "Gap", "Trench"], fontsize=9.2, fontweight="bold")
    axes[0].tick_params(axis="y", labelsize=9.2)
    axes[0].legend(title="Algo", loc="upper right", fontsize=8.8, title_fontsize=9.2, frameon=True)

    plot_half_split_violin(axes[1], df_ol, "iter_bin", "derivation_steps", "algo", BIN_ORDER, PALETTE_ALGO)
    axes[1].axhline(20, color="#e74c3c", ls=":", lw=1.8)
    axes[1].set_title("(b) Derivation Depth (500-Step Tranches)", fontweight="bold", fontsize=10.8)
    axes[1].set_xlabel("Iteration Tranches (steps)", fontweight="bold", fontsize=10.0)
    axes[1].set_ylabel("Rule Sequence Length (max = 20)", fontweight="bold", fontsize=10.0)
    axes[1].set_ylim(4, 21.5)
    axes[1].tick_params(axis="x", rotation=24, labelsize=8.8)
    axes[1].tick_params(axis="y", labelsize=9.2)
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()
    legend_v = [
        mpatches.Patch(color=PALETTE_ALGO["GHS"], label="GHS (Left)"),
        mpatches.Patch(color=PALETTE_ALGO["MCTS"], label="MCTS (Right)"),
        Line2D([0], [0], color="#e74c3c", ls=":", lw=1.8, label="Max Depth (20)"),
    ]
    axes[1].legend(handles=legend_v, loc="lower right", fontsize=8.4, frameon=True)

    late_500 = pd.concat([g.sort_values("iteration").tail(500) for _, g in df_ol.groupby("run_id")], ignore_index=True)
    ct = pd.crosstab(late_500["group"], late_500["archetype"], normalize="index") * 100.0
    arch_order = ["0-Limb (Snake/Static)", "2-Limb Biped (1 Seg)", "2-Limb + Tail (2+ Segs)", "4+ Limbs (Salamander)"]
    for col in arch_order:
        if col not in ct.columns:
            ct[col] = 0.0
    ct = ct.reindex([g for g in GROUP_ORDER if g in ct.index])[arch_order]
    ct.plot(kind="bar", stacked=True, ax=axes[2], color=["#95a5a6", "#e67e22", "#3498db", "#27ae60"], edgecolor="#1e293b", width=0.68)
    axes[2].set_title("(c) Converged Archetype Share (Last 500 Iters)", fontweight="bold", fontsize=10.8, pad=34)
    axes[2].set_xlabel("Terrain & Algorithm", fontweight="bold", fontsize=10.0)
    axes[2].set_ylabel("Share of Evaluations (%)", fontweight="bold", fontsize=10.0)
    short_g = [g.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.") for g in ct.index]
    axes[2].set_xticklabels(short_g, rotation=32, ha="right", fontsize=8.5, fontweight="bold")
    axes[2].tick_params(axis="y", labelsize=9.2)
    axes[2].set_ylim(0, 102)
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.9, frameon=True, columnspacing=0.8)

    clean_axes(axes)
    plt.suptitle("Re-Evaluation Dynamics, Grammar Depth & Converged Archetypes — Open-Loop (CMA-ES)", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_pdf(fig, out_dir / "si_p1_clone_farming_archetypes.pdf")


# Appendix B: Open-Loop 3-panel exploration waste and 8-seed native variance
def plot_si_openloop_exploration_waste(df_ol: pd.DataFrame, out_dir: Path):
    configure_style("notebook")
    df_fair = df_ol[df_ol["iteration"] < FAIR_BUDGET]
    ct = pd.crosstab(df_fair["group"], df_fair["eval_category"], normalize="index") * 100.0
    cat_order = ["Unique Morphology (1st Eval)", "Repeated Clone (Eval >= 2)"]
    ct = ct.reindex(GROUP_ORDER)[cat_order]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.55))
    ct.plot(kind="bar", stacked=True, ax=axes[0], color=["#27ae60", "#e74c3c"], edgecolor="#1e293b", width=0.68)
    axes[0].set_title(f"(a) Budget Allocation (First {FAIR_BUDGET:,} Evals)", fontweight="bold", fontsize=10.8, pad=26)
    axes[0].set_xlabel("Terrain & Algorithm", fontweight="bold", fontsize=10.0)
    axes[0].set_ylabel("Share of Evaluations (%)", fontweight="bold", fontsize=10.0)
    short_g = [g.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.") for g in ct.index]
    axes[0].set_xticklabels(short_g, rotation=32, ha="right", fontsize=8.5, fontweight="bold")
    axes[0].tick_params(axis="y", labelsize=9.2)
    axes[0].set_ylim(0, 102)
    for r_idx, (_, r_vals) in enumerate(ct.iterrows()):
        u_p, c_p = r_vals["Unique Morphology (1st Eval)"], r_vals["Repeated Clone (Eval >= 2)"]
        axes[0].text(r_idx, u_p / 2, f"{u_p:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.6)
        axes[0].text(r_idx, u_p + c_p / 2, f"{c_p:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.6)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=True)

    sns.lineplot(
        ax=axes[1], data=df_ol, x="iteration", y="cumulative_unique",
        hue="terrain", hue_order=TERRAIN_ORDER, style="algo", style_order=ALGO_ORDER,
        palette=PALETTE_TERRAIN, lw=2.0, errorbar="sd", legend=False,
    )
    max_it = int(df_ol["iteration"].max())
    axes[1].plot([0, max_it], [0, max_it], color="#7f8c8d", ls=":", lw=1.3)
    axes[1].set_title("(b) Cumulative Unique Plans (Mean ± SD)", fontweight="bold", fontsize=10.8)
    axes[1].set_xlabel("Search Iteration (count)", fontweight="bold", fontsize=10.0)
    axes[1].set_ylabel("Unique Body Plans (count)", fontweight="bold", fontsize=10.0)
    axes[1].set_ylim(0, max(df_ol["cumulative_unique"]) * 1.15)
    axes[1].tick_params(labelsize=9.2)
    axes[1].legend(handles=_unique_legend_handles(), loc="upper left", fontsize=7.6, ncol=2,
                   frameon=True, handlelength=1.4, columnspacing=0.75)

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
                   hue="Algo", hue_order=ALGO_ORDER, palette=PALETTE_ALGO, inner=None, alpha=0.28, cut=0, dodge=False, legend=False)
    sns.stripplot(ax=axes[2], data=df_nat, x="Group_Short", y="Test_Reward", order=g_short,
                  hue="Algo", hue_order=ALGO_ORDER, palette=PALETTE_ALGO, size=3.8, jitter=0.20, alpha=0.72,
                  edgecolor="black", linewidth=0.35, dodge=False, legend=False)
    means = df_nat.groupby("Group_Short")["Test_Reward"].mean()
    for x_i, g_lbl in enumerate(g_short):
        m_val = float(means[g_lbl])
        axes[2].hlines(m_val, x_i - 0.28, x_i + 0.28, colors="#1e293b", lw=2.0, zorder=11)
        axes[2].scatter([x_i], [m_val], color="#f1c40f", s=65, marker="D", edgecolors="#1e293b", linewidths=1.0,
                        zorder=12, label=("8-Seed Mean" if x_i == 0 else None))
    axes[2].axhline(4.00, color="#c0392b", ls="--", lw=1.4, label="Static Baseline (4.00)")
    axes[2].set_ylim(3.90, max(5.05, float(df_nat["Test_Reward"].max()) + 0.18))
    axes[2].set_title("(c) Eval-Seed Variance & Mean (Native)", fontweight="bold", fontsize=10.8)
    axes[2].set_xlabel("Champion Group (3 × 8 Unseen Seeds)", fontweight="bold", fontsize=10.0)
    axes[2].set_ylabel("Eval Reward (dimensionless)", fontweight="bold", fontsize=10.0)
    axes[2].set_xticks(range(len(g_short)))
    axes[2].set_xticklabels(g_short, rotation=34, ha="right", fontsize=8.2, fontweight="bold")
    axes[2].tick_params(axis="y", labelsize=9.2)
    axes[2].legend(loc="lower right", fontsize=8.2, frameon=True)

    clean_axes(axes)
    plt.suptitle("Search Efficiency & Native Evaluation Variance — Open-Loop (CMA-ES)", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_pdf(fig, out_dir / "si_p1_openloop_exploration_waste.pdf")


# Appendix B: Native algorithm inversion (MCTS - GHS) and open-loop opt_seed selection bias
def plot_si_controller_and_seed_bias(out_dir: Path):
    configure_style("notebook")
    df_mpc_x = pd.read_csv(CROSS_MPC_CSV)
    df_ol_x = pd.read_csv(CROSS_OL_CSV)
    if "Seed_Type" in df_mpc_x.columns:
        df_mpc_x = df_mpc_x[df_mpc_x["Seed_Type"] == "RandomEval"].copy()
    if "Seed_Type" in df_ol_x.columns:
        df_ol_x = df_ol_x[df_ol_x["Seed_Type"] == "RandomEval"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), gridspec_kw={"wspace": 0.24})

    inv_rows = []
    for ctrl_lbl, df_c in [("Closed-Loop (MPC)", df_mpc_x), ("Open-Loop (CMA-ES)", df_ol_x)]:
        df_nat = df_c[df_c["Origin_Terrain"] == df_c["Test_Terrain"]]
        for t_n in TERRAIN_ORDER:
            sub = df_nat[df_nat["Test_Terrain"] == t_n]
            delta = float(sub[sub["Algo"] == "MCTS"]["Test_Reward"].mean() - sub[sub["Algo"] == "GHS"]["Test_Reward"].mean())
            inv_rows.append({"Terrain": t_n, "Controller": ctrl_lbl, "Delta": delta})
    df_inv = pd.DataFrame(inv_rows)

    sns.barplot(ax=axes[0], data=df_inv, x="Terrain", y="Delta", order=TERRAIN_ORDER,
                hue="Controller", palette=PAL_CTRL, edgecolor="#1e293b", lw=0.8)
    axes[0].axhline(0.0, color="#1e293b", lw=1.2)
    axes[0].set_ylim(-0.27, 0.49)
    for container in axes[0].containers:
        for bar in container:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + (0.015 if h >= 0 else -0.017),
                f"{h:+.2f}",
                ha="center", va=("bottom" if h >= 0 else "top"),
                fontsize=8.6, fontweight="bold", color="#1e293b",
            )
    axes[0].set_title("(a) Native Algorithm Advantage: MCTS − GHS", fontweight="bold", fontsize=10.8, pad=7)
    axes[0].set_xlabel("Native Terrain", fontweight="bold", fontsize=9.8)
    axes[0].set_ylabel("Mean Reward Diff. (> 0 = MCTS)", fontweight="bold", fontsize=9.8)
    axes[0].set_xticks(range(len(TERRAIN_ORDER)))
    axes[0].set_xticklabels(["LowT.", "Wall", "Step", "Gap", "Trench"], fontsize=9.2, fontweight="bold")
    axes[0].tick_params(axis="y", labelsize=9.2)
    axes[0].legend(loc="upper left", fontsize=8.6, frameon=True)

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
        "Eval_Best8": "Re-Eval Best-of-8",
        "Eval_Mean": "Re-Eval Mean (8 Unseen Seeds)",
    }
    nat_melt["Stage"] = nat_melt["Stage"].map(stage_map)
    pal_stage = {
        "Training opt_seed (Winner's Curse)": "#27ae60",
        "Re-Eval Best-of-8": "#f39c12",
        "Re-Eval Mean (8 Unseen Seeds)": "#e74c3c",
    }
    sns.barplot(
        ax=axes[1], data=nat_melt, x="Origin_Terrain", y="Reward", order=TERRAIN_ORDER,
        hue="Stage", hue_order=list(pal_stage.keys()), palette=pal_stage,
        capsize=0.06, edgecolor="#1e293b", lw=0.8, err_kws={"linewidth": 1.1},
    )
    axes[1].axhline(4.00, color="#64748b", ls=":", lw=1.2)
    axes[1].set_ylim(3.95, 5.12)
    axes[1].set_title("(b) Open-Loop Selection Bias: Train vs. 8 Seeds", fontweight="bold", fontsize=10.8, pad=7)
    axes[1].set_xlabel("Native Terrain", fontweight="bold", fontsize=9.8)
    axes[1].set_ylabel("Reward (dim., ±95% CI)", fontweight="bold", fontsize=9.8)
    axes[1].set_xticks(range(len(TERRAIN_ORDER)))
    axes[1].set_xticklabels(["LowT.", "Wall", "Step", "Gap", "Trench"], fontsize=9.2, fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=9.2)
    axes[1].legend(loc="upper right", fontsize=8.3, frameon=True)

    clean_axes(axes)
    save_pdf(fig, out_dir / "si_p1_controller_and_seed_bias.pdf")


# Appendix B: Full 2-panel transfer matrices (mean reward + rel adv %, pass rate % + SD)
def plot_si_transfer_full(cross_csv: Path, label_ctrl: str, out_path: Path):
    configure_style("notebook")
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

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.9))
    vlim = max(5.0, float(np.nanmax(np.abs(piv_rel.values))) + 0.5)
    hm0 = sns.heatmap(piv_rel, annot=annot_l, fmt="", cmap="RdYlGn", vmin=-vlim, vmax=vlim, center=0.0,
                      cbar_kws={"label": "Relative Advantage (%)", "pad": 0.02}, ax=axes[0],
                      linewidths=0.7, linecolor="#333333", annot_kws={"fontsize": 9.2, "fontweight": "bold"})
    hm0.collections[0].colorbar.ax.tick_params(labelsize=9.2)
    hm0.collections[0].colorbar.set_label("Relative Advantage (%)", fontsize=10.2, fontweight="bold")
    for c_idx, col_t in enumerate(piv_mean.columns):
        axes[0].add_patch(Rectangle((c_idx, int(np.argmax(piv_mean[col_t].values))), 1, 1, fill=False, edgecolor="#f1c40f", lw=3.0, zorder=12))
        for r_idx, row_lbl in enumerate(piv_mean.index):
            if row_lbl.startswith(f"{col_t} ("):
                axes[0].add_patch(Rectangle((c_idx, r_idx), 1, 1, fill=False, edgecolor="#2c3e50", lw=2.0, ls="--", zorder=11))
    axes[0].set_title(f"{label_ctrl}: Mean Reward & Rel. Adv. (%)\n(Gold = #1 | Dashed = Native)", fontweight="bold", fontsize=11.0)
    axes[0].set_xlabel("Test Terrain", fontweight="bold", fontsize=10.5)
    axes[0].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold", fontsize=10.5)
    axes[0].set_xticklabels(short_cols, fontsize=9.8, fontweight="bold", rotation=0)
    axes[0].set_yticklabels(short_rows, fontsize=9.6, fontweight="bold", rotation=0)

    hm1 = sns.heatmap(piv_pass, annot=annot_r, fmt="", cmap="YlGnBu", vmin=0, vmax=100,
                      cbar_kws={"label": "Obstacle Pass Rate (% > 4.35)", "pad": 0.02}, ax=axes[1],
                      linewidths=0.7, linecolor="#333333", annot_kws={"fontsize": 9.2, "fontweight": "bold"})
    hm1.collections[0].colorbar.ax.tick_params(labelsize=9.2)
    hm1.collections[0].colorbar.set_label("Obstacle Pass Rate (% > 4.35)", fontsize=10.2, fontweight="bold")
    axes[1].set_title(f"{label_ctrl}: Obstacle Clearing Rate (% > 4.35)\n(Cell SD in Reward Units)", fontweight="bold", fontsize=11.0)
    axes[1].set_xlabel("Test Terrain", fontweight="bold", fontsize=10.5)
    axes[1].set_ylabel("Champion Origin (Terrain & Algo)", fontweight="bold", fontsize=10.5)
    axes[1].set_xticklabels(short_cols, fontsize=9.8, fontweight="bold", rotation=0)
    axes[1].set_yticklabels(short_rows, fontsize=9.6, fontweight="bold", rotation=0)

    plt.suptitle(f"Cross-Terrain Transfer Matrix — {label_ctrl}", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_pdf(fig, out_path)


# Appendix B: Hardware complexity (exact integer DOF) & limb span trade-offs
def plot_si_dof_and_complexity(df_mpc: pd.DataFrame, df_ol: pd.DataFrame, out_dir: Path):
    configure_style("notebook")
    max_rew = max(float(df_mpc["reward"].max()), float(df_ol["reward"].max()))
    y_top = max(6.05, np.ceil((max_rew + 0.12) * 10) / 10.0)
    max_dof = int(max(df_mpc["total_dof"].max(), df_ol["total_dof"].max()))

    fig, axes = plt.subplots(1, 5, figsize=(14.4, 3.45), sharey=True)
    for idx_t, t_name in enumerate(TERRAIN_ORDER):
        ax = axes[idx_t]
        for ctrl_lbl, df_c in [("Closed-Loop (MPC)", df_mpc), ("Open-Loop (CMA-ES)", df_ol)]:
            sub = df_c[(df_c["terrain"] == t_name) & (df_c["reward"] >= 3.85)]
            pts = sub.groupby("total_dof")["reward"].max().reset_index().sort_values("total_dof")
            pts["cum_max"] = pts["reward"].cummax()
            ax.plot(pts["total_dof"], pts["reward"], color=PAL_CTRL[ctrl_lbl], ls="--", alpha=0.45, lw=1.4)
            ax.plot(pts["total_dof"], pts["cum_max"], color=PAL_CTRL[ctrl_lbl], lw=2.3, marker="o", ms=4.5, label=ctrl_lbl)
        ax.set_title(t_name, fontweight="bold", fontsize=11.0)
        ax.set_xlabel("Active Motors (DOF)", fontweight="bold", fontsize=9.8)
        if idx_t == 0:
            ax.set_ylabel("Best Reward (Solid = Pareto)", fontweight="bold", fontsize=10.0)
        ax.set_xlim(-0.4, max_dof + 0.6)
        ax.set_xticks(range(0, max_dof + 1, 2))
        ax.set_ylim(3.92, y_top)
        ax.tick_params(labelsize=9.2)
    handles_p = [mpatches.Patch(color=PAL_CTRL[k], label=k) for k in PAL_CTRL]
    fig.legend(handles=handles_p, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, fontsize=10.0, frameon=True)
    fig.suptitle("Scalability to Hardware Complexity: MPC vs. Open-Loop Pareto Fronts by Terrain", fontsize=13.0, fontweight="bold", y=1.03)
    clean_axes(axes)
    plt.tight_layout(rect=[0.01, 0, 1, 0.87])
    save_pdf(fig, out_dir / "si_p1_dof_pareto_comparison.pdf", pad_inches=0.08)

    df_ub = df_ol.groupby(["terrain", "algo", "canonical_id"], as_index=False).agg({
        "reward": "max", "total_dof": "first", "mean_leg_length": "first",
    })
    df_uv = df_ub[df_ub["reward"] >= 3.85].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7))
    axes[0].axvspan(9.5, max_dof + 0.5, color="#f5b7b1", alpha=0.22, label="Diminishing Returns (> 9 DOF)", zorder=0)
    sns.scatterplot(ax=axes[0], data=df_uv, x="total_dof", y="reward", hue="terrain", hue_order=TERRAIN_ORDER,
                    palette=PALETTE_TERRAIN, s=18, alpha=0.16, edgecolor=None, legend=False, zorder=2)
    for t_name in TERRAIN_ORDER:
        grp_t = df_uv[df_uv["terrain"] == t_name]
        pts = grp_t.groupby("total_dof")["reward"].max().reset_index().sort_values("total_dof")
        pts["cum_max"] = pts["reward"].cummax()
        front = pts.drop_duplicates(subset=["cum_max"])
        axes[0].plot(front["total_dof"], front["cum_max"], color=PALETTE_TERRAIN[t_name], lw=2.4, marker="o", ms=5.5, label=t_name, zorder=4)
    axes[0].set_title("(a) Best Reward vs. Active Motors (Pareto Front)", fontweight="bold", fontsize=11.0)
    axes[0].set_xlabel("Total Active Motors (DOF, count)", fontweight="bold", fontsize=10.2)
    axes[0].set_ylabel("Max Reward per Unique Body (dim.)", fontweight="bold", fontsize=10.2)
    axes[0].set_xlim(-0.5, max_dof + 0.8)
    axes[0].set_xticks(range(0, max_dof + 1, 2))
    axes[0].set_ylim(3.84, 5.12)
    axes[0].tick_params(labelsize=9.4)
    axes[0].legend(loc="lower right", fontsize=8.8, frameon=True)

    sns.scatterplot(ax=axes[1], data=df_uv, x="mean_leg_length", y="reward", hue="terrain", hue_order=TERRAIN_ORDER,
                    palette=PALETTE_TERRAIN, s=18, alpha=0.16, edgecolor=None, legend=False, zorder=2)
    box_xy = {
        "NarrowTrench": (0.145, 4.92), "Gap": (0.375, 4.80), "Step": (0.435, 4.46),
        "Wall": (0.575, 5.06), "LowTunnel": (0.680, 4.74),
    }
    for t_name in TERRAIN_ORDER:
        grp_t = df_uv[df_uv["terrain"] == t_name]
        best_r = grp_t.loc[grp_t["reward"].idxmax()]
        bx, by = float(best_r["mean_leg_length"]), float(best_r["reward"])
        axes[1].scatter([bx], [by], color=PALETTE_TERRAIN[t_name], s=180, marker="*", edgecolors="black", lw=1.1, zorder=8)
        tx, ty = box_xy[t_name]
        short_tn = t_name.replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.")
        axes[1].annotate(
            f"{short_tn} ({best_r['algo']}, {bx * 100:.0f} cm, R={by:.2f})",
            xy=(bx, by), xytext=(tx, ty), ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PALETTE_TERRAIN[t_name], lw=1.4),
            arrowprops=dict(arrowstyle="-", color="#334155", lw=1.0), zorder=9,
        )
    axes[1].set_title("(b) Best Reward vs. Mean Limb Length (Stars = Best)", fontweight="bold", fontsize=11.0)
    axes[1].set_xlabel("Mean Limb Length (m)", fontweight="bold", fontsize=10.2)
    axes[1].set_ylabel("Max Reward per Unique Body (dim.)", fontweight="bold", fontsize=10.2)
    axes[1].set_xlim(-0.04, 0.84)
    axes[1].set_ylim(3.84, 5.14)
    axes[1].tick_params(labelsize=9.4)
    clean_axes(axes)
    plt.suptitle("Hardware Complexity & Limb Span Trade-Offs — Open-Loop (CMA-ES, 30 Runs)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_pdf(fig, out_dir / "si_p1_complexity_limb_pareto.pdf")


# Appendix B: 2D PCA morphospace, feature loadings, and dual-Y-axis physical descriptors
def plot_si_pca_morphospace(df_full: pd.DataFrame, champs: list[dict], label_ctrl: str, is_mpc: bool, out_path: Path):
    configure_style("notebook")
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

    # Sized at 15.5 x 5.45 in -> at 0.99*textwidth (6.44 in), scale = 0.415 -> ~4.4-6.0 pt rendered (vs ~2.5 pt before).
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.45), gridspec_kw={"wspace": 0.28})

    # Panel (a): PCA scatter + 6 champion skeletons
    sns.scatterplot(ax=axes[0], data=late_150, x="PC1", y="PC2", hue="algo", hue_order=ALGO_ORDER,
                    style="terrain", style_order=TERRAIN_ORDER, palette=PALETTE_ALGO, s=24, alpha=0.45)
    axes[0].legend(loc="lower center", ncol=2, fontsize=7.6, frameon=True, facecolor="white",
                   framealpha=0.95, markerscale=0.85, handletextpad=0.3, columnspacing=0.6, labelspacing=0.25)
    axes[0].set_title(
        f"(a) Physical Morphospace (Last 150 Iters × {n_runs} Runs)\n"
        f"PC1 ({var_exp[0]:.1f}%) + PC2 ({var_exp[1]:.1f}%) = {sum(var_exp):.1f}% Variance",
        fontweight="bold", fontsize=10.6,
    )
    axes[0].set_xlabel(f"PC1 (standardized, {var_exp[0]:.1f}% var.)", fontweight="bold", fontsize=10.0)
    axes[0].set_ylabel(f"PC2 (standardized, {var_exp[1]:.1f}% var.)", fontweight="bold", fontsize=10.0)
    axes[0].set_xlim(-5.6, 5.6)
    axes[0].set_ylim(-4.8, 5.6)
    axes[0].tick_params(labelsize=9.0)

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
        axes[0].scatter([cx], [cy], color=b_col, s=115, marker="*", edgecolors="black", linewidth=1.0, zorder=11)
        box_c = axes[0].transData.inverted().transform(axes[0].transAxes.transform([bx + bw / 2, by + bh / 2]))
        axes[0].annotate("", xy=(cx, cy), xytext=(box_c[0], box_c[1]),
                         arrowprops=dict(arrowstyle="->", color=b_col, lw=1.3, ls="--"), zorder=8)
        short_t = ch_row["terrain"].replace("NarrowTrench", "Trench").replace("LowTunnel", "LowT.")
        draw_robot_2d(axes[0].inset_axes([bx, by, bw, bh]), fk_by_run[ch_row["run_id"]], b_col,
                      f"{short_t} {ch_row['algo']} ({ch_row['reward']:.2f})", size_mode="inset")

    # Panel (b): Non-overlapping feature loadings (calibrated to exact leg_pos_mean=-0.5 eigenvectors)
    loadings = pca.components_.T
    feat_lbls = {
        "n_segments": "n_segments (Spine)",
        "n_leg_pairs": "n_leg_pairs",
        "dof_x": "dof_x (Elbow Pitch)",
        "dof_y": "dof_y (Yaw)",
        "dof_z": "dof_z (Pitch)",
        "mean_leg_length": "mean_leg_length (m)",
        "leg_pos_mean": "leg_pos_mean (norm.)",
    }
    if is_mpc:
        label_pos = {
            "n_segments": (-0.65, 1.98),
            "n_leg_pairs": (1.42, 1.92),
            "dof_x": (1.68, 1.18),
            "leg_pos_mean": (1.76, 0.42),
            "dof_y": (1.66, -0.36),
            "mean_leg_length": (1.52, -1.58),
            "dof_z": (-0.42, -1.35),
        }
    else:
        label_pos = {
            "n_segments": (-0.65, 1.92),
            "n_leg_pairs": (1.35, 1.92),
            "dof_x": (1.68, 1.24),
            "leg_pos_mean": (1.75, 0.48),
            "mean_leg_length": (1.68, -0.34),
            "dof_y": (1.50, -1.42),
            "dof_z": (-0.30, -1.52),
        }

    for i, feat in enumerate(desc_cols):
        vx, vy = loadings[i, 0] * 2.6, loadings[i, 1] * 2.6
        axes[1].annotate("", xy=(vx, vy), xytext=(0, 0),
                         arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.48", color="#c0392b", lw=2.0), zorder=5)
        lx, ly = label_pos[feat]
        axes[1].annotate(
            feat_lbls[feat], xy=(vx, vy), xytext=(lx, ly),
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cbd5e1", alpha=0.94, lw=0.75),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.85, ls=":", shrinkA=4, shrinkB=4),
            zorder=7,
        )
    axes[1].set_xlim(-2.1, 2.85)
    axes[1].set_ylim(-2.1, 2.35)
    axes[1].axhline(0, color="gray", ls="--", lw=0.9)
    axes[1].axvline(0, color="gray", ls="--", lw=0.9)
    axes[1].set_title("(b) PCA Feature Loadings (World-Frame DOF)", fontweight="bold", fontsize=10.6)
    axes[1].set_xlabel("PC1 Loading (dimensionless)", fontweight="bold", fontsize=10.0)
    axes[1].set_ylabel("PC2 Loading (dimensionless)", fontweight="bold", fontsize=10.0)
    axes[1].tick_params(labelsize=9.0)

    # Panel (c): Dual-Y-axis physical descriptors (counts left, leg length in meters right)
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    count_cols = ["n_segments", "n_leg_pairs", "dof_z"]
    count_labels = ["Spine\nSegs", "Limb\nPairs", "Pitch DOF\n(dof_z)", "Mean Leg\nLen. (m)"]
    n_t = len(TERRAIN_ORDER)
    width = 0.145
    offsets = np.linspace(-width * (n_t - 1) / 2, width * (n_t - 1) / 2, n_t)

    for x_i, col in enumerate(count_cols):
        for t_i, t_name in enumerate(TERRAIN_ORDER):
            vals = late_150.loc[late_150["terrain"] == t_name, col].values
            m = float(np.mean(vals))
            ci = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(max(1, len(vals)))
            ax3.bar(x_i + offsets[t_i], m, width=width, yerr=ci, capsize=2.0,
                    color=PALETTE_TERRAIN[t_name], edgecolor="#1e293b", lw=0.8,
                    label=(t_name if x_i == 0 else None), zorder=3)

    for t_i, t_name in enumerate(TERRAIN_ORDER):
        vals = late_150.loc[late_150["terrain"] == t_name, "mean_leg_length"].values
        m = float(np.mean(vals))
        ci = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(max(1, len(vals)))
        ax3_r.bar(3 + offsets[t_i], m, width=width, yerr=ci, capsize=2.0,
                  color=PALETTE_TERRAIN[t_name], edgecolor="#1e293b", lw=0.8, hatch="//", alpha=0.92, zorder=3)

    ax3.axvline(2.5, color="#475569", ls="--", lw=1.4, zorder=4)
    ax3.set_xticks([0, 1, 2, 3])
    ax3.set_xticklabels(count_labels, fontsize=9.4, fontweight="bold")
    ax3.set_xlim(-0.55, 3.55)
    ax3.set_ylim(0, 4.9)
    ax3_r.set_ylim(0, 0.90)
    ax3_r.grid(False)
    ax3.set_xlabel("Physical Descriptor", fontweight="bold", fontsize=10.0)
    ax3.set_ylabel("Counts (count, ±95% CI)", fontweight="bold", fontsize=10.0, color="#1e293b")
    ax3_r.set_ylabel("Mean Leg Length (m, hatched)", fontweight="bold", fontsize=9.8, color="#7c2d12")
    ax3.tick_params(axis="y", labelsize=9.0)
    ax3_r.tick_params(axis="y", colors="#7c2d12", labelsize=9.0)
    ax3.legend(loc="upper left", title="Terrain", fontsize=7.8, title_fontsize=8.4, frameon=True,
               handlelength=1.2, labelspacing=0.22)
    ax3.set_title("(c) Physical Descriptors (Last 150 Iters)", fontweight="bold", fontsize=10.6)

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

    clean_axes(axes[:2])
    ax3.spines["top"].set_visible(False)
    ax3_r.spines["top"].set_visible(False)
    fig.subplots_adjust(left=0.045, right=0.955, top=0.84, bottom=0.13, wspace=0.28)
    fig.suptitle(f"Physical Morphospace & Descriptor Comparison — {label_ctrl}", fontsize=13.5, fontweight="bold", y=0.98)
    save_pdf(fig, out_path, pad_inches=0.05)


# Appendix B: Complete 30-champion 2D atlas per controller
def plot_si_atlas_30runs(champs: list[dict], label_ctrl: str, out_path: Path):
    configure_style("notebook")
    cmap = {(c["terrain"], c["algo"], c["seed_idx"]): c for c in champs}
    # Compact 13.6 x 13.0 in canvas with tight tile gaps so rendered tile titles reach ~4.7 pt (vs ~2.3 pt before).
    fig, axes = plt.subplots(
        len(TERRAIN_ORDER), 6, figsize=(13.6, 13.0), squeeze=False,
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
                ax_cur.set_ylabel(t_name, fontsize=13.5, fontweight="bold", labelpad=8, color="#1e293b")
            if r_i == 0:
                ax_cur.annotate(f"{algo_l} — S{s_i}", xy=(0.5, 1.22), xycoords="axes fraction",
                                ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=PALETTE_ALGO[algo_l])

    fig.subplots_adjust(left=0.055, right=0.992, top=0.892, bottom=0.055)
    # Place vertical separator cleanly between column 2 (GHS S3) and column 3 (MCTS S1).
    x_sep = 0.5 * (axes[0, 2].get_position().x1 + axes[0, 3].get_position().x0)
    fig.add_artist(plt.Line2D([x_sep, x_sep], [0.05, 0.935], transform=fig.transFigure, color="#334155", ls="--", lw=2.0))
    legend_atlas = [
        mpatches.Patch(color="#27ae60", label="Green Frame = GHS"),
        mpatches.Patch(color="#2980b9", label="Blue Frame = MCTS"),
        mpatches.Patch(color="#16a34a", label="Green Joint = Yaw"),
        mpatches.Patch(color="#ea580c", label="Orange Joint = Pitch/Roll"),
        mpatches.Patch(color="#dc2626", label="Head Direction (▲)"),
    ]
    fig.legend(handles=legend_atlas, loc="lower center", ncol=5, fontsize=10.5, frameon=True,
               bbox_to_anchor=(0.52, 0.008), columnspacing=1.0, handlelength=1.4)
    fig.suptitle(f"Complete 2D Atlas of All 30 {label_ctrl} Champions (Left: GHS S1–S3  |  Right: MCTS S1–S3)",
                 fontsize=14.8, fontweight="bold", y=0.985)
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

    if args.only in ("all", "main"):
        plot_p1_f3_transfer_comparison(args.out_dir)
        generated.append("p1_f3_transfer_comparison.pdf")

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
        plot_p1_f2a_exploration_waste(df_mpc, args.out_dir)
        plot_p1_f2b_morphology_shift(df_mpc, df_ol, args.out_dir)
        generated.extend(["p1_f2a_exploration_waste.pdf", "p1_f2b_morphology_shift.pdf"])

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
