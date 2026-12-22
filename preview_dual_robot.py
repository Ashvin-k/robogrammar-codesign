import os
import sys
import ast
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", os.path.join(BASE_DIR, "data"))

import pyrobotdesign as rd
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "examples/design_search"))

import design_search as ds
import run_mcts_dual_env as rmd


def quat_to_rotmat(q):
    w = float(q.w() if callable(q.w) else q.w)
    x = float(q.x() if callable(q.x) else q.x)
    y = float(q.y() if callable(q.y) else q.y)
    z = float(q.z() if callable(q.z) else q.z)
    n = np.sqrt(w*w + x*x + y*y + z*z)
    if n < 1e-9:
        return np.eye(3)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def compute_segments(robot):
    """Cinématique directe 3D dans le repère monde du simulateur (+X avant, +Y haut, +Z latéral)."""
    R_sim = np.diag([-1.0, 1.0, -1.0])  # Rotation 180° autour de Y comme dans design_search.py
    n = len(robot.links)
    p_start = np.zeros((n, 3))
    p_end = np.zeros((n, 3))
    R_world = [np.eye(3) for _ in range(n)]
    segs = []

    for i, link in enumerate(robot.links):
        p = int(link.parent)
        R_loc = quat_to_rotmat(link.joint_rot)
        if p < 0:
            p_start[i] = np.zeros(3)
            R_world[i] = R_sim @ R_loc
        else:
            p_dir = R_world[p] @ np.array([1.0, 0.0, 0.0])
            p_start[i] = p_start[p] + float(link.joint_pos) * float(robot.links[p].length) * p_dir
            R_world[i] = R_world[p] @ R_loc

        p_end[i] = p_start[i] + float(link.length) * (R_world[i] @ np.array([1.0, 0.0, 0.0]))
        j_rgb = (float(link.joint_color[0]), float(link.joint_color[1]), float(link.joint_color[2]))
        j_type = str(link.joint_type).split(".")[-1]
        is_spine = abs(float(link.radius) - 0.045) < 1e-3
        is_dual = (j_rgb[2] > 0.65 and j_rgb[1] > 0.45 and j_rgb[0] < 0.35)

        segs.append({
            "idx": i,
            "start": p_start[i].copy(),
            "end": p_end[i].copy(),
            "radius": float(link.radius),
            "is_spine": is_spine,
            "joint_type": j_type,
            "joint_rgb": j_rgb,
            "is_dual": is_dual,
        })
    return segs


def draw_ortho(ax, segs, h_ax, v_ax, d_ax, lim_h, lim_v, title):
    ax.set_facecolor("#f8fafc")
    ax.grid(True, color="#e2e8f0", lw=0.7, zorder=0)

    # Ordre de profondeur (peintre)
    order = sorted(range(len(segs)), key=lambda i: 0.5 * (segs[i]["start"][d_ax] + segs[i]["end"][d_ax]))
    for i in order:
        s = segs[i]
        x0, y0 = s["start"][h_ax], s["start"][v_ax]
        x1, y1 = s["end"][h_ax], s["end"][v_ax]
        lw = 12 if s["is_spine"] else 7
        fc = "#475569" if s["is_spine"] else "#94a3b8"
        ax.plot([x0, x1], [y0, y1], color="#0f172a", lw=lw + 2.4, solid_capstyle="round", zorder=3)
        ax.plot([x0, x1], [y0, y1], color=fc, lw=lw, solid_capstyle="round", zorder=3.5)
        if s["idx"] == 0:
            # Flèche rouge indiquant la direction avant (+X)
            ax.annotate("", xy=(x0 + (0.09 if h_ax == 0 else 0.0), y0),
                        xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.2), zorder=12)

    # Dessiner les joints par-dessus
    for s in segs:
        if s["idx"] == 0:
            continue
        jx, jy = s["start"][h_ax], s["start"][v_ax]
        if s["is_dual"]:
            ax.scatter([jx], [jy], color="#06b6d4", marker="D", s=135, edgecolors="#0f172a", lw=1.4, zorder=11)
        elif s["joint_type"] == "HINGE":
            jc = "#16a34a" if s["joint_rgb"][1] > s["joint_rgb"][0] + 0.05 else "#ea580c"
            ax.scatter([jx], [jy], color=jc, marker="o", s=70, edgecolors="#0f172a", lw=1.0, zorder=9)
        else:
            ax.scatter([jx], [jy], color="#cbd5e1", marker="s", s=38, edgecolors="#334155", lw=0.8, zorder=8)

    ax.set_xlim(lim_h)
    ax.set_ylim(lim_v)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)


def render_pair_png(robot_a, robot_b, labels, out_path, subtitle=""):
    segs_a = compute_segments(robot_a)
    segs_b = compute_segments(robot_b)
    ca, xa, ya, za = rmd.measure_collision_and_bbox(robot_a)
    cb, xb, yb, zb = rmd.measure_collision_and_bbox(robot_b)

    # Échelle commune sur les 2 états pour une comparaison visuelle fidèle
    all_pts = np.array([s[k] for segs in (segs_a, segs_b) for s in segs for k in ("start", "end")])
    margin = 0.12
    mins = all_pts.min(axis=0) - margin
    maxs = all_pts.max(axis=0) + margin
    span = float(np.max(maxs - mins))
    c = 0.5 * (mins + maxs)
    lims = [(c[d] - span/2, c[d] + span/2) for d in range(3)]

    views = [
        ("TOP VIEW (X forward, Z width)",   0, 2, 1),
        ("SIDE VIEW (X forward, Y height)", 0, 1, 2),
        ("FRONT VIEW (Z width, Y height)",  2, 1, 0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2))
    rows = [
        ("STATE A (Env A)", segs_a, f"W_z={za:.2f}m | L_x={xa:.2f}m | H_y={ya:.2f}m | Coll={ca}", "#0284c7"),
        ("STATE B (Env B)", segs_b, f"W_z={zb:.2f}m | L_x={xb:.2f}m | H_y={yb:.2f}m | Coll={cb}", "#d97706"),
    ]

    for r_i, (state_lbl, segs, dims_txt, border_c) in enumerate(rows):
        for c_j, (v_name, h_ax, v_ax, d_ax) in enumerate(views):
            ax = axes[r_i, c_j]
            draw_ortho(ax, segs, h_ax, v_ax, d_ax, lims[h_ax], lims[v_ax],
                       f"{v_name}" if r_i == 0 else "")
            for sp in ax.spines.values():
                sp.set_edgecolor(border_c)
                sp.set_linewidth(2.2)
            if c_j == 0:
                ax.set_ylabel(f"{state_lbl}\n{dims_txt}", fontsize=11, fontweight="bold", color=border_c, labelpad=10)

    legend_handles = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#06b6d4", markeredgecolor="#0f172a", markersize=10, label="2-State Joint (Fixed Switch)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#ea580c", markeredgecolor="#0f172a", markersize=8, label="Active Hinge (Pitch)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#16a34a", markeredgecolor="#0f172a", markersize=8, label="Active Hinge (Yaw)"),
        plt.Line2D([0], [0], color="#dc2626", lw=2.2, label="Forward (+X)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=10.5, frameon=True, bbox_to_anchor=(0.5, 0.01))
    lbl_str = ", ".join(labels) if labels else "Rigid (no 2-state joint)"
    fig.suptitle(f"Dual-State Robot Preview — [{lbl_str}]\n{subtitle}", fontsize=14.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"✅ Image générée : {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Visualise les 2 états (A vs B) d'un robot 2-states en PNG.")
    ap.add_argument("--grammar", default="data/designs/grammar_dual_fold90.dot")
    ap.add_argument("--demo", action="store_true", help="Affiche le bipède de test avec dual_yaw_0_to_90 à la hanche")
    ap.add_argument("--csv", type=str, help="CSV d'un run run_mcts_dual_env.py")
    ap.add_argument("--iter", type=int, default=None, help="Itération précise du CSV (sinon prend le meilleur score)")
    ap.add_argument("--rule-seq", type=str, default=None, help="Séquence de règles manuelle, ex: '[0, 2, ...]'")
    ap.add_argument("--out", default="dual_robot_preview.png")
    args = ap.parse_args()

    rules = [rd.create_rule_from_graph(g) for g in rd.load_graphs(args.grammar)]

    if args.demo:
        g, seq = ds.make_initial_graph(), []
        for r_idx in [0, 2, 4, 5, 6, 7, 9, 9, 10, 10, 20]:
            ms = list(ds.get_applicable_matches(rules[r_idx], g))
            if ms:
                g = rd.apply_rule(rules[r_idx], g, ms[0]); seq.append(r_idx)
        while ds.has_nonterminals(g):
            avail = [i for i, r in enumerate(rules) if list(ds.get_applicable_matches(r, g))]
            r_idx = 18 if 18 in avail else avail[0]
            g = rd.apply_rule(rules[r_idx], g, list(ds.get_applicable_matches(rules[r_idx], g))[0])
            seq.append(r_idx)
        sub = f"Demo Biped (Hip 90° Fold) | rules={seq}"
    elif args.csv:
        rows = list(csv.DictReader(open(args.csv)))
        row = next(r for r in rows if int(r["iteration"]) == args.iter) if args.iter is not None else max(rows, key=lambda r: float(r["result"]))
        seq = ast.literal_eval(row["rule_seq"])
        sub = f"Iter {row['iteration']} | A={float(row['reward_a']):.3f}, B={float(row['reward_b']):.3f}, Mean={float(row['result']):.3f}"
    elif args.rule_seq:
        seq = ast.literal_eval(args.rule_seq)
        sub = f"Custom rule_seq={seq}"
    else:
        ap.error("Spécifie --demo, --csv ou --rule-seq")

    ra, rb, labels = rmd.build_dual_robots(rules, seq)
    render_pair_png(ra, rb, labels, args.out, subtitle=sub)


if __name__ == "__main__":
    main()