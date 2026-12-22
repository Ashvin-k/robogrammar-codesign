import re, sys, time
import numpy as np
import pyrobotdesign as rd
import openloop_eval as ole
import run_mcts_dual_env as rmd

sys.path.insert(0, "examples/design_search")
import design_search as ds
import tasks as tasks_mod

GRAMMAR_PATH = "data/designs/grammar_v3_fixed_dual.dot"
with open(GRAMMAR_PATH) as f:
    rule_names = re.findall(r'digraph\s+(\w+)\s*\{', f.read())
R = {name: i for i, name in enumerate(rule_names)}
rules = [rd.create_rule_from_graph(g) for g in rd.load_graphs(GRAMMAR_PATH)]

def build_seq(hip_front, hip_back, two_links=False):
    seq = [
        R["make_robot"],
        R["append_body"],
        R["end_head"],
        R["end_tail"],
        R["make_swing_body_joint"],
        R[hip_front],
        R[hip_back],
        R["make_long_limb_link" if not two_links else "make_normal_limb_link"],
        R["make_long_limb_link" if not two_links else "make_normal_limb_link"],
        R["make_swing_limb_joint"],
        R["make_swing_limb_joint"],
    ]
    if two_links:
        seq += [
            R["append_limb_link"],
            R["append_limb_link"],
            R["make_normal_limb_link"],
            R["make_normal_limb_link"],
            R["make_obtuse_lift_limb_joint"],
            R["make_obtuse_lift_limb_joint"],
        ]
    seq += [R["end_limb"], R["end_limb"]]
    return seq

def inspect_robot(robot):
    pos, self_col = ds.presimulate(robot)
    sim = rd.BulletSimulation(1.0 / 240.0)
    sim.add_robot(robot, pos, rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
    ridx = sim.find_robot_index(robot)
    dof = sim.get_robot_dof_count(ridx)
    lo, hi = np.zeros(3), np.zeros(3)
    sim.get_robot_world_aabb(ridx, lo, hi)
    return dict(dof=dof, col=self_col, wx=hi[0]-lo[0], hy=hi[1]-lo[1], wz=hi[2]-lo[2])

print("=== 1) Vérification géométrique (col doit être 0/0) ===")
valid_pairs = {}
for mname, two_links in [("Salamandre 1-link (Yaw)", False), ("Quadrupède 2-links (Yaw+Lift)", True)]:
    print(f"\n[{mname}]")
    combos = [
        ("Wide (0, 0)",        "make_body_with_legs_0",                  "make_body_with_legs_0"),
        ("Fold (+90, -90)",    "make_body_with_legs_90",                 "make_body_with_legs_neg90"),
        ("Fold (-90, +90)",    "make_body_with_legs_neg90",              "make_body_with_legs_90"),
        ("DUAL (+90/-90 -> 0)","make_body_with_legs_dual_90_to_0",       "make_body_with_legs_dual_neg90_to_0"),
        ("DUAL (-90/+90 -> 0)","make_body_with_legs_dual_neg90_to_0",    "make_body_with_legs_dual_90_to_0"),
    ]
    for label, hf, hb in combos:
        rob_a, rob_b, _ = rmd.build_dual_robots(rules, build_seq(hf, hb, two_links))
        ia, ib = inspect_robot(rob_a), inspect_robot(rob_b)
        print(
            f"  {label:22s} | DOF={ia['dof']:2d} | col={int(ia['col'])}/{int(ib['col'])} | "
            f"W_z: {ia['wz']:.2f}->{ib['wz']:.2f}m | H_y: {ia['hy']:.2f}->{ib['hy']:.2f}m"
        )
        if label.startswith("DUAL") and not ia["col"] and not ib["col"] and mname not in valid_pairs:
            valid_pairs[mname] = (hf, hb, two_links)

tasks = {
    "Trench":    tasks_mod.NarrowTrenchTerrainTask(),
    "LowTunnel": tasks_mod.LowTunnelTerrainTask(),
    "TwinRails": tasks_mod.TwinRailsTerrainTask(),
    "Hill":      tasks_mod.HillTerrainTask(),
}

def eval_one(robot, task, seed=42, threads=32):
    _, rew = ole.simulate_openloop(robot, task, seed, threads)
    return float(rew) if rew is not None else -1.0

DEFAULT_OFF = ole.OFFSET_MAX
t0 = time.time()

print("\n=== 2) Smoke Test : impact du bridage d'offset ===")
for mname, (hf, hb, two_links) in valid_pairs.items():
    rob_fold, rob_wide, _ = rmd.build_dual_robots(rules, build_seq(hf, hb, two_links))
    print(f"\n--- {mname} ({hf} / {hb}) ---")
    for off_label, off_val in [("LIBRE (90°)", DEFAULT_OFF), ("BRIDE 0.20 rad (~11°)", 0.20), ("BRIDE 0.00 rad (0°)", 0.0)]:
        ole.OFFSET_MAX = off_val
        s_fold = {k: eval_one(rob_fold, t) for k, t in tasks.items()}
        s_wide = {k: eval_one(rob_wide, t) for k, t in tasks.items()}
        print(f"\n  [OFFSET_MAX = {off_label}]")
        print(f"    {'Config':14s} | {'Trench':>7s} | {'LowTun':>7s} | {'TwinR':>7s} | {'Hill':>7s}")
        print(f"    {'RIGID Replié':14s} | {s_fold['Trench']:7.3f} | {s_fold['LowTunnel']:7.3f} | {s_fold['TwinRails']:7.3f} | {s_fold['Hill']:7.3f}")
        print(f"    {'RIGID Large':14s} | {s_wide['Trench']:7.3f} | {s_wide['LowTunnel']:7.3f} | {s_wide['TwinRails']:7.3f} | {s_wide['Hill']:7.3f}")
        for b_name in ["LowTunnel", "TwinRails", "Hill"]:
            m_fold = 0.5 * (s_fold["Trench"] + s_fold[b_name])
            m_wide = 0.5 * (s_wide["Trench"] + s_wide[b_name])
            m_dual = 0.5 * (s_fold["Trench"] + s_wide[b_name])
            m_swap = 0.5 * (s_wide["Trench"] + s_fold[b_name])
            delta = m_dual - max(m_fold, m_wide)
            mark = "✅ DUAL GAGNE" if delta > 0.02 else "❌ rigide devant"
            print(
                f"       Trench + {b_name:9s} | FixFold={m_fold:.3f} | FixWide={m_wide:.3f} | "
                f"Swap={m_swap:.3f} | DUAL={m_dual:.3f} (Δ={delta:+.3f}) {mark}"
            )

ole.OFFSET_MAX = DEFAULT_OFF
print(f"\nTerminé en {time.time()-t0:.1f} s")
