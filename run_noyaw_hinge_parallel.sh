#!/usr/bin/env bash
set -u
cd "$HOME/RoboGrammar" || exit 1
PYTHON="$HOME/RoboGrammar/venv/bin/python3"

echo "[$(date)] Vérification pre-flight..."
"$PYTHON" -c "import pyrobotdesign as rd; assert hasattr(rd.MPPIOptimizer, 'last_sim_returns'); print('pyrobotdesign OK')" || exit 1
test -f data/designs/grammar_noyaw_hinge_fold90.dot || exit 1
test -f data/designs/grammar_noyaw_rigid.dot || exit 1
echo "[$(date)] ✅ Pre-flight OK — lancement immédiat (charnière 2-états + moteur Pitch)"

# 1. Priorité 1 : Conflit fort AVEC charnière 2-états 90° + moteur Pitch (23 règles)
nice -n 19 "$PYTHON" -u run_mcts_dual_env.py \
  --task-a NarrowTrenchTerrainTask --task-b LowTunnelTerrainTask \
  --grammar data/designs/grammar_noyaw_hinge_fold90.dot \
  -s 1 -j 32 -i 3000 -d 20 -l logs_noyaw_hinge_fold90_trench_lowtunnel_s1

# 2. Priorité 2 : Baseline rigide exacte sans Yaw aux pattes (19 règles)
nice -n 19 "$PYTHON" -u run_mcts_dual_env.py \
  --task-a NarrowTrenchTerrainTask --task-b LowTunnelTerrainTask \
  --grammar data/designs/grammar_noyaw_rigid.dot \
  -s 1 -j 32 -i 3000 -d 20 -l logs_noyaw_rigid_trench_lowtunnel_s1

# 3. Priorité 3 : Contrôle négatif (Wall + LowTunnel) avec charnière 2-états + moteur Pitch
nice -n 19 "$PYTHON" -u run_mcts_dual_env.py \
  --task-a WallTerrainTask --task-b LowTunnelTerrainTask \
  --grammar data/designs/grammar_noyaw_hinge_fold90.dot \
  -s 1 -j 32 -i 3000 -d 20 -l logs_noyaw_hinge_fold90_wall_lowtunnel_s1

echo "[$(date)] 🏁 Batch noyaw-hinge terminé."
