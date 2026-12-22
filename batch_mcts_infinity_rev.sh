#!/bin/bash

JOBS=32
GRAMMAR="data/designs/grammar_apr30.dot"

RUNS=(
    "NarrowTrenchTerrainTask 3 logs_mcts_openloop_trench_seed3"
    "NarrowTrenchTerrainTask 2 logs_mcts_openloop_trench_seed2"
    "NarrowTrenchTerrainTask 1 logs_mcts_openloop_trench_seed1"
    "LowTunnelTerrainTask 3 logs_mcts_openloop_lowtunnel_seed3"
    "LowTunnelTerrainTask 2 logs_mcts_openloop_lowtunnel_seed2"
    "LowTunnelTerrainTask 1 logs_mcts_openloop_lowtunnel_seed1"
    "GapTerrainTask 3 logs_mcts_openloop_gap_seed3"
    "GapTerrainTask 2 logs_mcts_openloop_gap_seed2"
    "GapTerrainTask 1 logs_mcts_openloop_gap_seed1"
    "NewSteppedTerrainTask2 3 logs_mcts_openloop_newstep2_seed3"
)

echo "🚀 Démarrage batch MCTS Open-Loop (ordre inverse) sur $(hostname) avec $JOBS cœurs ($(date))"

for run in "${RUNS[@]}"; do
    read -r TASK SEED LOGDIR <<< "$run"
    echo "============================================================"
    echo "▶️ [$(date)] MCTS | $TASK | Seed $SEED -> $LOGDIR (-j $JOBS)"
    echo "============================================================"

    nice -n 19 python3 -u run_mcts_openloop.py \
        -a mcts -j "$JOBS" -i 3000 -d 20 \
        -s "$SEED" -l "$LOGDIR" "$TASK" "$GRAMMAR"

    echo "✅ [$(date)] Terminé : $LOGDIR (code sortie: $?)"
done

echo "🏁 Batch MCTS (ordre inverse) terminé ($(date))"
