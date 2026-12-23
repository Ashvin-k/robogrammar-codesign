"""Launch RoboGrammar MCTS with the open-loop sep-CMA-ES controller."""

import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", str(REPO_ROOT / "data"))

# Import pyrobotdesign first from the active environment (requires last_sim_returns).
import pyrobotdesign as rd

assert hasattr(rd.MPPIOptimizer, "last_sim_returns"), (
    "Loaded pyrobotdesign build lacks MPPIOptimizer.last_sim_returns."
)

for p in (
    SCRIPT_DIR,
    REPO_ROOT,
    REPO_ROOT / "examples",
    REPO_ROOT / "examples/design_search",
    REPO_ROOT / "examples/graph_learning",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import design_search
from eval_gait_openloop import simulate_openloop

design_search.simulate = simulate_openloop
print("Open-loop sep-CMA-ES controller attached for MCTS.")

mcts_script = REPO_ROOT / "examples/design_search/design_search.py"
code = mcts_script.read_text()
main_block = "if __name__ == '__main__':\n" + code.split("if __name__ == '__main__':")[1]
design_search.__dict__["__name__"] = "__main__"
exec(compile(main_block, str(mcts_script), "exec"), design_search.__dict__)
