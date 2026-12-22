import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", os.path.join(BASE_DIR, "data"))

# 1. On importe pyrobotdesign EN PREMIER depuis le venv (avec last_sim_returns)
import pyrobotdesign as rd
assert hasattr(rd.MPPIOptimizer, "last_sim_returns"), (
    "ERREUR: C'est l'ancien pyrobotdesign qui est chargé !"
)

# 2. Ajout des chemins Python de RoboGrammar
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "examples"))
sys.path.insert(0, os.path.join(BASE_DIR, "examples/design_search"))
sys.path.insert(0, os.path.join(BASE_DIR, "examples/graph_learning"))

# 3. Remplacement du contrôleur MPC par le contrôleur Open-Loop
import design_search
from openloop_eval import simulate_openloop

design_search.simulate = simulate_openloop
print("✅ Contrôleur Open-Loop (CMA-ES) branché avec succès pour MCTS !")

# 4. Exécution du bloc principal de design_search.py avec tes arguments habituels
mcts_script = os.path.join(BASE_DIR, "examples/design_search/design_search.py")
with open(mcts_script, "r") as f:
    code = f.read()

main_block = "if __name__ == '__main__':\n" + code.split("if __name__ == '__main__':")[1]
design_search.__dict__["__name__"] = "__main__"
exec(compile(main_block, mcts_script, "exec"), design_search.__dict__)
