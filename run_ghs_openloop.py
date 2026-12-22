import os
import sys
import runpy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", os.path.join(BASE_DIR, "data"))

# 1. On importe pyrobotdesign EN PREMIER depuis le venv (avec last_sim_returns)
# Cela empêche les sous-scripts de charger l'ancien build/ local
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
print("✅ Contrôleur Open-Loop (CMA-ES) branché avec succès à la place du MPC !")

# 4. Exécution du script GHS officiel avec tous tes arguments en ligne de commande
ghs_script = os.path.join(BASE_DIR, "examples/graph_learning/heuristic_search_algo_mpc.py")
runpy.run_path(ghs_script, run_name="__main__")
