import sys, runpy
import openloop_eval as ole

if "--offset-max" in sys.argv:
    idx = sys.argv.index("--offset-max")
    ole.OFFSET_MAX = float(sys.argv[idx + 1])
    del sys.argv[idx:idx + 2]
else:
    ole.OFFSET_MAX = 0.20

print(f"🔒 [V3] openloop_eval.OFFSET_MAX = {ole.OFFSET_MAX:.4f} rad")
runpy.run_path("run_mcts_dual_env.py", run_name="__main__")
