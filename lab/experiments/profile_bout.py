import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import cProfile, pstats, time, tempfile
from pathlib import Path
from duckfight.config import Rules, robot_directory
from duckfight.engine import Duel
from duckfight.policy import PolicySpec, load_policy
from duckfight.scene import build_arena
from duckfight.match import round_seed
rules = Rules(radius=0.5, time_limit=30.0, max_rounds=1, wins_to_take_match=1)
t=time.time(); arena = build_arena(robot_directory(), rules); print('arena', time.time()-t)
specs=[PolicySpec('examples/baselines/rookie-starter.onnx','pressure'), PolicySpec('policies/velstand.onnx','pressure')]
def bout():
    g = Duel(arena, [load_policy(s) for s in specs], [s.strategy for s in specs], rules, round_seed(3,0))
    return g.run()
t=time.time(); r=bout(); print('bout', time.time()-t, r.verdict, r.elapsed)
cProfile.run('bout()', '/tmp/prof.out') if False else None
pr=cProfile.Profile(); pr.enable(); bout(); pr.disable()
pstats.Stats(pr).sort_stats('tottime').print_stats(22)
