import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import sys, json, math, numpy as np
import fastsim as F, strategies as S
from duckfight.match import round_seed
from search import BASE_PANEL, entrant
def trace(p, opp, seed=5000, sides=(0,1), radius=0.5, every=25):
    rules=F.make_rules(radius,30.0); arena=F.arena_for(rules)
    me=F.Entrant('cmd',p).load(); op=entrant(BASE_PANEL[opp]).load()
    pols=[me,op] if sides==(0,1) else [op,me]; strat=['chase',BASE_PANEL[opp][2]] if sides==(0,1) else [BASE_PANEL[opp][2],'chase']
    g=F.FastDuel(arena,pols,strat,rules,round_seed(seed,0)); a=sides.index(0)
    el=0; v=None; k=0
    while v is None:
        v,el,_=g.step(el); k+=1
        if k%every==0:
            R=arena.robots; mx,my,myaw=g.location(a); ox,oy,_=g.location(1-a)
            up_me=g.data.xmat[R[a].trunk].reshape(3,3)[2,2]; up_op=g.data.xmat[R[1-a].trunk].reshape(3,3)[2,2]
            d=math.hypot(ox-mx,oy-my)
            print(f't={el:5.2f} me=({mx:+.2f},{my:+.2f}) r={math.hypot(mx,my):.2f} up={up_me:.2f} | opp r={math.hypot(ox,oy):.2f} up={up_op:.2f} | dist={d:.2f}')
    print(v, el)
if __name__=='__main__':
    src=sys.argv[1]; opp=sys.argv[2]; radius=float(sys.argv[3]) if len(sys.argv)>3 else 0.5
    d=json.load(open(src)); p=d.get('params',d)
    if 'best_params' in d: p=d['best_params']
    trace(p, opp, radius=radius)
