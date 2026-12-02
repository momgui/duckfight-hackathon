import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
pr=json.load(open('runs/finalists/sym_g12c15.json'))
CANDS={"couché (réf.)":pr,
       "départ pose repos 1,2 s":dict(pr,start=1.2),
       "départ pose repos 1,5 s":dict(pr,start=1.5),
       "repos 1,2 s + fuite bord 18 cm":dict(pr,start=1.2,m_edge=0.18),
       "repos 1,5 s + fuite bord 18 cm":dict(pr,start=1.5,m_edge=0.18)}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    n,o,s,sd=x
    return n,o,F.bout(F.Entrant("onnx",C.build(CANDS[n]),"chase"),oe(o),s,sd,0.5)["score"]
def opening(p, seed=12100):
    """our radial displacement during the first 2 s against hold at 0.5 m (positive = towards the edge)"""
    from duckfight.match import round_seed
    rules=F.make_rules(0.5,3.0); arena=F.arena_for(rules)
    g=F.FastDuel(arena,[F.FastOnnx(C.build(p)),F.Entrant('hold',None,'idle').load()],['chase','idle'],rules,round_seed(seed,0))
    el=0; v=None; r0=None; out={}
    while v is None:
        v,el,_=g.step(el); x,y,_=g.location(0); r=math.hypot(x,y)
        if r0 is None: r0=r
        for tt in (1.0,2.0,3.0):
            if tt not in out and el>=tt-1e-9: out[tt]=round((r-r0)*100,1)
    return out
if __name__=="__main__":
    for n,p in CANDS.items(): C.build(p); print(f"{n:32s} recul vers le bord à 1 / 2 / 3 s (cm): {opening(p)}", flush=True)
    Q=["vel_chase","rookie","vel_pressure","rookie~inert","hold"]  # where the prone fighter loses most, plus hold
    jobs=[(n,o,s,sd) for n in CANDS for o in Q for s in (12100,) for sd in ((0,1),(1,0))]  # 10 bouts per variant
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        iw=sum(x[2]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        print(f"{n:32s} r=0.5  V{w} N{len(rs)-w-l} D{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}  au sol sortis {iw}/4", flush=True)
