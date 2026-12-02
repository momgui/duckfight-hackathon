import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
base=json.load(open('runs/finalists/sym_g12c15.json'))
b=json.load(open('runs/pc2_push_combat/best.json'))['fighter']
def wp(d): return dict(base, push=b['push'], push_db=b['push_db'], push_left=False, d_push=d)
CANDS={"g12c15 (réf.)":base, "g12c15 + poussée combat < 40 cm":wp(0.40), "g12c15 + poussée combat < 30 cm":wp(0.30)}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    n,o,s,sd=x
    return n,o,F.bout(F.Entrant("onnx",C.build(CANDS[n]),"chase"),oe(o),s,sd,0.5)["score"]
if __name__=="__main__":
    from pathlib import Path
    from duckfight.validation import validate_policy
    for n,p in CANDS.items(): assert validate_policy(Path(C.build(p)))['valid'], n
    jobs=[(n,o,s,sd) for n in CANDS for o in OPPS for s in (12000,12001) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        iw=sum(x[2]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        print(f"{n:34s} r=0.5  V{w} N{len(rs)-w-l} D{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}  au sol sortis {iw}/16", flush=True)
    json.dump(CANDS, open('runs/pc2_push_combat/fight_cands.json','w'))
