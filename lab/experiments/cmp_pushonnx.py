import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import fastsim as F
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
PATH=str(Path('submissions/prone-pc2-push.onnx').resolve())
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    o,s,sd=x
    r=F.bout(F.Entrant("onnx",PATH,"chase"),oe(o),s,sd,0.5)
    return o,r["score"],r["reason"],r["elapsed"]
if __name__=="__main__":
    from duckfight.validation import validate_policy
    v=validate_policy(Path(PATH)); print("push.onnx valide:", v["valid"], "contrat", v.get("contract"), "inférence", v.get("test_inference_ms"), "ms")
    jobs=[(o,s,sd) for o in OPPS for s in (12000,12001) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    w=sum(x[1]==1 for x in out); l=sum(x[1]==0 for x in out)
    iw=sum(x[1]==1 for x in out if x[0]=="hold" or x[0].endswith("~inert"))
    print(f"push.onnx (PC2)  r=0.5  V{w} N{len(out)-w-l} D{l} / {len(out)}  score {(w+(len(out)-w-l)/2)/len(out):.3f}  au sol sortis {iw}/16")
    from collections import Counter
    print("défaites par adversaire:", dict(Counter(x[0] for x in out if x[1]==0)), "| instant médian des défaites:", sorted(x[3] for x in out if x[1]==0)[len([x for x in out if x[1]==0])//2] if l else None)
