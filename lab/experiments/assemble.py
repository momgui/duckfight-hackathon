import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
g12=json.load(open('runs/finalists/sym_g12c15.json'))
crawl=json.load(open('runs/forward_drill/best_real.json'))['gait']
pivot=json.load(open('runs/spin_drill/best_clock.json'))['gait']
pushf=json.load(open('runs/push_clock/best.json'))['fighter']
base=dict(g12, crawl=crawl, spin=pivot, spin_left=True, spin_one_way=True, db=[0.0, 0.0, -1.0],
          crawl_amp=1.0, crawl_freq=1.0, spin_amp=1.0, spin_freq=1.0)
withpush=dict(base, push=pushf['push'], push_db=pushf['push_db'], push_left=False, d_push=0.40)
CANDS={"g12c15 (réf.)":g12, "push.onnx (réf.)":str(Path('submissions/prone-pc2-push.onnx').resolve()),
       "nouveau: rampe + pivot":base, "nouveau: rampe + pivot, pivot dès 0,6 rad":dict(base, a_th=0.6),
       "nouveau: rampe + pivot + poussée":withpush}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def path(n):
    c=CANDS[n]; return c if isinstance(c,str) else C.build(c)
def job(x):
    n,o,s,sd=x
    return n,o,F.bout(F.Entrant("onnx",path(n),"chase"),oe(o),s,sd,0.5)["score"]
if __name__=="__main__":
    from duckfight.validation import validate_policy
    for n in CANDS: assert validate_policy(Path(path(n)))['valid'], n
    jobs=[(n,o,s,sd) for n in CANDS for o in OPPS for s in (12000,12001,12002) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        iw=sum(x[2]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        print(f"{n:42s} r=0.5  V{w} N{len(rs)-w-l} D{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}  au sol sortis {iw}/24", flush=True)
    json.dump({k:v for k,v in CANDS.items() if not isinstance(v,str)}, open('runs/assemble_cands.json','w'))
