import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import crawl as C, fastsim as F, strategies as S
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
st=json.load(open('baselines/hunter-stand.json')); pr=json.load(open('runs/finalists/sym_g12c15.json'))
CANDS={"stand (réf.)":("cmd",st), "stand boost < 8 cm":("cmd",dict(st,boost_margin=0.08)),
       "stand boost < 12 cm":("cmd",dict(st,boost_margin=0.12)),
       "couché (réf.)":("crawl",pr), "couché fuite bord 18 cm":("crawl",dict(pr,m_edge=0.18)),
       "couché fuite bord 12 cm":("crawl",dict(pr,m_edge=0.12))}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def me(n):
    k,p=CANDS[n]
    return F.Entrant("cmd",p) if k=="cmd" else F.Entrant("onnx",C.build(p),"chase")
def job(x):
    n,o,s,sd=x
    return n,o,F.bout(me(n),oe(o),s,sd,0.5)["score"]
if __name__=="__main__":
    for k,p in CANDS.values():
        S.path_for(p) if k=="cmd" else C.build(p)
    jobs=[(n,o,s,sd) for n in CANDS for o in OPPS for s in (12100,12101,12102) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        print(f"{n:26s} r=0.5  V{w} N{len(rs)-w-l} D{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}", flush=True)
