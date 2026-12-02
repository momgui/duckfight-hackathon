import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json
from concurrent.futures import ProcessPoolExecutor
import crawl as C, fastsim as F, prone_search as P
ip=json.load(open('runs/finalists/prone_g6c9.json'))
base={k:ip[k] for k in ("crawl","spin","db","k_push","m_edge","crawl_amp","crawl_freq","spin_amp","spin_freq")}
def sym(a_th,k_steer,m_close,d_close=0.2):
    p=dict(base); p.update({"mode":"seek3","spin_left":True,"crawl_left":False,"a_th":a_th,"k_steer":k_steer,
                            "m_close":m_close,"d_close":d_close}); return p
VAR={"g6c9(one-way)":ip}
for a in (0.6,1.2):
    for ks in (1.0,3.0):
        for mc in (0.02,0.10):
            VAR[f"sym a{a} ks{ks} mc{mc}"]=sym(a,ks,mc)
OPPS=["hold","rookie","rookie~inert","alpha_chase","alpha_chase~inert","vel_pressure","rookie_aggr","vel_counter"]
def job(x):
    n,o,s,sd,r=x
    res=F.bout(F.Entrant("onnx",C.build(VAR[n]),"chase"),P.opp_ent(o),s,sd,r)
    return n,o,res["score"],res["opp_min_margin"]
if __name__=="__main__":
    for p in VAR.values(): C.build(p)
    jobs=[(n,o,s,sd,r) for n in VAR for o in OPPS for s in (9900,) for sd in ((0,1),(1,0)) for r in (0.5,1.0)]
    with ProcessPoolExecutor(10) as ex: out=list(ex.map(job,jobs,chunksize=1))
    for n in VAR:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        hm=min(x[3] for x in rs if x[1] in("hold","rookie~inert","alpha_chase~inert"))
        per={o:"".join({1:"W",0:"L",0.5:"D",None:"?"}[x[2]] for x in rs if x[1]==o) for o in OPPS}
        print(f"{n:22s} W{w} D{len(rs)-w-l} L{l}  closest inert-to-edge {hm:.2f} m", per, flush=True)
    json.dump(VAR, open('runs/prone/sym_variants.json','w'))
