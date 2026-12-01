import sys, time
import fastsim as F, strategies as S
from concurrent.futures import ProcessPoolExecutor
from search import BASE_PANEL, entrant
P=S.to_params(S.DEFAULT2,'alpha_walking','hunter2')
def run(args):
    fast, opp, seed, sides = args
    if fast:
        import fastservo; fastservo.install()
    t=time.time(); r=F.bout(F.Entrant('cmd',P), entrant(BASE_PANEL[opp]), seed, sides, 0.5)
    return (r['reason'], r['elapsed'], r['contact_s'], r['steps'], r['opp_min_margin']), time.time()-t
if __name__=='__main__':
    S.path_for(P)
    cases=[(o,s,sd) for o in ['vel_pressure','rookie','alpha_chase','hold','rookie_aggr'] for s in (31,32) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(10, max_tasks_per_child=1) as ex:
        ref=list(ex.map(run,[(False,)+c for c in cases])); new=list(ex.map(run,[(True,)+c for c in cases]))
    same=sum(a[0]==b[0] for a,b in zip(ref,new))
    print(f'identical {same}/{len(cases)}  time ref={sum(a[1] for a in ref):.0f}s fast={sum(b[1] for b in new):.0f}s')
    for a,b in zip(ref,new):
        if a[0]!=b[0]: print('DIFF',a[0],b[0])
