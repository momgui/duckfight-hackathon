import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import math, sys, numpy as np
import fastsim as F
from duckfight.match import round_seed
from duckfight.policy import HoldPolicy
class Const:
    def __init__(s,v): s.v=v; s.name='const'
    def __call__(s,obs): return s.v
def run(wname, cmd, T=4.0, seed=1):
    rules=F.make_rules(3.0, T)
    arena=F.arena_for(rules)
    me=F.CommanderPolicy(Const(cmd), wname)
    g=F.FastDuel(arena,[me,HoldPolicy()],['chase','idle'],rules,round_seed(seed,0))
    r=arena.robots[0]; el=0; v=None; traj=[]
    while v is None:
        v,el,_=g.step(el)
        x,y,yaw=g.location(0); up=g.data.xmat[r.trunk].reshape(3,3)[2,2]
        traj.append((el,x,y,yaw,up))
    t=np.array(traj); a=t[t[:,0]>=1.0]
    # velocity in body frame from 1s to end
    dx,dy=a[-1,1]-a[0,1],a[-1,2]-a[0,2]; dt=a[-1,0]-a[0,0]; yaw0=a[0,3]
    fwd=( dx*math.cos(yaw0)+dy*math.sin(yaw0))/dt; lat=(-dx*math.sin(yaw0)+dy*math.cos(yaw0))/dt
    dyaw=np.unwrap(a[:,3]); yr=(dyaw[-1]-dyaw[0])/dt
    return fwd,lat,yr,t[:,4].min()
if __name__=="__main__":
  for w in ["alpha_walking","velstand"]:
      print('==',w)
      for cmd in [(0,0,0),(0.3,0,0),(0.6,0,0),(0.9,0,0),(1.2,0,0),(-0.3,0,0),(0,0.3,0),(0,0.6,0),(0,0,1.0),(0,0,2.0),(0.5,0,1.0),(0.6,0.3,0)]:
          f,l,y,up=run(w,cmd)
          print(f'cmd={cmd}  fwd={f:+.3f} lat={l:+.3f} yaw={y:+.2f} min_up={up:.2f}')
