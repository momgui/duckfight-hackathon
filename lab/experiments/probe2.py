import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
from probe_walker import run
for w in ['alpha_walking','velstand']:
    print('==',w)
    for cmd in [(0,0,1.2),(0,0,1.4),(0,0,1.6),(0,0,3.0),(0.1,0,0),(0.15,0,0),(0.2,0,0),(0.1,0,0.8),(0.2,0,0.8),(0.3,0,0.8),(0.3,0,1.5),(0.6,0,0.8),(0.6,0,1.5),(0,-0.3,0),(0,0.15,0)]:
        f,l,y,up=run(w,cmd)
        print(f'cmd={cmd}  fwd={f:+.3f} lat={l:+.3f} yaw={y:+.2f} min_up={up:.2f}')
