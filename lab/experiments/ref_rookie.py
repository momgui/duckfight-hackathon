import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import sys
from concurrent.futures import ProcessPoolExecutor
import finalize as FZ
if __name__ == "__main__":
    R = str(FZ.KIT / 'examples/baselines/rookie-starter.onnx')
    jobs = [(R, o, r, [601, 602, 603, 604, 605]) for r in (0.5, 1.0) for o in FZ.OPPS]
    with ProcessPoolExecutor(10) as ex:
        rows = list(ex.map(FZ.official, jobs))
    lines = ['| Rayon | Adversaire | V | N | D |', '|---|---|---|---|---|']
    t = [0, 0, 0]
    for opp, r, w, d, l, v, _ in rows:
        t = [t[0] + w, t[1] + d, t[2] + l]
        lines.append(f'| {r} | {opp} | {w} | {d} | {l} |')
    lines.append(f'| | **Total** | **{t[0]}** | **{t[1]}** | **{t[2]}** |')
    open('submissions/rookie-starter-reference.md', 'w').write(
        '# rookie-starter (référence), évaluateur officiel, graines 601-605, deux côtés\n\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))
