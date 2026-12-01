"""Export a searched commander to ONNX, validate it, and run the kit's OFFICIAL evaluator.

  python finalize.py runs/search1/best.json --name hunter-v1 --seeds 601 602 603 604 605
Writes lab/submissions/<name>.onnx (+ .sha256) and lab/submissions/<name>-report.md.
Official evaluation runs one opponent per process in parallel (each is the unmodified
`duckfight.evaluation.evaluate`).
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402
import strategies as S  # noqa: E402

KIT = F.KIT
OPPS = {
    "velstand/pressure": (str(KIT / "policies/velstand.onnx"), "pressure"),
    "velstand/counter": (str(KIT / "policies/velstand.onnx"), "counter"),
    "alpha/pressure": (str(KIT / "policies/alpha_walking.onnx"), "pressure"),
    "alpha/chase": (str(KIT / "policies/alpha_walking.onnx"), "chase"),
    "hold": ("hold", "idle"),
    "rookie-starter": (str(KIT / "examples/baselines/rookie-starter.onnx"), "chase"),
    "rookie_aggr": (str(LAB / "opponents/rookie_aggr.onnx"), "chase"),
}
# Team baseline: every new fighter is also scored head-to-head against it (not part of the
# historical 7-opponent table, so totals stay comparable).
BASELINE = LAB / "baselines/hunter-stand.onnx"
if BASELINE.exists() and "--no-baseline" not in sys.argv:
    OPPS["BASELINE hunter-stand"] = (str(BASELINE), "chase")


def official(args):
    onnx_path, opp, radius, seeds = args
    from duckfight.config import robot_directory
    from duckfight.evaluation import evaluate
    from duckfight.policy import PolicySpec

    src, strat = OPPS[opp]
    rep = evaluate(robot_directory(), (PolicySpec(onnx_path), PolicySpec(src, strat)),
                   F.make_rules(radius, 30.0), seeds)
    reasons = [b["reason"] for b in rep["bouts"]]
    return opp, radius, rep["wins"][0], rep["draws"], rep["wins"][1], rep["voids"], reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[601, 602, 603, 604, 605])
    ap.add_argument("--radius", type=float, nargs="*", default=[0.5, 1.0])
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()
    data = json.loads(Path(a.params).read_text())
    params = data.get("params", data)
    out_dir = LAB / "submissions"
    out_dir.mkdir(exist_ok=True)
    onnx_path = out_dir / f"{a.name}.onnx"
    if params.get("mode"):  # prone fighters from crawl.py
        import onnx
        import crawl as C
        onnx.save(C.build_model(params), str(onnx_path))
    else:
        S.export(params, onnx_path)
    from duckfight.validation import validate_policy

    v = validate_policy(onnx_path)
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    (out_dir / f"{a.name}.sha256").write_text(f"{sha}  {onnx_path.name}\n")
    print("valid:", v.get("valid"), "sha256:", sha, "size:", onnx_path.stat().st_size)
    jobs = [(str(onnx_path), o, r, a.seeds) for r in a.radius for o in OPPS]
    with ProcessPoolExecutor(min(10, len(jobs))) as ex:
        rows = list(ex.map(official, jobs))
    lines = [f"# {a.name}", "", f"- SHA-256: `{sha}`", f"- Taille : {onnx_path.stat().st_size} octets",
             f"- validate : {v.get('valid')}, inference {v.get('test_inference_ms')} ms",
             f"- Paramètres : `{json.dumps(params, sort_keys=True)}`",
             f"- Évaluateur officiel `duckfight.evaluation.evaluate`, 30 s, graines {a.seeds}, deux côtés",
             "", "| Rayon | Adversaire | V | N | D | Annulés | Sorties de ring |", "|---|---|---|---|---|---|---|"]
    tot = [0, 0, 0]
    for opp, r, w, d, l_, voids, reasons in rows:
        if not opp.startswith("BASELINE"):
            tot = [tot[0] + w, tot[1] + d, tot[2] + l_]
        lines.append(f"| {r} | {opp} | {w} | {d} | {l_} | {voids} | {sum(x == 'ringout' for x in reasons)} |")
    lines.append(f"| | **Total (7 adversaires, hors baseline)** | **{tot[0]}** | **{tot[1]}** | **{tot[2]}** | | |")
    report = "\n".join(lines)
    (out_dir / f"{a.name}-report.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
