"""Find where each submitted ONNX fighter comes from.

Every fighter exported by crawl.py / strategies.py stores its parameters in the ONNX metadata
(`commander_parameters`). This script reads them (no dependency beyond the standard library),
then looks for the same parameters in the JSON files under runs/ and prints the SHA-256.

  python provenance.py                 # all files in submissions/ and baselines/
  python provenance.py submissions/prone-pc2-push.onnx
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent


def onnx_params(path: Path):
    data = path.read_bytes()
    i = data.find(b"commander_parameters")
    if i < 0:
        return None
    chunk = data[i : i + 200_000]
    j = chunk.find(b"{")
    depth = 0
    for k in range(j, len(chunk)):
        c = chunk[k : k + 1]
        if c == b"{":
            depth += 1
        elif c == b"}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(chunk[j : k + 1])
                except ValueError:
                    return None
    return None


def canon(d) -> str:
    return json.dumps(d, sort_keys=True)


def candidates(obj, where):
    """Yield (location, params) for every dict in a JSON file that looks like fighter parameters."""
    if isinstance(obj, dict):
        if "mode" in obj or "walker" in obj:
            yield where, obj
        for k, v in obj.items():
            yield from candidates(v, f"{where}.{k}" if where else k)
    elif isinstance(obj, list):
        for n, v in enumerate(obj):
            yield from candidates(v, f"{where}[{n}]")


def index():
    table = {}
    for f in sorted((LAB / "runs").rglob("*.json")):
        try:
            obj = json.loads(f.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        for where, p in candidates(obj, ""):
            table.setdefault(canon(p), []).append(f"{f.relative_to(LAB)}{(' :: ' + where) if where else ''}")
    for f in sorted((LAB / "runs").rglob("*.jsonl")):
        for n, line in enumerate(f.read_text().splitlines()):
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            for where, p in candidates(obj, ""):
                table.setdefault(canon(p), []).append(f"{f.relative_to(LAB)} :: line {n + 1}{(' ' + where) if where else ''}")
    return table


def main():
    files = [Path(a) for a in sys.argv[1:]] or sorted(
        list((LAB / "submissions").glob("*.onnx")) + list((LAB / "baselines").rglob("*.onnx"))
    )
    table = index()
    for f in files:
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        p = onnx_params(f)
        name = f.relative_to(LAB) if f.is_absolute() else f
        print(f"{name}\n  sha256 {sha}")
        if p is None:
            print("  parameters: none found in the ONNX metadata")
        else:
            print(f"  commander: {p.get('mode', p.get('walker', '?'))}")
            src = table.get(canon(p), [])
            for s in src[:3]:
                print(f"  source: {s}")
            if len(src) > 3:
                print(f"  (+{len(src) - 3} more matches)")
            if not src:
                print("  source: no matching JSON under runs/")


if __name__ == "__main__":
    main()
