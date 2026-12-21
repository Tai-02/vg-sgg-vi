import argparse
import json
import sys
from pathlib import Path

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
if str(SGG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGG_ROOT))

from sgg.baseline_frequency import run_frequency_baseline
from sgg.utils import resolve_path, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Frequency baseline for VG Scene Graph")
    parser.add_argument("--processed", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--out", default="models/scene_graph/baseline_frequency.json")
    args = parser.parse_args()

    res = run_frequency_baseline(resolve_path(args.processed, REPO_ROOT), split=args.split)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out:
        save_json(res, resolve_path(args.out, REPO_ROOT))


if __name__ == "__main__":
    main()
