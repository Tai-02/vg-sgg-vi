import argparse
import json
import sys
from pathlib import Path

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
if str(SGG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGG_ROOT))

from sgg.prepare_data import prepare_sgg_data
from sgg.utils import load_config, resolve_existing_file, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Visual Genome relationships for SGG")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--max-predicates", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(resolve_existing_file(args.config, [REPO_ROOT, SGG_ROOT]))
    data_cfg = cfg.get("data", {})

    data_root = resolve_path(args.data_root or data_cfg["data_root"], REPO_ROOT)
    raw_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_root]
    image_dirs = [resolve_path(d, REPO_ROOT) for d in raw_dirs]
    out_dir = resolve_path(args.out or data_cfg["processed_dir"], REPO_ROOT)

    stats = prepare_sgg_data(
        data_root=data_root,
        out_dir=out_dir,
        image_dirs=image_dirs,
        objects_file=data_cfg.get("objects_file", "objects.json"),
        relationships_file=data_cfg.get("relationships_file", "relationships.json"),
        max_objects=args.max_objects if args.max_objects is not None else int(data_cfg.get("max_objects", 150)),
        max_predicates=(
            args.max_predicates
            if args.max_predicates is not None
            else int(data_cfg.get("max_predicates", 50))
        ),
        min_object_freq=int(data_cfg.get("min_object_freq", 1)),
        min_predicate_freq=int(data_cfg.get("min_predicate_freq", 1)),
        train_ratio=float(data_cfg.get("train_ratio", 0.85)),
        val_ratio=float(data_cfg.get("val_ratio", 0.05)),
        seed=int(cfg.get("seed", 42)),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
