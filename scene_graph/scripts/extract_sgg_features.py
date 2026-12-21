import argparse
import json
import sys
from pathlib import Path

import torch

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
DETECTOR_ROOT = REPO_ROOT / "detector"
for p in (str(SGG_ROOT), str(DETECTOR_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from faster_rcnn.models import load_detector_checkpoint
from sgg.extract_region_features import extract_sgg_features_for_split
from sgg.utils import build_image_index, load_config, resolve_existing_file, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 2048-d Faster R-CNN features for SGG")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--processed", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    parser.add_argument("--include-all-pairs", action="store_true")
    parser.add_argument("--limit-images", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(resolve_existing_file(args.config, [REPO_ROOT, SGG_ROOT]))
    data_cfg = cfg.get("data", {})
    det_cfg = cfg.get("detector", {})

    ckpt_path = resolve_existing_file(
        args.checkpoint or det_cfg.get("checkpoint", "models/detector/faster_rcnn_res101_vg.pth"),
        [REPO_ROOT, DETECTOR_ROOT],
    )
    vocab_txt = resolve_existing_file(
        det_cfg.get("vocab_file", "detector/assets/objects_vocab.txt"),
        [REPO_ROOT, DETECTOR_ROOT],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector_model, _, _, _ = load_detector_checkpoint(
        ckpt_path,
        vocab_txt_path=vocab_txt if vocab_txt.is_file() else None,
        device=device,
    )

    processed_dir = resolve_path(args.processed or data_cfg["processed_dir"], REPO_ROOT)
    feature_dir = resolve_path(args.feature_dir or data_cfg["feature_dir"], REPO_ROOT)
    raw_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_dirs = [resolve_path(d, REPO_ROOT) for d in raw_dirs]
    image_index = build_image_index(image_dirs)

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    summary = {}
    for sp in splits:
        obj_file = processed_dir / f"objects_{sp}.jsonl"
        rel_file = processed_dir / f"{sp}.jsonl"
        if not obj_file.is_file() or not rel_file.is_file():
            continue
        summary[sp] = extract_sgg_features_for_split(
            detector_model=detector_model,
            objects_jsonl=obj_file,
            rels_jsonl=rel_file,
            image_index=image_index,
            out_dir=feature_dir,
            include_all_pairs=args.include_all_pairs or (sp in ("val", "test")),
            limit_images=args.limit_images,
            target_size=int(det_cfg.get("target_size", 600)),
            max_size=int(det_cfg.get("max_size", 1000)),
            amp_enabled=bool(cfg.get("train", {}).get("amp", True)),
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
