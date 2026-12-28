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
    parser = argparse.ArgumentParser(description="Extract CNN-detected 2048-d features for SGG")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--processed", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--out-dir", default=None, help="Thư mục chứa file zip feature")
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--num-parts", type=int, default=1, help="Chia split thành N phần")
    parser.add_argument("--part", type=int, default=1, help="Chạy phần thứ mấy (từ 1)")
    parser.add_argument("--no-gt-fallback", action="store_true")
    parser.add_argument("--limit-images", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.part <= args.num_parts:
        parser.error("--part phải nằm trong khoảng 1..--num-parts")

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
    out_dir = resolve_path(args.out_dir or data_cfg["feature_out_dir"], REPO_ROOT)
    raw_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_index = build_image_index([resolve_path(d, REPO_ROOT) for d in raw_dirs])

    include_gt_in_train = (
        False if args.no_gt_fallback else bool(data_cfg.get("include_gt_in_train", True))
    )
    iou_thresh = float(data_cfg.get("iou_thresh", 0.5))

    sp = args.split
    obj_file = processed_dir / f"objects_{sp}.jsonl"
    rel_file = processed_dir / f"{sp}.jsonl"
    if not obj_file.is_file() or not rel_file.is_file():
        raise SystemExit(f"Missing {obj_file} or {rel_file}. Run prepare_sgg_data.py first.")

    suffix = f"_part{args.part}of{args.num_parts}" if args.num_parts > 1 else ""
    summary = extract_sgg_features_for_split(
        detector_model=detector_model,
        objects_jsonl=obj_file,
        rels_jsonl=rel_file,
        image_index=image_index,
        out_zip=out_dir / f"features_{sp}{suffix}.zip",
        part=args.part,
        num_parts=args.num_parts,
        include_gt_fallback=(sp == "train" and include_gt_in_train),
        iou_thresh=iou_thresh,
        conf_thresh=float(det_cfg.get("conf_thresh", 0.05)),
        nms_thresh=float(det_cfg.get("nms_thresh", 0.3)),
        min_boxes=int(det_cfg.get("min_boxes", 10)),
        max_boxes=int(det_cfg.get("max_boxes", 36)),
        limit_images=args.limit_images,
        target_size=int(det_cfg.get("target_size", 600)),
        max_size=int(det_cfg.get("max_size", 1000)),
        amp_enabled=bool(cfg.get("train", {}).get("amp", True)),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
