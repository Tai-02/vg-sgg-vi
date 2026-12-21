import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

DETECTOR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DETECTOR_ROOT.parent
if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

from faster_rcnn.models import load_detector_checkpoint
from faster_rcnn.utils import (
    FIELDNAMES,
    build_image_index,
    encode_tsv_row,
    load_config,
    load_jsonl,
    resolve_existing_file,
    resolve_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 2048-d Bottom-Up Attention features")
    parser.add_argument("--config", default="detector/configs/shilrley6_vg.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--vocab", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--jsonl", default=None, help="Optional JSONL to filter image_ids")
    parser.add_argument("--format", choices=["tsv", "npz", "both"], default="tsv")
    parser.add_argument("--out-tsv", default=None)
    parser.add_argument("--out-npz-dir", default=None)
    parser.add_argument("--conf-thresh", type=float, default=None)
    parser.add_argument("--nms-thresh", type=float, default=None)
    parser.add_argument("--min-boxes", type=int, default=None)
    parser.add_argument("--max-boxes", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cfg_path = resolve_existing_file(args.config, [REPO_ROOT, DETECTOR_ROOT])
    cfg = load_config(cfg_path)
    det_cfg = cfg.get("detector", {})
    data_cfg = cfg.get("data", {})
    ext_cfg = cfg.get("extract", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_existing_file(
        args.checkpoint or det_cfg.get("checkpoint", "models/detector/faster_rcnn_res101_vg.pth"),
        [REPO_ROOT, DETECTOR_ROOT],
    )
    vocab_txt = resolve_existing_file(
        args.vocab or det_cfg.get("vocab_file", "detector/assets/objects_vocab.txt"),
        [REPO_ROOT, DETECTOR_ROOT],
    )
    model, _, _, _ = load_detector_checkpoint(
        ckpt_path,
        vocab_txt_path=vocab_txt if vocab_txt.is_file() else None,
        device=device,
    )

    raw_image_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_index = build_image_index([resolve_path(d, REPO_ROOT) for d in raw_image_dirs])

    if args.jsonl:
        rows = load_jsonl(resolve_existing_file(args.jsonl, [REPO_ROOT, DETECTOR_ROOT]))
        ordered_ids = []
        seen = set()
        for r in rows:
            iid = int(r["image_id"])
            if iid in image_index and iid not in seen:
                seen.add(iid)
                ordered_ids.append(iid)
    else:
        ordered_ids = sorted(image_index.keys())

    if args.limit > 0:
        ordered_ids = ordered_ids[: args.limit]

    conf_thresh = (
        args.conf_thresh if args.conf_thresh is not None else float(ext_cfg.get("conf_thresh", 0.2))
    )
    nms_thresh = (
        args.nms_thresh if args.nms_thresh is not None else float(det_cfg.get("nms_thresh", 0.3))
    )
    min_boxes = args.min_boxes if args.min_boxes is not None else int(ext_cfg.get("min_boxes", 10))
    max_boxes = args.max_boxes if args.max_boxes is not None else int(ext_cfg.get("max_boxes", 36))
    target_size = int(det_cfg.get("target_size", 600))
    max_size = int(det_cfg.get("max_size", 1000))

    out_tsv = resolve_path(args.out_tsv or ext_cfg.get("output_tsv", "outputs/vg_features.tsv"), REPO_ROOT)
    out_npz_dir = resolve_path(
        args.out_npz_dir or ext_cfg.get("output_npz_dir", "outputs/vg_npz"), REPO_ROOT
    )
    if args.format in ("npz", "both"):
        out_npz_dir.mkdir(parents=True, exist_ok=True)

    tsv_file = None
    tsv_writer = None
    n_written = 0
    if args.format in ("tsv", "both"):
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        tsv_file = out_tsv.open("w", encoding="utf-8", newline="")
        tsv_writer = csv.DictWriter(tsv_file, delimiter="\t", fieldnames=FIELDNAMES)
        tsv_writer.writeheader()

    amp_enabled = device.type == "cuda"

    try:
        for img_id in tqdm(ordered_ids, desc="Extracting features"):
            with Image.open(image_index[img_id]) as im:
                rgb = im.convert("RGB")
            img_w, img_h = rgb.size

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = model.detect_and_extract(
                    rgb,
                    conf_thresh=conf_thresh,
                    nms_thresh=nms_thresh,
                    min_boxes=min_boxes,
                    max_boxes=max_boxes,
                    target_size=target_size,
                    max_size=max_size,
                )

            boxes = out["boxes"].cpu().numpy().astype(np.float32)
            feats = out["features"].cpu().numpy().astype(np.float32)
            labels = out["labels"].cpu().numpy().astype(np.int64)
            scores = out["scores"].cpu().numpy().astype(np.float32)

            if tsv_writer is not None:
                tsv_writer.writerow(encode_tsv_row(img_id, img_w, img_h, boxes, feats))
                n_written += 1
            if args.format in ("npz", "both"):
                np.savez_compressed(
                    out_npz_dir / f"{img_id}.npz",
                    image_id=img_id,
                    image_w=img_w,
                    image_h=img_h,
                    boxes=boxes,
                    features=feats,
                    labels=labels,
                    scores=scores,
                )
    finally:
        if tsv_file is not None:
            tsv_file.close()

    if args.format in ("tsv", "both"):
        print(f"Wrote {n_written} rows to TSV: {out_tsv}")
    if args.format in ("npz", "both"):
        print(f"Wrote NPZ feature files to: {out_npz_dir}")


if __name__ == "__main__":
    main()
