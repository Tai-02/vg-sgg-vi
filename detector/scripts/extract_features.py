import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

DETECTOR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DETECTOR_ROOT.parent
if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

from faster_rcnn.data import Compose, ToTensor, VGDetectionDataset, detection_collate_fn
from faster_rcnn.models import load_detector_checkpoint
from faster_rcnn.utils import (
    FIELDNAMES,
    build_image_index,
    encode_tsv_row,
    load_config,
    load_json,
    resolve_existing_file,
    resolve_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 2048-d Bottom-Up Attention features")
    parser.add_argument("--config", default="detector/configs/vg_pretrain_kaggle.yaml")
    parser.add_argument("--checkpoint", default="models/detector/best_model.pth")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--format", choices=["tsv", "npz", "both"], default="tsv")
    parser.add_argument("--out-tsv", default=None)
    parser.add_argument("--out-npz-dir", default=None)
    parser.add_argument("--conf-thresh", type=float, default=None)
    parser.add_argument("--min-boxes", type=int, default=None)
    parser.add_argument("--max-boxes", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cfg_path = resolve_existing_file(args.config, [REPO_ROOT, DETECTOR_ROOT])
    cfg = load_config(cfg_path)
    data_cfg = cfg.get("data", {})
    ext_cfg = cfg.get("extract", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_existing_file(args.checkpoint, [REPO_ROOT, DETECTOR_ROOT])
    processed_dir = resolve_path(args.processed or data_cfg["processed_dir"], REPO_ROOT)
    vocab_fallback = (
        load_json(processed_dir / "vocab.json")
        if (processed_dir / "vocab.json").is_file()
        else None
    )
    model, vocab, ckpt_cfg, _ = load_detector_checkpoint(
        ckpt_path,
        config_fallback=cfg,
        vocab_fallback=vocab_fallback,
        device=device,
    )

    num_attributes = len(vocab["attributes"])
    raw_image_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_dirs = [resolve_path(d, REPO_ROOT) for d in raw_image_dirs]
    image_index = build_image_index(image_dirs)

    ds = VGDetectionDataset(
        processed_dir / f"{args.split}.jsonl",
        image_index=image_index,
        num_attributes=num_attributes,
        transforms=Compose([ToTensor()]),
        limit=args.limit,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=int(cfg.get("train", {}).get("num_workers", 2)),
        collate_fn=detection_collate_fn,
        pin_memory=device.type == "cuda",
    )

    conf_thresh = (
        args.conf_thresh if args.conf_thresh is not None else float(ext_cfg.get("conf_thresh", 0.2))
    )
    min_boxes = args.min_boxes if args.min_boxes is not None else int(ext_cfg.get("min_boxes", 10))
    max_boxes = args.max_boxes if args.max_boxes is not None else int(ext_cfg.get("max_boxes", 100))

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

    amp_enabled = bool(ckpt_cfg.get("train", {}).get("amp", True)) and device.type == "cuda"

    try:
        for images, targets in tqdm(loader, desc=f"Extracting ({args.split})"):
            images_dev = [img.to(device, non_blocking=True) for img in images]
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model.extract_features(
                    images_dev,
                    conf_thresh=conf_thresh,
                    min_boxes=min_boxes,
                    max_boxes=max_boxes,
                )

            for out, tgt in zip(outputs, targets):
                img_id = int(tgt["image_id"].item())
                img_h, img_w = [int(x) for x in tgt["orig_size"].tolist()]
                boxes = out["boxes"].cpu().numpy().astype(np.float32)
                feats = out["features"].cpu().numpy().astype(np.float32)
                labels = out["labels"].cpu().numpy().astype(np.int64)
                scores = out["scores"].cpu().numpy().astype(np.float32)

                if tsv_writer is not None:
                    tsv_writer.writerow(encode_tsv_row(img_id, img_w, img_h, boxes, feats))
                    n_written += 1
                if args.format in ("npz", "both"):
                    payload = {
                        "image_id": img_id,
                        "image_w": img_w,
                        "image_h": img_h,
                        "boxes": boxes,
                        "features": feats,
                        "labels": labels,
                        "scores": scores,
                    }
                    if "attr_labels" in out:
                        payload["attr_labels"] = out["attr_labels"].cpu().numpy().astype(np.int64)
                        payload["attr_scores"] = out["attr_scores"].cpu().numpy().astype(np.float32)
                    np.savez_compressed(out_npz_dir / f"{img_id}.npz", **payload)
    finally:
        if tsv_file is not None:
            tsv_file.close()

    if args.format in ("tsv", "both"):
        print(f"Wrote {n_written} rows to TSV: {out_tsv}")
    if args.format in ("npz", "both"):
        print(f"Wrote NPZ feature files to: {out_npz_dir}")


if __name__ == "__main__":
    main()
