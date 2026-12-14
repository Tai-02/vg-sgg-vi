import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

DETECTOR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DETECTOR_ROOT.parent
if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

from faster_rcnn.data import Compose, ToTensor, VGDetectionDataset, detection_collate_fn
from faster_rcnn.engine import evaluate_detector
from faster_rcnn.models import load_detector_checkpoint
from faster_rcnn.utils import (
    build_image_index,
    load_config,
    load_json,
    resolve_existing_file,
    resolve_path,
    save_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Faster R-CNN checkpoint on VG")
    parser.add_argument("--config", default="detector/configs/vg_pretrain_kaggle.yaml")
    parser.add_argument("--checkpoint", default="models/detector/best_model.pth")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--split", choices=["val", "test", "train"], default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg_path = resolve_existing_file(args.config, [REPO_ROOT, DETECTOR_ROOT])
    cfg = load_config(cfg_path)
    data_cfg = cfg.get("data", {})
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

    metrics = evaluate_detector(
        model,
        loader,
        device=device,
        use_amp=bool(ckpt_cfg.get("train", {}).get("amp", True)),
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.out:
        save_json(metrics, resolve_path(args.out, REPO_ROOT))


if __name__ == "__main__":
    main()
