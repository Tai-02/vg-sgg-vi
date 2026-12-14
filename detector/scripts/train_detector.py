import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

DETECTOR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DETECTOR_ROOT.parent
if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

from faster_rcnn.data import (
    Compose,
    RandomHorizontalFlip,
    ToTensor,
    VGDetectionDataset,
    detection_collate_fn,
)
from faster_rcnn.engine import train_detector
from faster_rcnn.models import build_detector
from faster_rcnn.utils import (
    build_image_index,
    load_config,
    load_json,
    resolve_existing_file,
    resolve_path,
    seed_everything,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Faster R-CNN on Visual Genome")
    parser.add_argument("--config", default="detector/configs/vg_pretrain_kaggle.yaml")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    args = parser.parse_args()

    cfg_path = resolve_existing_file(args.config, [REPO_ROOT, DETECTOR_ROOT])
    cfg = load_config(cfg_path)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg.setdefault("train", {})["batch_size"] = args.batch_size
    if args.limit_train is not None:
        cfg.setdefault("train", {})["limit_train"] = args.limit_train
    if args.limit_val is not None:
        cfg.setdefault("train", {})["limit_val"] = args.limit_val

    seed_everything(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})

    processed_dir = resolve_path(args.processed or data_cfg["processed_dir"], REPO_ROOT)
    raw_image_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_dirs = [resolve_path(d, REPO_ROOT) for d in raw_image_dirs]
    out_dir = resolve_path(args.out or train_cfg.get("output_dir", "models/detector"), REPO_ROOT)
    resume_path = (
        resolve_existing_file(args.resume, [REPO_ROOT, DETECTOR_ROOT]) if args.resume else None
    )

    vocab = load_json(processed_dir / "vocab.json")
    num_objects = len(vocab["objects"]) - 1
    num_attributes = len(vocab["attributes"])
    print(f"Loaded vocab: {num_objects} object classes, {num_attributes} attribute classes")

    image_index = build_image_index(image_dirs)
    print(f"Indexed {len(image_index)} images")

    max_boxes = int(data_cfg.get("max_boxes_per_image", 0))
    train_ds = VGDetectionDataset(
        processed_dir / "train.jsonl",
        image_index=image_index,
        num_attributes=num_attributes,
        transforms=Compose([ToTensor(), RandomHorizontalFlip(0.5)]),
        limit=int(train_cfg.get("limit_train", 0)),
        max_boxes_per_image=max_boxes,
    )
    val_ds = VGDetectionDataset(
        processed_dir / "val.jsonl",
        image_index=image_index,
        num_attributes=num_attributes,
        transforms=Compose([ToTensor()]),
        limit=int(train_cfg.get("limit_val", 0)),
        max_boxes_per_image=max_boxes,
    )
    print(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}")

    batch_size = int(train_cfg.get("batch_size", 4))
    num_workers = int(train_cfg.get("num_workers", 2))
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_mem,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=detection_collate_fn,
            pin_memory=pin_mem,
        )
        if len(val_ds) > 0
        else None
    )

    model = build_detector(cfg, num_objects=num_objects, num_attributes=num_attributes).to(device)
    best_path = train_detector(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        vocab=vocab,
        device=device,
        out_dir=out_dir,
        resume_path=resume_path,
    )
    print(f"Finished training. Best checkpoint saved at: {best_path}")


if __name__ == "__main__":
    main()
