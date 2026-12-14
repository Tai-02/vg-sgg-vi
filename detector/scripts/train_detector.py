import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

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


def _setup_distributed() -> tuple[bool, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and torch.cuda.is_available():
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, rank, world_size, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Faster R-CNN on Visual Genome")
    parser.add_argument("--config", default="detector/configs/vg_pretrain_kaggle.yaml")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    args = parser.parse_args()

    distributed, rank, world_size, device = _setup_distributed()
    is_main = rank == 0

    try:
        cfg_path = resolve_existing_file(args.config, [REPO_ROOT, DETECTOR_ROOT])
        cfg = load_config(cfg_path)
        train_cfg = cfg.setdefault("train", {})
        if args.epochs is not None:
            train_cfg["epochs"] = args.epochs
        if args.batch_size is not None:
            train_cfg["batch_size"] = args.batch_size
        if args.lr is not None:
            train_cfg["lr"] = args.lr
        if args.num_workers is not None:
            train_cfg["num_workers"] = args.num_workers
        if args.limit_train is not None:
            train_cfg["limit_train"] = args.limit_train
        if args.limit_val is not None:
            train_cfg["limit_val"] = args.limit_val

        seed_everything(int(cfg.get("seed", 42)) + rank)
        if is_main:
            print(f"Using device: {device} (distributed={distributed}, world_size={world_size})")

        data_cfg = cfg.get("data", {})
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
        if is_main:
            print(f"Loaded vocab: {num_objects} object classes, {num_attributes} attribute classes")

        image_index = build_image_index(image_dirs)
        if is_main:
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
        if is_main:
            print(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}")

        batch_size = int(train_cfg.get("batch_size", 8))
        num_workers = int(train_cfg.get("num_workers", 4))
        pin_mem = device.type == "cuda"

        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
            if distributed
            else None
        )
        loader_kwargs: dict = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "collate_fn": detection_collate_fn,
            "pin_memory": pin_mem,
            "persistent_workers": num_workers > 0,
        }
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = 2

        train_loader = DataLoader(
            train_ds,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            **loader_kwargs,
        )
        val_loader = (
            DataLoader(val_ds, shuffle=False, **loader_kwargs)
            if (is_main and len(val_ds) > 0)
            else None
        )

        model = build_detector(cfg, num_objects=num_objects, num_attributes=num_attributes).to(device)
        if distributed:
            model = DDP(model, device_ids=[device.index], find_unused_parameters=False)

        best_path = train_detector(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            vocab=vocab,
            device=device,
            out_dir=out_dir,
            resume_path=resume_path,
            train_sampler=train_sampler,
            distributed=distributed,
            rank=rank,
        )
        if is_main:
            print(f"Finished training. Best checkpoint saved at: {best_path}")
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
