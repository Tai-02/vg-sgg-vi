import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
if str(SGG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGG_ROOT))

from sgg.dataset import SGGPairDataset, collate_sgg_pairs
from sgg.model import SceneGraphTransformer
from sgg.train import train_sgg_model
from sgg.utils import (
    build_image_index,
    load_config,
    load_json,
    resolve_existing_file,
    resolve_path,
    seed_everything,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SceneGraphTransformer on VG Faster R-CNN features")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--model-type", choices=["transformer", "mlp"], default=None)
    parser.add_argument(
        "--ablation",
        choices=["full", "no_visual", "no_spatial", "no_semantic"],
        default=None,
    )
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(resolve_existing_file(args.config, [REPO_ROOT, SGG_ROOT]))
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.setdefault("model", {})
    train_cfg = cfg.setdefault("train", {})

    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.model_type is not None:
        model_cfg["model_type"] = args.model_type
    if args.ablation is not None:
        model_cfg["ablation"] = args.ablation
    if args.limit_train is not None:
        train_cfg["limit_train"] = args.limit_train
    if args.limit_val is not None:
        train_cfg["limit_val"] = args.limit_val

    seed_everything(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processed_dir = resolve_path(args.processed or data_cfg["processed_dir"], REPO_ROOT)
    feature_dir = resolve_path(args.feature_dir or data_cfg["feature_dir"], REPO_ROOT)
    raw_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_index = build_image_index([resolve_path(d, REPO_ROOT) for d in raw_dirs])
    out_dir = resolve_path(args.out or train_cfg.get("output_dir", "models/scene_graph"), REPO_ROOT)
    resume_path = resolve_existing_file(args.resume, [REPO_ROOT, SGG_ROOT]) if args.resume else None

    vocab = load_json(processed_dir / "vocab.json")
    nobj = len(vocab["objects"]) - 1
    npred = len(vocab["predicates"]) - 1
    visual_dim = int(model_cfg.get("visual_dim", 2048))

    train_ds = SGGPairDataset(
        processed_dir / "train.jsonl",
        feature_dir=feature_dir,
        image_index=image_index,
        visual_dim=visual_dim,
        limit=int(train_cfg.get("limit_train", 0)),
    )
    val_ds = SGGPairDataset(
        processed_dir / "val.jsonl",
        feature_dir=feature_dir,
        image_index=image_index,
        visual_dim=visual_dim,
        limit=int(train_cfg.get("limit_val", 0)),
    )
    print(f"SGG dataset sizes: train={len(train_ds)}, val={len(val_ds)}")

    if len(train_ds) == 0:
        train_file = processed_dir / "train.jsonl"
        val_file = processed_dir / "val.jsonl"
        if not train_file.is_file():
            detail = f"Processed training split not found: {train_file}"
        elif not feature_dir.is_dir():
            detail = f"Feature directory not found: {feature_dir}"
        else:
            from sgg.utils import load_jsonl

            train_rows = load_jsonl(train_file, limit=int(train_cfg.get("limit_train", 0)))
            feature_count = sum(
                1 for row in train_rows if (feature_dir / f"{int(row['image_id'])}.pt").is_file()
            )
            if not train_rows:
                detail = f"Training split is empty: {train_file}. Prepare the SGG data first."
            elif feature_count == 0:
                sample_ids = sorted({int(row["image_id"]) for row in train_rows[:10]})
                detail = (
                    f"No training rows have extracted features in {feature_dir}. "
                    f"Expected files such as {feature_dir / (str(sample_ids[0]) + '.pt')}; "
                    "run scene_graph/scripts/extract_sgg_features.py after preparing the data."
                )
            else:
                detail = "No usable training rows were found; check the processed split and feature files."
        raise RuntimeError(f"Cannot train with an empty SGG training dataset. {detail}")

    bs = int(train_cfg.get("batch_size", 128))
    nw = int(train_cfg.get("num_workers", 2))
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        collate_fn=collate_sgg_pairs,
        pin_memory=pin_mem,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            collate_fn=collate_sgg_pairs,
            pin_memory=pin_mem,
        )
        if len(val_ds) > 0
        else None
    )

    ablation = str(model_cfg.get("ablation", "full"))
    model = SceneGraphTransformer(
        num_objects=nobj,
        num_predicates=npred,
        visual_dim=visual_dim,
        hidden=int(model_cfg.get("hidden_dim", 256)),
        heads=int(model_cfg.get("transformer_heads", 4)),
        layers=int(model_cfg.get("transformer_layers", 3)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        use_transformer=str(model_cfg.get("model_type", "transformer")) == "transformer",
        use_visual=ablation != "no_visual",
        use_spatial=ablation != "no_spatial",
        use_semantic=ablation != "no_semantic",
    ).to(device)

    best_path = train_sgg_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocab=vocab,
        cfg=cfg,
        device=device,
        out_dir=out_dir,
        resume_path=resume_path,
    )
    print(f"Finished SGG training. Best checkpoint saved at: {best_path}")


if __name__ == "__main__":
    main()
