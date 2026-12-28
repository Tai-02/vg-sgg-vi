import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
if str(SGG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGG_ROOT))

from sgg.dataset import SGGSceneDataset, collate_sgg_scenes
from sgg.model import SceneContextGraphTransformer
from sgg.train import train_sgg_model
from sgg.utils import (
    build_feature_index,
    load_config,
    load_json,
    load_jsonl,
    resolve_existing_file,
    resolve_path,
    seed_everything,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SceneContextGraphTransformer (SGDet)")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--feature-dir", action="append", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-transformer", action="store_true")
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
    if args.no_transformer:
        model_cfg["use_transformer"] = False
    if args.ablation is not None:
        if args.ablation == "no_visual":
            model_cfg["use_visual"] = False
        elif args.ablation == "no_spatial":
            model_cfg["use_spatial"] = False
        elif args.ablation == "no_semantic":
            model_cfg["use_semantic"] = False
    if args.limit_train is not None:
        train_cfg["limit_train"] = args.limit_train
    if args.limit_val is not None:
        train_cfg["limit_val"] = args.limit_val

    seed_everything(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processed_dir = resolve_path(args.processed or data_cfg["processed_dir"], REPO_ROOT)
    feature_dirs = args.feature_dir or [data_cfg["feature_dir"]]
    print(f"Scanning features in: {feature_dirs}")
    feature_index = build_feature_index([resolve_path(d, REPO_ROOT) for d in feature_dirs])
    print(f"Found {len(feature_index)} feature files")
    out_dir = resolve_path(args.out or train_cfg.get("output_dir", "models/scene_graph"), REPO_ROOT)
    resume_path = resolve_existing_file(args.resume, [REPO_ROOT, SGG_ROOT]) if args.resume else None

    vocab = load_json(processed_dir / "vocab.json")
    nobj = len(vocab["objects"]) - 1
    npred = len(vocab["predicates"]) - 1

    train_ds = SGGSceneDataset(
        objects_jsonl=processed_dir / "objects_train.jsonl",
        feature_dir=feature_index,
        train=True,
        neg_pos_ratio=int(train_cfg.get("neg_pos_ratio", 3)),
        max_pairs_per_image=int(train_cfg.get("max_pairs_per_image", 64)),
        box_jitter_std=float(data_cfg.get("box_jitter_std", 0.03)),
        limit=int(train_cfg.get("limit_train", 0)),
    )
    print(f"SGG training scenes: {len(train_ds)}")
    for split in ("train", "val"):
        obj_file = processed_dir / f"objects_{split}.jsonl"
        if not obj_file.is_file():
            continue
        ids = [int(r["image_id"]) for r in load_jsonl(obj_file)]
        found = sum(i in feature_index for i in ids)
        print(f"Feature coverage {split}: {found}/{len(ids)}")
        if found == 0:
            raise SystemExit(f"No {split} features found. Check that the feature dataset is added.")

    bs = int(train_cfg.get("batch_size", 16))
    nw = int(train_cfg.get("num_workers", 2))
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        collate_fn=collate_sgg_scenes,
        pin_memory=pin_mem,
    )

    model = SceneContextGraphTransformer(
        num_objects=nobj,
        num_predicates=npred,
        visual_dim=int(model_cfg.get("visual_dim", 2048)),
        hidden=int(model_cfg.get("hidden_dim", 256)),
        obj_layers=int(model_cfg.get("obj_layers", 2)),
        rel_layers=int(model_cfg.get("rel_layers", 2)),
        heads=int(model_cfg.get("transformer_heads", 4)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        use_transformer=bool(model_cfg.get("use_transformer", True)),
        use_visual=bool(model_cfg.get("use_visual", True)),
        use_spatial=bool(model_cfg.get("use_spatial", True)),
        use_semantic=bool(model_cfg.get("use_semantic", True)),
    ).to(device)

    val_objects_file = processed_dir / "objects_val.jsonl"
    best_path = train_sgg_model(
        model=model,
        train_loader=train_loader,
        val_objects_jsonl=val_objects_file if val_objects_file.is_file() else None,
        feature_dir=feature_index,
        vocab=vocab,
        cfg=cfg,
        device=device,
        out_dir=out_dir,
        resume_path=resume_path,
    )
    print(f"Finished SGG training. Best checkpoint saved at: {best_path}")


if __name__ == "__main__":
    main()
