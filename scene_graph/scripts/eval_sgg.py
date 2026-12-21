import argparse
import json
import sys
from pathlib import Path

import torch

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
if str(SGG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGG_ROOT))

from sgg.evaluate import evaluate_sgg_all_pairs
from sgg.model import SceneGraphTransformer
from sgg.utils import build_image_index, load_config, resolve_existing_file, resolve_path, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SceneGraphTransformer (All-Pairs PredCls)")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--checkpoint", default="models/scene_graph/best_sgg_transformer.pth")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--out", default="models/scene_graph/eval_predcls.json")
    args = parser.parse_args()

    cfg = load_config(resolve_existing_file(args.config, [REPO_ROOT, SGG_ROOT]))
    data_cfg = cfg.get("data", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_existing_file(args.checkpoint, [REPO_ROOT, SGG_ROOT])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("cfg") or cfg
    model_cfg = ckpt_cfg.get("model", {})

    ablation = str(model_cfg.get("ablation", "full"))
    model = SceneGraphTransformer(
        num_objects=int(ckpt["num_objects"]),
        num_predicates=int(ckpt["num_predicates"]),
        visual_dim=int(model_cfg.get("visual_dim", 2048)),
        hidden=int(model_cfg.get("hidden_dim", 256)),
        heads=int(model_cfg.get("transformer_heads", 4)),
        layers=int(model_cfg.get("transformer_layers", 3)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        use_transformer=str(model_cfg.get("model_type", "transformer")) == "transformer",
        use_visual=ablation != "no_visual",
        use_spatial=ablation != "no_spatial",
        use_semantic=ablation != "no_semantic",
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)

    processed_dir = resolve_path(args.processed or data_cfg["processed_dir"], REPO_ROOT)
    feature_dir = resolve_path(args.feature_dir or data_cfg["feature_dir"], REPO_ROOT)
    raw_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_index = build_image_index([resolve_path(d, REPO_ROOT) for d in raw_dirs])

    metrics = evaluate_sgg_all_pairs(
        model=model,
        processed_dir=processed_dir,
        feature_dir=feature_dir,
        image_index=image_index,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=int(cfg.get("train", {}).get("num_workers", 2)),
        limit_images=args.limit_images,
        visual_dim=int(model_cfg.get("visual_dim", 2048)),
        device=device,
        use_amp=bool(ckpt_cfg.get("train", {}).get("amp", True)),
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.out:
        save_json(metrics, resolve_path(args.out, REPO_ROOT))


if __name__ == "__main__":
    main()
