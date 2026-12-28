import argparse
import json
import sys
from pathlib import Path

import torch

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
if str(SGG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGG_ROOT))

from sgg.evaluate import evaluate_sgdet
from sgg.model import SceneContextGraphTransformer
from sgg.utils import build_feature_index, load_config, resolve_existing_file, resolve_path, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SceneContextGraphTransformer (SGDet)")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--checkpoint", default="models/scene_graph/best_sgg_transformer.pth")
    parser.add_argument("--processed", default=None)
    parser.add_argument("--feature-dir", action="append", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--out", default="models/scene_graph/eval_sgdet.json")
    args = parser.parse_args()

    cfg = load_config(resolve_existing_file(args.config, [REPO_ROOT, SGG_ROOT]))
    data_cfg = cfg.get("data", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_existing_file(args.checkpoint, [REPO_ROOT, SGG_ROOT])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("cfg") or cfg
    model_cfg = ckpt_cfg.get("model", {})

    model = SceneContextGraphTransformer(
        num_objects=int(ckpt["num_objects"]),
        num_predicates=int(ckpt["num_predicates"]),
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
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)

    processed_dir = resolve_path(args.processed or data_cfg["processed_dir"], REPO_ROOT)
    feature_dirs = args.feature_dir or [data_cfg["feature_dir"]]
    feature_index = build_feature_index([resolve_path(d, REPO_ROOT) for d in feature_dirs])

    metrics = evaluate_sgdet(
        model=model,
        objects_jsonl=processed_dir / f"objects_{args.split}.jsonl",
        feature_dir=feature_index,
        batch_size=args.batch_size,
        num_workers=int(cfg.get("train", {}).get("num_workers", 2)),
        limit_images=args.limit_images,
        iou_thresh=float(data_cfg.get("iou_thresh", 0.5)),
        device=device,
        use_amp=bool(ckpt_cfg.get("train", {}).get("amp", True)),
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.out:
        save_json(metrics, resolve_path(args.out, REPO_ROOT))


if __name__ == "__main__":
    main()
