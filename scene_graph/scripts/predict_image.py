import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

SGG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SGG_ROOT.parent
DETECTOR_ROOT = REPO_ROOT / "detector"
for root in (SGG_ROOT, DETECTOR_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from faster_rcnn.models import load_detector_checkpoint
from sgg.dataset import compute_pair_spatial
from sgg.model import SceneGraphTransformer
from sgg.utils import load_config, load_json, normalize_label, resolve_existing_file, resolve_path, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run object detection and scene graph prediction on new images")
    parser.add_argument("--image", required=True, help="Image file or directory")
    parser.add_argument("--checkpoint", default="models/scene_graph/best_sgg_transformer.pth")
    parser.add_argument("--detector-checkpoint", default="models/detector/faster_rcnn_res101_vg.pth")
    parser.add_argument("--config", default="scene_graph/configs/sgg_kaggle.yaml")
    parser.add_argument("--processed", default=None, help="Directory containing vocab.json")
    parser.add_argument("--out-dir", default="outputs/scene_graph")
    parser.add_argument("--conf-thresh", type=float, default=0.35)
    parser.add_argument("--max-boxes", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=3, help="Predicates to save per ordered object pair")
    parser.add_argument("--relation-thresh", type=float, default=0.0)
    args = parser.parse_args()

    cfg_path = resolve_existing_file(args.config, [REPO_ROOT, SGG_ROOT])
    cfg = load_config(cfg_path)
    ckpt_path = resolve_existing_file(args.checkpoint, [REPO_ROOT, SGG_ROOT])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("cfg") or cfg
    model_cfg = ckpt_cfg.get("model", {})
    processed = resolve_path(args.processed or cfg["data"]["processed_dir"], REPO_ROOT)
    vocab = load_json(processed / "vocab.json")
    obj_to_id = {normalize_label(name): i for i, name in enumerate(vocab["objects"])}
    pred_names = vocab["predicates"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ablation = str(model_cfg.get("ablation", "full"))
    model = SceneGraphTransformer(
        num_objects=int(ckpt["num_objects"]), num_predicates=int(ckpt["num_predicates"]),
        visual_dim=int(model_cfg.get("visual_dim", 2048)), hidden=int(model_cfg.get("hidden_dim", 256)),
        heads=int(model_cfg.get("transformer_heads", 4)), layers=int(model_cfg.get("transformer_layers", 3)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        use_transformer=str(model_cfg.get("model_type", "transformer")) == "transformer",
        use_visual=ablation != "no_visual", use_spatial=ablation != "no_spatial",
        use_semantic=ablation != "no_semantic",
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    det_path = resolve_existing_file(args.detector_checkpoint, [REPO_ROOT, DETECTOR_ROOT])
    vocab_path = resolve_existing_file("detector/assets/objects_vocab.txt", [REPO_ROOT, DETECTOR_ROOT])
    detector, det_vocab, _ = load_detector_checkpoint(det_path, vocab_txt_path=vocab_path, device=device)
    image_arg = resolve_path(args.image, REPO_ROOT)
    image_paths = sorted(p for p in image_arg.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}) if image_arg.is_dir() else [image_arg]
    if not image_paths or any(not p.is_file() for p in image_paths):
        raise FileNotFoundError(f"No readable image found: {image_arg}")
    out_dir = resolve_path(args.out_dir, REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for image_path in image_paths:
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        detected = detector.detect_and_extract(image, conf_thresh=args.conf_thresh, max_boxes=args.max_boxes,
                                               target_size=int(cfg.get("detector", {}).get("target_size", 600)),
                                               max_size=int(cfg.get("detector", {}).get("max_size", 1000)))
        boxes = detected["boxes"].detach().cpu()
        labels = detected["labels"].detach().cpu().tolist()
        scores = detected["scores"].detach().cpu().tolist()
        features = detected["features"].detach().cpu().float()
        objects = []
        for i, (box, label_id, score) in enumerate(zip(boxes.tolist(), labels, scores)):
            name = det_vocab["objects"][label_id] if label_id < len(det_vocab["objects"]) else f"class_{label_id}"
            objects.append({"id": i, "label": name, "label_id": int(label_id), "score": float(score),
                            "box": [round(float(x), 2) for x in box]})
        relations = []
        width, height = image.size
        with torch.inference_mode():
            for si, subj in enumerate(objects):
                for oi, obj in enumerate(objects):
                    if si == oi:
                        continue
                    s_id = obj_to_id.get(normalize_label(subj["label"]), 0)
                    o_id = obj_to_id.get(normalize_label(obj["label"]), 0)
                    sb, ob = subj["box"], obj["box"]
                    visual = torch.stack([features[si], features[oi], 0.5 * (features[si] + features[oi])]).unsqueeze(0).to(device)
                    spatial = compute_pair_spatial([sb[0], sb[1], sb[2]-sb[0], sb[3]-sb[1]],
                                                   [ob[0], ob[1], ob[2]-ob[0], ob[3]-ob[1]], width, height).unsqueeze(0).to(device)
                    logits = model(visual, spatial, torch.tensor([s_id], device=device), torch.tensor([o_id], device=device))
                    probs = logits.softmax(-1)[0]
                    k = min(max(1, args.top_k), max(1, len(pred_names)-1))
                    values, ids = probs[1:].topk(k)
                    for value, pred_id in zip(values.tolist(), ids.tolist()):
                        pred_id += 1
                        if value >= args.relation_thresh:
                            relations.append({"subject_id": si, "predicate": pred_names[pred_id],
                                              "predicate_id": pred_id, "object_id": oi, "score": float(value)})
        result = {"image": str(image_path), "objects": objects, "relations": relations}
        out_path = out_dir / f"{image_path.stem}_scene_graph.json"
        save_json(result, out_path)
        results.append(str(out_path))
        print(f"{image_path.name}: {len(objects)} objects, {len(relations)} relations -> {out_path}")
    save_json({"outputs": results}, out_dir / "index.json")


if __name__ == "__main__":
    main()
