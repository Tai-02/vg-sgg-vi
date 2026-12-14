import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as TF

DETECTOR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DETECTOR_ROOT.parent
if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

from faster_rcnn.models import load_detector_checkpoint
from faster_rcnn.utils import (
    build_image_index,
    load_config,
    load_json,
    load_jsonl,
    resolve_existing_file,
    resolve_path,
    save_json,
)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
]


def _collect_image_paths(
    image_args: list[str] | None,
    cfg: dict[str, Any],
    split: str,
    num_samples: int,
    processed_arg: str | None,
    image_dir_args: list[str] | None,
) -> list[Path]:
    if image_args:
        paths: list[Path] = []
        for raw in image_args:
            p = resolve_path(raw, REPO_ROOT)
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.suffix.lower() in _IMAGE_EXTS:
                        paths.append(child)
            elif p.is_file():
                paths.append(p)
            else:
                raise FileNotFoundError(f"Image path not found: {p}")
        return paths[:num_samples] if num_samples > 0 and len(paths) > num_samples else paths

    data_cfg = cfg.get("data", {})
    processed_dir = resolve_path(processed_arg or data_cfg["processed_dir"], REPO_ROOT)
    raw_image_dirs = image_dir_args or data_cfg.get("image_dirs") or [data_cfg["data_root"]]
    image_dirs = [resolve_path(d, REPO_ROOT) for d in raw_image_dirs]
    image_index = build_image_index(image_dirs)

    rows = load_jsonl(processed_dir / f"{split}.jsonl")
    selected: list[Path] = []
    for row in rows:
        iid = int(row["image_id"])
        if iid in image_index:
            selected.append(Path(image_index[iid]))
            if num_samples > 0 and len(selected) >= num_samples:
                break
    if not selected:
        raise FileNotFoundError(
            f"No images found for split='{split}' in {processed_dir} matching {image_dirs}"
        )
    return selected


def _draw_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    line_width = max(2, min(canvas.size) // 250)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cls_id = int(det["label_id"])
        color = _PALETTE[cls_id % len(_PALETTE)]

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        attr_prefix = f"{det['attribute']} " if det.get("attribute") else ""
        text = f"{attr_prefix}{det['label']} ({det['score']:.2f})"

        bbox = draw.textbbox((x1, y1), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        ty = max(0.0, y1 - th - 4.0)
        draw.rectangle([x1, ty, x1 + tw + 6.0, ty + th + 4.0], fill=color)
        draw.text((x1 + 3.0, ty + 2.0), text, fill=(255, 255, 255), font=font)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test a trained VG Faster R-CNN checkpoint on images and save visual outputs"
    )
    parser.add_argument("--checkpoint", default="models/detector/best_model.pth")
    parser.add_argument("--config", default="detector/configs/vg_pretrain_kaggle.yaml")
    parser.add_argument("--vocab", default=None, help="Optional fallback vocab.json path")
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="Image file or folder to test (can pass multiple times). Omit to sample from split.",
    )
    parser.add_argument("--processed", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--conf-thresh", type=float, default=0.25)
    parser.add_argument("--attr-thresh", type=float, default=0.30)
    parser.add_argument("--min-boxes", type=int, default=0)
    parser.add_argument("--max-boxes", type=int, default=25)
    parser.add_argument("--out-dir", default="outputs/detector_test")
    args = parser.parse_args()

    cfg_fallback = {}
    cfg_path = resolve_existing_file(args.config, [REPO_ROOT, DETECTOR_ROOT])
    if cfg_path.is_file():
        cfg_fallback = load_config(cfg_path)

    vocab_fallback = None
    if args.vocab:
        vocab_fallback = load_json(resolve_existing_file(args.vocab, [REPO_ROOT, DETECTOR_ROOT]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = resolve_existing_file(args.checkpoint, [REPO_ROOT, DETECTOR_ROOT])
    model, vocab, ckpt_cfg, ckpt = load_detector_checkpoint(
        ckpt_path,
        config_fallback=cfg_fallback,
        vocab_fallback=vocab_fallback,
        device=device,
    )

    obj_names: list[str] = vocab["objects"]
    attr_names: list[str] = vocab["attributes"]
    print(
        f"Loaded checkpoint: {ckpt_path} "
        f"(epoch={ckpt.get('epoch', '?')}, best_mAP@0.5={ckpt.get('best_map', '?')}, "
        f"objects={len(obj_names) - 1}, attributes={len(attr_names)}, device={device})"
    )

    image_paths = _collect_image_paths(
        image_args=args.image,
        cfg=ckpt_cfg or cfg_fallback,
        split=args.split,
        num_samples=args.num_samples,
        processed_arg=args.processed,
        image_dir_args=args.image_dir,
    )

    out_dir = resolve_path(args.out_dir, REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = bool(ckpt_cfg.get("train", {}).get("amp", True)) and device.type == "cuda"

    all_results: list[dict[str, Any]] = []
    for img_path in image_paths:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")

        tensor = TF.to_tensor(rgb).to(device)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            pred = model.extract_features(
                [tensor],
                conf_thresh=args.conf_thresh,
                min_boxes=args.min_boxes,
                max_boxes=args.max_boxes,
            )[0]

        boxes = pred["boxes"].detach().cpu().tolist()
        labels = pred["labels"].detach().cpu().tolist()
        scores = pred["scores"].detach().cpu().tolist()
        features_shape = list(pred["features"].shape)
        attr_labels = pred["attr_labels"].detach().cpu().tolist() if "attr_labels" in pred else []
        attr_scores = pred["attr_scores"].detach().cpu().tolist() if "attr_scores" in pred else []

        detections: list[dict[str, Any]] = []
        for idx, (box, lbl_id, score) in enumerate(zip(boxes, labels, scores)):
            lbl_name = obj_names[lbl_id] if 0 <= lbl_id < len(obj_names) else f"class_{lbl_id}"
            entry: dict[str, Any] = {
                "box": [round(float(v), 2) for v in box],
                "label_id": int(lbl_id),
                "label": lbl_name,
                "score": round(float(score), 4),
            }
            if idx < len(attr_labels) and attr_names:
                a_id = int(attr_labels[idx])
                a_score = float(attr_scores[idx])
                if 0 <= a_id < len(attr_names) and a_score >= args.attr_thresh:
                    entry["attribute"] = attr_names[a_id]
                    entry["attribute_score"] = round(a_score, 4)
            detections.append(entry)

        vis_img = _draw_detections(rgb, detections)
        vis_path = out_dir / f"{img_path.stem}_pred.jpg"
        vis_img.save(vis_path, quality=95)

        record = {
            "image": str(img_path),
            "annotated_image": str(vis_path),
            "image_size": [rgb.width, rgb.height],
            "num_detections": len(detections),
            "features_shape": features_shape,
            "detections": detections,
        }
        all_results.append(record)

        print(f"\n[{img_path.name}] -> {len(detections)} detections, features={features_shape}")
        for det in detections[:10]:
            attr_str = (
                f"{det['attribute']} ({det['attribute_score']:.2f}) "
                if det.get("attribute")
                else ""
            )
            print(f"  - {attr_str}{det['label']} ({det['score']:.2f}) box={det['box']}")
        if len(detections) > 10:
            print(f"  ... ({len(detections) - 10} more; see predictions.json)")

    json_path = out_dir / "predictions.json"
    save_json(all_results, json_path)
    print(f"\nSaved annotated images and predictions to: {out_dir}")
    print(f"JSON summary: {json_path}")


if __name__ == "__main__":
    main()
