import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_ROOT = REPO_ROOT / "detector"
if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

from faster_rcnn.models import load_detector_checkpoint, run_detector_on_pil
from faster_rcnn.utils import resolve_existing_file, resolve_path, save_json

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


def _find_checkpoint(arg_ckpt: str | None) -> Path:
    if arg_ckpt:
        p = resolve_existing_file(arg_ckpt, [REPO_ROOT, DETECTOR_ROOT])
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified checkpoint not found: {arg_ckpt}")

    for c in (
        "models/detector/faster_rcnn_res101_vg.pth",
        "faster_rcnn_res101_vg.pth",
        "models/detector/best_model.pth",
    ):
        p = resolve_existing_file(c, [REPO_ROOT, DETECTOR_ROOT])
        if p.is_file():
            return p

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for pattern in ("faster_rcnn*.pth", "*.pth"):
            hits = sorted(m for m in kaggle_input.rglob(pattern) if m.is_file())
            if hits:
                return hits[0]

    raise FileNotFoundError(
        "Detector checkpoint not found. Place faster_rcnn_res101_vg.pth in models/detector/, "
        "upload it to Kaggle Input, or pass --checkpoint /path/to/faster_rcnn_res101_vg.pth."
    )


def _collect_images(image_args: list[str] | None, limit: int) -> list[Path]:
    paths: list[Path] = []
    if image_args:
        for raw in image_args:
            p = resolve_path(raw, REPO_ROOT)
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.suffix.lower() in _IMAGE_EXTS:
                        paths.append(child)
            elif p.is_file():
                paths.append(p)
            else:
                raise FileNotFoundError(f"Image not found: {p}")
    else:
        samples_dir = REPO_ROOT / "demo" / "samples"
        if samples_dir.is_dir():
            for child in sorted(samples_dir.iterdir()):
                if child.suffix.lower() in _IMAGE_EXTS:
                    paths.append(child)
    if not paths:
        raise FileNotFoundError(
            "No input images provided. Pass --image path/to/image.jpg or put images in demo/samples/."
        )
    return paths[:limit] if limit > 0 else paths


def _draw_boxes(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    line_width = max(2, min(canvas.size) // 250)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = _PALETTE[int(det["label_id"]) % len(_PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        text = f"{det['label']} ({det['score']:.2f})"
        tb = draw.textbbox((x1, y1), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0.0, y1 - th - 4.0)
        draw.rectangle([x1, ty, x1 + tw + 6.0, ty + th + 4.0], fill=color)
        draw.text((x1 + 3.0, ty + 2.0), text, fill=(255, 255, 255), font=font)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo 1: Object Detection with pretrained VG Faster R-CNN")
    parser.add_argument("--image", action="append", default=None, help="Input image file or folder")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--vocab", default="detector/assets/objects_vocab.txt")
    parser.add_argument("--conf-thresh", type=float, default=0.35)
    parser.add_argument("--nms-thresh", type=float, default=0.30)
    parser.add_argument("--min-boxes", type=int, default=0)
    parser.add_argument("--max-boxes", type=int, default=30)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out-dir", default="outputs/demo_1_detect")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = _find_checkpoint(args.checkpoint)
    vocab_path = resolve_existing_file(args.vocab, [REPO_ROOT, DETECTOR_ROOT])

    model, vocab, _, ckpt = load_detector_checkpoint(
        ckpt_path,
        vocab_txt_path=vocab_path if vocab_path.is_file() else None,
        device=device,
    )
    obj_names = vocab["objects"]
    print(
        f"[Demo 1 - Detect] Checkpoint: {ckpt_path} | epoch={ckpt.get('epoch', '?')} | "
        f"classes={len(obj_names) - 1} | device={device}"
    )

    image_paths = _collect_images(args.image, limit=args.limit)
    out_dir = resolve_path(args.out_dir, REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for img_path in image_paths:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")

        pred = run_detector_on_pil(
            model,
            rgb,
            conf_thresh=args.conf_thresh,
            nms_thresh=args.nms_thresh,
            min_boxes=args.min_boxes,
            max_boxes=args.max_boxes,
            amp_enabled=(device.type == "cuda"),
        )

        boxes = pred["boxes"].detach().cpu().tolist()
        labels = pred["labels"].detach().cpu().tolist()
        scores = pred["scores"].detach().cpu().tolist()
        features_shape = list(pred["features"].shape)

        detections: list[dict[str, Any]] = []
        for box, lbl_id, score in zip(boxes, labels, scores):
            lbl_name = obj_names[lbl_id] if 0 <= lbl_id < len(obj_names) else f"class_{lbl_id}"
            detections.append(
                {
                    "box": [round(float(v), 2) for v in box],
                    "label_id": int(lbl_id),
                    "label": lbl_name,
                    "score": round(float(score), 4),
                }
            )

        vis = _draw_boxes(rgb, detections)
        out_img = out_dir / f"{img_path.stem}_detect.jpg"
        vis.save(out_img, quality=95)

        results.append(
            {
                "image": str(img_path),
                "annotated_image": str(out_img),
                "num_detections": len(detections),
                "features_shape": features_shape,
                "detections": detections,
            }
        )
        print(f"\n[{img_path.name}] -> {len(detections)} objects, features={features_shape}")
        for d in detections[:15]:
            print(f"  - {d['label']} ({d['score']:.2f}) box={d['box']}")

    save_json(results, out_dir / "detections.json")
    print(f"\nSaved Demo 1 outputs to: {out_dir}")


if __name__ == "__main__":
    main()
