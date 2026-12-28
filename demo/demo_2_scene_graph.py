import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_ROOT = REPO_ROOT / "detector"
SGG_ROOT = REPO_ROOT / "scene_graph"
for p in (str(DETECTOR_ROOT), str(SGG_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from faster_rcnn.models import load_detector_checkpoint, run_detector_on_pil
from faster_rcnn.utils import resolve_existing_file, resolve_path, save_json
from sgg.model import SceneContextGraphTransformer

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
    (0, 128, 128),
]


def _find_detector_ckpt(arg_ckpt: str | None) -> Path:
    if arg_ckpt:
        p = resolve_existing_file(arg_ckpt, [REPO_ROOT, DETECTOR_ROOT])
        if p.is_file():
            return p
        raise FileNotFoundError(f"Detector checkpoint not found: {arg_ckpt}")
    for c in (
        "models/detector/faster_rcnn_res101_vg.pth",
        "faster_rcnn_res101_vg.pth",
    ):
        p = resolve_existing_file(c, [REPO_ROOT, DETECTOR_ROOT])
        if p.is_file():
            return p
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        hits = sorted(m for m in kaggle_input.rglob("faster_rcnn*.pth") if m.is_file())
        if hits:
            return hits[0]
    raise FileNotFoundError("Detector checkpoint faster_rcnn_res101_vg.pth not found.")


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
        raise FileNotFoundError("Pass --image path/to/image.jpg or put images in demo/samples/.")
    return paths[:limit] if limit > 0 else paths


def _draw_scene_graph(
    image: Image.Image,
    nodes: list[dict[str, Any]],
    triples: list[dict[str, Any]],
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    line_w = max(2, min(canvas.size) // 250)

    centers: list[tuple[float, float]] = []
    for n in nodes:
        x1, y1, x2, y2 = n["box"]
        centers.append((0.5 * (x1 + x2), 0.5 * (y1 + y2)))
        color = _PALETTE[int(n["label_id"]) % len(_PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        text = f"[{n['node_id']}] {n['label']} ({n['score']:.2f})"
        tb = draw.textbbox((x1, y1), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0.0, y1 - th - 4.0)
        draw.rectangle([x1, ty, x1 + tw + 6.0, ty + th + 4.0], fill=color)
        draw.text((x1 + 3.0, ty + 2.0), text, fill=(255, 255, 255), font=font)

    for tr in triples:
        sx, sy = centers[tr["subject_node"]]
        ox, oy = centers[tr["object_node"]]
        draw.line([sx, sy, ox, oy], fill=(255, 230, 0), width=max(2, line_w))
        mx, my = 0.5 * (sx + ox), 0.5 * (sy + oy)
        rel_txt = f"{tr['predicate']} ({tr['score']:.2f})"
        tb = draw.textbbox((mx, my), rel_txt, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([mx, my, mx + tw + 6.0, my + th + 4.0], fill=(30, 30, 30))
        draw.text((mx + 3.0, my + 2.0), rel_txt, fill=(255, 230, 0), font=font)

    return canvas


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Demo 2: End-to-End Scene Graph Detection")
    parser.add_argument("--image", action="append", default=None)
    parser.add_argument("--detector-ckpt", default=None)
    parser.add_argument("--sgg-ckpt", default="models/scene_graph/best_sgg_transformer.pth")
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument("--top-rels", type=int, default=15)
    parser.add_argument("--rel-thresh", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out-dir", default="outputs/demo_2_scene_graph")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det_path = _find_detector_ckpt(args.detector_ckpt)
    det_model, _, _, _ = load_detector_checkpoint(det_path, device=device)

    sgg_path = resolve_existing_file(args.sgg_ckpt, [REPO_ROOT, SGG_ROOT])
    sgg_ckpt = torch.load(sgg_path, map_location="cpu", weights_only=False)
    sgg_cfg = sgg_ckpt.get("cfg") or {}
    model_cfg = sgg_cfg.get("model", {})
    vocab = sgg_ckpt["vocab"]
    obj_names = vocab["objects"]
    pred_names = vocab["predicates"]

    sgg_model = SceneContextGraphTransformer(
        num_objects=int(sgg_ckpt["num_objects"]),
        num_predicates=int(sgg_ckpt["num_predicates"]),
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
    sgg_model.load_state_dict(sgg_ckpt["model"])
    sgg_model.eval()

    image_paths = _collect_images(args.image, limit=args.limit)
    out_dir = resolve_path(args.out_dir, REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = device.type == "cuda"

    all_results: list[dict[str, Any]] = []
    for img_path in image_paths:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            img_w, img_h = rgb.size

        det = run_detector_on_pil(
            det_model,
            rgb,
            conf_thresh=args.det_conf,
            nms_thresh=0.3,
            min_boxes=2,
            max_boxes=args.max_boxes,
            amp_enabled=amp_enabled,
        )
        boxes_xyxy = det["boxes"].float()
        feats = det["features"].float()
        det_scores = det["scores"].float()
        n_nodes = boxes_xyxy.shape[0]
        if n_nodes < 2:
            print(f"[{img_path.name}] Not enough detected objects ({n_nodes}).")
            continue

        scale = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32, device=device)
        norm_boxes = (boxes_xyxy / scale).clamp(0.0, 1.0).unsqueeze(0)
        obj_mask = torch.ones((1, n_nodes), dtype=torch.bool, device=device)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            ctx_nodes, obj_logits, soft_sem = sgg_model.encode_objects(
                feats.unsqueeze(0), norm_boxes, obj_mask, det_scores.unsqueeze(0)
            )

        obj_probs = torch.softmax(obj_logits[0].float(), dim=-1)
        fg_scores, fg_classes = obj_probs[:, 1:].max(dim=-1)
        fg_classes = fg_classes + 1

        nodes: list[dict[str, Any]] = []
        boxes_list = boxes_xyxy.detach().cpu().tolist()
        fg_cls_list = fg_classes.detach().cpu().tolist()
        fg_sc_list = fg_scores.detach().cpu().tolist()
        for idx, (box, cid, sc) in enumerate(zip(boxes_list, fg_cls_list, fg_sc_list)):
            nodes.append(
                {
                    "node_id": idx,
                    "box": [round(float(v), 2) for v in box],
                    "label_id": int(cid),
                    "label": obj_names[cid] if 0 <= cid < len(obj_names) else f"obj_{cid}",
                    "score": round(float(sc), 4),
                }
            )

        p_b, p_s, p_o = [], [], []
        for s_idx in range(n_nodes):
            for o_idx in range(n_nodes):
                if s_idx != o_idx:
                    p_b.append(0)
                    p_s.append(s_idx)
                    p_o.append(o_idx)

        pb_t = torch.tensor(p_b, dtype=torch.int64, device=device)
        ps_t = torch.tensor(p_s, dtype=torch.int64, device=device)
        po_t = torch.tensor(p_o, dtype=torch.int64, device=device)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            rel_logits = sgg_model.predict_relations(
                ctx_nodes, soft_sem, norm_boxes, pb_t, ps_t, po_t
            )
        rel_probs = torch.softmax(rel_logits.float(), dim=-1)[:, 1:]
        best_rel_scores, best_rel_ids = rel_probs.max(dim=-1)
        best_rel_ids = best_rel_ids + 1

        triples: list[dict[str, Any]] = []
        for s_idx, o_idx, r_id, r_sc in zip(
            p_s, p_o, best_rel_ids.cpu().tolist(), best_rel_scores.cpu().tolist()
        ):
            if r_sc < args.rel_thresh:
                continue
            tri_score = float(fg_sc_list[s_idx] * fg_sc_list[o_idx] * r_sc)
            triples.append(
                {
                    "subject_node": s_idx,
                    "object_node": o_idx,
                    "subject": nodes[s_idx]["label"],
                    "predicate": pred_names[r_id] if 0 <= r_id < len(pred_names) else f"rel_{r_id}",
                    "object": nodes[o_idx]["label"],
                    "rel_score": round(float(r_sc), 4),
                    "score": round(tri_score, 4),
                }
            )
        triples.sort(key=lambda x: x["score"], reverse=True)
        triples = triples[: args.top_rels]

        vis = _draw_scene_graph(rgb, nodes, triples)
        out_img = out_dir / f"{img_path.stem}_sg.jpg"
        vis.save(out_img, quality=95)

        all_results.append(
            {
                "image": str(img_path),
                "annotated_image": str(out_img),
                "nodes": nodes,
                "triples": triples,
            }
        )
        print(f"\n[{img_path.name}] -> {len(nodes)} nodes, {len(triples)} relations")
        for t in triples:
            print(
                f"  ({t['subject']}[{t['subject_node']}]) --[{t['predicate']} ({t['rel_score']:.2f})]--> "
                f"({t['object']}[{t['object_node']}])"
            )

    save_json(all_results, out_dir / "scene_graph.json")
    print(f"\nSaved Demo 2 outputs to: {out_dir}")


if __name__ == "__main__":
    main()
