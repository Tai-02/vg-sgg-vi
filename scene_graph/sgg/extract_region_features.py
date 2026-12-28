import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.ops import box_iou
from tqdm import tqdm

from .utils import load_jsonl


def _xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = map(float, box)
    return [x, y, x + max(1.0, w), y + max(1.0, h)]


@torch.inference_mode()
def extract_sgg_features_for_split(
    detector_model: Any,
    objects_jsonl: str | Path,
    rels_jsonl: str | Path,
    image_index: dict[int, str],
    out_zip: str | Path,
    part: int = 1,
    num_parts: int = 1,
    include_gt_fallback: bool = False,
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.05,
    nms_thresh: float = 0.3,
    min_boxes: int = 10,
    max_boxes: int = 36,
    limit_images: int = 0,
    target_size: int = 600,
    max_size: int = 1000,
    amp_enabled: bool = True,
) -> dict[str, Any]:
    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    device = next(detector_model.parameters()).device
    use_amp = bool(amp_enabled and device.type == "cuda")

    obj_rows = load_jsonl(objects_jsonl)[part - 1 :: num_parts]
    rel_rows = load_jsonl(rels_jsonl)

    rels_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rel_rows:
        rels_by_img[int(r["image_id"])].append(r)

    n_processed = 0
    n_skipped = 0
    n_det_boxes = 0
    n_gt_fallback = 0
    n_matched_rels = 0

    # Ghi thẳng từng file .pt vào zip (không nén) để không tốn chỗ gấp đôi
    archive = zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED)

    for item in tqdm(obj_rows, desc=f"Extract CNN SGG features ({Path(rels_jsonl).stem})"):
        if limit_images > 0 and n_processed >= limit_images:
            break
        iid = int(item["image_id"])
        img_path = image_index.get(iid)
        if not img_path:
            n_skipped += 1
            continue

        objs = item.get("objects", [])
        if not objs:
            continue

        gt_ids = [int(o["object_id"]) for o in objs]
        gt_vocabs = [int(o["object_id_vocab"]) for o in objs]
        gt_boxes_xyxy = torch.tensor(
            [_xywh_to_xyxy(o["box"]) for o in objs], dtype=torch.float32
        )
        gt_id_to_gidx = {oid: g for g, oid in enumerate(gt_ids)}

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            img_w, img_h = rgb.size

        with torch.amp.autocast("cuda", enabled=use_amp):
            det = detector_model.detect_and_extract(
                rgb,
                conf_thresh=conf_thresh,
                nms_thresh=nms_thresh,
                min_boxes=min_boxes,
                max_boxes=max_boxes,
                target_size=target_size,
                max_size=max_size,
            )

        det_boxes = det["boxes"].detach().cpu().float()
        det_feats = det["features"].detach().cpu().half()
        det_scores = det["scores"].detach().cpu().float()

        k_det = det_boxes.shape[0]
        if k_det > 0:
            ious = box_iou(det_boxes, gt_boxes_xyxy)
            best_iou_per_det, best_gt_per_det = ious.max(dim=1)
            matched_mask = best_iou_per_det >= iou_thresh
            node_gt_labels = torch.where(
                matched_mask,
                torch.tensor(gt_vocabs, dtype=torch.int64)[best_gt_per_det],
                torch.zeros(k_det, dtype=torch.int64),
            )
            node_best_iou = best_iou_per_det
            node_matched_gidx = torch.where(
                matched_mask, best_gt_per_det, torch.full((k_det,), -1, dtype=torch.int64)
            )
        else:
            ious = torch.zeros((0, len(objs)), dtype=torch.float32)
            node_gt_labels = torch.zeros((0,), dtype=torch.int64)
            node_best_iou = torch.zeros((0,), dtype=torch.float32)
            node_matched_gidx = torch.zeros((0,), dtype=torch.int64)

        node_boxes = det_boxes
        node_feats = det_feats
        node_scores = det_scores
        n_det_boxes += k_det

        if include_gt_fallback and len(objs) > 0:
            best_det_for_gt = (
                ious.max(dim=0).values if k_det > 0 else torch.zeros(len(objs), dtype=torch.float32)
            )
            missed_gidx = torch.where(best_det_for_gt < iou_thresh)[0].tolist()
            if missed_gidx:
                missed_boxes = gt_boxes_xyxy[missed_gidx]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    missed_feats = detector_model.extract_features_for_boxes(
                        rgb, missed_boxes, target_size=target_size, max_size=max_size
                    )
                missed_feats = missed_feats.detach().cpu().half()
                missed_labels = torch.tensor(
                    [gt_vocabs[g] for g in missed_gidx], dtype=torch.int64
                )
                missed_scores = torch.ones(len(missed_gidx), dtype=torch.float32)
                missed_ious = torch.ones(len(missed_gidx), dtype=torch.float32)
                missed_gidx_t = torch.tensor(missed_gidx, dtype=torch.int64)

                node_boxes = torch.cat([node_boxes, missed_boxes], dim=0)
                node_feats = torch.cat([node_feats, missed_feats], dim=0)
                node_scores = torch.cat([node_scores, missed_scores], dim=0)
                node_gt_labels = torch.cat([node_gt_labels, missed_labels], dim=0)
                node_best_iou = torch.cat([node_best_iou, missed_ious], dim=0)
                node_matched_gidx = torch.cat([node_matched_gidx, missed_gidx_t], dim=0)
                n_gt_fallback += len(missed_gidx)

        gidx_to_best_node: dict[int, int] = {}
        for n_i in range(node_matched_gidx.shape[0]):
            g_i = int(node_matched_gidx[n_i].item())
            if g_i < 0:
                continue
            prev = gidx_to_best_node.get(g_i)
            if prev is None or float(node_best_iou[n_i]) > float(node_best_iou[prev]):
                gidx_to_best_node[g_i] = n_i

        matched_triples: list[list[int]] = []
        gt_raw_triples: list[list[int]] = []
        for r in rels_by_img.get(iid, []):
            sg = gt_id_to_gidx.get(int(r["subject_id"]))
            og = gt_id_to_gidx.get(int(r["object_id"]))
            pid = int(r["predicate_id"])
            if sg is None or og is None or sg == og:
                continue
            gt_raw_triples.append([sg, og, pid])
            sn = gidx_to_best_node.get(sg)
            on = gidx_to_best_node.get(og)
            if sn is not None and on is not None and sn != on:
                matched_triples.append([sn, on, pid])
                n_matched_rels += 1

        payload = {
            "image_id": iid,
            "image_w": img_w,
            "image_h": img_h,
            "node_boxes": node_boxes,
            "node_features": node_feats,
            "node_det_scores": node_scores,
            "node_gt_labels": node_gt_labels,
            "matched_triples": torch.tensor(matched_triples, dtype=torch.int64).reshape(-1, 3),
            "gt_boxes": gt_boxes_xyxy,
            "gt_labels": torch.tensor(gt_vocabs, dtype=torch.int64),
            "gt_triples": torch.tensor(gt_raw_triples, dtype=torch.int64).reshape(-1, 3),
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        archive.writestr(f"{iid}.pt", buffer.getvalue())
        n_processed += 1

    archive.close()

    return {
        "output": str(out),
        "size_gb": round(out.stat().st_size / 1e9, 2),
        "images_extracted": n_processed,
        "images_skipped": n_skipped,
        "cnn_boxes_total": n_det_boxes,
        "gt_fallback_boxes": n_gt_fallback,
        "matched_rel_triples": n_matched_rels,
    }
