from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from tqdm import tqdm

from .dataset import SGGSceneDataset, collate_sgg_scenes


def _score_sgdet_predictions(
    per_image_preds: list[dict[str, Any]],
    ks: tuple[int, ...] = (20, 50, 100),
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    recall_lists = {f"SGDet_R@{k}": [] for k in ks}
    micro_hits = {k: 0 for k in ks}
    class_hits = {k: defaultdict(int) for k in ks}
    class_totals = defaultdict(int)
    total_gt_triples = 0
    obj_correct = 0
    obj_total = 0

    for item in per_image_preds:
        pred_boxes = item["pred_boxes"]
        pred_obj_labels = item["pred_obj_labels"]
        gt_node_labels = item["gt_node_labels"]

        valid_fg = gt_node_labels > 0
        if valid_fg.any():
            obj_correct += int((pred_obj_labels[valid_fg] == gt_node_labels[valid_fg]).sum().item())
            obj_total += int(valid_fg.sum().item())

        gt_boxes = item["gt_boxes"]
        gt_labels = item["gt_labels"]
        gt_triples = item["gt_triples"]
        if gt_triples.numel() == 0:
            continue

        total_gt_triples += int(gt_triples.shape[0])
        for row in gt_triples.tolist():
            class_totals[int(row[2])] += 1

        candidates = item["candidates"]
        if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
            for k in ks:
                recall_lists[f"SGDet_R@{k}"].append(0.0)
            continue

        ious = box_iou(pred_boxes, gt_boxes)
        matched_gt_for_k: dict[int, set[int]] = {k: set() for k in ks}

        gt_list = gt_triples.tolist()
        for k in ks:
            top_cands = candidates[:k]
            hits_this_k = set()
            for _, s_idx, o_idx, pred_s_cls, pred_o_cls, pred_rel in top_cands:
                for gt_t_idx, (gt_s, gt_o, gt_rel) in enumerate(gt_list):
                    if gt_t_idx in hits_this_k:
                        continue
                    if pred_rel != gt_rel:
                        continue
                    if pred_s_cls != int(gt_labels[gt_s]) or pred_o_cls != int(gt_labels[gt_o]):
                        continue
                    if float(ious[s_idx, gt_s]) >= iou_thresh and float(ious[o_idx, gt_o]) >= iou_thresh:
                        hits_this_k.add(gt_t_idx)
                        break

            recall_lists[f"SGDet_R@{k}"].append(len(hits_this_k) / max(1, len(gt_list)))
            micro_hits[k] += len(hits_this_k)
            for gt_t_idx in hits_this_k:
                class_hits[k][int(gt_list[gt_t_idx][2])] += 1

    out: dict[str, Any] = {
        name: round(sum(vals) / len(vals), 5) if vals else 0.0
        for name, vals in recall_lists.items()
    }
    for k in ks:
        out[f"SGDet_micro_R@{k}"] = round(micro_hits[k] / max(1, total_gt_triples), 5)
        per_cls = [class_hits[k][pid] / cnt for pid, cnt in class_totals.items() if cnt > 0]
        out[f"SGDet_mR@{k}"] = round(sum(per_cls) / len(per_cls), 5) if per_cls else 0.0
    out["obj_top1_acc"] = round(obj_correct / max(1, obj_total), 5)
    out["evaluated_images"] = len(per_image_preds)
    out["ground_truth_triples"] = total_gt_triples
    return out


@torch.inference_mode()
def evaluate_sgdet(
    model: torch.nn.Module,
    objects_jsonl: str | Path,
    feature_dir: str | Path,
    batch_size: int = 16,
    num_workers: int = 2,
    limit_images: int = 0,
    iou_thresh: float = 0.5,
    top_k_rels_per_pair: int = 2,
    device: torch.device | str = "cpu",
    use_amp: bool = True,
) -> dict[str, Any]:
    ds = SGGSceneDataset(
        objects_jsonl=objects_jsonl,
        feature_dir=feature_dir,
        train=False,
        max_pairs_per_image=0,
        limit=limit_images,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_sgg_scenes,
    )

    dev = torch.device(device)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    model.eval()
    per_image_preds: list[dict[str, Any]] = []

    for batch in tqdm(loader, desc="Evaluating SGDet", leave=False):
        obj_visual = batch["obj_visual"].to(dev)
        obj_boxes = batch["obj_boxes"].to(dev)
        obj_mask = batch["obj_mask"].to(dev)
        det_scores = batch["det_scores"].to(dev)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            ctx_nodes, obj_logits, soft_sem = model.encode_objects(
                obj_visual, obj_boxes, obj_mask, det_scores
            )

        obj_probs_all = torch.softmax(obj_logits.float(), dim=-1)
        b_size = obj_visual.shape[0]

        for b_i in range(b_size):
            n_nodes = int(obj_mask[b_i].sum().item())
            if n_nodes < 2:
                continue
            node_probs = obj_probs_all[b_i, :n_nodes]
            fg_scores, fg_classes = node_probs[:, 1:].max(dim=-1)
            fg_classes = fg_classes + 1

            p_b, p_s, p_o = [], [], []
            for s_idx in range(n_nodes):
                for o_idx in range(n_nodes):
                    if s_idx != o_idx:
                        p_b.append(b_i)
                        p_s.append(s_idx)
                        p_o.append(o_idx)

            pb_t = torch.tensor(p_b, dtype=torch.int64, device=dev)
            ps_t = torch.tensor(p_s, dtype=torch.int64, device=dev)
            po_t = torch.tensor(p_o, dtype=torch.int64, device=dev)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                rel_logits = model.predict_relations(
                    ctx_nodes, soft_sem, obj_boxes, pb_t, ps_t, po_t
                )
            rel_probs = torch.softmax(rel_logits.float(), dim=-1)[:, 1:]
            top_rel_scores, top_rel_ids = torch.topk(
                rel_probs, k=min(top_k_rels_per_pair, rel_probs.shape[1]), dim=-1
            )
            top_rel_ids = top_rel_ids + 1

            candidates: list[tuple[float, int, int, int, int, int]] = []
            fg_scores_cpu = fg_scores.cpu().tolist()
            fg_classes_cpu = fg_classes.cpu().tolist()
            rel_scores_cpu = top_rel_scores.cpu().tolist()
            rel_ids_cpu = top_rel_ids.cpu().tolist()

            for pair_idx, (s_idx, o_idx) in enumerate(zip(p_s, p_o)):
                s_sc = fg_scores_cpu[s_idx]
                o_sc = fg_scores_cpu[o_idx]
                s_cls = fg_classes_cpu[s_idx]
                o_cls = fg_classes_cpu[o_idx]
                for r_sc, r_id in zip(rel_scores_cpu[pair_idx], rel_ids_cpu[pair_idx]):
                    triple_score = float(s_sc * o_sc * r_sc)
                    candidates.append((triple_score, s_idx, o_idx, s_cls, o_cls, int(r_id)))

            candidates.sort(key=lambda x: x[0], reverse=True)
            per_image_preds.append(
                {
                    "pred_boxes": batch["obj_boxes_xyxy"][b_i].cpu(),
                    "pred_obj_labels": fg_classes.cpu(),
                    "gt_node_labels": batch["gt_obj_labels"][b_i, :n_nodes].cpu(),
                    "gt_boxes": batch["gt_boxes"][b_i].cpu(),
                    "gt_labels": batch["gt_labels"][b_i].cpu(),
                    "gt_triples": batch["gt_triples"][b_i].cpu(),
                    "candidates": candidates,
                }
            )

    return _score_sgdet_predictions(per_image_preds, iou_thresh=iou_thresh)
