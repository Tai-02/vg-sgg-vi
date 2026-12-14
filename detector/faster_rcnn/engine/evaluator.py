from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torchvision.ops import box_iou
from tqdm import tqdm


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_detection_metrics(
    predictions: list[dict[str, torch.Tensor]],
    ground_truths: list[dict[str, torch.Tensor]],
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    gt_by_cls: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = defaultdict(list)

    total_gt_boxes = 0
    matched_gt_boxes = 0
    attr_correct = 0
    attr_total = 0

    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        gt_boxes = gt["boxes"].cpu()
        gt_labels = gt["labels"].cpu()
        pred_boxes = pred["boxes"].cpu()
        pred_labels = pred["labels"].cpu()
        pred_scores = pred["scores"].cpu()

        total_gt_boxes += int(gt_boxes.shape[0])

        if gt_boxes.numel() > 0 and pred_boxes.numel() > 0:
            ious = box_iou(pred_boxes, gt_boxes)
            best_iou_per_gt, best_pred_for_gt = ious.max(dim=0)
            matched_gt_boxes += int((best_iou_per_gt >= iou_thresh).sum().item())

            if "attr_labels" in pred and "attributes" in gt and "has_attributes" in gt:
                has_attr = gt["has_attributes"].cpu()
                gt_attr_mat = gt["attributes"].cpu()
                pred_attr = pred["attr_labels"].cpu()
                for gt_i in range(gt_boxes.shape[0]):
                    if not has_attr[gt_i] or best_iou_per_gt[gt_i] < iou_thresh:
                        continue
                    p_i = int(best_pred_for_gt[gt_i].item())
                    a_id = int(pred_attr[p_i].item())
                    attr_total += 1
                    if gt_attr_mat[gt_i, a_id] > 0.5:
                        attr_correct += 1

        gt_boxes_np = gt_boxes.numpy()
        gt_labels_np = gt_labels.numpy()
        for cls_id in np.unique(gt_labels_np):
            mask = gt_labels_np == cls_id
            gt_by_cls[int(cls_id)][img_idx] = gt_boxes_np[mask]

        pred_boxes_np = pred_boxes.numpy()
        pred_labels_np = pred_labels.numpy()
        pred_scores_np = pred_scores.numpy()
        for b, l, s in zip(pred_boxes_np, pred_labels_np, pred_scores_np):
            preds_by_cls[int(l)].append((img_idx, float(s), b))

    aps: list[float] = []
    for cls_id, img_to_gt in gt_by_cls.items():
        n_pos = sum(arr.shape[0] for arr in img_to_gt.values())
        if n_pos == 0:
            continue
        cls_preds = preds_by_cls.get(cls_id, [])
        if not cls_preds:
            aps.append(0.0)
            continue

        cls_preds.sort(key=lambda x: x[1], reverse=True)
        detected = {
            img_idx: np.zeros(arr.shape[0], dtype=bool) for img_idx, arr in img_to_gt.items()
        }

        tp = np.zeros(len(cls_preds), dtype=np.float32)
        fp = np.zeros(len(cls_preds), dtype=np.float32)

        for i, (img_idx, _, p_box) in enumerate(cls_preds):
            gt_arr = img_to_gt.get(img_idx)
            if gt_arr is None or gt_arr.shape[0] == 0:
                fp[i] = 1.0
                continue

            ixmin = np.maximum(gt_arr[:, 0], p_box[0])
            iymin = np.maximum(gt_arr[:, 1], p_box[1])
            ixmax = np.minimum(gt_arr[:, 2], p_box[2])
            iymax = np.minimum(gt_arr[:, 3], p_box[3])
            iw = np.maximum(ixmax - ixmin, 0.0)
            ih = np.maximum(iymax - iymin, 0.0)
            inter = iw * ih
            union = (
                (p_box[2] - p_box[0]) * (p_box[3] - p_box[1])
                + (gt_arr[:, 2] - gt_arr[:, 0]) * (gt_arr[:, 3] - gt_arr[:, 1])
                - inter
            )
            ious = inter / np.maximum(union, 1e-8)
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_thresh and not detected[img_idx][best_idx]:
                tp[i] = 1.0
                detected[img_idx][best_idx] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / float(n_pos)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
        aps.append(_compute_ap(recalls, precisions))

    mean_ap = float(np.mean(aps)) if aps else 0.0
    box_recall = float(matched_gt_boxes / max(1, total_gt_boxes))
    attr_acc = float(attr_correct / attr_total) if attr_total > 0 else 0.0

    return {
        "mAP@0.5": round(mean_ap * 100.0, 4),
        "box_recall@0.5": round(box_recall * 100.0, 4),
        "attr_top1_acc": round(attr_acc * 100.0, 4),
        "evaluated_classes": len(aps),
        "gt_boxes": total_gt_boxes,
    }


@torch.inference_mode()
def evaluate_detector(
    model: torch.nn.Module,
    dataloader: Any,
    device: torch.device,
    iou_thresh: float = 0.5,
    max_batches: int = 0,
    use_amp: bool = True,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    predictions: list[dict[str, torch.Tensor]] = []
    ground_truths: list[dict[str, torch.Tensor]] = []

    amp_enabled = use_amp and device.type == "cuda"
    for step, (images, targets) in enumerate(tqdm(dataloader, desc="Evaluating", leave=False)):
        images_dev = [img.to(device, non_blocking=True) for img in images]
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(images_dev)
        for out, tgt in zip(outputs, targets):
            predictions.append({k: v.detach().cpu() for k, v in out.items()})
            ground_truths.append({k: v.detach().cpu() for k, v in tgt.items()})
        if max_batches > 0 and (step + 1) >= max_batches:
            break

    if was_training:
        model.train()
    return compute_detection_metrics(predictions, ground_truths, iou_thresh=iou_thresh)
