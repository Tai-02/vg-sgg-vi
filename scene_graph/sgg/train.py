from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .evaluate import evaluate_sgdet
from .metrics import classification_metrics
from .utils import save_json


def _compute_class_weights(
    counts: np.ndarray, num_classes: int, bg_weight: float = 0.25, power: float = 0.5
) -> np.ndarray:
    weights = np.ones(num_classes + 1, dtype=np.float32)
    weights[0] = bg_weight
    fg = np.maximum(counts[1:], 1)
    weights[1:] = np.power(fg.sum() / fg, power)
    weights[1:] /= weights[1:].mean()
    return weights


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    obj_criterion: torch.nn.Module,
    rel_criterion: torch.nn.Module,
    loss_obj_weight: float,
    loss_rel_weight: float,
    device: torch.device,
    train: bool = True,
    use_amp: bool = True,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    model.train(train)
    amp_enabled = bool(use_amp and device.type == "cuda")
    total_losses: list[float] = []
    obj_losses: list[float] = []
    rel_losses: list[float] = []
    rel_ys: list[int] = []
    rel_ps: list[int] = []

    for batch in tqdm(loader, leave=False, desc="Train" if train else "Val"):
        obj_visual = batch["obj_visual"].to(device, non_blocking=True)
        obj_boxes = batch["obj_boxes"].to(device, non_blocking=True)
        obj_mask = batch["obj_mask"].to(device, non_blocking=True)
        det_scores = batch["det_scores"].to(device, non_blocking=True)
        gt_obj_labels = batch["gt_obj_labels"].to(device, non_blocking=True)
        pair_b = batch["pair_batch_idx"].to(device, non_blocking=True)
        pair_s = batch["pair_subj_idx"].to(device, non_blocking=True)
        pair_o = batch["pair_obj_idx"].to(device, non_blocking=True)
        pair_y = batch["pair_targets"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train), torch.amp.autocast("cuda", enabled=amp_enabled):
            obj_logits, rel_logits = model(
                obj_visual, obj_boxes, obj_mask, det_scores, pair_b, pair_s, pair_o
            )
            l_obj = obj_criterion(obj_logits.view(-1, obj_logits.shape[-1]), gt_obj_labels.view(-1))
            if pair_y.numel() > 0:
                l_rel = rel_criterion(rel_logits, pair_y)
            else:
                l_rel = rel_logits.sum() * 0.0
            loss = loss_obj_weight * l_obj + loss_rel_weight * l_rel

        if train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and amp_enabled:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

        total_losses.append(float(loss.detach().cpu()))
        obj_losses.append(float(l_obj.detach().cpu()))
        rel_losses.append(float(l_rel.detach().cpu()))

        if pair_y.numel() > 0:
            fg_mask = pair_y > 0
            if fg_mask.any():
                rel_ys.extend(pair_y[fg_mask].cpu().tolist())
                rel_ps.extend(rel_logits[fg_mask, 1:].argmax(dim=-1).add(1).cpu().tolist())

    return {
        "total_loss": float(np.mean(total_losses)) if total_losses else 0.0,
        "obj_loss": float(np.mean(obj_losses)) if obj_losses else 0.0,
        "rel_loss": float(np.mean(rel_losses)) if rel_losses else 0.0,
        "rel_ys": rel_ys,
        "rel_ps": rel_ps,
    }


def train_sgg_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_objects_jsonl: str | Path | None,
    feature_dir: str | Path,
    vocab: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
    out_dir: str | Path,
    resume_path: str | Path | None = None,
) -> Path:
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    epochs = int(train_cfg.get("epochs", 15))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    cw_power = float(train_cfg.get("class_weight_power", 0.5))
    loss_obj_w = float(train_cfg.get("loss_obj_weight", 1.0))
    loss_rel_w = float(train_cfg.get("loss_rel_weight", 1.0))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    nobj = len(vocab["objects"]) - 1
    npred = len(vocab["predicates"]) - 1

    obj_counts_dict = vocab.get("object_counts", {})
    obj_counts = np.zeros(nobj + 1, dtype=np.float32)
    for idx, name in enumerate(vocab["objects"]):
        if idx > 0:
            obj_counts[idx] = float(obj_counts_dict.get(name, 1))
    obj_weights = _compute_class_weights(obj_counts, nobj, bg_weight=0.25, power=0.3)

    pred_counts_dict = vocab.get("predicate_counts", {})
    pred_counts = np.zeros(npred + 1, dtype=np.float32)
    for idx, name in enumerate(vocab["predicates"]):
        if idx > 0:
            pred_counts[idx] = float(pred_counts_dict.get(name, 1))
    rel_weights = _compute_class_weights(pred_counts, npred, bg_weight=0.25, power=cw_power)

    obj_criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(obj_weights, dtype=torch.float32, device=device),
        ignore_index=-100,
    )
    rel_criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(rel_weights, dtype=torch.float32, device=device)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_score = -1.0
    history: list[dict[str, Any]] = []

    if resume_path and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        history = list(ckpt.get("history", []))
        print(f"Resumed SGG from {resume_path} at epoch {start_epoch} (best SGDet_R@50={best_score:.4f})")

    best_path = out / "best_sgg_transformer.pth"

    def _save(filename: str, ep: int) -> Path:
        p = out / filename
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "num_objects": nobj,
                "num_predicates": npred,
                "cfg": cfg,
                "vocab": vocab,
                "epoch": ep,
                "best_score": best_score,
                "history": history,
            },
            p,
        )
        return p

    for epoch in range(start_epoch, epochs + 1):
        tr = run_epoch(
            model,
            train_loader,
            optimizer,
            obj_criterion,
            rel_criterion,
            loss_obj_w,
            loss_rel_w,
            device,
            train=True,
            use_amp=use_amp,
            scaler=scaler,
        )
        tr_cls = classification_metrics(tr["rel_ys"], tr["rel_ps"], npred) if tr["rel_ys"] else {}
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(tr["total_loss"], 5),
            "train_obj_loss": round(tr["obj_loss"], 5),
            "train_rel_loss": round(tr["rel_loss"], 5),
            "train_rel_macro_f1": round(tr_cls.get("macro_f1", 0.0), 5),
            "lr": optimizer.param_groups[0]["lr"],
        }

        if val_objects_jsonl and Path(val_objects_jsonl).is_file():
            val_metrics = evaluate_sgdet(
                model=model,
                objects_jsonl=val_objects_jsonl,
                feature_dir=feature_dir,
                batch_size=int(train_cfg.get("batch_size", 16)),
                num_workers=int(train_cfg.get("num_workers", 2)),
                limit_images=int(train_cfg.get("limit_val", 0)),
                iou_thresh=float(data_cfg.get("iou_thresh", 0.5)),
                device=device,
                use_amp=use_amp,
            )
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            score = float(val_metrics.get("SGDet_R@50", 0.0)) + 0.1 * float(
                val_metrics.get("obj_top1_acc", 0.0)
            )
            scheduler.step(score)
            if score > best_score:
                best_score = score
                best_path = _save("best_sgg_transformer.pth", epoch)
                save_json(val_metrics, out / "best_val_sgdet.json")

        history.append(row)
        print(row)
        _save("last_sgg_checkpoint.pth", epoch)
        save_json(history, out / "history.json")

    if not best_path.exists():
        _save("best_sgg_transformer.pth", epochs)
    return best_path
