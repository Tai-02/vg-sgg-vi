from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import classification_metrics, pair_conditioned_recall
from .utils import save_json


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: torch.nn.Module,
    device: torch.device,
    train: bool = True,
    use_amp: bool = True,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, list[int], list[int], list[dict[str, Any]]]:
    model.train(train)
    amp_enabled = bool(use_amp and device.type == "cuda")
    losses: list[float] = []
    ys: list[int] = []
    ps: list[int] = []
    records: list[dict[str, Any]] = []

    for batch in tqdm(loader, leave=False, desc="Train" if train else "Val"):
        v = batch["visual"].to(device, non_blocking=True)
        s = batch["spatial"].to(device, non_blocking=True)
        sub = batch["subject"].to(device, non_blocking=True)
        obj = batch["object"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train), torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(v, s, sub, obj)
            loss = criterion(logits, y)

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

        losses.append(float(loss.detach().cpu()))
        pred = logits.argmax(dim=1)
        ys.extend(y.cpu().tolist())
        ps.extend(pred.cpu().tolist())

        if not train:
            probs = torch.softmax(logits.float(), dim=1).detach().cpu().numpy()
            for i in range(len(y)):
                records.append(
                    {
                        "image_id": batch["image_id"][i],
                        "subject_id": batch["subject_id"][i],
                        "object_id": batch["object_id"][i],
                        "target": int(y[i]),
                        "scores": probs[i].tolist(),
                    }
                )

    return float(np.mean(losses)) if losses else 0.0, ys, ps, records


def train_sgg_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    vocab: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
    out_dir: str | Path,
    resume_path: str | Path | None = None,
) -> Path:
    train_cfg = cfg.get("train", {})
    epochs = int(train_cfg.get("epochs", 15))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    cw_power = float(train_cfg.get("class_weight_power", 0.5))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    nobj = len(vocab["objects"]) - 1
    npred = len(vocab["predicates"]) - 1

    counts = np.bincount([int(r["predicate_id"]) for r in train_loader.dataset.rows], minlength=npred + 1)[1:]
    weights = np.ones(npred + 1, dtype=np.float32)
    weights[1:] = np.power(np.maximum(counts, 1).sum() / np.maximum(counts, 1), cw_power)
    weights[1:] /= weights[1:].mean()
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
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
        print(f"Resumed SGG from {resume_path} at epoch {start_epoch} (best macro_f1={best_score:.4f})")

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
        tloss, _, _, _ = run_epoch(
            model, train_loader, optimizer, criterion, device, train=True, use_amp=use_amp, scaler=scaler
        )
        row: dict[str, Any] = {"epoch": epoch, "train_loss": round(tloss, 5)}

        if val_loader is not None and len(val_loader.dataset) > 0:
            vloss, ys, ps, records = run_epoch(
                model, val_loader, None, criterion, device, train=False, use_amp=use_amp
            )
            cls = classification_metrics(ys, ps, npred)
            rec = pair_conditioned_recall(records)
            score = cls["macro_f1"]
            scheduler.step(score)
            row.update({"val_loss": round(vloss, 5), **cls, **rec, "lr": optimizer.param_groups[0]["lr"]})
            if score > best_score:
                best_score = score
                best_path = _save("best_sgg_transformer.pth", epoch)
                save_json(cls, out / "best_val_classification.json")
        else:
            row["lr"] = optimizer.param_groups[0]["lr"]

        history.append(row)
        print(row)
        _save("last_sgg_checkpoint.pth", epoch)
        save_json(history, out / "history.json")

    if not best_path.exists():
        _save("best_sgg_transformer.pth", epochs)
    return best_path
