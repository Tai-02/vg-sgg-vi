from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils.io import save_json
from .evaluator import evaluate_detector


def _build_optimizer(model: torch.nn.Module, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    opt_name = str(train_cfg.get("optimizer", "sgd")).lower()
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    momentum = float(train_cfg.get("momentum", 0.9))
    return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)


def _adjust_warmup_lr(
    optimizer: torch.optim.Optimizer,
    base_lrs: list[float],
    global_step: int,
    warmup_iters: int,
    warmup_factor: float = 0.1,
) -> None:
    if warmup_iters <= 0 or global_step >= warmup_iters:
        return
    alpha = float(global_step + 1) / float(warmup_iters)
    factor = warmup_factor * (1.0 - alpha) + alpha
    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = base_lr * factor


def train_detector(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: dict[str, Any],
    vocab: dict[str, Any],
    device: torch.device,
    out_dir: str | Path,
    resume_path: str | Path | None = None,
    train_sampler: Any = None,
    distributed: bool = False,
    rank: int = 0,
) -> Path:
    is_main = rank == 0
    raw_model = model.module if hasattr(model, "module") else model

    train_cfg = cfg.get("train", {})
    epochs = int(train_cfg.get("epochs", 8))
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    grad_clip = float(train_cfg.get("grad_clip_norm", 10.0))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    warmup_iters = int(train_cfg.get("warmup_iters", 500))
    lr_step_size = int(train_cfg.get("lr_decay_step", 4))
    lr_gamma = float(train_cfg.get("lr_decay_gamma", 0.1))
    eval_every = int(train_cfg.get("eval_every_epochs", 1))
    eval_max_batches = int(train_cfg.get("eval_max_batches", 0))
    save_every_steps = int(train_cfg.get("save_every_steps", 0))
    log_every_steps = max(1, int(train_cfg.get("log_every_steps", 50)))

    out_path = Path(out_dir)
    if is_main:
        out_path.mkdir(parents=True, exist_ok=True)

    optimizer = _build_optimizer(model, train_cfg)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, lr_step_size), gamma=lr_gamma
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    global_step = 0
    best_map = -1.0
    history: list[dict[str, Any]] = []

    if resume_path and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_map = float(ckpt.get("best_map", -1.0))
        history = list(ckpt.get("history", []))
        if is_main:
            print(f"Resumed from {resume_path} at epoch {start_epoch} (best mAP@0.5={best_map:.3f})")

    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def _save_checkpoint(filename: str, epoch_num: int, metrics: dict[str, Any] | None = None) -> Path:
        ckpt_file = out_path / filename
        if is_main:
            torch.save(
                {
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch_num,
                    "global_step": global_step,
                    "best_map": best_map,
                    "history": history,
                    "cfg": cfg,
                    "vocab": vocab,
                    "metrics": metrics or {},
                },
                ckpt_file,
            )
        return ckpt_file

    best_ckpt_path = out_path / "best_model.pth"

    for epoch in range(start_epoch, epochs + 1):
        if train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss_tensors: dict[str, torch.Tensor] = {}
        num_steps = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{epochs}",
            leave=True,
            disable=not is_main,
        )
        for step_idx, (images, targets) in enumerate(pbar):
            images_dev = [img.to(device, non_blocking=True) for img in images]
            targets_dev = [
                {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in t.items()}
                for t in targets
            ]

            if epoch == 1 and global_step < warmup_iters:
                _adjust_warmup_lr(optimizer, base_lrs, global_step, warmup_iters)

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images_dev, targets_dev)
                total_loss = sum(loss for loss in loss_dict.values())

            scaled_loss = total_loss / float(grad_accum)
            scaler.scale(scaled_loss).backward()

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if save_every_steps > 0 and global_step % save_every_steps == 0:
                    _save_checkpoint("last_checkpoint.pth", epoch - 1)

            num_steps += 1
            with torch.no_grad():
                detached_total = total_loss.detach()
                running_loss_tensors["total_loss"] = (
                    running_loss_tensors["total_loss"] + detached_total
                    if "total_loss" in running_loss_tensors
                    else detached_total
                )
                for k, v in loss_dict.items():
                    dv = v.detach()
                    running_loss_tensors[k] = (
                        running_loss_tensors[k] + dv if k in running_loss_tensors else dv
                    )

            if is_main and (
                (step_idx + 1) % log_every_steps == 0 or (step_idx + 1) == len(train_loader)
            ):
                avg_loss = float(running_loss_tensors["total_loss"].item()) / float(num_steps)
                pbar.set_postfix(
                    loss=f"{avg_loss:.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

        if epoch == 1 and global_step < warmup_iters:
            for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = base_lr
        scheduler.step()
        base_lrs = [pg["lr"] for pg in optimizer.param_groups]

        if is_main:
            epoch_stats: dict[str, Any] = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                **{
                    f"train_{k}": round(float(v.item()) / max(1, num_steps), 5)
                    for k, v in running_loss_tensors.items()
                },
            }

            if val_loader is not None and (epoch % eval_every == 0 or epoch == epochs):
                val_metrics = evaluate_detector(
                    raw_model,
                    val_loader,
                    device=device,
                    max_batches=eval_max_batches,
                    use_amp=use_amp,
                )
                epoch_stats.update({f"val_{k}": v for k, v in val_metrics.items()})
                score = float(val_metrics.get("mAP@0.5", 0.0))
                if score > best_map:
                    best_map = score
                    best_ckpt_path = _save_checkpoint("best_model.pth", epoch, epoch_stats)

            history.append(epoch_stats)
            print(epoch_stats)
            _save_checkpoint("last_checkpoint.pth", epoch, epoch_stats)
            save_json(history, out_path / "history.json")

        if distributed and dist.is_initialized():
            dist.barrier()

    if is_main and not best_ckpt_path.exists():
        _save_checkpoint("best_model.pth", epochs, history[-1] if history else {})
    return best_ckpt_path
