"""Train and evaluate paired Houston 2013 Cropr."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cropr import HoustonCropr
from houston import datasets


def metrics(cm):
    cm = cm.double()
    counts = cm.sum(1)
    if (counts == 0).any():
        raise ValueError("Missing test class")
    oa = cm.trace() / cm.sum()
    aa = (cm.diag() / counts).mean()
    chance = (counts @ cm.sum(0)) / cm.sum().square()
    return float(oa * 100), float(aa * 100), float((oa - chance) / (1 - chance))


def epoch(model, loader, device, optimizer=None, aux_weight=1.0, predictions=None, smoothing=0.0):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros((), device=device)
    cm = torch.zeros(15, 15, dtype=torch.long)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits, aux = model(x[:, :144], x[:, 144:])
            loss = F.cross_entropy(logits, y, label_smoothing=smoothing if training else 0.0)
            if training:
                if aux:
                    loss = loss + aux_weight * torch.stack([
                        F.cross_entropy(a, y, label_smoothing=smoothing) for a in aux]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            else:
                ids = (15 * y + logits.argmax(1)).cpu()
                if predictions is not None:
                    predictions.extend((ids % 15 + 1).tolist())
                cm += torch.bincount(ids, minlength=225).reshape(15, 15)
            total += loss.detach() * y.numel()
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite loss")
    return total.item() / len(loader.dataset), cm


def make_parser(*, custom_keeps=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="/kaggle/input")
    parser.add_argument("--output", default="/kaggle/working/cropr" if Path("/kaggle/working").is_dir() else "runs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0005 if custom_keeps else None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    if custom_keeps:
        parser.add_argument("--keeps", type=int, nargs=2, default=[81, 41])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def parse_args(parser):
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 0.0003 if getattr(args, "mode", None) == "regularized" else 0.0005
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.workers < 0:
        parser.error("Use positive epochs, batch size and learning rate, nonnegative workers")
    return args


def fit(args, train, test, out, record_predictions=False, *, selection=False, selected_epoch=None):
    if selected_epoch is not None and not 1 <= selected_epoch <= args.epochs:
        raise ValueError("Selected epoch outside training schedule")
    split = "validation" if selection else "test"
    chosen = selected_epoch or args.epochs
    best_key = None
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    options = dict(batch_size=args.batch_size, num_workers=args.workers,
                   pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_loader = DataLoader(train, shuffle=True, **options)
    test_loader = DataLoader(test, shuffle=False, **options)
    model = HoustonCropr(keeps=args.keeps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.02)
    out.mkdir(parents=True, exist_ok=selected_epoch is not None)
    print(f"{device} | train={len(train)} {split}={len(test)} | tokens=121 -> {args.keeps[0]} -> {args.keeps[1]}")
    print(f"Results: {out.resolve()}", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf8")
    with (out / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", f"{split}_loss", "OA", "AA", "kappa", "lr", "seconds"])
        for i in range(1, args.epochs + 1):
            start = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, _ = epoch(model, train_loader, device, optimizer)
            predictions = [] if record_predictions and i == chosen else None
            test_loss, cm = epoch(model, test_loader, device, predictions=predictions)
            oa, aa, kappa = metrics(cm)
            elapsed = time.perf_counter() - start
            writer.writerow([i, train_loss, test_loss, oa, aa, kappa, lr, round(elapsed, 3)])
            f.flush()
            print(f"Epoch [{i:03d}/{args.epochs:03d}] Train Loss: {train_loss:.5f} | "
                  f"{split.title()} Loss: {test_loss:.5f} | OA: {oa:.2f}% | AA: {aa:.2f}% | "
                  f"Kappa: {kappa:.5f} | {elapsed:.1f}s", flush=True)
            schedule.step()
            if selection:
                key = (-oa, test_loss, i)
                if best_key is None or key < best_key:
                    best_key = key
                continue
            if i == chosen:
                saved_cm, saved_pred = cm, predictions
                scores = dict(train_loss=train_loss, test_loss=test_loss, OA=oa, AA=aa, kappa=kappa)
                if selected_epoch is not None:
                    torch.save({"epoch": i, "model": model.state_dict(), "config": vars(args)},
                               out / "best.tmp")
                    (out / "best.tmp").replace(out / "best.pt")
            torch.save({"epoch": i, "model": model.state_dict(), "config": vars(args)},
                       out / "last.tmp")
            (out / "last.tmp").replace(out / "last.pt")
    if selection:
        loss_epoch = dict(best_epoch=best_key[2], val_OA=-best_key[0], val_loss=best_key[1])
        return None, None, loss_epoch
    if selected_epoch is not None and chosen != args.epochs:
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model"])
    cm, predictions = saved_cm, saved_pred
    save_outputs(model, test, device, out, cm, predictions)
    optimizer.zero_grad(set_to_none=True)
    return model, predictions, scores


def save_outputs(model, test, device, out, cm, predictions):
    np.savetxt(out / "confusion_matrix.csv", cm.numpy(), fmt="%d", delimiter=",")
    if predictions is not None:
        assert len(predictions) == len(test)
        np.savetxt(out / "predictions.csv",
                   np.column_stack((test.coords, test.targets + 1, predictions)),
                   fmt="%d", delimiter=",", header="row,col,true,pred", comments="")
    from visualize import save_comparisons
    save_comparisons(model, test, device, out)


def main():
    args = parse_args(make_parser())
    out = Path(args.output) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fit(args, *datasets(args.data), out)


if __name__ == "__main__":
    main()
