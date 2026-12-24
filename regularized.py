"""One-pass training with a spatial validation split of Houston TRLabel."""
import csv
import json
import random
from copy import copy
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from cropr import HoustonCropr
from train import epoch, metrics, save_outputs


class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.best = None

    def update(self, step, loss, oa):
        key = (loss, -oa, step)
        improved = self.best is None or key < self.best
        if improved:
            self.best = key
        return improved, step - self.best[2] >= self.patience


def fit_regularized(cfg, train, val, test, out):
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(vars(cfg), indent=2), encoding="utf8")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    options = dict(batch_size=cfg.batch_size, num_workers=cfg.workers,
                   pin_memory=device.type == "cuda")
    clean = copy(train)
    clean.augment = False
    train_loader = DataLoader(train, shuffle=True, **options)
    clean_loader, val_loader, test_loader = [DataLoader(data, **options) for data in (clean, val, test)]
    model = HoustonCropr(keeps=cfg.keeps, dropout=cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs, eta_min=cfg.lr*0.02)
    stop = EarlyStopping(cfg.patience)
    with (out / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_ce", "train_OA", "val_loss", "val_OA",
                         "test_loss", "OA", "AA", "kappa", "lr", "seconds", "is_best_so_far"])
        for i in range(1, cfg.epochs+1):
            start = perf_counter()
            objective, _ = epoch(model, train_loader, device, optimizer, smoothing=cfg.smoothing)
            train_ce, train_cm = epoch(model, clean_loader, device)
            train_oa = metrics(train_cm)[0]
            val_loss, val_cm = epoch(model, val_loader, device)
            val_oa = metrics(val_cm)[0]
            improved, done = stop.update(i, val_loss, val_oa)
            state = dict(epoch=i, model=model.state_dict(), config=vars(cfg),
                         val_loss=val_loss, val_OA=val_oa, train_loss=objective)
            for name in (["last", "best"] if improved else ["last"]):
                tmp = out / (name + ".tmp")
                torch.save(state, tmp)
                tmp.replace(out / (name + ".pt"))
            # Test metrics are logged only after the validation decision.
            test_loss, cm = epoch(model, test_loader, device)
            oa, aa, kappa = metrics(cm)
            writer.writerow([i, objective, train_ce, train_oa, val_loss, val_oa, test_loss,
                             oa, aa, kappa, optimizer.param_groups[0]["lr"],
                             round(perf_counter()-start, 3), int(improved)])
            f.flush()
            print(f"[{i:03d}/{cfg.epochs:03d}] Train Loss: {objective:.5f} | "
                  f"Train CE: {train_ce:.5f} OA: {train_oa:.2f}% | "
                  f"Val Loss: {val_loss:.5f} OA: {val_oa:.2f}% | "
                  f"Test Loss: {test_loss:.5f} OA: {oa:.2f}% AA: {aa:.2f}% "
                  f"Kappa: {kappa:.5f} | Best: {stop.best[2]}", flush=True)
            schedule.step()
            if done:
                print(f"Early stopping at epoch {i}", flush=True)
                break

    optimizer.zero_grad(set_to_none=True)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    pred = []
    loss, cm = epoch(model, test_loader, device, predictions=pred)
    oa, aa, kappa = metrics(cm)
    save_outputs(model, test, device, out, cm, pred)
    selection = dict(best_epoch=best["epoch"], val_OA=best["val_OA"], val_loss=best["val_loss"],
                     epochs_run=i, early_stopped=done and i < cfg.epochs)
    scores = dict(train_loss=best["train_loss"], test_loss=loss, OA=oa, AA=aa, kappa=kappa)
    from plot_results import plot_history
    plot_history(out, selection)
    print(f"{cfg.experiment}: restored epoch {best['epoch']} of {i}, test OA {oa:.2f}%")
    return model, pred, scores, selection
