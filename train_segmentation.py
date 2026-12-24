"""Independent dense Houston2013 baseline. Run from the repository root."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from segmentation.data import scene, Tiles
from segmentation.model import HoustonSegmenter
from train import metrics


def masked_ce(logits, target):
    # 0 in the MAT files becomes -1. Never include it as a sixteenth class.
    return F.cross_entropy(logits, target, ignore_index=-1)


def evaluate_counts(cm):
    oa, aa, kappa = metrics(cm)
    cm = cm.double()
    union = cm.sum(0) + cm.sum(1) - cm.diag()
    iou = 100 * cm.diag() / union
    return (oa, aa, kappa, iou.mean().item()), iou


def run_epoch(model, loader, device, remove, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros((), device=device)
    count = 0
    cm = torch.zeros(15, 15, dtype=torch.long)
    with torch.set_grad_enabled(training):
        for x, y, _, _ in loader:
            n = int((y >= 0).sum())
            if not n:
                continue
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, aux = model(x[:, :144], x[:, 144:], remove)
            loss = masked_ce(logits, y)
            if training:
                if aux:
                    loss = loss + torch.stack([masked_ce(a, y) for a in aux]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            else:
                valid = y >= 0
                ids = (15 * y[valid] + logits.argmax(1)[valid]).cpu()
                cm += torch.bincount(ids, minlength=225).reshape(15, 15)
            total += loss.detach() * n
            count += n
    if count == 0 or not torch.isfinite(total):
        raise ValueError("Empty supervision or non-finite loss")
    return total.item()/count, cm


@torch.inference_mode()
def export_scene(model, image, labels, device, remove, batch_size, out):
    model.eval()
    t = model.tile
    pred = np.zeros(image.shape[-2:], dtype=np.uint8)
    stages = np.zeros_like(pred)
    tiles = Tiles(image, labels, t, full=True)
    for x, _, rows, cols in DataLoader(tiles, batch_size=batch_size):
        x = x.to(device)
        logits, _, groups = model(x[:, :144], x[:, 144:], remove, trace=True)
        codes = torch.zeros(len(x), t*t, dtype=torch.long, device=device)
        for stage, indices in enumerate(groups[:-1], 1):
            codes.scatter_(1, indices, stage)
        for r, c, y, s in zip(rows.tolist(), cols.tolist(), logits.argmax(1).cpu().numpy(),
                              codes.reshape(-1,t,t).cpu().numpy()):
            pred[r:r+t,c:c+t] = y+1
            stages[r:r+t,c:c+t] = s
    h, w = labels.shape
    pred, stages = pred[:h,:w], stages[:h,:w]
    if not pred.all():
        raise RuntimeError("Missing pixels in reconstructed grid")
    palette = np.array([[15,24,38],[80,176,69],[167,211,79],[56,128,87],[15,98,57],
                        [181,125,76],[54,151,228],[238,186,108],[218,76,79],[142,147,162],
                        [245,208,58],[104,79,145],[110,181,189],[192,122,190],[255,133,50],
                        [60,82,185]], dtype=np.uint8)
    colors = np.array([[27,135,102],[241,189,98],[222,129,75],[171,81,97],[102,70,136]], dtype=np.uint8)
    np.save(out / "prediction.npy", pred)
    np.save(out / "pruning_stage.npy", stages)
    Image.fromarray(colors[stages]).save(out / "pruning_stage.png")
    for name, data in [("prediction", pred), ("test_labels", labels),
                       ("prediction_test_only", np.where(labels > 0, pred, 0))]:
        Image.fromarray(palette[data.astype(int)]).save(out / (name + ".png"))
    np.savetxt(out / "palette.csv", np.column_stack((np.arange(16), palette)), fmt="%d",
               delimiter=",", header="class_id,red,green,blue", comments="")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="/kaggle/input")
    p.add_argument("--output", default="/kaggle/working/segmentation" if Path("/kaggle/working").is_dir()
                   else "runs/segmentation")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tile", type=int, default=32)
    p.add_argument("--remove", type=int, help="Tokens pruned per stage (default: 3/16 of grid)")
    p.add_argument("--warmup", type=int, help="Epochs to ramp pruning from 1 to target")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    n = args.tile**2
    if args.remove is None:
        args.remove = 3*n//16
    if args.warmup is None:
        args.warmup = min(32, max(1, args.epochs//2))
    if (args.tile < 4 or min(args.epochs,args.lr,args.batch_size) <= 0 or
            not 0 <= args.remove*4 < n or not 1 <= args.warmup <= args.epochs):
        p.error("Require tile >= 4, positive batch/epochs/lr, 0 <= 4*remove < tile^2 and 1 <= warmup <= epochs")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    image, tr, ts = scene(args.data, args.tile)
    train = DataLoader(Tiles(image, tr, args.tile, augment=True), batch_size=args.batch_size, shuffle=True)
    test = DataLoader(Tiles(image, ts, args.tile), batch_size=args.batch_size)
    model = HoustonSegmenter(tile=args.tile).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr*.02)
    out = Path(args.output) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out/"config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf8")
    print(f"{device} | train/test pixels: {np.count_nonzero(tr)}/{np.count_nonzero(ts)} | "
          f"tiles: {len(train.dataset)}/{len(test.dataset)} | output: {out.resolve()}", flush=True)
    with (out/"metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","remove_per_stage","pre_llf_tokens","train_loss","test_loss",
                         "OA","AA","kappa","mIoU","lr","seconds"])
        for i in range(1,args.epochs+1):
            start = time.perf_counter()
            remove = args.remove
            if i < args.warmup and remove:
                remove = 1 + round((remove-1)*(i-1)/(args.warmup-1))
            train_loss, _ = run_epoch(model, train, device, remove, optimizer)
            test_loss, cm = run_epoch(model, test, device, remove)
            if cm.sum().item() != np.count_nonzero(ts):
                raise RuntimeError("Test label coverage mismatch")
            (oa, aa, kappa, miou), ious = evaluate_counts(cm)
            writer.writerow([i,remove,n-4*remove,train_loss,test_loss,oa,aa,kappa,miou,
                             optimizer.param_groups[0]["lr"],round(time.perf_counter()-start,3)])
            f.flush()
            print(f"Epoch {i}/{args.epochs} | tokens {n} -> {n-4*remove} -> LLF {n} | "
                  f"Train Loss {train_loss:.5f} | Test Loss {test_loss:.5f} | OA {oa:.2f}% | "
                  f"AA {aa:.2f}% | Kappa {kappa:.5f} | mIoU {miou:.2f}%", flush=True)
            scheduler.step()
            torch.save(dict(epoch=i, model=model.state_dict(), config=vars(args), remove=remove), out/"last.tmp")
            (out/"last.tmp").replace(out/"last.pt")
    np.savetxt(out/"confusion_matrix.csv", cm.numpy(), delimiter=",", fmt="%d")
    np.savetxt(out/"class_iou.csv", np.column_stack((np.arange(1,16),ious.numpy())),
               delimiter=",", fmt=["%d","%.6f"], header="class_id,IoU_pct", comments="")
    export_scene(model, image, ts, device, args.remove, args.batch_size, out)
    print(f"Saved full scene and masked predictions to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
