"""Run Houston2013 token pruning experiments in isolation or as one suite."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmark import benchmark
from houston import ablation_data, regularized_data
from train import fit, make_parser, parse_args


EXPERIMENTS = {"A0": (121, 121), "A1": (101, 81), "A2": (91, 61),
               "A3": (81, 41), "A4": (71, 21), "A5": (61, 11)}


def compare(test, reference, current, out):
    truth = test.targets + 1
    a, b = np.asarray(reference), np.asarray(current)
    # Each code encodes two correctness bits: A0 first, current second.
    codes = 2 * (a == truth).astype(int) + (b == truth)
    names = ["both_wrong", "only_pruned_correct", "only_A0_correct", "both_correct"]
    with (out / "vs_A0.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "true", "A0_pred", "pred", "outcome"])
        for (r, c), y, p, q, k in zip(test.coords, truth, a, b, codes):
            writer.writerow([r, c, y, p, q, names[k]])
    return {name: int((codes == k).sum()) for k, name in enumerate(names)}


def main():
    parser = make_parser(custom_keeps=False)
    parser.description = __doc__
    parser.set_defaults(output=str(Path(parser.get_default("output")).parent / "ablations"))
    parser.add_argument("--experiment", choices=["all", *EXPERIMENTS], default="all")
    parser.add_argument("--mode", choices=["random80", "regularized"], default="random80")
    parser.add_argument("--patience", type=int, default=15, help="Regularized mode only")
    args = parse_args(parser)
    root = Path(args.output) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    regular = args.mode == "regularized"
    if regular:
        if args.patience < 1:
            parser.error("patience must be positive")
        from regularized import fit_regularized
        args.dropout, args.smoothing, args.weight_decay = 0.2, 0.1, 0.05
        train, val, test, gap = regularized_data(args.data, args.seed)
        splits = [(train, "train", "train"), (val, "validation", "validation"),
                  (gap, "buffer", ""), (test, "test", "")]
        print(f"Shared split: train={len(train)}, val={len(val)}, buffer={len(gap)}, test={len(test)}")
    else:
        (inner, val), (train, test) = ablation_data(args.data, args.seed)
        splits = [(inner, "train", "train"), (val, "train", "validation"), (test, "test", "")]
        print(f"Shared split: train={len(train)}, test={len(test)}, inner={len(inner)}, val={len(val)}")
    root.mkdir(parents=True)
    with (root / "split.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "label", "split", "inner_split"])
        for data, outer, phase in splits:
            writer.writerows((r, c, label+1, outer, phase)
                             for (r, c), label in zip(data.coords, data.targets))
    results = []
    reference = None
    for name, keeps in EXPERIMENTS.items():
        if args.experiment not in ("all", name):
            continue
        cfg = argparse.Namespace(**vars(args))
        cfg.keeps, cfg.experiment = keeps, name
        out = root / name
        print(f"\n=== {name} ===", flush=True)
        if regular:
            cfg.split = "official_spatial_validation"
            model, pred, scores, selection = fit_regularized(cfg, train, val, test, out)
            selection.update(val_n=len(val), buffer_n=len(gap))
        else:
            cfg.split = "stratified_80_20"
            _, _, selection = fit(cfg, inner, val, out / "selection", selection=True)
            cfg.best_epoch = selection["best_epoch"]
            print(f"{name} | Best validation epoch: {cfg.best_epoch}, OA: {selection['val_OA']:.2f}%")
            model, pred, scores = fit(cfg, train, test, out, record_predictions=True,
                                      selected_epoch=cfg.best_epoch)
        stats = benchmark(model, test, args.batch_size)
        del model
        if name == "A0":
            reference = pred
        outcomes = dict.fromkeys(["both_wrong", "only_pruned_correct", "only_A0_correct", "both_correct"])
        if name != "A0" and reference is not None:
            outcomes = compare(test, reference, pred, out)
        row = dict(experiment=name, mode=args.mode, keep1=keeps[0], keep2=keeps[1],
                   pruning_pct=100*(121-keeps[1])/121, epochs=args.epochs, seed=args.seed,
                   train_n=len(train), test_n=len(test), **selection, **scores, **stats, **outcomes)
        results.append(row)
        path = root / "summary.csv"
        first = not path.exists()
        with path.open("a", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if first:
                writer.writeheader()
            writer.writerow(row)
        print(f"{name}: {stats['MFLOPs']:.2f} MFLOPs, {stats['samples_per_s']:.1f} samples/s",
              flush=True)
    print("\nGroup  Best_epoch  Val_OA   Test_OA  Test_AA  Kappa    Test_loss")
    for r in results:
        print(f"{r['experiment']:5} {r['best_epoch']:10}  {r['val_OA']:6.2f}%  {r['OA']:6.2f}%  "
              f"{r['AA']:6.2f}%  {r['kappa']:.5f}  {r['test_loss']:.5f}")
    from plot_results import plot
    plot(root / "summary.csv")
    print(f"Summary: {root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
