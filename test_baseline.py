import unittest
import torch
from cropr import Cropr, HoustonCropr
from train import metrics


class BaselineTests(unittest.TestCase):
    def test_early_stopping(self):
        from regularized import EarlyStopping
        state = EarlyStopping(2)
        self.assertEqual(state.update(1, .4, 85), (True, False))
        self.assertEqual(state.update(2, .4, 86), (True, False))
        self.assertEqual(state.update(3, .41, 99), (False, False))
        self.assertEqual(state.update(4, .42, 100), (False, True))
        self.assertEqual(state.best[2], 2)

    def test_spatial_buffer(self):
        import numpy as np
        from houston import spatial_holdout
        labels = np.zeros((60, 60), dtype=int)
        for c in (1, 2):
            for r in (1, 25):
                labels[r:r+6, 25*c:25*c+6] = c
        train, val, gap = spatial_holdout(labels, 42)
        np.testing.assert_array_equal(train+val+gap, labels)
        self.assertEqual(np.count_nonzero(val), round(.15*144))
        self.assertGreater(np.count_nonzero(gap), 0)
        for r, c in np.argwhere(val):
            self.assertFalse(train[max(0,r-10):r+11, max(0,c-10):c+11].any())
        for data in (train, val):
            self.assertEqual(set(np.unique(data)), {0, 1, 2})
        np.testing.assert_array_equal(spatial_holdout(labels, 42)[1], val)

    def test_stratified_split(self):
        import numpy as np
        from houston import stratified_holdout
        y = np.repeat(np.arange(16), np.arange(100, 116))
        a, b = stratified_holdout(y, 0.2, np.random.default_rng(42))
        self.assertEqual(np.count_nonzero(b), round(0.2*np.count_nonzero(y)))
        self.assertFalse(np.any((a > 0) & (b > 0)))
        np.testing.assert_array_equal(a+b, y)
        np.testing.assert_array_equal(np.unique(b), np.arange(16))
        np.testing.assert_array_equal(b, stratified_holdout(y, 0.2, np.random.default_rng(42))[1])

    def test_selected_epoch_is_restored(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from train import make_parser, fit
        from torch.utils.data import TensorDataset
        args = make_parser().parse_args(["--epochs", "3", "--device", "cpu"])
        data = TensorDataset(torch.randn(15, 145, 11, 11), torch.arange(15))
        good = torch.eye(15, dtype=torch.long)
        bad = good.roll(1, dims=1)
        def fake_epoch(model, loader, device, optimizer=None, **kwargs):
            if optimizer is not None:
                optimizer.step()
                with torch.no_grad():
                    model.pos.add_(1)
                return 0., None
            return next(values)
        with TemporaryDirectory() as folder, patch("train.epoch", fake_epoch), patch("visualize.save_comparisons"):
            root = Path(folder)
            values = iter([(0.5, good), (0.4, good), (0.3, bad)])
            _, _, selected = fit(args, data, data, root / "selection", selection=True)
            self.assertEqual(selected["best_epoch"], 2)
            values = iter([(0.5, good), (0.6, bad), (0.3, good)])
            model, _, scores = fit(args, data, data, root, selected_epoch=selected["best_epoch"])
            self.assertEqual(scores["OA"], 0.)
            best = torch.load(root / "best.pt", weights_only=True)
            last = torch.load(root / "last.pt", weights_only=True)
            self.assertEqual((best["epoch"], last["epoch"]), (2, 3))
            torch.testing.assert_close(model.pos, best["model"]["pos"])
            torch.testing.assert_close(model.pos + 1, last["model"]["pos"])

    def test_ablation_presets(self):
        from ablation import EXPERIMENTS
        from benchmark import estimate_flops
        self.assertEqual(EXPERIMENTS["A3"], (81, 41))
        self.assertEqual(len(EXPERIMENTS), 6)
        h, l = torch.randn(2, 144, 11, 11), torch.randn(2, 1, 11, 11)
        previous = float("inf")
        torch.manual_seed(42)
        original = HoustonCropr().state_dict()
        for name, keeps in EXPERIMENTS.items():
            with self.subTest(name=name):
                torch.manual_seed(42)
                model = HoustonCropr(keeps=keeps)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, original[key])
                self.assertEqual(len(model.routers), 0 if name == "A0" else 2)
                logits, aux, pos = model(h, l, return_positions=True)
                self.assertEqual(len(aux), len(model.routers))
                self.assertEqual([p.size(1) for p in pos], [121, *keeps])
                self.assertTrue(all((p[:, 0] == 60).all() for p in pos))
                if name == "A0":
                    torch.testing.assert_close(pos[0], pos[-1])
                logits.sum().backward()
                self.assertIsNotNone(model.hsi[0].weight.grad)
                self.assertLess(estimate_flops(model), previous)
                previous = estimate_flops(model)

    def test_metrics(self):
        # 8/10 correct, recalls 1 and 1/2, chance = .56
        oa, aa, k = metrics(torch.tensor([[6, 0], [2, 2]]))
        self.assertAlmostEqual(oa, 80)
        self.assertAlmostEqual(aa, 75)
        self.assertAlmostEqual(k, 0.24 / 0.44)

    def test_selection_and_stop_gradient(self):
        router = Cropr(4, 3, 15)
        with torch.no_grad():
            router.query.fill_(1)
        x = torch.arange(20.).reshape(1, 5, 4).requires_grad_()
        kept, aux = router(x)
        torch.testing.assert_close(kept, x[:, [0, 4, 3]])
        aux.sum().backward()
        self.assertIsNone(x.grad)
        self.assertIsNotNone(router.query.grad)
        kept.sum().backward()
        self.assertEqual(x.grad.sum(), 12)

    def test_branches_and_eval(self):
        model = HoustonCropr()
        h, l = torch.randn(2, 144, 11, 11), torch.randn(2, 1, 11, 11)
        y, aux = model(h, l)
        self.assertEqual(len(aux), 2)
        y.sum().backward()
        for branch in (model.hsi, model.lidar):
            self.assertGreater(branch[0].weight.grad.abs().sum(), 0)
        with torch.no_grad():
            logits, aux = model.eval()(h, l)
        self.assertEqual(tuple(logits.shape), (2, 15))
        self.assertEqual(aux, [])

    def test_original_positions(self):
        model = HoustonCropr(keeps=(65, 17)).eval()
        h, l = torch.randn(2, 144, 11, 11), torch.randn(2, 1, 11, 11)
        with torch.no_grad():
            reference, _ = model(h, l)
            actual, _, pos = model(h, l, return_positions=True)
        torch.testing.assert_close(reference, actual)
        self.assertEqual([p.size(1) for p in pos], [121, 65, 17])
        for batch in range(2):
            previous = set(range(121))
            for p in pos:
                ids = p[batch].tolist()
                self.assertEqual(ids[0], 60)
                self.assertEqual(len(set(ids)), len(ids))
                self.assertTrue(set(ids) <= previous)
                previous = set(ids)


if __name__ == "__main__":
    unittest.main()
