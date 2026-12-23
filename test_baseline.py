import unittest
import torch
from cropr import Cropr, HoustonCropr
from train import metrics


class BaselineTests(unittest.TestCase):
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
