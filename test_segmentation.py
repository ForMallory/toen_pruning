import unittest
import numpy as np
import torch

from segmentation.data import Tiles
from segmentation.model import HoustonSegmenter, restore
from train_segmentation import masked_ce, evaluate_counts


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_reactivation_and_gradients(self):
        x = torch.randn(2, 6, 8, requires_grad=True)
        ids = torch.tensor([[4, 0, 1, 2, 5, 3], [3, 1, 5, 4, 2, 0]])
        parts = [(i, x.gather(1, i[..., None].expand(-1,-1,8))) for i in ids.split(2, 1)]
        restored = restore(parts)
        torch.testing.assert_close(restored, x)
        restored.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_llf_and_multiquery(self):
        model = HoustonSegmenter(tile=8, dim=16)
        x, l = torch.randn(2,144,8,8), torch.randn(2,1,8,8)
        lengths = []
        for block in model.blocks:
            block.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
        logits, aux, groups = model(x,l,12,trace=True)
        self.assertEqual(lengths, [64,52,40,28,16,64])
        self.assertEqual(logits.shape, (2,15,8,8))
        self.assertEqual(len(aux), 4)
        self.assertTrue(all(z.shape == logits.shape for z in aux))
        self.assertEqual([g.size(1) for g in groups], [12]*4+[16])
        torch.testing.assert_close(torch.cat(groups,1).sort(1).values, torch.arange(64).expand(2,-1))
        sum(z.square().mean() for z in aux).backward()
        self.assertTrue(all(r.query.grad.abs().sum() > 0 for r in model.routers))
        self.assertIsNone(model.hsi[0].weight.grad)
        logits.square().mean().backward()
        self.assertGreater(model.lidar[0].weight.grad.abs().sum(), 0)
        with torch.no_grad():
            _, aux, fast = model.eval()(x,l,12,trace=True)
            self.assertEqual(aux, [])
            torch.testing.assert_close(torch.cat(fast,1).sort(1).values, torch.arange(64).expand(2,-1))
            _, _, full = model(x,l,0,trace=True)
            self.assertEqual(len(full),1)
            self.assertEqual(full[0].size(1),64)

    def test_query_sum_same_input(self):
        # Isolate a router: backbone dropout and BN change the inputs in train mode.
        from segmentation.model import DenseCropr
        router = DenseCropr(64,16,15)
        features = torch.randn(2,28,16)
        ids = torch.arange(28).expand(2,-1)
        _, a, _, _ = router.train()(features,ids,12)
        _, b, _, aux = router.eval()(features,ids,12)
        self.assertIsNone(aux)
        torch.testing.assert_close(a.sort(1).values,b.sort(1).values)

    def test_sparse_mask_and_padding(self):
        labels = np.zeros((7,9), dtype=np.uint8)
        labels[0,0], labels[6,8] = 1,15
        data = Tiles(torch.zeros(145,8,12),labels,4)
        self.assertEqual(len(data),2)
        y = torch.stack([s[1] for s in data])
        self.assertEqual((y>=0).sum(),2)
        z = torch.randn(2,15,4,4,requires_grad=True)
        masked_ce(z,y).backward()
        self.assertEqual(z.grad.permute(0,2,3,1)[y<0].abs().sum(),0)
        self.assertEqual(len(Tiles(data.image,labels,4,full=True)),6)

    def test_iou(self):
        (_, _, _, miou), iou = evaluate_counts(torch.tensor([[6,0],[2,2]]))
        self.assertAlmostEqual(miou,62.5)
        self.assertEqual(iou.tolist(),[75.,50.])


if __name__ == "__main__":
    unittest.main()
