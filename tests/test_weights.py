import unittest
import importlib.util
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch not installed")
class WeightTest(unittest.TestCase):
    def test_fixed_weighted_ce(self):
        import torch
        from ladg.losses import weighted_ce
        import torch.nn.functional as F
        logits=torch.tensor([[0.,1.],[1.,0.]])
        labels=torch.tensor([0,1])
        weights=torch.tensor([4.,.5])
        expected=(F.cross_entropy(logits,labels,reduction="none")*weights[labels]).mean()
        self.assertTrue(torch.allclose(weighted_ce(logits,labels,weights),expected))
