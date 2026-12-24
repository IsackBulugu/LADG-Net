"""Run from project root: python -m unittest discover -s tests -v."""
import unittest,importlib.util
HAS_TORCH=importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None

@unittest.skipUnless(HAS_TORCH,"PyTorch and torchvision not installed")
class TorchTest(unittest.TestCase):
    def test_protected_cells_and_padding(self):
        import torch
        from ladg.lpfs import stylize
        torch.manual_seed(42)
        z=torch.randn(2,4,8,8,requires_grad=True)
        valid=torch.ones(2,1,8,8);valid[:,:,:,7]=0
        mask=torch.zeros_like(valid);mask[:,:,2:5,2:5]=1
        t=stylize(z,valid,mask,torch.tensor([1,0]),torch.tensor([.2,.2]),torch.tensor([True,True]),"lpfs")
        protected=((mask==1)|(valid==0)).expand_as(z)
        self.assertTrue(torch.equal(t[protected],z[protected]))
        self.assertFalse(torch.equal(t[~protected],z[~protected]))
        t.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
    def test_model_training_and_inference(self):
        import torch
        from ladg.model import LADGNet
        from ladg.losses import objective
        torch.manual_seed(42);torch.set_num_threads(2)
        b=dict(image=torch.randn(4,3,96,96),valid=torch.ones(4,1,96,96),label=torch.tensor([1,0,1,0]),
               boxes=[torch.tensor([[.35,.35,.55,.55]]),torch.empty(0,4),torch.tensor([[.2,.2,.3,.3]]),torch.empty(0,4)],
               status=["complete","negative","partial","none"],group=["a","b","c","d"])
        model=LADGNet(pretrained=False,channels=16,prob=1.,eta=.5,margin=0,min_context=1)
        model.train();out=model(b)
        self.assertEqual(tuple(out["logits"].shape),(4,2))
        self.assertEqual(out["active"].tolist(),[True,True,False,False])
        loss,_=objective(out,b,margin=0);self.assertTrue(torch.isfinite(loss));loss.backward()
        model.eval()
        with torch.no_grad():
            out=model(b);self.assertIsNone(out["perturbed_logits"])
            self.assertEqual(tuple(out["logits"].shape),(4,2))
        model.train();b["group"]=["a","a","a","a"];self.assertFalse(bool(model(b)["active"].any()))

if __name__=="__main__":unittest.main()
