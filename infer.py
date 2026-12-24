"""Classify a single local image using a trusted trained checkpoint.

No lesion annotations, feature perturbation, or target tuning at inference.
The predicted class is a model output, not a confirmed pathogen diagnosis.
"""
import argparse
import json
from pathlib import Path
import torch
from ladg.data import ArecanutDataset,collate,to_device
from ladg.engine import device_from
from ladg.model import build_model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--device",default="auto")
    a=p.parse_args()
    # Unpickling arbitrary checkpoints is unsafe; load only trusted own runs.
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    meta=ck["meta"]
    device=device_from(a.device)
    model=build_model(meta["model"],False,**meta["model_options"]).to(device)
    model.load_state_dict(ck["state_dict"],strict=True)
    model.eval()
    row=dict(image_path=str(a.image.resolve()),archive_path="",boxes=[],label=0,
             annotation_status="none",group_id="inference",image_id="inference",dataset="local")
    data=ArecanutDataset([row],size=meta["config"]["size"],augment=False)
    batch=to_device(collate([data[0]]),device)
    with torch.inference_mode():
        prob=float(model(batch,perturb=False)["logits"].float().softmax(1)[0,1])
    print(json.dumps({"model":meta["model"],"probability_diseased":prob,"threshold":0.5,
                      "prediction":"diseased" if prob>=0.5 else "healthy"},indent=2))
if __name__=="__main__":
    main()
