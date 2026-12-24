import os, random, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import ArecanutDataset,collate,to_device
from .sampling import PairedBatchSampler
from .lpfs import box_masks
from .metrics import measures
import torch.nn.functional as F

def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)

def device_from(name):
    if name=="auto":return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

def loader(rows,size,batch_size,workers,seed,training=False,batching='random'):
    # LADG_PAIRED_BATCHES_V01
    g=torch.Generator().manual_seed(seed)
    if training and batching=='paired':
        return DataLoader(ArecanutDataset(rows,size,training),batch_sampler=PairedBatchSampler(rows,batch_size,seed),num_workers=workers,collate_fn=collate,generator=g,pin_memory=torch.cuda.is_available())
    return DataLoader(ArecanutDataset(rows,size,training),batch_size=batch_size,num_workers=workers,
                      shuffle=training,collate_fn=collate,generator=g,pin_memory=torch.cuda.is_available())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")

@torch.inference_mode()
def predict(model,data,device,attention=False):
    model.eval();rows=[]
    for b in data:
        batch=to_device(b,device);out=model(batch,perturb=False)
        p=out["logits"].float().softmax(1)[:,1].cpu().numpy()
        a=None
        if attention and out["attention"]:
            size=batch["valid"].shape[-2:]
            a=torch.stack([F.interpolate(m.float(),size=size,mode="bilinear",align_corners=False) for m in out["attention"]]).mean(0)
            a=a*batch["valid"]
        for i,prob in enumerate(p):
            r=dict(image_id=b["id"][i],group_id=b["group"][i],dataset=b["dataset"][i],label=int(b["label"][i]),prob_disease=float(prob),prediction=int(prob>=.5),annotation_status=b["status"][i],point_hit=None,laer=None,lac=None)
            if a is not None and len(batch["boxes"][i]):
                h,w=a.shape[-2:];masks=box_masks(batch["boxes"][i],h,w,device)
                valid=batch["valid"][i,0]>0;mask=torch.stack(masks).any(0)&valid
                heat=a[i,0];pos=heat.masked_fill(~valid,-1).flatten().argmax()
                energy=heat[mask].sum()/heat.sum().clamp_min(1e-8)
                area=mask.sum()/valid.sum().clamp_min(1)
                r.update(point_hit=int(mask.flatten()[pos].item()),laer=float(energy),lac=float(energy/area.clamp_min(1e-8)))
            rows.append(r)
    if not rows:raise ValueError("No evaluation rows")
    result=measures([r["label"] for r in rows],[r["prob_disease"] for r in rows],[r["group_id"] for r in rows])
    loc=[r for r in rows if r["point_hit"] is not None]
    if loc:
        result["localization_annotated_n"]=len(loc)
        for key in ("point_hit","laer","lac"):result[key]=float(np.mean([r[key] for r in loc]))
    return result,rows
