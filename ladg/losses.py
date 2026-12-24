import torch
import torch.nn.functional as F
from .lpfs import box_masks

def localization(outputs,batch,margin=1,delta=1.):
    """Box MIL positives; negatives only on confirmed exhaustive or healthy images."""
    zero=outputs["logits"].sum()*0
    scale=[]
    for a,valid in zip(outputs["attention"],outputs["valids"]):
        _,_,h,w=a.shape; pos=[];neg=[]
        for i,(boxes,status) in enumerate(zip(batch["boxes"],batch["status"])):
            v=valid[i,0]>0
            masks=box_masks(boxes,h,w,a.device)
            union=torch.zeros((h,w),dtype=torch.bool,device=a.device)
            for m in masks:
                union |= m
                selected=a[i,0][m & v]
                if selected.numel():pos.append(-selected.float().max().clamp_min(1e-6).log())
            if status in {"complete","negative"}:
                if margin:union=F.max_pool2d(union.float()[None,None],2*margin+1,stride=1,padding=margin)[0,0]>0
                selected=a[i,0][v & ~union]
                if selected.numel():neg.append(-torch.log1p(-selected.float().clamp(max=1-1e-6)).mean())
        scale.append((torch.stack(pos).mean() if pos else zero)+delta*(torch.stack(neg).mean() if neg else zero))
    return torch.stack(scale).mean() if scale else zero

# LADG_BALANCED_V01
def weighted_ce(logits,labels,class_weights=None):
    """Fixed training-distribution normalization; no batch-dependent weight denominator."""
    per_sample=F.cross_entropy(logits.float(),labels,reduction="none")
    return (per_sample if class_weights is None else per_sample*class_weights[labels]).mean()

def objective(outputs,batch,*,class_weights=None,beta_loc=.5,beta_cons=1.,gamma=1.,delta=1.,margin=1):
    clean=weighted_ce(outputs["logits"],batch["label"],class_weights)
    zero=clean*0; pert=zero;cons=zero
    active=outputs["active"]
    if outputs["perturbed_logits"] is not None and bool(active.any()):
        student=outputs["perturbed_logits"][active].float()
        teacher=outputs["logits"][active].detach().float().softmax(1)
        pert=weighted_ce(student,batch["label"][active],class_weights)
        cons=F.kl_div(student.log_softmax(1),teacher,reduction="batchmean")
    loc=localization(outputs,batch,margin,delta)
    total=clean+gamma*pert+beta_loc*loc+beta_cons*cons
    return total,dict(clean=clean.detach(),pert=pert.detach(),loc=loc.detach(),cons=cons.detach(),active=int(active.sum().item()))
