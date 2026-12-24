"""Weighted context statistics and lesion-protected reconstruction."""
import torch
import torch.nn.functional as F
import math

def valid_at(valid,h,w):
    occ=F.adaptive_avg_pool2d(valid.float(),(h,w))
    mask=(occ>=.5).float()
    # Very narrow aspect ratios can leave no majority-valid cell at coarse scales.
    fallback=(occ>0).float()
    mask=torch.where(mask.sum((2,3),keepdim=True)>0,mask,fallback)
    return mask

def box_masks(boxes,h,w,device):
    masks=[]
    for b in boxes:
        m=torch.zeros((h,w),dtype=torch.bool,device=device)
        x1=max(0,min(w-1,math.floor(float(b[0])*w)));x2=max(x1+1,min(w,math.ceil(float(b[2])*w)))
        y1=max(0,min(h-1,math.floor(float(b[1])*h)));y2=max(y1+1,min(h,math.ceil(float(b[3])*h)))
        m[y1:y2,x1:x2]=True;masks.append(m)
    return masks

def protect_maps(boxes,valid,attention,margin=1,soft=False):
    b,_,h,w=valid.shape; protect=torch.zeros_like(valid)
    for i,bb in enumerate(boxes):
        masks=box_masks(bb,h,w,valid.device)
        if masks:protect[i,0]=torch.stack(masks).any(0).float()
    if margin:
        protect=F.max_pool2d(protect,2*margin+1,stride=1,padding=margin)
    if soft:protect=torch.maximum(protect,attention.detach().float())
    return (protect*valid).detach()

def stats(z,weight,eps=1e-5):
    zf=z.float();q=weight.float()
    count=q.sum((2,3),keepdim=True).clamp_min(eps)
    mean=(zf*q).sum((2,3),keepdim=True)/count
    std=(((zf-mean).square()*q).sum((2,3),keepdim=True)/count+eps).sqrt()
    return mean,std

def random_protect(protect,valid):
    out=torch.zeros_like(protect)
    for i in range(len(out)):
        indexes=torch.nonzero(valid[i,0].flatten()>0,as_tuple=False).flatten()
        n=min(len(indexes),int((protect[i,0]>0.5).sum().item()))
        if n:
            chosen=indexes[torch.randperm(len(indexes),device=out.device)[:n]]
            out[i,0].view(-1)[chosen]=1
    return out

def stylize(z,valid,protect,donor,lam,active,mode):
    # Controlled modes: full LPFS, context-statistics-only, protection-only,
    # and globally mixed feature statistics (same eligible recipients).
    q=valid*(1-protect)
    weights=q if mode in {"lpfs","stats","random"} else valid
    gate=q if mode in {"lpfs","protect","random"} else valid
    mu,sd=stats(z,weights); mu=mu.detach(); sd=sd.detach()
    l=lam.view(-1,1,1,1).float()
    new_mu=l*mu+(1-l)*mu[donor]
    new_sd=l*sd+(1-l)*sd[donor]
    transformed=(z.float()-mu)/sd*new_sd+new_mu
    gate=gate*active.view(-1,1,1,1).float()
    result=z.float()+gate*(transformed-z.float())
    # Gate is zero at protected cells, invalid padding and inactive samples.
    return result.to(z.dtype)
