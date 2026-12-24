import torch
from torch import nn
import torch.nn.functional as F
from .lpfs import valid_at, protect_maps, random_protect, stylize

VARIANTS={"mlr":None,"mixstyle":"global","mixstyle_cons":"global","lpfs_nocons":"lpfs",
          "ladg":"lpfs","stats_only":"stats","protect_only":"protect","random_protection":"random",
          "mixstyle_all":"global"}
CONSISTENCY={"mixstyle_cons","ladg","stats_only","protect_only","random_protection"}

class LADGNet(nn.Module):
    def __init__(self,variant="ladg",pretrained=True,channels=256,prob=.5,eta=.1,margin=1,soft=False,min_context=4):
        super().__init__()
        if variant not in VARIANTS:raise ValueError(variant)
        from torchvision.models import resnet50, ResNet50_Weights
        self.backbone=resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc=nn.Identity()
        self.proj=nn.ModuleList([nn.Conv2d(c,channels,1,bias=False) for c in (512,1024,2048)])
        self.attn=nn.ModuleList([nn.Sequential(nn.Conv2d(channels,channels//4,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(channels//4,1,1)) for _ in range(3)])
        self.score=nn.ModuleList([nn.Linear(2*channels,1) for _ in range(3)])
        self.classifier=nn.Linear(2*channels,2)
        self.variant=variant; self.mode=VARIANTS[variant];self.prob=prob;self.eta=eta;self.margin=margin;self.soft=soft;self.min_context=min_context
    def features(self,x):
        m=self.backbone
        x=m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x=m.layer1(x); f2=m.layer2(x); f3=m.layer3(f2); f4=m.layer4(f3)
        return [p(f) for p,f in zip(self.proj,[f2,f3,f4])]
    def predict(self,zs,valids):
        descriptors=[];maps=[];scores=[]
        for z,valid,head,score in zip(zs,valids,self.attn,self.score):
            a=head(z).sigmoid(); maps.append(a)
            weighted=a.float()*valid
            local=(z.float()*weighted).sum((2,3))/(weighted.sum((2,3)).clamp_min(1e-6))
            glob=(z.float()*valid).sum((2,3))/valid.sum((2,3)).clamp_min(1e-6)
            v=torch.cat([local,glob],1);descriptors.append(v);scores.append(score(v))
        alpha=torch.cat(scores,1).softmax(1)
        z=(torch.stack(descriptors,1)*alpha[:,:,None]).sum(1)
        return self.classifier(z),maps,alpha
    def forward(self,batch,perturb=True):
        zs=self.features(batch["image"]); valids=[valid_at(batch["valid"],*z.shape[-2:]) for z in zs]
        logits,maps,alpha=self.predict(zs,valids)
        b=len(logits);dev=logits.device
        active=torch.zeros(b,dtype=torch.bool,device=dev)
        result=dict(logits=logits,attention=maps,valids=valids,scale_weights=alpha,active=active,perturbed_logits=None)
        if not self.training or not perturb or self.mode is None:return result
        eligible=torch.tensor([st in {"complete","negative"} for st in batch["status"]],device=dev,dtype=torch.bool)
        if self.variant=="mixstyle_all":eligible=torch.ones_like(eligible)
        masks=[protect_maps(batch["boxes"],v,a,self.margin,self.soft) for v,a in zip(valids,maps)]
        # Verified-negative samples have no protected lesion; do not protect spurious predicted attention.
        for m in masks:
            negative_indices=[i for i,s in enumerate(batch["status"]) if s=="negative"]
            if negative_indices:m[negative_indices]=0
        # All matched variants share the same eligibility (including sufficient context).
        for v,m in zip(valids,masks):
            mass=(v if self.variant=="mixstyle_all" else v*(1-m)).sum((1,2,3))
            eligible &= mass>=self.min_context
        if self.mode=="random":masks=[random_protect(m,v) for m,v in zip(masks,valids)]
        donor=torch.arange(b,device=dev)
        for i in range(b):
            if not bool(eligible[i]) or bool(torch.rand((),device=dev)>=self.prob):continue
            options=[j for j in range(b) if j!=i and bool(eligible[j]) and batch["group"][j]!=batch["group"][i]]
            if options:
                donor[i]=options[int(torch.randint(len(options),(1,),device=dev).item())];active[i]=True
        if not bool(active.any()):return result
        concentration=torch.full((b,),self.eta,device=dev)
        lam=torch.distributions.Beta(concentration,concentration).sample()
        transformed=[stylize(z,v,m,donor,lam,active,self.mode) for z,v,m in zip(zs,valids,masks)]
        pt,_,_=self.predict(transformed,valids)
        result.update(active=active,perturbed_logits=pt)
        return result

BASELINES={"resnet50","densenet121","mobilenet_v3_large","efficientnet_b3","convnext_tiny","swin_t"}
class Baseline(nn.Module):
    def __init__(self,name,pretrained=True):
        super().__init__()
        from torchvision import models as m
        constructors={
            "resnet50":(m.resnet50,m.ResNet50_Weights.IMAGENET1K_V2),
            "densenet121":(m.densenet121,m.DenseNet121_Weights.DEFAULT),
            "mobilenet_v3_large":(m.mobilenet_v3_large,m.MobileNet_V3_Large_Weights.DEFAULT),
            "efficientnet_b3":(m.efficientnet_b3,m.EfficientNet_B3_Weights.DEFAULT),
            "convnext_tiny":(m.convnext_tiny,m.ConvNeXt_Tiny_Weights.DEFAULT),
            "swin_t":(m.swin_t,m.Swin_T_Weights.DEFAULT)}
        fn,w=constructors[name];self.net=fn(weights=w if pretrained else None)
        if name=="resnet50":self.net.fc=nn.Linear(self.net.fc.in_features,2)
        elif name=="swin_t":self.net.head=nn.Linear(self.net.head.in_features,2)
        elif name=="densenet121":self.net.classifier=nn.Linear(self.net.classifier.in_features,2)
        else:
            head=self.net.classifier[-1];self.net.classifier[-1]=nn.Linear(head.in_features,2)
    def forward(self,batch,perturb=True):
        return dict(logits=self.net(batch["image"]),attention=[],valids=[],perturbed_logits=None,active=torch.zeros(len(batch["image"]),dtype=torch.bool,device=batch["image"].device))

def build_model(name,pretrained=True,**kwargs):
    return Baseline(name,pretrained) if name in BASELINES else LADGNet(name,pretrained,**kwargs)
