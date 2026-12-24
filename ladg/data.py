import io, random, zipfile
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance

MEAN=np.array([.485,.456,.406],dtype=np.float32)
STD=np.array([.229,.224,.225],dtype=np.float32)

class ArecanutDataset(Dataset):
    def __init__(self,rows,size=384,augment=False):
        self.rows=rows; self.size=size; self.augment=augment; self._zips={}
    def __len__(self):return len(self.rows)
    def __getstate__(self):
        state=self.__dict__.copy();state["_zips"]={};return state
    def image(self,r):
        if r["archive_path"]:
            path=r["archive_path"]
            if path not in self._zips:self._zips[path]=zipfile.ZipFile(path)
            data=self._zips[path].read(r["image_path"])
            with Image.open(io.BytesIO(data)) as im:return im.convert("RGB")
        with Image.open(r["image_path"]) as im:return im.convert("RGB")
    def __getitem__(self,i):
        r=self.rows[i]; im=self.image(r); w,h=im.size
        b=np.array(r["boxes"],dtype=np.float32).reshape(-1,4)
        # Do not EXIF-transpose: existing boxes refer to encoded pixel coordinates.
        if self.augment:
            if random.random()<.5:
                im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if len(b):b[:,[0,2]]=1-b[:,[2,0]]
            if random.random()<.5:
                im=im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                if len(b):b[:,[1,3]]=1-b[:,[3,1]]
            im=ImageEnhance.Brightness(im).enhance(random.uniform(.85,1.15))
            im=ImageEnhance.Contrast(im).enhance(random.uniform(.85,1.15))
            im=ImageEnhance.Color(im).enhance(random.uniform(.90,1.10))
        s=self.size; scale=min(s/w,s/h); nw=max(1,min(s,round(w*scale))); nh=max(1,min(s,round(h*scale)))
        x0=(s-nw)//2;y0=(s-nh)//2
        resized=np.asarray(im.resize((nw,nh),Image.Resampling.BILINEAR),dtype=np.float32)/255.
        canvas=np.broadcast_to(MEAN,(s,s,3)).copy();canvas[y0:y0+nh,x0:x0+nw]=resized
        valid=np.zeros((1,s,s),np.float32);valid[:,y0:y0+nh,x0:x0+nw]=1
        if len(b):
            b[:,[0,2]]=(b[:,[0,2]]*nw+x0)/s
            b[:,[1,3]]=(b[:,[1,3]]*nh+y0)/s
        x=torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1).copy())
        return dict(image=x,valid=torch.from_numpy(valid),label=r["label"],boxes=torch.from_numpy(b),status=r["annotation_status"],group=r["group_id"],id=r["image_id"],dataset=r["dataset"])

def collate(samples):
    return dict(image=torch.stack([s["image"] for s in samples]),valid=torch.stack([s["valid"] for s in samples]),label=torch.tensor([s["label"] for s in samples],dtype=torch.long),
                boxes=[s["boxes"] for s in samples],status=[s["status"] for s in samples],group=[s["group"] for s in samples],id=[s["id"] for s in samples],dataset=[s["dataset"] for s in samples])

def to_device(batch,device):
    return {**batch,"image":batch["image"].to(device),"valid":batch["valid"].to(device),"label":batch["label"].to(device),"boxes":[b.to(device) for b in batch["boxes"]]}
