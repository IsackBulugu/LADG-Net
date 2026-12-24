"""Train on source train/val only; never evaluate held-out test data here."""
import argparse, csv, math, os, platform, sys, time
from pathlib import Path
import torch
from ladg.manifest import read_manifest
from ladg.model import build_model, VARIANTS, BASELINES, CONSISTENCY
from ladg.engine import seed_all,device_from,loader,digest,write_json,predict
from ladg.data import to_device
from ladg.losses import objective

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True,type=Path);p.add_argument("--model",choices=sorted(set(VARIANTS)|BASELINES),default="ladg")
    p.add_argument("--out",required=True,type=Path);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--size",type=int,default=384);p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--epochs",type=int,default=100);p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--patience",type=int,default=15);p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--weight-decay",type=float,default=1e-4);p.add_argument("--workers",type=int,default=0)
    p.add_argument("--device",default="auto");p.add_argument("--no-pretrained",action="store_true")
    p.add_argument("--amp",action="store_true");p.add_argument("--prob",type=float,default=.5);p.add_argument("--eta",type=float,default=.1)
    p.add_argument("--channels",type=int,default=256);p.add_argument("--margin",type=int,default=1)
    p.add_argument("--soft-protect",action="store_true");p.add_argument("--beta-loc",type=float,default=.5)
    p.add_argument("--beta-cons",type=float,default=1.);p.add_argument("--gamma",type=float,default=1.)
    p.add_argument("--delta",type=float,default=1.);p.add_argument("--min-context",type=int,default=4)
    p.add_argument("--allow-no-complete",action="store_true",help="Diagnostic only; not full lesion-protected validation")
    p.add_argument("--class-weighting",choices=["balanced","none"],default="balanced",help="Training-only inverse-frequency weights applied to all models")
    # LADG_PAIRED_BATCHES_V01
    p.add_argument("--batching",choices=["random","paired"],default="random",help="Pair eligible training images from different groups once per epoch; use the same setting for all models")
    a=p.parse_args()
    if a.size<64 or a.size%32 or a.batch_size<2 or a.epochs<1 or a.patience<1 or a.eta<=0 or not 0<=a.prob<=1 or a.channels<4 or a.margin<0 or a.min_context<=0:raise ValueError("Invalid configuration")
    if a.model=="random_protection" and a.soft_protect:raise ValueError("Area-matched random control requires binary protection; disable --soft-protect.")
    seed_all(a.seed); device=device_from(a.device)
    rows=read_manifest(a.manifest)
    if any(r["split"]=="external" for r in rows):raise ValueError("Do not include external target data in training manifest.")
    tr=[r for r in rows if r["split"]=="train"];va=[r for r in rows if r["split"]=="val"]
    for subset in (tr,va):
        if set(r["label"] for r in subset)!={0,1}:raise ValueError("Both classes required in train and validation")
    # LADG_BALANCED_V01: estimate weights from source TRAIN labels only.
    class_counts=[sum(r["label"]==k for r in tr) for k in (0,1)]
    class_weights=[len(tr)/(2*n) for n in class_counts] if a.class_weighting=="balanced" else [1.,1.]
    class_weights_tensor=torch.tensor(class_weights,dtype=torch.float32,device=device)
    print(f"Training class counts: {class_counts}; loss weights: {class_weights}",flush=True)
    complete=[r for r in tr if r["annotation_status"]=="complete"]
    eligible=[r for r in tr if r["annotation_status"] in {"complete","negative"}]
    if a.model in VARIANTS and VARIANTS[a.model] is not None and a.model!="mixstyle_all":
        if not complete and not a.allow_no_complete:raise ValueError("No verified complete positive training annotations. Review completeness CSV before claiming lesion-protected training; --allow-no-complete is diagnostic only.")
        if len({r["group_id"] for r in eligible})<2:raise ValueError("Need ≥2 eligible independent groups for context donors.")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    options=dict(channels=a.channels,prob=a.prob,eta=a.eta,margin=a.margin,soft=a.soft_protect,min_context=a.min_context)
    model=build_model(a.model,not a.no_pretrained,**options).to(device)
    tr_loader=loader(tr,a.size,a.batch_size,a.workers,a.seed,True,batching=a.batching)
    va_loader=loader(va,a.size,a.batch_size,a.workers,a.seed,False)
    optim=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    def schedule(ep):
        if ep<a.warmup:return (ep+1)/max(1,a.warmup)
        return .01+.99*.5*(1+math.cos(math.pi*(ep-a.warmup)/max(1,a.epochs-a.warmup)))
    sch=torch.optim.lr_scheduler.LambdaLR(optim,schedule)
    amp=a.amp and device.type=="cuda";scaler=torch.amp.GradScaler("cuda",enabled=amp)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    meta=dict(model=a.model,model_options=options,config=cfg,manifest_sha256=digest(a.manifest),torch=torch.__version__,python=sys.version,platform=platform.platform(),device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,n_train=len(tr),n_val=len(va),complete_train=len(complete),eligible_train=len(eligible),parameters=sum(p.numel() for p in model.parameters()),diagnostic_no_complete=not bool(complete) and a.allow_no_complete)
    meta.update(class_counts_train=class_counts,class_weights=class_weights,loss_weighting=a.class_weighting)
    write_json(out/"run_config.json",meta)
    print(f"Training batching: {a.batching}; status-eligible images: {len(eligible)} in {len({r['group_id'] for r in eligible})} groups",flush=True)
    best=-1.;stale=0;total_active=0;history=[]
    for epoch in range(1,a.epochs+1):
        model.train();active=0;loss_sum=0.;n=0;parts={k:0. for k in ("clean","pert","loc","cons")}
        active_complete=active_negative=pairable_status=0
        for b in tr_loader:
            eligible_groups={g for g,s in zip(b["group"],b["status"]) if s in {"complete","negative"}}
            if len(eligible_groups)>1:pairable_status+=sum(s in {"complete","negative"} for s in b["status"])
            b=to_device(b,device);optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                output=model(b)
                loss,detail=objective(output,b,class_weights=class_weights_tensor,beta_loc=a.beta_loc if a.model in VARIANTS else 0.,beta_cons=a.beta_cons if a.model in CONSISTENCY else 0.,gamma=a.gamma,delta=a.delta,margin=a.margin)
            if not torch.isfinite(loss):raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward();scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(optim);scaler.update()
            k=len(b["label"]);n+=k;loss_sum+=float(loss.detach())*k;active+=detail["active"]
            actual=output["active"].detach().cpu().tolist()
            active_complete+=sum(v and s=="complete" for v,s in zip(actual,b["status"]))
            active_negative+=sum(v and s=="negative" for v,s in zip(actual,b["status"]))
            for name in parts:parts[name]+=float(detail[name])*k
        total_active+=active
        metrics,predictions=predict(model,va_loader,device,attention=True)
        score=metrics["macro_f1"]
        entry=dict(epoch=epoch,train_loss=loss_sum/n,lr=optim.param_groups[0]["lr"],n_stylized=active,val_macro_f1=score,val_accuracy=metrics["accuracy"],**{f"train_{k}":v/n for k,v in parts.items()})
        entry.update(n_stylized_complete=active_complete,n_stylized_negative=active_negative,n_pairable_status=pairable_status)
        history.append(entry); print(f"Epoch {epoch:03d} loss={entry['train_loss']:.4f} val macro-F1={score:.4f} stylized={active}/{n} complete={active_complete} negative={active_negative} pairable={pairable_status}",flush=True)
        if score>best+1e-8:
            best=score;stale=0
            torch.save(dict(state_dict=model.state_dict(),meta=meta,best_epoch=epoch,validation=metrics),out/"best.pt")
            write_json(out/"best_val_metrics.json",metrics)
            with (out/"best_val_predictions.csv").open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
        else:stale+=1
        with (out/"history.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        sch.step()
        if stale>=a.patience:break
    trained_perturb=a.model in VARIANTS and VARIANTS[a.model] is not None
    write_json(out/"training_summary.json",dict(best_val_macro_f1=best,total_stylized_examples=total_active,total_stylized_complete=sum(h["n_stylized_complete"] for h in history),total_stylized_negative=sum(h["n_stylized_negative"] for h in history),total_pairable_status=sum(h["n_pairable_status"] for h in history),epochs=len(history),valid_stylization_run=(not trained_perturb or total_active>0)))
    if trained_perturb and not total_active:raise RuntimeError("No stylized samples across training; run is invalid for LPFS/MixStyle claims.")
    print(f"Checkpoint selected on validation only: {out/'best.pt'}")
if __name__=="__main__":main()
