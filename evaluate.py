"""Evaluate one frozen checkpoint on one split; no target-side tuning."""
import argparse,csv,time
from pathlib import Path
import torch
from ladg.manifest import read_manifest
from ladg.model import build_model
from ladg.engine import device_from,loader,digest,write_json,predict
from ladg.data import to_device

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True,type=Path);p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--split",choices=["test","external","val"],default="test");p.add_argument("--out",required=True,type=Path)
    p.add_argument("--device",default="auto");p.add_argument("--batch-size",type=int,default=16);p.add_argument("--workers",type=int,default=0)
    p.add_argument("--latency",action="store_true");p.add_argument("--source-manifest",type=Path);a=p.parse_args()
    # Only load checkpoints produced by this project or a trusted source.
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); meta=ck["meta"]
    if a.split!="external" and meta["manifest_sha256"]!=digest(a.manifest):raise ValueError("Internal manifest differs from checkpoint training manifest.")
    summary_path=a.checkpoint.parent/"training_summary.json"
    if summary_path.exists():
        import json
        if not json.loads(summary_path.read_text())["valid_stylization_run"]:raise ValueError("Training run never stylized any images.")
    rs=read_manifest(a.manifest);selected=[r for r in rs if r["split"]==a.split]
    if not selected:raise ValueError(f"No rows with split {a.split}")
    if a.split=="external":
        import json
        if a.source_manifest is None or digest(a.source_manifest)!=meta["manifest_sha256"]:raise ValueError("External evaluation needs --source-manifest matching the training checkpoint.")
        audit=a.manifest.with_suffix(".audit.json")
        if not audit.exists():raise ValueError("Run prepare_external.py and retain its audit JSON.")
        info=json.loads(audit.read_text())
        if info["source_manifest_sha256"]!=meta["manifest_sha256"]:raise ValueError("External audit used a different source manifest.")
        source_sha={r["sha256"] for r in read_manifest(a.source_manifest)}
        if any(r["sha256"] in source_sha for r in selected):raise ValueError("Exact source/external overlap.")
    if {r["label"] for r in selected}!={0,1}:raise ValueError("Both classes needed for planned binary metrics.")
    device=device_from(a.device);model=build_model(meta["model"],False,**meta["model_options"]).to(device)
    model.load_state_dict(ck["state_dict"]);size=meta["config"]["size"]
    dl=loader(selected,size,a.batch_size,a.workers,meta["config"]["seed"],False)
    metrics,pred=predict(model,dl,device,attention=True)
    metrics.update(model=meta["model"],seed=meta["config"]["seed"],split=a.split,n_parameters=sum(x.numel() for x in model.parameters()),best_epoch=ck["best_epoch"],evaluation_manifest_sha256=digest(a.manifest),training_manifest_sha256=meta["manifest_sha256"],checkpoint=str(a.checkpoint.resolve()))
    if a.latency:
        b=to_device(next(iter(loader(selected,size,1,0,0,False))),device)
        def sync():
            if device.type=="cuda":torch.cuda.synchronize(device)
        with torch.inference_mode():
            for _ in range(10):model(b,perturb=False)
            sync()
            if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
            t=time.perf_counter()
            for _ in range(50):model(b,perturb=False)
            sync();ms=(time.perf_counter()-t)*1000/50
        metrics.update(latency_ms_batch1=ms,throughput_images_per_s_batch1=1000/ms,device=str(device),peak_cuda_allocated_mb=(torch.cuda.max_memory_allocated(device)/1e6 if device.type=="cuda" else None))
    a.out.mkdir(parents=True,exist_ok=False);write_json(a.out/"metrics.json",metrics)
    with (a.out/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(pred[0]));w.writeheader();w.writerows(pred)
    print(metrics)
if __name__=="__main__":main()
