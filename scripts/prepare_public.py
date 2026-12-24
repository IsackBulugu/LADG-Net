"""Generate a conservative group-aware manifest from the existing review files.
Read-only on source files. No guessed labels, lesion completeness or disease subtype.
"""
import argparse, csv, hashlib, json, re, sys, zipfile
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from contextlib import ExitStack
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ladg.manifest import write_manifest, read_manifest, summary

ARCHIVES={"leaf_spot_v2":"arecanut leaf spot diseases.v2i.yolov8.zip",
          "arecanut_leaf_v1":"Arecanut leaf.v1i.yolov8.zip",
          "github_arecanut":"ARECANUT-DATASET-main.zip"}
REQUIRED={"id","dataset","image_path","classification_label","classification_include","detection_include","lesion_boxes_verified"}

def read_csv(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        r=csv.DictReader(f); return set(r.fieldnames or []),list(r)

def norm(s): return str(s or "").strip().lower()
def yes(s): return norm(s)=="yes"
def key(a,b): return tuple(sorted((str(a),str(b))))

class UF:
    def __init__(self, ids): self.p={i:i for i in ids}
    def root(self,x):
        while self.p[x]!=x:
            self.p[x]=self.p[self.p[x]]; x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.root(a),self.root(b)
        if a!=b: self.p[max(a,b)]=min(a,b)

def inventory_candidates(root):
    result=[]
    for p in list(root.glob("*.csv"))+list((root/"Arecanut_Screening").glob("*.csv")):
        try:
            cols,rows=read_csv(p)
            if REQUIRED<=cols:
                result.append((p,len(rows),sum(yes(r.get("classification_include")) for r in rows)))
        except (UnicodeError,OSError,csv.Error): pass
    return result

def yolo_boxes(z, row):
    path=row["image_path"].replace("\\","/")
    label=row.get("label_path","").strip().replace("\\","/")
    if not label:
        p=PurePosixPath(path)
        parts=list(p.parts)
        indices=[i for i,x in enumerate(parts) if x.lower()=="images"]
        if not indices: raise ValueError(f"No label_path and cannot derive YOLO path: {path}")
        parts[indices[-1]]="labels"; label=str(PurePosixPath(*parts).with_suffix(".txt"))
    raw=z.read(label).decode("utf-8-sig")
    boxes=[]
    for line in raw.splitlines():
        if not line.strip(): continue
        t=line.split()
        if len(t)!=5: raise ValueError(f"Unsupported annotation format: {label}: {line}")
        c,x,y,w,h=map(float,t)
        if c<0 or not c.is_integer() or not all(np.isfinite([x,y,w,h])): raise ValueError(f"Invalid annotation: {label}")
        a=[x-w/2,y-h/2,x+w/2,y+h/2]
        if min(a)<-1e-5 or max(a)>1+1e-5 or w<=0 or h<=0: raise ValueError(f"Out-of-bounds annotation: {label}")
        boxes.append([min(1.,max(0.,v)) for v in a])
    if not boxes: raise ValueError(f"No positive boxes in {label}")
    return boxes

def filename_key(path):
    s=PurePosixPath(path).stem.lower()
    s=re.sub(r"\.rf\.[0-9a-f]+$","",s)
    s=re.sub(r"[_-](jpg|jpeg|png|bmp)$","",s)
    return s

def allocate(rows,seed, trials=2000):
    groups=defaultdict(list)
    for r in rows: groups[r["group_id"]].append(r)
    names=sorted(groups); n=len(names)
    counts=np.array([[sum(r["label"]==str(k) for r in groups[g]) for k in (0,1)] for g in names])
    if n<3 or np.any((counts>0).sum(0)<3): raise ValueError("Insufficient independent groups per class for three partitions.")
    rng=np.random.default_rng(seed); targets=np.array([.70,.15,.15]); totals=counts.sum(0)
    best=None; best_score=np.inf
    # Search randomized group assignments, evaluating actual class/image distribution.
    for _ in range(trials):
        assignment=rng.choice(3,n,p=targets)
        observed=np.array([counts[assignment==i].sum(0) for i in range(3)])
        if (observed==0).any(): continue
        score=((observed/totals[None,:]-targets[:,None])**2).sum()
        if score<best_score: best_score=score; best=assignment.copy()
    if best is None: raise ValueError("Could not locate a split with both classes in every partition.")
    mapping={g:["train","val","test"][int(a)] for g,a in zip(names,best)}
    for r in rows:r["split"]=mapping[r["group_id"]]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"Downloads")
    p.add_argument("--inventory",type=Path,help="Explicit latest manually reviewed complete inventory CSV")
    p.add_argument("--pairs",type=Path,help="Candidate CSV; default searches known locations")
    p.add_argument("--complete-boxes-csv",type=Path,help="CSV columns image_id,complete; YES only after confirming exhaustiveness")
    p.add_argument("--out",type=Path,default=Path("data/public_manifest.csv"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--list-inventories",action="store_true")
    a=p.parse_args(); root=a.root.resolve()
    candidates=inventory_candidates(root)
    if a.list_inventories or a.inventory is None:
        print("Compatible CSV inventory candidates (path, total rows, included classification rows):")
        for item in candidates: print(*item,sep=" | ")
        if not a.inventory:
            print("Choose the latest reviewed COMPLETE inventory explicitly with --inventory. No changes made.")
            return
    inv=a.inventory.resolve(); cols,records=read_csv(inv)
    if not REQUIRED<=cols: raise ValueError(f"Missing columns: {sorted(REQUIRED-cols)}")
    if not records or len({r["id"] for r in records})!=len(records): raise ValueError("Inventory IDs must be nonempty and unique.")
    ids={r["id"] for r in records}
    if "" in ids: raise ValueError("Blank ID")
    sources={r["id"]:r for r in records}
    uf=UF(ids); edges=Counter(); no_pairs=[]
    def union(x,y,kind): uf.union(x,y); edges[kind]+=1
    pair_candidates=[root/"Arecanut_Screening"/"near_duplicate_candidates.csv",root/"near_duplicate_candidates(1).csv"]
    base=a.pairs or next((x for x in pair_candidates if x.exists()),None)
    if base is None: raise FileNotFoundError("Candidate CSV not found. Use --pairs.")
    _,pairs=read_csv(base)
    allkeys={}
    for r in pairs:
        k=key(r["image_id_1"],r["image_id_2"])
        if k in allkeys or k[0]==k[1] or not set(k)<=ids: raise ValueError(f"Invalid/duplicate candidate edge {k}")
        allkeys[k]=r
    rev=root/"reviewed_duplicate_pairs.csv"
    decisions={}
    if rev.exists():
        _,review=read_csv(rev)
        for r in review:
            k=key(r["image_id_1"],r["image_id_2"])
            if k in decisions or k not in allkeys: raise ValueError(f"Review inconsistent with candidate list: {k}")
            dec=norm(r["same_original_confirmed"])
            if dec not in {"","pending","yes","no","unsure"}: raise ValueError(f"Unknown decision {dec}")
            decisions[k]=dec
        if set(decisions)!=set(allkeys): raise ValueError("Review file does not match candidate set.")
    for k,r in allkeys.items():
        d=decisions.get(k,norm(r.get("same_original_confirmed","")))
        if d not in {"","pending","yes","no","unsure"}: raise ValueError(f"Invalid decision {d}")
        if d=="no": no_pairs.append(k); edges["manual_no"]+=1
        else: union(*k,"manual_yes" if d=="yes" else "manual_unsure" if d=="unsure" else "conservative_pending")
    completion=set()
    if a.complete_boxes_csv:
        cc,rr=read_csv(a.complete_boxes_csv)
        if not {"image_id","complete"}<=cc: raise ValueError("Completion CSV needs image_id,complete")
        completion={r["image_id"] for r in rr if yes(r["complete"])}
        if not completion<=ids: raise ValueError("Unrecognized IDs in completeness file")
    hashes=defaultdict(list); filenames={}; sha_by_id={}; included=[]; candidate_complete=[]
    with ExitStack() as stack:
        archives={d:stack.enter_context(zipfile.ZipFile(root/name)) for d,name in ARCHIVES.items() if any(r["dataset"]==d for r in records)}
        for r in records:
            i=r["id"]; ds=r["dataset"]; member=r["image_path"].replace("\\","/")
            if ds not in archives: raise ValueError(f"Unknown dataset key: {ds}")
            data=archives[ds].read(member); sha=hashlib.sha256(data).hexdigest()
            hashes[sha].append(i); sha_by_id[i]=sha
            fk=(ds,filename_key(member))
            if fk[1]:
                if fk in filenames: union(i,filenames[fk],"same_source_filename")
                else: filenames[fk]=i
            if not yes(r["classification_include"]): continue
            lab=norm(r["classification_label"])
            if lab not in {"healthy","diseased"}: raise ValueError(f"Included image has unrecognized class {lab}: {i}")
            lab="0" if lab=="healthy" else "1"
            status="none"; boxes=[]
            if yes(r["detection_include"]) and norm(r["lesion_boxes_verified"])=="negative" and lab=="0": status="negative"
            if yes(r["detection_include"]) and yes(r["lesion_boxes_verified"]) and lab=="1":
                boxes=yolo_boxes(archives[ds],r); status="complete" if i in completion else "partial"
                candidate_complete.append({"image_id":i,"dataset":ds,"image_path":member,"complete":"YES" if i in completion else ""})
            if i in completion and status!="complete": raise ValueError(f"Completeness override on unverified/nonpositive sample: {i}")
            included.append(dict(image_id=i,image_path=member,archive_path=str(root/ARCHIVES[ds]),label=lab,group_id="",split="",annotation_status=status,boxes_json=json.dumps(boxes),dataset=ds,sha256=sha))
    for sha,items in hashes.items():
        for i in items[1:]: union(items[0],i,"sha256")
    # Exclude byte-identical conflicting labels, never infer a replacement label.
    labels=defaultdict(set)
    for r in included: labels[r["sha256"]].add(r["label"])
    conflicts={h for h,v in labels.items() if len(v)>1}
    excluded=[r["image_id"] for r in included if r["sha256"] in conflicts]
    included=[r for r in included if r["sha256"] not in conflicts]
    # Retain one byte-identical representative, prioritizing usable annotation.
    rank={"complete":0,"partial":1,"negative":2,"none":3}
    kept={}; redundant=[]
    for r in sorted(included,key=lambda r:(rank[r["annotation_status"]],r["image_id"])):
        if r["sha256"] in kept: redundant.append(r["image_id"])
        else:kept[r["sha256"]]=r
    included=list(kept.values())
    for r in included:r["group_id"]="public_"+uf.root(r["image_id"])
    allocate(included,a.seed)
    group_labels=defaultdict(set)
    for r in included:group_labels[r["group_id"]].add(r["label"])
    mixed=[g for g,v in group_labels.items() if len(v)>1]
    indirect=[list(k) for k in no_pairs if uf.root(k[0])==uf.root(k[1])]
    out=a.out.resolve(); out.parent.mkdir(parents=True,exist_ok=True)
    audit=out.with_suffix(".audit.json"); complete_file=out.with_suffix(".complete_box_candidates.csv")
    for f in (out,audit,complete_file):
        if f.exists(): raise FileExistsError(f"Choose new --out; no overwrite: {f}")
    write_manifest(out,included)
    r=read_manifest(out)
    stats=[{"split":s,"label":k,"status":t,"n":n} for (s,k,t),n in summary(r).items()]
    audit.write_text(json.dumps(dict(inventory=str(inv),inventory_n=len(records),candidate_n=len(pairs),edge_counts=dict(edges),exact_label_conflict_exclusions=excluded,exact_redundant_ids=redundant,mixed_label_groups=mixed,manual_no_indirect_connections=indirect,split_summary=stats,group_counts={s:len({x["group_id"] for x in r if x["split"]==s}) for s in ("train","val","test")},seed=a.seed,important="pending and unsure edges retained conservatively, not confirmed duplicates; mixed-label groups need audit; source files unchanged"),indent=2))
    with complete_file.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["image_id","dataset","image_path","complete"]);w.writeheader();w.writerows(candidate_complete)
    print(json.dumps(stats,indent=2));print(f"Manifest: {out}\nAudit: {audit}\nCompleteness template: {complete_file}")
    print(f"Mixed-label groups: {len(mixed)}; indirect NO connections: {len(indirect)}; exact conflicting labels excluded: {len(excluded)}")
    print("Review audit before locking splits. Verified boxes are PARTIAL unless completeness explicitly confirmed.")
if __name__=="__main__":main()
