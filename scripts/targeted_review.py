"""Build a local visual review of conservative mixed-label groups and training box completeness."""
import argparse, base64, csv, html, io, json, zipfile
from collections import defaultdict, Counter
from contextlib import ExitStack
from pathlib import Path

def h(s):
    return html.escape(str(s), quote=True)

CSS = """
*{box-sizing:border-box}body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f5f6f8;color:#192433}header{background:#133a32;color:white;padding:22px 5vw}h1{font-size:24px;margin:0}main{max-width:1400px;margin:0 auto;padding:18px 24px}
h2{margin:28px 0 10px}h3{margin:0 0 5px}p{margin:7px 0 12px}.panel{border:1px solid #d5dce3;background:white;border-radius:10px;padding:16px;margin:12px 0}.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}.tile{padding:8px;border:1px solid #d5dce3;border-radius:8px;background:#fff;min-width:0}.tile.healthy{border:2px solid #168659}.tile.diseased{border:2px solid #c58a28}img{width:100%;height:185px;object-fit:contain;background:#e8edf0;display:block;cursor:zoom-in}.photo img{height:235px}.meta{overflow-wrap:anywhere;font-size:12px;margin:6px 0;color:#425365}.choice{font:inherit;width:100%;padding:8px;border:1px solid #bac5cc;border-radius:6px;background:#fff;color:#192433}.actions{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button{background:#285f50;color:white;border:none;padding:11px 16px;font:inherit;border-radius:7px;cursor:pointer}button.secondary{background:#46596d}nav{display:flex;gap:16px;flex-wrap:wrap}a{color:inherit}#zoom{display:none;position:fixed;inset:0;background:#000b;align-items:center;justify-content:center;z-index:10;cursor:zoom-out}#zoom img{width:auto;height:auto;max-width:95vw;max-height:95vh;object-fit:contain;background:black}small{color:#425365}.counts{font-weight:600}details summary{cursor:pointer;font-weight:600;padding:6px 0}.warning{border-left:4px solid #c58a28;padding-left:12px}
"""
JS = r"""
const all = (s) => [...document.querySelectorAll(s)];
function csvCell(s){return '"' + String(s).replaceAll('"','""') + '"';}
function download(name, head, rows){
 const data=[head,...rows].map(r=>r.map(csvCell).join(',')).join('\r\n')+'\r\n';
 const url=URL.createObjectURL(new Blob([data],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function groupExport(){
 download('ladg_mixed_group_review.csv',['group_id','decision'],all('.group-choice').map(s=>[s.dataset.id,s.value||'PENDING']));
}
function boxExport(){
 download('ladg_verified_complete_boxes.csv',['image_id','complete'],all('.box-choice').map(s=>[s.dataset.id,s.value==='YES'?'YES':'']));
}
function recount(){
 let groups=all('.group-choice'),boxes=all('.box-choice');
 document.getElementById('groupsDone').textContent=groups.filter(s=>s.value).length+'/'+groups.length+' groups assessed';
 document.getElementById('boxesDone').textContent=boxes.filter(s=>s.value==='YES').length+' confirmed complete / '+boxes.length+' training candidates';
}
function zoom(img){const z=document.getElementById('zoom');z.querySelector('img').src=img.src;z.style.display='flex';}
function closeZoom(){document.getElementById('zoom').style.display='none';}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeZoom();});
document.addEventListener('change',recount);recount();
"""

def build_review(project, manifest, out):
    from PIL import Image, ImageDraw
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"image_id","group_id","label","dataset","archive_path","image_path","annotation_status","boxes_json","split"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("Manifest lacks required columns.")
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group_id"]].append(r)
    mixed = {g:rs for g,rs in by_group.items() if {r["label"] for r in rs}=={"0","1"}}
    positives = [r for r in rows if r["split"]=="train" and r["annotation_status"]=="partial" and r["label"]=="1"]
    positives.sort(key=lambda r:(r["dataset"],r["group_id"],int(r["image_id"]) if r["image_id"].isdigit() else r["image_id"]))
    if out.exists():
        print(f"Review report already exists (not overwritten): {out}")
        return
    zips={}
    with ExitStack() as stack:
        def picture(r, boxes=False):
            archive=r["archive_path"]
            if archive not in zips:
                zips[archive]=stack.enter_context(zipfile.ZipFile(archive))
            raw=zips[archive].read(r["image_path"])
            with Image.open(io.BytesIO(raw)) as im:
                im=im.convert("RGB")
                im.thumbnail((720,720) if boxes else (560,560),Image.Resampling.LANCZOS)
                if boxes:
                    draw=ImageDraw.Draw(im)
                    for x0,y0,x1,y1 in json.loads(r["boxes_json"]):
                        draw.rectangle((x0*im.width,y0*im.height,x1*im.width,y1*im.height),outline="#00ff9a",width=3)
                buf=io.BytesIO()
                im.save(buf,format="JPEG",quality=84)
            return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")
        def tile(r, boxes=False):
            label="Healthy" if r["label"]=="0" else "Diseased"
            cl=label.lower()
            s=f'<div class="tile {cl}'+(' photo' if boxes else '')+f'"><img loading="lazy" alt="{h(label)} image {h(r["image_id"])}" src="{picture(r,boxes)}" onclick="zoom(this)">'
            s+=f'<strong>{h(r["image_id"])} · {label}</strong><div class="meta">{h(r["dataset"])} · {h(r["group_id"])}<br>{h(r["image_path"])}</div>'
            if boxes:
                s+=f'<select class="choice box-choice" data-id="{h(r["image_id"])}" aria-label="Completeness of image {h(r["image_id"])}"><option value="">Not assessed</option><option value="YES">Complete: all relevant visible lesions boxed</option><option value="NO">Partial: visible lesion(s) missing</option><option value="UNSURE">Unsure / cannot confirm</option></select>'
            return s+"</div>"
        parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LADG-Net targeted review</title><style>'+CSS+'</style><body><header><h1>LADG-Net targeted dataset review</h1><nav><a href="#mixed">A. Mixed-label groups</a><a href="#boxes">B. Training lesion boxes</a></nav></header><main>',
          '<div class="panel"><p>Only the remaining targeted checks are shown. Click an image to enlarge it. No photos, labels, annotations or splits are modified. Selections are not saved automatically: export each CSV before closing or refreshing this page.</p></div>',
          f'<h2 id="mixed">A. Mixed-label groups ({len(mixed)})</h2><p>Healthy images have green borders; diseased images have amber borders. Different images in a conservative group can legitimately have different labels. Flag a group if the same photograph has inconsistent labels, or if any image looks mislabeled. Do not relabel or remove a group solely because labels differ.</p><div class="actions"><button onclick="groupExport()">Export group review CSV</button><span id="groupsDone" class="counts"></span></div>']
        for g,rs in sorted(mixed.items()):
            cnt=Counter(r["label"] for r in rs)
            parts.append(f'<section class="panel"><h3>{h(g)} · {h(rs[0]["split"])} · {cnt["0"]} healthy / {cnt["1"]} diseased</h3><div class="cards">')
            parts.extend(tile(r) for r in sorted(rs,key=lambda r:r["label"]))
            parts.append(f'</div><p><select class="choice group-choice" data-id="{h(g)}" aria-label="Decision for {h(g)}"><option value="">Not assessed</option><option value="CLEAR">Image labels appear consistent with visual evidence</option><option value="RECHECK">Possible incorrect or conflicting label — recheck</option><option value="UNSURE">Uncertain — recheck</option></select></p></section>')
        parts += ['<div class="actions"><button onclick="groupExport()">Export group review CSV</button></div>',
          f'<h2 id="boxes">B. Training lesion-box completeness ({len(positives)})</h2><p class="warning">Green rectangles show existing verified boxes. Choose Complete only where every relevant visible lesion is covered by an appropriate existing annotation. Incomplete, unclear and unreviewed images remain partial. Do not mark an entire group complete based on another image.</p><p>Prioritize clear images across different groups and sources, then assess the remaining candidates as time permits. This section contains training images only.</p><div class="actions"><button onclick="boxExport()">Export verified completeness CSV</button><span id="boxesDone" class="counts"></span></div><div class="cards">']
        parts.extend(tile(r,True) for r in positives)
        parts+=['</div><p><button onclick="boxExport()">Export verified completeness CSV</button></p><div id="zoom" onclick="closeZoom()"><img alt="Enlarged reviewed photograph"></div></main><script>'+JS+'</script></body></html>']
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("\n".join(parts),encoding="utf-8")
    print(f"Targeted review: {out}")
    print(f"Mixed groups: {len(mixed)}; mixed-group images: {sum(len(rs) for rs in mixed.values())}")
    print(f"Training positive completeness candidates: {len(positives)} across {len({r['group_id'] for r in positives})} groups")
    print("Open the local HTML in your browser. Export CSVs before closing. No decisions are auto-filled.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    build_review(Path.cwd(), args.manifest.resolve(), args.out.resolve())
