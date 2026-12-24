import csv,io,json,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
from PIL import Image
from ladg.manifest import read_manifest,write_manifest

ROOT=Path(__file__).resolve().parents[1]
class ManifestTest(unittest.TestCase):
    def test_preparation_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);screen=root/"Arecanut_Screening";screen.mkdir()
            name="arecanut leaf spot diseases.v2i.yolov8.zip"
            records=[]
            with zipfile.ZipFile(root/name,"w") as z:
                for i in range(16):
                    label="healthy" if i%2==0 else "diseased"
                    member=f"train/images/sample_{i}.jpg"
                    buf=io.BytesIO();Image.new("RGB",(64,48),(i*13,100,i*7)).save(buf,format="JPEG")
                    z.writestr(member,buf.getvalue())
                    if label=="diseased":z.writestr(f"train/labels/sample_{i}.txt","0 .5 .5 .2 .2\n")
                    records.append(dict(id=str(i),dataset="leaf_spot_v2",image_path=member,classification_label=label,classification_include="YES",detection_include="YES",lesion_boxes_verified="NEGATIVE" if label=="healthy" else "YES"))
            inventory=root/"review.csv"
            with inventory.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
            with (screen/"near_duplicate_candidates.csv").open("w",newline="") as f:
                w=csv.writer(f);w.writerow(["image_id_1","image_id_2","same_original_confirmed"]);w.writerow([0,2,""]);w.writerow([1,3,"YES"])
            completion=root/"complete.csv";completion.write_text("image_id,complete\n1,YES\n")
            out=root/"manifest.csv"
            run=subprocess.run([sys.executable,str(ROOT/"scripts/prepare_public.py"),"--root",str(root),"--inventory",str(inventory),"--complete-boxes-csv",str(completion),"--out",str(out)],check=True,capture_output=True,text=True)
            rs=read_manifest(out);by_id={r["image_id"]:r for r in rs}
            self.assertEqual(len(rs),16)
            self.assertEqual(by_id["0"]["group_id"],by_id["2"]["group_id"])
            self.assertEqual(by_id["1"]["split"],by_id["3"]["split"])
            self.assertEqual(by_id["1"]["annotation_status"],"complete")
            self.assertEqual(by_id["3"]["annotation_status"],"partial")
            self.assertEqual(by_id["0"]["annotation_status"],"negative")
            for split in ("train","val","test"):self.assertEqual({r["label"] for r in rs if r["split"]==split},{0,1})
            audit=json.loads(out.with_suffix(".audit.json").read_text())
            self.assertEqual(audit["candidate_n"],2)
            self.assertEqual(audit["edge_counts"]["conservative_pending"],1)
    def test_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"bad.csv"
            common=dict(archive_path="",label="0",group_id="g",annotation_status="negative",boxes_json="[]",dataset="dummy")
            write_manifest(p,[dict(**common,image_id="a",image_path="a.png",split="train",sha256="a"*64),dict(**common,image_id="b",image_path="b.png",split="test",sha256="b"*64)])
            with self.assertRaisesRegex(ValueError,"Groups span"):read_manifest(p)

if __name__=="__main__":unittest.main()
