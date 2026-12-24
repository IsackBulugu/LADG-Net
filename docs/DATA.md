# Data preparation and audit

## Original experiment inventory

Initial reviewed inventory: 1,587 images, three source dataset keys:

- `leaf_spot_v2` → `arecanut leaf spot diseases.v2i.yolov8.zip`
- `arecanut_leaf_v1` → `Arecanut leaf.v1i.yolov8.zip`
- `github_arecanut` → `ARECANUT-DATASET-main.zip`

These are original archive filenames, not links or evidence of redistribution permissions. Obtain them from the original authorized sources, and preserve the reviewed CSV and pair decisions. The candidate and review files are not supplied. The public preparation script reads the full inventory when constructing related groups, including excluded images as grouping links, then retains manually screened binary image entries. Exact byte duplicates are reduced to a representative; contradictory byte-identical labels are excluded rather than overwritten. Pending/unsure related-image candidates are grouped conservatively, not confirmed duplicates. Group membership is not field- or plant-level independence. Seventeen mixed-label groups were flagged; they are related-image groups and not necessarily visually identical photos. Do not claim all groups or candidates were manually confirmed.

## Preferred workflow: use the actual frozen manifests

Keep the original copies from the experiment computer. Expected historical SHA-256 (bytes including paths and line endings):

| Manifest | SHA-256 |
|---|---|
| public_lpfs_pilot.csv | 5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68 |
| catas_grouped.csv | ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f |
| holdout_github_arecanut.csv | 3710ad3c2a1f5cefcf863de49976a8c7c478ebad46e126d8d1706eb310ee667d |
| holdout_leaf_spot_v2.csv | aea72765b07821943806c83bc6383ad0b1ea2d137387f5cd85b2f3e9bb6418d0 |

Original grouped public distribution:

| Split | Healthy | Diseased | Images | Conservative groups |
|---|---:|---:|---:|---:|
| Train | 39 | 486 | 525 | 153 |
| Validation | 9 | 105 | 114 | 41 |
| Test | 8 | 114 | 122 | 28 |
| Total | 56 | 705 | 761 | 222 |

The training split has 27 complete-positive and 10 verified negative images (37 status-eligible in 12 groups). This is sparse lesion completeness supervision, and actual stylization counts are logged in history.csv.

A copy of the frozen manifest can be relocated for new training:
```bash
python scripts/relocate_manifest.py --manifest data/public_lpfs_pilot.csv --archive-root /path/to/archives --out data/public_relocated.csv
```
Every retained image's bytes are checked before archive paths are changed. A relocated file cannot be used with original historical checkpoints because its manifest hash changes. Use its new path consistently.

## Rebuild a manifest when the original is unavailable

1. Place the original source ZIPs and inventory/review CSVs together in a local authorized folder. The inventory columns required are `id,dataset,image_path,classification_label,classification_include,detection_include,lesion_boxes_verified`. Optional `label_path` identifies the YOLO annotation member. The pair list uses `image_id_1,image_id_2,same_original_confirmed`. The full candidate CSV and optional `reviewed_duplicate_pairs.csv` in the root must match exactly.
2. Generate a preliminary manifest using the original deterministic grouping code:
```bash
python scripts/prepare_public.py --root /path/to/archives --inventory /path/to/archives/reviewed_inventory.csv --pairs /path/to/archives/near_duplicate_candidates.csv --out data/public_preliminary.csv
```
3. Inspect the audit JSON (candidate grouping, mixed labels, class counts, indirect connections), and create a local targeted review report:
```bash
python scripts/targeted_review.py --manifest data/public_preliminary.csv --out data/ladg_targeted_review.html
```
4. Export the completeness review CSV. Confirm each positive training image only when all relevant visible lesions are covered by the verified existing boxes. Preserve original group membership/splits by updating statuses in place only in a **new** manifest:
```bash
python scripts/mark_complete.py --manifest data/public_preliminary.csv --review /path/to/ladg_verified_complete_boxes.csv --out data/public_rebuilt.csv
```
The last script is a release convenience; the original frozen file remains authoritative. Do not treat visually related images as necessarily duplicates. Do not automatically approve box completeness, or adjust decisions based on test predictions. Rebuilt outputs may not match the historical SHA-256.

### Manifest schema

`image_id,image_path,archive_path,label,split,group_id,annotation_status,boxes_json,dataset,sha256`

- `image_path`: ZIP member or standalone image path; `archive_path` may be blank for standalone images. Relative paths resolve against the manifest folder.
- `label`: 0 = healthy, 1 = visibly diseased.
- `split`: train, val, test or external. Groups and exact hashes cannot span partitions.
- `annotation_status`: none (no verified boxes), partial (verified positive boxes, not exhaustive), complete (verified exhaustive positive boxes), negative (verified healthy negative).
- `boxes_json`: list of normalized xyxy boxes, e.g. `[[0.2,0.3,0.4,0.5]]`; empty list for none/negative.
- `sha256`: digest of the actual image file bytes.

## CATAS exploratory external set

Requires authorized CATAS ZIP and public source inventory with ZIP archives in the same parent folder. Use the historical script, which includes recorded visual links between source stems:
```bash
python scripts/prepare_catas_grouped.py prepare --archive /path/to/CATAS.zip --source-manifest data/public_lpfs_pilot.csv --source-inventory /path/to/archives/reviewed_inventory.csv --out data/catas_grouped.csv
```
The audit checks every public inventory image against transformed target fingerprints. Candidate overlaps are removed at conservative group level; the procedure is not exhaustive. The original archive contained 207 augmented images, 31 filename stems and 13 provisional groups. After overlap and exact-redundancy exclusion, 106 images remained (65 healthy, 41 operationally diseased), from 15 filename stems and 8 conservative groups (5 healthy, 3 diseased). Raw original photographs and verified plant IDs were unavailable. The historical source folder called "yellow leaf disease" was operationally mapped to anthracnose by the study team; this is a dataset-specific label mapping, not proof that yellow leaf disease and anthracnose are biologically equivalent. Use "diseased" in general model outputs. Do not infer this mapping for a new dataset.

## Leave-one-source-out

```bash
python scripts/prepare_loso_folds.py --manifest data/public_lpfs_pilot.csv --out-dir data/loso
```

Remove every non-target sample belonging to a group represented in the target domain; split source-only train and validation groups. The two primary binary folds had:

| Held-out | Train | Val | Test | Purged source |
|---|---:|---:|---:|---:|
| github_arecanut | 552 | 139 | 49 | 21 |
| leaf_spot_v2 | 78 | 20 | 557 | 106 |

`arecanut_leaf_v1` was excluded from primary binary LOSO because its retained subset has only one class. `leaf_spot_v2` has only four healthy training images and three complete positives in two groups, making it a challenging low-supervision fold. Do not claim the two held-out folds constitute two independent new field collections.
