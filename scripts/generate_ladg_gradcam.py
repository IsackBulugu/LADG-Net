"""Generate publication-ready disease-class Grad-CAM overlays from saved LADG-Net runs.

Run from the LADG-Net project folder (requires original manifests and checkpoints).
No training, no weight downloads, no changes to existing checkpoints or manifests.
Only load your own trusted checkpoints.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

# Reference predictions and metadata from the uploaded, recorded CATAS evaluations.
# Keys are model:seed; the six fixed images are the six panels of the earlier figure.
REFERENCE = {'resnet50:42': {'best_epoch': 6, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 23512130, 'predictions': {'catas_00094': {'prob': 0.0007304668542928994, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.19659972190856934, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.14316503703594208, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.9976131916046143, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.20677734911441803, 'prediction': 0, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.030585337430238724, 'prediction': 0, 'label': 1, 'group': 'catas_group_013'}}}, 'ladg:42': {'best_epoch': 12, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 24870856, 'predictions': {'catas_00094': {'prob': 0.00018040566646959633, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.005789708346128464, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.00037879441515542567, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.9992185831069946, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.9499139189720154, 'prediction': 1, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.9829480051994324, 'prediction': 1, 'label': 1, 'group': 'catas_group_013'}}}, 'resnet50:43': {'best_epoch': 4, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 23512130, 'predictions': {'catas_00094': {'prob': 0.006910975091159344, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.06196625903248787, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.012997006066143513, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.9940263032913208, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.18255576491355896, 'prediction': 0, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.7901452779769897, 'prediction': 1, 'label': 1, 'group': 'catas_group_013'}}}, 'ladg:43': {'best_epoch': 12, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 24870856, 'predictions': {'catas_00094': {'prob': 0.001787471235729754, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.14176258444786072, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.5926681756973267, 'prediction': 1, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.9998693466186523, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.9998619556427002, 'prediction': 1, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.2539710998535156, 'prediction': 0, 'label': 1, 'group': 'catas_group_013'}}}, 'resnet50:44': {'best_epoch': 5, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 23512130, 'predictions': {'catas_00094': {'prob': 0.02136392705142498, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.4480177164077759, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.13610439002513885, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.9992515444755554, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.9821365475654602, 'prediction': 1, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.9844951033592224, 'prediction': 1, 'label': 1, 'group': 'catas_group_013'}}}, 'ladg:44': {'best_epoch': 5, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 24870856, 'predictions': {'catas_00094': {'prob': 0.0002575841499492526, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.1803717315196991, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 7.325090791709954e-06, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 1.0, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.9999971389770508, 'prediction': 1, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.9999991655349731, 'prediction': 1, 'label': 1, 'group': 'catas_group_013'}}}, 'resnet50:45': {'best_epoch': 9, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 23512130, 'predictions': {'catas_00094': {'prob': 7.615381747427818e-08, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.9511118531227112, 'prediction': 1, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.00015181703201960772, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.9998842477798462, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.32752594351768494, 'prediction': 0, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.9999996423721313, 'prediction': 1, 'label': 1, 'group': 'catas_group_013'}}}, 'ladg:45': {'best_epoch': 13, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 24870856, 'predictions': {'catas_00094': {'prob': 4.592720142682083e-05, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.31914934515953064, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.8029059767723083, 'prediction': 1, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.999879002571106, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.9998164772987366, 'prediction': 1, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.13312940299510956, 'prediction': 0, 'label': 1, 'group': 'catas_group_013'}}}, 'resnet50:46': {'best_epoch': 7, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 23512130, 'predictions': {'catas_00094': {'prob': 0.000171456893440336, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.9890350699424744, 'prediction': 1, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.06542752683162689, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.999998927116394, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.9701017737388611, 'prediction': 1, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.9932734966278076, 'prediction': 1, 'label': 1, 'group': 'catas_group_013'}}}, 'ladg:46': {'best_epoch': 8, 'training_sha256': '5b478996b9d09ee0cc55b0a8c3c891ed891a5e7fa2989860e04612b469a91a68', 'external_sha256': 'ab3b73203bdbb32bfe66f84720bd65e8ecddf9a627b056898a630b102794774f', 'n_parameters': 24870856, 'predictions': {'catas_00094': {'prob': 6.488260987680405e-05, 'prediction': 0, 'label': 0, 'group': 'catas_group_003'}, 'catas_00048': {'prob': 0.29989713430404663, 'prediction': 0, 'label': 0, 'group': 'catas_group_007'}, 'catas_00056': {'prob': 0.00021923353779129684, 'prediction': 0, 'label': 0, 'group': 'catas_group_008'}, 'catas_00112': {'prob': 0.9990744590759277, 'prediction': 1, 'label': 1, 'group': 'catas_group_010'}, 'catas_00096': {'prob': 0.962615430355072, 'prediction': 1, 'label': 1, 'group': 'catas_group_009'}, 'catas_00206': {'prob': 0.7715887427330017, 'prediction': 1, 'label': 1, 'group': 'catas_group_013'}}}}
IDS = ["catas_00094", "catas_00048", "catas_00056",
       "catas_00112", "catas_00096", "catas_00206"]
MODELS = ("resnet50", "ladg")
LABELS = {0: "Healthy", 1: "Diseased"}


def sha256_file(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def resolve(project, p):
    p = Path(p)
    return p if p.is_absolute() else project / p


def letterbox_bounds(w, h, size):
    """Exactly match ladg/data.py's evaluation letterbox geometry."""
    scale = min(size / w, size / h)
    nw = max(1, min(size, round(w * scale)))
    nh = max(1, min(size, round(h * scale)))
    return (size - nw) // 2, (size - nh) // 2, nw, nh


def cam_from_logits(model, target_layer, batch):
    """Vanilla Grad-CAM for disease logit (class 1), not predicted class."""
    import torch
    import torch.nn.functional as F

    features = []
    def capture(_module, _input, output):
        features.append(output)
    handle = target_layer.register_forward_hook(capture)
    try:
        # Model is in eval mode. Gradients are enabled for the input and
        # activations; no optimizer or parameter updates.
        batch = dict(batch)
        batch["image"] = batch["image"].detach().requires_grad_(True)
        with torch.enable_grad():
            out = model(batch, perturb=False)
            if len(features) != 1:
                raise RuntimeError(f"Expected one layer4 output, got {len(features)}")
            feat = features[0]
            if not isinstance(feat, torch.Tensor) or feat.ndim != 4:
                raise RuntimeError("Target layer output must be a spatial NCHW tensor.")
            logits = out["logits"]
            if logits.shape != (1, 2):
                raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)}")
            grad, = torch.autograd.grad(logits[0, 1], feat, retain_graph=False)
            weights = grad.float().mean(dim=(2, 3), keepdim=True)
            cam = (weights * feat.float()).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=batch["image"].shape[-2:],
                                mode="bilinear", align_corners=False)[0, 0]
            prob = float(logits.detach().float().softmax(1)[0, 1].cpu())
            return cam.detach().cpu().numpy(), prob, list(feat.shape[-2:])
    finally:
        handle.remove()


def map_to_original(cam, w, h, size, display_size=None):
    """Remove inference padding before resizing, without changing source pixels."""
    import numpy as np
    from PIL import Image

    x0, y0, nw, nh = letterbox_bounds(w, h, size)
    cropped = cam[y0:y0 + nh, x0:x0 + nw]
    if not np.isfinite(cropped).all():
        raise RuntimeError("Nonfinite Grad-CAM values.")
    peak = float(cropped.max())
    norm = cropped / peak if peak > 0 else np.zeros_like(cropped)
    # Only resize the heatmap. The underlying photograph remains unmodified.
    resized = Image.fromarray(norm.astype(np.float32)).resize(
        display_size or (w, h), Image.Resampling.BILINEAR
    )
    return np.clip(np.asarray(resized), 0, 1), peak


def compose_figure(results, images, rows, seed, out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(7.4, 10.8), facecolor="white")
    gs = fig.add_gridspec(7, 3, height_ratios=[0.42] + [1] * 6,
                          left=.035, right=.965, top=.98, bottom=.10,
                          wspace=.15, hspace=.47)
    heads = ["Input / dataset label", "ResNet-50 Grad-CAM", "LADG-Net Grad-CAM"]
    for j, title in enumerate(heads):
        ax = fig.add_subplot(gs[0, j]); ax.axis("off")
        ax.text(.5, .35, title, ha="center", va="center", fontsize=9, fontweight="bold")
    cmap = plt.get_cmap("inferno")
    for i, ident in enumerate(IDS):
        image = images[ident]
        truth = rows[ident]["label"]
        for j in range(3):
            ax = fig.add_subplot(gs[i+1, j])
            ax.axis("off")
            ax.imshow(image)
            if j == 0:
                ax.set_title(f"({chr(97+i)}) {ident[-5:]} | {LABELS[truth]}",
                             fontsize=8, pad=3, fontweight="bold")
            else:
                model = MODELS[j-1]
                info = results[model][ident]
                heat = info["heat"]
                # Transparent at zero; warmer colours denote greater relative
                # positive disease-logit gradient-weighted activation.
                ax.imshow(cmap(heat), alpha=0.60 * heat)
                pred = info["prediction"]
                ax.set_title(f"{LABELS[pred]} | P(D)={info['prob']:.4f}",
                             fontsize=8, pad=3,
                             color="#176343" if pred == truth else "#AD302B")
    cax = fig.add_axes([.26, .064, .48, .013])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
                      cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    cb.set_label("Relative positive disease-class Grad-CAM (per image / model)", fontsize=8)
    fig.text(.5, .012, f"Seed {seed}; common target: disease logit | layer4 backbone output",
             ha="center", fontsize=8)
    fig.savefig(out / f"Figure_GradCAM_seed{seed}.png", dpi=600, facecolor="white")
    fig.savefig(out / f"Figure_GradCAM_seed{seed}.pdf", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--manifest", default="data/catas_grouped.csv")
    p.add_argument("--source-manifest", default="data/public_lpfs_pilot.csv")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    project = a.project.resolve()
    manifest = resolve(project, a.manifest)
    source = resolve(project, a.source_manifest)
    out = resolve(project, a.out or f"visual_results/gradcam_seed{a.seed}")
    checkpoints = {m: project / "runs" / f"main_{m}_seed{a.seed}" / "best.pt"
                   for m in MODELS}
    for path in [project/"ladg"/"model.py", manifest, source, *checkpoints.values()]:
        if not path.is_file():
            p.error(f"Required file not found: {path}")
    if out.exists():
        p.error(f"Output already exists: {out}. Use a new --out directory.")

    # Match the exact evaluation manifests used in the recorded experiments.
    external_sha, source_sha = sha256_file(manifest), sha256_file(source)
    for m in MODELS:
        ref = REFERENCE[f"{m}:{a.seed}"]
        if external_sha != ref["external_sha256"]:
            raise ValueError("CATAS manifest differs from the recorded evaluation.")
        if source_sha != ref["training_sha256"]:
            raise ValueError("Source manifest differs from the recorded training data.")

    sys.path.insert(0, str(project))
    import torch
    import numpy as np
    from ladg.manifest import read_manifest
    from ladg.data import ArecanutDataset, collate, to_device
    from ladg.model import build_model
    from PIL import Image
    import zipfile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the .venv-gpu interpreter or --device cpu.")
    # Consistent full-precision evaluation; do not use AMP for gradient maps.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f"Running on {device}; using frozen seed-{a.seed} checkpoints.")
    rows = {r["image_id"]: r for r in read_manifest(manifest) if r["split"] == "external"}
    if len(rows) != 106:
        raise ValueError(f"Expected 106 retained CATAS images, found {len(rows)}.")
    selected = [rows[ident] for ident in IDS]
    assert len({r["group_id"] for r in selected}) == len(IDS)
    images, original_sizes = {}, {}
    # Verify raw bytes and decode through the original project dataset class.
    for row in selected:
        ident = row["image_id"]
        ref = REFERENCE[f"ladg:{a.seed}"]["predictions"][ident]
        if row["label"] != ref["label"] or row["group_id"] != ref["group"]:
            raise ValueError(f"Image label or group differs: {ident}")
        if row["archive_path"]:
            with zipfile.ZipFile(row["archive_path"]) as archive:
                data = archive.read(row["image_path"])
            image_hash = hashlib.sha256(data).hexdigest()
        else:
            image_hash = sha256_file(row["image_path"])
        if image_hash != row["sha256"]:
            raise ValueError(f"Image byte hash differs: {ident}")
        dataset = ArecanutDataset([row], size=384, augment=False)
        try:
            original = dataset.image(row)
            original_sizes[ident] = original.size
            # Downsample the display copy only to keep publication export memory bounded.
            original.thumbnail((1500, 1500), resample=Image.Resampling.LANCZOS)
            images[ident] = original
        finally:
            for archive in dataset._zips.values():
                archive.close()

    records, results = [], {}
    provenance = {"seed": a.seed, "device": str(device), "torch": torch.__version__,
                  "catas_manifest_sha256": external_sha, "source_manifest_sha256": source_sha,
                  "target_class": 1, "target_score": "unscaled disease logit",
                  "method": "Grad-CAM", "display_max_side_px": 1500, "normalization": "ReLU then divide by peak on unpadded image; independently normalized",
                  "selection": "Six preselected images from the qualitative comparison; not a random sample.",
                  "checkpoints": {}}

    for m in MODELS:
        path = checkpoints[m]
        ref = REFERENCE[f"{m}:{a.seed}"]
        # This is safe only for checkpoints you created or otherwise trust.
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        if meta["model"] != m or int(meta["config"]["seed"]) != a.seed:
            raise ValueError(f"Checkpoint model or seed mismatch: {path}")
        if meta["manifest_sha256"] != source_sha or int(ck["best_epoch"]) != ref["best_epoch"]:
            raise ValueError(f"Checkpoint metadata differs from recorded evaluation: {path}")
        model = build_model(m, False, **meta["model_options"])
        model.load_state_dict(ck["state_dict"], strict=True)
        if sum(x.numel() for x in model.parameters()) != ref["n_parameters"]:
            raise ValueError("Checkpoint architecture parameter count differs.")
        size = int(meta["config"]["size"])
        if size != 384:
            raise ValueError(f"Expected recorded input size of 384, got {size}.")
        model.eval().to(device)
        # Freeze parameters. Input gradients still enable activation gradients.
        for param in model.parameters():
            param.requires_grad_(False)
        target = model.net.layer4 if m == "resnet50" else model.backbone.layer4
        provenance["checkpoints"][m] = {
            "path": str(path), "sha256": sha256_file(path), "best_epoch": int(ck["best_epoch"]),
            "input_size": size, "target_layer": "net.layer4" if m == "resnet50" else "backbone.layer4"}
        del ck
        ds = ArecanutDataset(selected, size=size, augment=False)
        results[m] = {}
        try:
            for index, row in enumerate(selected):
                ident = row["image_id"]
                batch = to_device(collate([ds[index]]), device)
                heat_raw, prob, spatial = cam_from_logits(model, target, batch)
                pred = int(prob >= .5)
                expected = ref["predictions"][ident]
                error = abs(prob - expected["prob"])
                # Allow small floating-point differences, but reject changed labels
                # or materially different probabilities.
                if pred != expected["prediction"] or error > .002:
                    raise ValueError(f"{m} {ident}: regenerated P(D)={prob:.8f}, "
                                     f"recorded={expected['prob']:.8f}, abs diff={error:.8f}. "
                                     "Stop: verify checkpoint, preprocessing and device.")
                heat, peak = map_to_original(heat_raw, *original_sizes[ident], size, display_size=images[ident].size)
                results[m][ident] = {"heat": heat, "prob": prob, "prediction": pred}
                records.append(dict(image_id=ident, group_id=row["group_id"], label=row["label"],
                                    seed=a.seed, model=m, prob_disease=prob, prediction=pred,
                                    recorded_prob=expected["prob"], abs_probability_difference=error,
                                    correct=int(pred == row["label"]), cam_peak_before_normalization=peak,
                                    cam_all_zero=int(peak == 0), feature_height=spatial[0],
                                    feature_width=spatial[1], image_sha256=row["sha256"]))
                print(f"{m:8s} {ident}  label={row['label']}  P(D)={prob:.5f}  "
                      f"recorded={expected['prob']:.5f}  CAM peak={peak:.6g}")
        finally:
            for archive in ds._zips.values():
                archive.close()
            del model, target
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Only produce outputs after every prediction has passed its reference check.
    out.mkdir(parents=True, exist_ok=False)
    compose_figure(results, images, rows, a.seed, out)
    with (out / "gradcam_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader(); writer.writerows(records)
    (out / "gradcam_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    # Save normalized numerical maps (float32), independent from the colour overlays.
    np.savez_compressed(out / "gradcam_maps.npz",
                        **{f"{m}_{ident}": results[m][ident]["heat"].astype(np.float32)
                           for m in MODELS for ident in IDS})
    print(f"All 12 probabilities verified. Results: {out}")
    if any(r["cam_all_zero"] for r in records):
        print("Note: zero positive evidence maps are intentionally shown as unmodified images.")


if __name__ == "__main__":
    main()
