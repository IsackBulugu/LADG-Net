# Packaging verification

This is a reconstructed release candidate, not a new training run. Exact source patches were applied against the expected source hashes (both patch scripts completed successfully). No model, LPFS, training or evaluation mathematics were intentionally changed from the reconstructed experimental version.

Recorded run configuration verification:
- 30 main/LOSO training configurations and 30 ablation training configurations matched the five-seed settings in configs/paper.json.
- The aggregation script processed 100 archived held-out/external evaluations: 40 pooled public, 40 CATAS, 10 github_arecanut holdout, 10 leaf_spot_v2 holdout.
- CATAS grouping was computed using the original stem-to-group two-stage aggregation and the retained membership table from the ablation archive. Result values are from these actual files (provenance.json records SHA-256).
- The full ablation table preserves the archived LADG-Net macro-F1 values: 52.86 ± 8.74 public, 85.32 ± 5.67 CATAS, 92.38 ± 6.96 CATAS group F1. Use these figures unless new experiment records substantiate a revision.
- Historical environment: Windows, Python 3.11.1, torch 2.9.1+cu128, torchvision 0.24.1, NVIDIA RTX 4050 Laptop GPU. Non-torch dependency patch versions were not captured, so the dependency file specifies compatible ranges rather than inventing a complete lockfile.

Tests in the package-build environment:
- Python compilation: PASS.
- Synthetic public preparation and leakage rejection: PASS (2 tests).
- Paired batch coverage and distinct-group pairing: PASS (2 tests).
- CATAS two-level group probability aggregation and label mismatch guard: PASS (1 test).
- Torch LPFS cell protection, model forward/backward, and weighted CE: NOT RUN (3 tests skipped; torch/torchvision not installed in this environment). Original experiments ran in the user's GPU environment; re-run all tests there before publishing.
- Driver dry runs: 60 training commands and 100 evaluation commands, as expected.
- New helper inference and visualization scripts compile. They require trusted checkpoints/authorized data and have not been re-executed against real images in this release environment. The historical Grad-CAM script is included from the prior verified run.
- GitHub Actions test workflow is supplied, but has not yet been run on GitHub.

No original dataset or checkpoint is bundled. There is no assertion of bitwise training reproducibility on different devices. Existing archived runs and their metrics have not been changed.
