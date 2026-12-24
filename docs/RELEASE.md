# GitHub publication checklist

This archive is prepared for the researcher to review and publish. It has not been pushed to GitHub.

Before making the repository public:

- Confirm manuscript title and full contributor list in README/CITATION.cff. The author entry in the citation is the known submitting researcher, not a verified complete author list.
- Confirm institutional and co-author authorization to release the code, CATAS-associated grouping metadata and derived experiment results. Private photographs/weights/review CSVs/dataset archives are intentionally excluded.
- Select a software license (e.g. MIT or Apache-2.0 if all rights holders agree). No rights have been granted automatically by this preparation. Dataset licenses and checkpoint distribution are separate.
- For full reproducibility, release authorized frozen split/review manifests in portable form, source archive links, license information, and optional trained weights via a controlled release. Rebased manifests change historical path-dependent digests; preserve the original reproducibility record.
- Validate model tests on the original GPU environment (the build environment lacks PyTorch). Review the released code against the final files on the experiment computer.
- Verify the paper tables against results/table_ablation_percent.csv and summary_metrics.csv.
- If submitting double-blind, create an appropriately anonymized version and remove identity from citation metadata and remote repository name until the journal permits disclosure.

## Publish on GitHub

Create a new **empty** repository named LADG-Net (private initially recommended). Extract the ZIP outside the original working directory to avoid overwriting your experiments. Open a terminal in the extracted LADG-Net folder:
```powershell
git init
git add .
git status
git commit -m "Initial LADG-Net research implementation"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/LADG-Net.git
git push -u origin main
```

Inspect staged files before committing; ensure no original images, checkpoints, unapproved files, local credentials, or personal machine paths enter the repository. The code excludes usual local data/runs folders through .gitignore. If you already have a remote repository, inspect its history before attempting a push; do not force-push.
