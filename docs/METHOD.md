# Method and implementation mapping

## MLR
`ladg/model.py`: extract ResNet50 layer2, layer3 and layer4 maps; project to 256 channels per scale. A two-convolution sigmoid attention head generates a spatial map at each scale. For each projected feature map, form the valid-region global mean and a valid-region attention-weighted mean; concatenate and combine descriptors using learned softmax scale weights. A linear head predicts two classes.

## LPFS
`ladg/lpfs.py`: rasterize lesion boxes onto each feature lattice, dilate by one feature cell, and intersect protection with valid nonpadding cells. For complete-positive and verified negative images, choose another eligible sample in the same minibatch from a different conservative group. Verified negatives have no protected lesion cells. Restrict donor/recipient statistics to context, interpolate channelwise mean and standard deviation with a Beta(0.1,0.1) coefficient, and reconstruct only unprotected valid cells (probability 0.5; minimum four context cells at each scale). Feature statistics are detached. Padding and protected feature cells are unchanged. The method operates on feature maps rather than image-pixel augmentation; protection is not a guarantee of biological invariance.

`ladg/sampling.py`: deterministic seeded pairing maximizes across-group eligible pairs while using every training sample once per epoch; there is no oversampling. Incomplete/partial/none images do not receive matched-variant stylization. The training log reports eligible/active recipient counts.

## Objectives

`ladg/losses.py`: fixed training-distribution inverse-frequency weighting `N/(2*n_c)` multiplies unreduced cross entropy before averaging across images. Main training uses clean classification, perturbed classification (active recipients only), lesion box MIL (positive max per lesion, supervised negatives only where verified), and clean-teacher to perturbed-student KL divergence. Recorded weights: localization 0.5, consistency 1.0, perturbed classification 1.0, negative localization 1.0. The teacher probabilities are detached.

## Experiment variants

| CLI | MLR | Statistics | Spatial perturbation | KL |
|---|---|---|---|---|
| resnet50 | No | none | none | No |
| mlr | Yes | none | none | No |
| mixstyle_cons | Yes | global | global valid cells | Yes |
| lpfs_nocons | Yes | context | unprotected | No |
| stats_only | Yes | context | global valid cells | Yes |
| protect_only | Yes | global | unprotected | Yes |
| random_protection | Yes | context of random area-matched mask | unprotected by random mask | Yes |
| ladg | Yes | context | lesion-protected | Yes |

All matched variants share the same source splits, class weights, annotation eligibility and training settings. Global stylization is a matched internal control, not a claimed verbatim reproduction of a published MixStyle implementation. Other model options remain present from v0.1 but are not validated results in the supplied archives.

## Evaluation

`ladg/metrics.py`, `ladg/engine.py`, `evaluate.py`: image-level metrics at fixed threshold 0.5, AUROC and average precision from continuous probabilities, Brier score and equal-total-image-weight-per-group macro-F1. Localization diagnostics: average the three interpolated sigmoid attention maps after intersecting valid pixels; compute peak hit in annotation union, energy ratio LAER and enrichment ratio LAC. These diagnostics are only available for annotated positives and are not object detection/segmentation metrics.

CATAS group-level metrics follow the two-level stem-then-group probability aggregation. This is not the image-level group-weighted F1. With eight provisional groups, bootstrap intervals are exploratory. Mean/SD across seeds characterize optimization variability on a fixed evaluation set, not independent population-level replication.
