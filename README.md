# StainFocus

**Heatmap-Guided High-Resolution Local Refinement for Multi-Phase Colposcopic CIN2+ Classification**

StainFocus scores an examination from the available photographs. A ResNet18 processes the whole image at 224 × 224. A supervised heatmap selects four patches from a 384 × 384 image. A separately trained segmentation path outlines clinically suspected regions.

## Where to start

| Paper experiment | Source under `02_src/` |
|---|---|
| Classifier, heatmap and contextual segmenter | [Networks](02_src/strong_core_v4/v4_dual.py), [attention](02_src/strong_core_v4/v4_model.py), [training](02_src/review_matched_v1/run.py) |
| Fold assignments and synchronized transforms | `colpo_v2/runtime.py`, `structural_followup_v5/v5_data.py`, `structural_followup_v7/v7_train.py` |
| ResNet50, DenseNet121, ROI channel, U-Net and U-Net++ | `deadline_baselines_v2` |
| ConvNeXt-Tiny and Swin-T | `modern_baseline_v032`, `swin_baseline_v033` |
| Heatmap control and component ablations | `deadline_roi_v1`, [component experiments](word_revision_v031/run_components.py) |
| Static MMTC-Net adaptation, frozen patch weighting and learned weighting | `attention_v034`, `attention_v036`, `attention_v038` |
| Final segmentation and compute profile | [Fusion and metrics](02_src/segmentation_v042/refit_report.py), [cost](02_src/segmentation_v042/cost.py) |
| Supplementary three-fold training comparison | `segmentation_fair_v046` |
| Public data, HuatuoGPT-Vision-2-27B and Qwen4-35B-A3B | `malhari_v1`, `foundation_reference_v1`, `qwen_reference_v035` |

Directory suffixes preserve imports and saved experiment paths. Use the entry points below. The shared training modules also contain helper routines for constructing individual networks.

## Environment and checks

Use Linux with a CUDA GPU for training. The Conda specification is a starting environment for the supervised models. Run from the repository root.

```bash
conda env create -f environment.yml
conda activate stainfocus
umask 077
mkdir -p 05_runs 06_reports/export
python test_models.py
python 02_src/review_matched_v1/test_contract.py
python 02_src/attention_v036/test_match.py
python 02_src/malhari_v1/test_malhari.py
```

These checks use synthetic tensors and require no clinical images. The first test exercises both networks and both DINOv2 feature decoder shapes with random weights.

## Data

Private images, annotations, case manifests, individual predictions and trained weights are excluded. The private analysis requires authorized access to the original cohort. Store CSVs under `01_data/manifests/`.

| File | Required fields |
|---|---|
| cases.csv | case_id, identity_key, binary_label (1 for CIN2+), fold (0 to 4) |
| images.csv | case_id, identity_key, image_id, phase (native, acetic or iodine), phase_index, cache_image_path, cache_mask_path |

Use local image and binary mask paths. Each group stays in one fold. The code checks 580 examinations, 524 groups and 1,044 photographs. The default case manifest digest protects the study split. For an authorized local copy with changed serialization, record the verified cases.csv SHA256 digest alone in `local_cases.sha256` beside the CSV. This does not change cohort size or group checks. A different cohort needs a separate split and an adapted loader.

## Private experiments

The test fold is f, the validation fold is (f+1) mod 5 and the other three folds supply initial training. Each run uses seeds 2026, 2027 and 2028. Keep the same checkout and inputs between stages.

```bash
set -e
for entry in 02_src/review_matched_v1/run.py 02_src/deadline_baselines_v2/run_baselines.py \
  02_src/modern_baseline_v032/run_modern.py 02_src/swin_baseline_v033/run_modern.py \
  02_src/deadline_roi_v1/run_roi.py word_revision_v031/run_components.py
do
  python "$entry" --smoke
  python "$entry"
done
```

The initial classifier gives AUROC 0.6005 on private data. The first segmenter produces the starting checkpoints for the final segmentation experiment.

### Final segmentation

```bash
s=02_src/segmentation_v042
python "$s/seg_data.py"
python "$s/test_segmentation.py"
python "$s/fetch.py"
python "$s/large_fetch.py"
python "$s/features.py"
python "$s/features.py" --large
python "$s/train_folds.py"
python "$s/train_folds.py" --large
python "$s/compare.py"
python "$s/evaluate.py"
python "$s/refit.py"
python "$s/refit_report.py" refit
python "$s/adapt.py"
python "$s/refit_report.py" adapt
python "$s/audit_final.py"
python "$s/cost.py"
```

The main segmentation values come from `05_runs/segmentation_v042/adapt_summary.json`. Both ResNet34 models receive three further epochs on the four non-test folds. The two additional decoders train for 15 epochs on those folds with frozen [DINOv2](https://github.com/facebookresearch/dinov2) ViT-B/14 and ViT-L/14 encoders at 448 × 448. Each prediction averages four orientations after reversing flips. The fusion weights are 0.50, 0.25 and 0.25. The mask threshold is 0.5.

| Method | Result key | Dice | IoU |
|---|---|---:|---:|
| ResNet34-U-Net | flip_core | 0.7688 | 0.6678 |
| Context alone | flip_full | 0.7703 | 0.6698 |
| StainFocus-Seg | refined | 0.7880 | 0.6926 |

For the supplementary comparison without the two frozen encoders, run `python 02_src/segmentation_fair_v046/run.py --smoke` followed by the same command with `--train`. This comparison uses only three training folds and four inference views for both methods.

### Malhari Dataset V1

Place the original 134-photo archive at `01_data/malhari_original.zip`. After duplicate removal, the analysis includes 132 photographs from 32 cases, with CIN1 versus CIN2 or CIN3. The within-dataset run uses case-level folds. External evaluation uses the frozen private classifiers and needs their checkpoints.

```bash
m=02_src/malhari_v1
python "$m/prepare.py"
python "$m/run_experiments.py" cv --smoke
python "$m/run_experiments.py" cv
python "$m/run_experiments.py" external --smoke
python "$m/run_experiments.py" external
python word_revision_v031/evaluate_transfer_subgroups.py
```

The frozen StainFocus classifier achieved AUROC 0.7989. Malhari has no phase metadata or segmentation masks in this release.

### Optional reference models

The vision-language scripts are separate from supervised training. HuatuoGPT requires a separate Transformers environment with Accelerate and bitsandbytes. The model revision, prompt and quantization settings are in [the reference protocol](02_src/foundation_reference_v1/protocol.json). The Qwen inference client sends image content to a remote endpoint. Use only inputs approved for that service. No endpoint credentials are distributed.
