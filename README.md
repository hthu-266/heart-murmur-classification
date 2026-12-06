# Heart Murmur Classification with Deep Learning

Research project on three-class heart murmur classification using phonocardiogram (PCG) Log-Mel spectrogram crops, a 2D CNN, patient-level aggregation, metadata fusion, and explainable AI.

**Status:** Archived experiment / portfolio review draft. All reported metrics and plots are taken from saved notebook outputs, not newly generated. No clinical use is intended.

## Highlights

- 942 patients, 3,163 recordings and 21,907 preprocessed crops in the original manifest.
- Patient-stratified 70/15/15 split, avoiding overlap between patients in different sets.
- Lightweight PyTorch CNN with class-weighted loss, spectrogram augmentation and early stopping.
- Crop-to-recording-to-patient aggregation and validation-based threshold tuning.
- CNN–MLP fusion experiment with a 35-dimensional metadata vector; probability blending as an exploratory extension.
- Local explanations using occlusion sensitivity and SHAP GradientExplainer.

## Architecture

```mermaid
flowchart LR
  A[Precomputed Log-Mel crops] --> B[2D CNN: 32 / 64 / 128 channels]
  B --> C[Audio-only classifier]
  B --> D[64-d audio embedding]
  E[Patient metadata] --> F[32-d MLP embedding]
  D --> G[Concatenate: 96-d]
  F --> G
  G --> H[Fusion classifier]
  C --> I[Crop to recording to patient]
  H --> I
  I --> J[Present / Unknown / Absent]
```

The notebook consumes precomputed features rather than implementing raw PCG preprocessing. The fusion experiment loads a pretrained audio backbone and fine-tunes it (`META_FREEZE_AUDIO_BRANCH=False`). Metadata preprocessing is fit using training patients in the supplied code.

## Data and evaluation protocol

| Split | Patients | Crops |
| --- | ---: | ---: |
| Train | 659 | 15,183 |
| Validation | 141 | 3,410 |
| Test | 142 | 3,314 |

The original notebook uses a labeled manifest (`preprocessing_manifest_labeled.csv`), precomputed `.npz` features and `training_data.csv`. Dataset origin, access conditions, preprocessing notebook and checkpoints are not included in the supplied files; these must be documented by the project team before release. No patient-level records, raw PCG or model weights are bundled here.

## Recorded patient-level results

| Model / decision rule | Split | Accuracy | Macro F1 | Macro AUROC | Weighted accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Audio-only / argmax | Validation | 86.52% | 79.41% | 94.06% | 89.22% |
| Metadata fusion / argmax | Validation | 84.40% | 73.91% | 93.18% | 80.67% |
| Audio-only / argmax | Test | 77.46% | 64.84% | 90.91% | 74.07% |
| Audio-only / validation threshold | Test | 80.99% | 67.08% | 90.91% | 74.44% |
| Metadata fusion / argmax | Test | 83.10% | 72.09% | 89.45% | 78.52% |
| Metadata fusion / validation threshold | Test | 78.17% | 68.70% | 89.45% | 77.41% |
| Probability blend (metadata alpha=0.80) | Exploratory test | 83.10% | 72.09% | 90.25% | 78.52% |

The audio-only argmax baseline had higher validation weighted accuracy than metadata fusion. The fusion test metrics are retrospective comparisons; they do not justify choosing a model based on test scores. The blending coefficient 0.80 was selected after viewing test performance, whereas the validation sweep selected 0.10 (tied weighted accuracy with 0.00 and 0.05). The 0.80 blend result is **exploratory, not independent test performance**. The original notebook also contains inconsistent checkpoint epoch references across saved outputs; this archive does not reconcile or reproduce them. See [full recorded metrics](patient_level_metrics.csv) for the original rounded values and source cell indices.

## Training curves (saved outputs)

| Audio-only CNN | Metadata fusion |
| --- | --- |
| ![Audio training loss](audio_training_loss.png) | ![Metadata training loss](metadata_training_loss.png) |
| ![Audio validation weighted accuracy](audio_validation_weighted_accuracy.png) | ![Metadata validation weighted accuracy](metadata_validation_weighted_accuracy.png) |

## Repository structure

```text
heart_murmur_portfolio.ipynb  # reading copy, outputs and record-level cells removed
                              # original training figures
patient_level_metrics.csv     # aggregate metrics transcribed from saved outputs
requirements.txt                     # preliminary dependency list
```

## Viewing and reproducibility

Open the notebook on GitHub or in a notebook viewer **without executing cells**. The review copy intentionally disables code execution by default and omits notebook outputs and record-level inspection/export cells. Do not use Run All. The separate original notebook backup retains every original cell and output.

A future reproduction requires the upstream feature-generation pipeline, access to the original dataset and manifest, the metadata table, and the relevant checkpoints or explicit authorization to train new models. The notebook configuration has been adapted for a separate data path and a new experiment directory; it is untested. Some sections rely on artifacts or state from earlier runs. `requirements.txt` is inferred from imports, not a tested environment lockfile. Do not assume the code is immediately runnable. No experiment was run while creating this repository draft.

## Attribution and release checklist

This draft describes the project as a whole. Confirm the team members, individual contributions, dataset provenance, reuse permissions, and checkpoint-sharing rights before public release. Do not add an open-source license until ownership and permissions are established. Individual clinical records and case-level XAI plots are intentionally not distributed.

**Disclaimer:** Educational/research use only; not a validated clinical diagnostic system.


## Group report and attribution

[Read the group research report](DAV_Group17.pdf). The report lists Huyen-Thu Ha as a coauthor alongside Dieu-My Nguyen, Xuan-Anh Vu, Minh-Khang Hong, Thanh-Hai Tran and Hanh-Trang Bui. Individual task assignments are not specified in the report.

The report identifies the PhysioNet Challenge 2022 dataset and reports a validation-selected blend with test accuracy 75.35% and weighted accuracy 77.41%. The notebook-derived table above records different experimental results. The relationship between these runs has not been established.
