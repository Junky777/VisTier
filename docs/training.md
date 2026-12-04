# Training VisTier on your own sweeps

VisTier fits the spatial predictors first and freezes them before fitting the temporal localizer and frame ranker. Each training command reads caches for **one** stage from `CACHE/STAGE/SWEEP_ID.npz` and saves a reloadable `best.pt` in a stage-specific output directory. Training and validation use separate patient groups. Do not include a test cohort in the training manifest.

## Sweeps and annotations

The manifest is a UTF-8 JSON object with a `cases` list. Supply one entry per sweep. Use stable anonymous identifiers.

| Field | Meaning |
|---|---|
| `id`, `patient` | Unique sweep ID and patient-group ID. Repeated sweeps from one patient share the latter. |
| `split`, `video` | `train` or `validation` and a local de-identified video path. The numerical fitting commands do not open videos. |
| `fps`, `frame_count` | Original source frame rate and number of frames. All frame numbers below are zero-based source frames. |
| `intervals`, `reference` | Five `[first_frame,last_frame]` pairs and five clinician-selected original frame numbers. The view order throughout is ABD, 4CH, LVOT, RVOT, 3VT. |
| `interval_seconds` | Five original `[start_s,end_s]` annotations. Preserve recorded times here if available. Otherwise the endpoints are computed as the corresponding source frame numbers divided by `fps`. Temporal labels use `start_s <= frame/fps < end_s` and all other frames are labeled Other (5). |
| `annotations`, `absent` | Five lists of drawn structures and five lists of explicitly absent structure slots, all on the reference images. Each drawing has a `slot`, `geometry` (`rect` or `ellipse`) and normalized native-image `box: [left,top,width,height]`. An omitted structure is unlabeled unless listed in `absent`. |
| `reference_images`, `stratum` | Optional original annotated reference stills (one path per view), and an optional stratification label for the five training folds. |

| View | Slots in the full image | Parent for ranking | Landmarks |
|---|---|---|---|
| ABD | 0 fetal region, 1 stomach, 2 inferior vena cava, 3 abdominal aorta | 0 | 1, 2, 3 |
| 4CH | 4 fetal region, 5 heart, 6 cardiac crux | 5 | 6 |
| LVOT | 7 fetal region, 8 heart, 9 aorta | 8 | 9 |
| RVOT | 10 fetal region, 11 heart, 12 pulmonary valve | 11 | 12 |
| 3VT | 13 fetal region, 14 three-vessel region | 13 | 14 |

Use the same geometry for the de-identified video and the annotations. The regular grid rounds times `0, 0.1, 0.2, ...` seconds to the nearest source frame using NumPy rounding and removes duplicate or out-of-range indices. The localization head uses one class-independent fetal rectangle. Ranking uses the view-dependent fetal or heart region predicted by a separate ConvNeXt head.

## Fits and model selection

See [Preparing videos, annotations and feature caches](preparing-data.md) for the raw-video workflow.

Run from the repository root or pass `--config` with the path to [training.json](../configs/training.json). Cache each stage after fitting its prerequisites. Run the first four fits once. Repeat the locator and ranker for each desired seed and use different output directories. The study used 20261012, 20261013 and 20261014 for those two fits.

```bash
python -m vistier.training convnext --manifest manifest.json --cache cache --output fits/convnext
python -m vistier.training fetal --manifest manifest.json --cache cache --output fits/fetal
python -m vistier.training parent --manifest manifest.json --cache cache --output fits/parent
python -m vistier.training landmark --manifest manifest.json --cache cache --output fits/landmark
python -m vistier.training locator --manifest manifest.json --cache cache --output fits/locator-1 --mstcn-source /path/to/MS-TCN2/model.py --seed 20261012
python -m vistier.training ranker --manifest manifest.json --cache cache --output fits/ranker-1 --candidates candidates.csv --seed 20261012
```

| Stage | Trainable inputs and supervision | Selected checkpoint |
|---|---|---|
| `convnext` | Adapt ImageNet-initialized ConvNeXt-Tiny to five views and Other using cross-entropy. Within each sweep sample up to four regular frames per class and add the five reference images. AdamW, learning rate 0.00005, 20 epochs. | Highest six-class frame macro-F1 on validation sweeps. The frozen second and third stage feature maps feed the parent-region head. |
| `fetal` | A 16 × 16 head takes frozen full-frame FetalCLIP patch features. Train it to predict fractional fetal-rectangle coverage with binary cross-entropy plus soft Dice. AdamW, 0.0003, batch of 20 images. | Highest validation IoU of the predicted native crop, including enlargement and fallback, against the clinician's rectangle. |
| `parent` | Predict 15 maps on a 28 × 28 grid from fixed ConvNeXt feature maps. Train on soft rectangles/ellipses and known absences using binary cross-entropy plus soft Dice over labeled channels. AdamW, 0.001, six sweeps per batch. | Fixed final epoch 30. |
| `landmark` | Predict 15 maps from frozen FetalCLIP tokens on each automatically predicted parent crop. The targets are patch coverage within that crop. Omit unavailable or out-of-crop positives, retain documented negatives in valid crops. AdamW, 0.0003, one sweep per update. | Fixed final epoch 12. The ranker reads seven landmark channels across the five views. |
| `locator` | Jointly train the CTF adapter and MS-TCN++ network. Each temporal stage uses cross-entropy plus truncated log-probability smoothing. Training-only terms supervise attention coverage on the annotated reference frames and cross-patient view consistency on the sampled sweep. Their weights reach 0.10 and 0.05 over five epochs. Adam at 0.0005 for the temporal network and 0.0003 for the adapter and auxiliary projection. | Highest validation mean tIoU across the five ordered view predictions. |
| `ranker` | Within each training sweep/view bag, use the observed original frame as the single listwise target. The score logits for this loss are sigmoid outputs divided by 0.1. Average over eligible views, then over sweeps. Frozen vision and intervals, AdamW at 0.0003, eight sweeps per batch. | Highest average full-frame DINOv2 similarity to the clinician's reference for selections in fixed validation intervals. The initial checkpoint is eligible. |

The full temporal network requires the separately obtained MS-TCN++ source pinned by the inference code. `--mstcn-source` accepts the file or its directory. The ConvNeXt classifier uses the timm weights identifier `convnext_tiny.fb_in22k_ft_in1k`; the `--random-convnext` switch is only for an offline installation check. Full-frame and crop FetalCLIP weights remain frozen throughout. The code, public pretrained weights and a suitable local dataset are separate inputs. The private study patients, clinical annotations, original fold checkpoints and patient-specific caches are not distributed.

## Predicted windows and candidate frames

Fit the training proposal generator on five patient-disjoint folds. Install `scikit-learn` for the optional fold-planning command. The study stratified training sweeps by acquisition period and scanner category (GE Voluson E10 versus other scanners). Supply the corresponding `stratum` value when available. Patients with multiple sweeps must stay together. The study generated training windows with a separate BaFormer-based pipeline using five fits of 50 epochs and snapshots from epochs 40, 45 and 50. Its trained checkpoints and private predictions are external inputs. To use a different proposer, record its identity and report that choice.

```bash
python -m vistier.training.folds --manifest manifest.json --output folds.json
# Fit the five proposal models and a fixed validation locator, then record their IDs in folds.json.
python -m vistier.training.candidates --manifest manifest.json --folds folds.json --windows windows.csv --output candidates.csv
```

The fold plan lists `fit_patients`, `held_out_patients` and `model_id` for each training fold, with a separate `validation` entry for the fixed validation locator fitted on all training patients. Record the actual fitted model identifiers, for example the digest of each model or snapshot manifest. The candidate importer checks that training patient partitions are complete and disjoint, each training patient is held out exactly once, and every sweep/view prediction matches its declared model and fold. An externally supplied declaration must correspond to the training that was actually performed.

`windows.csv` has columns `id,view,fold,model_id,start_frame,end_frame,start_s,end_s`. Supply one prediction per sweep/view, including windows that miss the reference. Use view integers 0–4, a training fold ID 0–4 or the literal `validation`, native frame bounds inclusive and continuous times in seconds. For training the reference is eligible only when its original frame number lies in the predicted frame bounds. The bag then contains that reference and up to eight evenly spaced, distinct regular-grid alternatives. For validation all regular-grid frames whose centers lie inside the continuous predicted window are retained, with no reference inserted. All ranker seeds use the same validation windows. Annotations enter validation only to score the resulting selections.

## Exporting VisTier proposal windows

Use the following command for the fixed validation windows, which the study generated with one VisTier locator fitted on the training set. It reads full-frame embeddings and fetal-crop tokens on the regular grid and applies the same ordered decoder as video inference. It does not read clinician reference frames or temporal labels from the feature cache.

```bash
python -m vistier.training.predict_windows --manifest manifest.json --fit-manifest manifest.json --folds folds.json --fold validation --cache cache --checkpoint fits/locator-1/best.pt --mstcn-source /path/to/MS-TCN2/model.py --output validation-windows.csv
```

By default `model_id` is the SHA-256 of the checkpoint. Record the printed ID in `folds.json` before merging predictions. If your plan uses a distinct human-readable model ID, pass `--model-id` and optionally enter the digest in its `checkpoint_sha256` field. `--fit-manifest` must be the exact manifest used to train the supplied locator. Its byte digest is checked against the saved checkpoint.

To investigate **VisTier-generated training proposals**, run a separate VisTier fit for each of the five folds. This changes the training-window method from the BaFormer-based procedure in the paper. Within each fold's `fit_patients`, assign some patient groups to checkpoint selection, label the remaining groups `train`, and omit that fold's held-out groups entirely from the fit manifest. Fit the fetal-region head and localizer using this fold-specific manifest. Generate the held-out sweeps' locator features using the same fold-specific fetal head. A supervised fetal head trained on all five folds would also have seen the held-out patients. The split checks validate the locator's recorded fit and selection manifest; users supplying precomputed feature caches must also verify their feature provenance.

Run the export with the master manifest, the fold-specific fit manifest, cache and checkpoint, and `--fold 0` (then 1–4). Combine the six CSVs with `python -m vistier.training.candidates --manifest manifest.json --folds folds.json --windows fold0.csv fold1.csv fold2.csv fold3.csv fold4.csv validation-windows.csv --output candidates.csv`. The published route can instead combine five externally generated BaFormer prediction files with the VisTier validation file.

## Cache layout

Each `.npz` contains numerical arrays only. Use float16 or float32 for features, float32 in [0,1] for spatial targets, integer source frames and view labels, and Boolean validity flags. N denotes the number of retained candidate/view pairs, T the length of the 10 Hz grid and R the five views. A sweep can have no eligible ranker training views; supply arrays with zero rows. Do not load test cases into the training output directory.

| Stage | Per-sweep arrays |
|---|---|
| convnext | `rgb[T,224,224,3]` uint8 RGB, `labels[T]`, `reference_rgb[5,224,224,3]`. The validation classifier reads all regular frames. |
| fetal | `tokens[R,256,1024]`, `target[R,16,16]`, `boxes[R,4]` normalized native xyxy, `image_hw[R,2]` in native height, width order (or a shared `[2]` when all references have the same size). |
| parent | `fine[R,192,28,28]`, `coarse[R,384,14,14]`, `target[R,15,28,28]`, `valid[R,15]`. This stage only reads training sweeps. |
| landmark | `tokens[R,256,1024]`, `target[R,15,16,16]`, `valid[R,15]`. This stage only reads training sweeps. |
| locator | `global_features[T,768]`, `tokens[T,256,1024]` from the predicted fetal crops, `frames[T]`, `labels[T]`. **Training only:** `ref_tokens[R,256,1024]`, `ac_target[R,3,16,16]` (each visible landmark normalized by its maximum), `ac_valid[R,3]`. |
| ranker | In candidate CSV order: `global_features[N,768]`, `parent_mean[N,1024]`, `landmark_cells[N,3,4,1024]`, `peak_probs[N,3]`, `parent_valid[N]`, `view[N]`, `frame[N]`, `observed[N]`. For validation also supply `dino[N]`, the full-frame DINOv2-S/14 cosine similarity for each candidate and the same view's clinician reference. These scores are used only for checkpoint selection. |

`best.pt` contains the selected model state, stage, epoch and the SHA-256 of the training manifest. `last.pt` is for local recovery; for the locator it also contains the training-only projection and per-sweep embedding memory. Keep this file and the clinical caches private. To resume after a completed epoch, repeat the original command with `--resume`. Use a new directory for a different configuration or cache. On a new cohort the results depend on its labels, folds, predictions, random seeds and execution environment.

## Export inference weights

The six selected checkpoints can be converted to the inference-only format after fitting. For the ConvNeXt classifier, the exporter keeps only the three stages needed by the parent head.

```bash
python scripts/prepare_inference_weights.py --out inference-weights --mstcn-source /path/to/MS-TCN2/model.py --fetal-region fits/fetal/best.pt --parent-encoder fits/convnext/best.pt --parent-region fits/parent/best.pt --landmark fits/landmark/best.pt --locator fits/locator-1/best.pt --ranker fits/ranker-1/best.pt
```

## Check the installation with synthetic data

```bash
python -m vistier.training.smoke synthetic
python -m vistier.training fetal --manifest synthetic/manifest.json --cache synthetic/cache --output synthetic/fetal --device cpu --epochs 1
python -m vistier.training ranker --manifest synthetic/manifest.json --cache synthetic/cache --output synthetic/ranker --candidates synthetic/candidates.csv --device cpu --epochs 1
```

The generator also writes a six-sweep fold example for testing the candidate importer. The two-sweep cache is deliberately small. Synthetic DINO values and image features exercise the software interface and have no performance interpretation.

