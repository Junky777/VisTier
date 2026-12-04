# Preparing training caches

Use a manifest with patient-disjoint training and validation groups as described in the [training guide](training.md#sweeps-and-annotations). Video and reference-image paths are relative to that manifest unless absolute. Source frame numbers begin at zero. Spatial annotations use coordinates normalized to the original reference image. If annotated reference images are provided separately, list them in view order in `reference_images`; otherwise the loader decodes the five indicated source frames. Always use de-identified images in the same orientation as the video.

Prepare each stage **before** running its fit. Later caches require the fitted upstream predictors; fitting commands and model selection are described in [training](training.md#fits-and-model-selection). The examples use `manifest.json`, a local `cache/` directory and one checkpoint per stage under `fits/`. Use the FetalCLIP file specified in the [README](../README.md).

```bash
python -m vistier.training.prepare_cache convnext --manifest manifest.json --cache cache
python -m vistier.training.prepare_cache fetal --manifest manifest.json --cache cache --fetalclip weights/FetalCLIP_weights.pt
# After fitting convnext
python -m vistier.training.prepare_cache parent --manifest manifest.json --cache cache --parent-encoder fits/convnext/best.pt
# After fitting parent
python -m vistier.training.prepare_cache landmark --manifest manifest.json --cache cache --fetalclip weights/FetalCLIP_weights.pt --parent-encoder fits/convnext/best.pt --parent-region fits/parent/best.pt
# After fitting fetal
python -m vistier.training.prepare_cache locator --manifest manifest.json --cache cache --fetalclip weights/FetalCLIP_weights.pt --fetal-region fits/fetal/best.pt
```

ConvNeXt adaptation uses regularly sampled frames and the five source reference frames. Its integer-frame class labels include both annotated endpoints. If earlier annotations were used for this adaptation, provide the optional `convnext_intervals` and `convnext_reference` fields with the same shapes and frame units as `intervals` and `reference`. The temporal localizer uses the recorded continuous times and a half-open interval instead. Only the training fold requires spatial annotations for the parent-region and landmark fits.

## Ranker candidates

After fitting the landmark head and generating the training and validation windows, run the [candidate importer](training.md#predicted-windows-and-candidate-frames). Obtain the original `model.safetensors` from the [pinned timm DINOv2 checkpoint](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/tree/4610ca143709d58a633b6397a74412c2c3842454) for the validation similarity calculation. Then run:

```bash
python -m vistier.training.prepare_cache ranker --manifest manifest.json --cache cache --candidates candidates.csv --fetalclip weights/FetalCLIP_weights.pt --parent-encoder fits/convnext/best.pt --parent-region fits/parent/best.pt --landmark fits/landmark/best.pt --dino-checkpoint weights/dino/model.safetensors
```

The scorer compares each validation candidate to the clinician's reference for that view. DINOv2 is used during checkpoint selection; video inference requires only the six VisTier components, FetalCLIP and MS-TCN++. Each cache file belongs to one sweep. Use a fresh cache directory when you change source annotations, windows or supply different upstream weights. Pass `--replace` to rebuild an existing stage.
