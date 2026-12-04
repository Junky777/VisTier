# VisTier

VisTier locates five standard views in an ordered fetal cardiac ultrasound sweep and selects a representative frame from each interval. It first combines a whole-frame embedding with features from the fetal region. Within each predicted interval, it ranks the candidate frames using the surrounding anatomical region and landmarks specific to that view.

The expected order is abdominal (ABD), four-chamber (4CH), left ventricular outflow tract (LVOT), right ventricular outflow tract (RVOT) and three-vessel-and-trachea (3VT). The decoder assigns all five intervals. Use sweeps that contain all five views in this order.

## Installation

From the repository root, create a Python 3.11 environment and install the package:

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

For GPU inference, install the PyTorch build that matches your driver before installing VisTier. The reported benchmark used PyTorch 2.9.1, torchvision 0.24.1 and CUDA 12.6. The inference command also accepts `--device cpu`. See [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

## Run on one sweep

Obtain the VisTier inference bundle from the authors during peer review or export one from your own fitted models. The authors plan to release the study weights upon publication. Extract the bundle so that `weights/manifest.json` and its six `.safetensors` files are in the same directory. Separately obtain `FetalCLIP_weights.pt` from the [pinned FetalCLIP release](https://huggingface.co/numansaeed/fetalclip-model/tree/2c02ad7b3eea314a328c5ebe5b81be4ef3a4d5db) and place it in `weights/`.

Fetch the pinned MS-TCN++ implementation, then give VisTier a local de-identified ultrasound video and a new output directory:

```bash
python scripts/fetch_mstcn.py --output external/MS-TCN2
python -m vistier.infer --video sweep.mp4 --weights weights --mstcn-source external/MS-TCN2 --output predictions/sweep
```

The output contains `predictions.json` and five full-resolution PNG files. For each view, the JSON records the interval endpoints, the selected zero-based source frame number, its time in seconds, its ranking score and the number of candidate frames. The score orders candidates within the predicted view. Clinical acceptability was assessed separately by a blinded reader in the study.

## Train on your own data

1. Describe the patient split, videos, interval labels, representative frames and spatial annotations in a local manifest. See [data and feature preparation](docs/preparing-data.md).
2. Fit the spatial predictors, temporal localizer and frame ranker using the [training instructions](docs/training.md). The published ranker used training windows predicted out of fold by BaFormer. The training guide describes the input format for these predictions and how to generate windows with a VisTier locator as an alternative.
3. Convert the six selected checkpoints into a portable inference bundle with `scripts/prepare_inference_weights.py`. The training guide includes the complete command.

The [synthetic installation check](docs/training.md#check-the-installation-with-synthetic-data) runs without access to patient data. Clinical videos, annotations and patient-specific feature caches are held by the participating institutions.

## External software and weights

- [FetalCLIP](https://github.com/BioMedIA-MBZUAI/FetalCLIP) supplies the frozen ViT-L/14 image encoder. Obtain the checkpoint from the authors under the terms on their model card.
- [MS-TCN++](https://github.com/sj-li/MS-TCN2/tree/9d31fb3c23467b9ce3030d43b6d33a96869b6422) provides the temporal network. The download script checks the upstream model file and includes its license alongside it.
- [timm](https://github.com/huggingface/pytorch-image-models) supplies ConvNeXt-Tiny. The ranker uses [DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/tree/4610ca143709d58a633b6397a74412c2c3842454) for validation checkpoint selection.
