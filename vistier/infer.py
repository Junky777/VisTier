"""Command-line interface for processing one deidentified fetal cardiac sweep."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", type=Path, required=True, help="Input sweep in the five-view acquisition order."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Directory with manifest.json and the inference safetensors.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New or empty directory for predictions.json and five PNGs.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Default: CUDA if available, otherwise CPU.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="JSON with device (auto, cuda or cpu) and visual_batch_size; default batch size 8.",
    )
    parser.add_argument(
        "--mstcn-source",
        type=Path,
        help="MS-TCN++ model.py or its checkout. Default: WEIGHTS/model.py.",
    )
    parser.add_argument(
        "--fetalclip",
        type=Path,
        help="Original FetalCLIP model file. Default: WEIGHTS/FetalCLIP_weights.pt.",
    )
    args = parser.parse_args(argv)
    import cv2
    import torch
    from .inference import load_pipeline, save_predictions

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    settings = json.loads(args.config.read_bytes()) if args.config else {}
    if not isinstance(settings, dict) or set(settings) - {"device", "visual_batch_size"}:
        parser.error("Unsupported inference configuration")
    device = args.device or settings.get("device", "auto")
    batch = settings.get("visual_batch_size", 8)
    if device not in ("auto", "cpu", "cuda") or type(batch) is not int or batch < 1:
        parser.error("Expected device auto/cpu/cuda and a positive integer visual_batch_size")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = load_pipeline(
        args.weights,
        device=device,
        mstcn_source=args.mstcn_source,
        fetalclip=args.fetalclip,
        batch_size=batch,
    )
    prediction, images = pipeline.predict(args.video)
    save_predictions(args.output, prediction, images)
    print(f"Wrote five intervals and five representative frames to {args.output}")


if __name__ == "__main__":
    main()
