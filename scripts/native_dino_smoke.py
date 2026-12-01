"""Validate the CUDA extension and run GroundingDINO on a local image offline."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import torch


def check_extension():
    from groundingdino.models.GroundingDINO.ms_deform_attn import (
        MultiScaleDeformableAttnFunction,
        multi_scale_deformable_attn_pytorch,
    )
    torch.manual_seed(42)
    shapes = torch.tensor([[2, 2], [1, 1]], device="cuda", dtype=torch.long)
    starts = torch.tensor([0, 4], device="cuda", dtype=torch.long)
    value = torch.randn(1, 5, 2, 4, device="cuda", requires_grad=True)
    locations = torch.rand(1, 3, 2, 2, 2, 2, device="cuda", requires_grad=True)
    weights = torch.rand(1, 3, 2, 2, 2, device="cuda", requires_grad=True)
    actual = MultiScaleDeformableAttnFunction.apply(value, shapes, starts, locations, weights, 64)
    reference = multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
    gradient = torch.randn_like(actual).contiguous()
    inputs = (value, locations, weights)
    actual_grads = torch.autograd.grad(actual, inputs, gradient)
    reference_grads = torch.autograd.grad(reference, inputs, gradient)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad, rtol=1e-4, atol=1e-5)
    return {"forward_and_backward": "passed", "max_forward_error": float((actual - reference).abs().max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", default="tree . building . road .")
    parser.add_argument("--box-threshold", type=float, default=0.3)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    image_path = args.image.resolve()
    os.chdir(root)
    output = root / "output/native-dino" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "image": str(image_path), "prompt": args.prompt,
              "offline": True, "torch": torch.__version__}
    try:
        report["gpu"] = torch.cuda.get_device_name(0)
        report["extension"] = check_extension()
        from groundingdino.util.inference import load_image, load_model, predict
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        model = load_model(
            "external/Grounded_Sam_Lite/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            "external/Grounded_Sam_Lite/weights/groundingdino_swint_ogc.pth",
        )
        image, tensor = load_image(str(image_path))
        boxes, scores, phrases = predict(model, tensor, args.prompt, args.box_threshold, 0.25)
        torch.cuda.synchronize()
        if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite detections")
        report["load_and_inference_seconds"] = time.perf_counter() - begin
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
        report["detections"] = [{"label": phrase, "score": float(score), "box_cxcywh_normalized": box.tolist()}
                                for box, score, phrase in zip(boxes, scores, phrases)]
        annotated = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        for box, score, phrase in zip(boxes.tolist(), scores.tolist(), phrases):
            cx, cy, w, h = box
            x1, y1 = int((cx - w / 2) * width), int((cy - h / 2) * height)
            x2, y2 = int((cx + w / 2) * width), int((cy + h / 2) * height)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(annotated, f"{phrase} {score:.2f}", (max(0, x1), max(12, y1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        if not cv2.imwrite(str(output / "detections.png"), annotated):
            raise RuntimeError("Could not save annotated image")
        report["passed"] = len(boxes) > 0
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    report["output"] = str(output)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
