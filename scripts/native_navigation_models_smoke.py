"""Check SAM+DINO segmentation and CLIP inference on a local scene image."""
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
from PIL import Image
import torch


def main():
    report = {"passed": False}
    image = np.asarray(Image.open(ROOT / "output/native-smoke/20261201T094644Z/rgb.png").convert("RGB"))
    start = time.perf_counter()
    try:
        from external.Grounded_Sam_Lite.grounded_sam_api import GroundedSam
        torch.cuda.reset_peak_memory_stats()
        model = GroundedSam(
            dino_checkpoint_path="external/Grounded_Sam_Lite/weights/groundingdino_swint_ogc.pth",
            sam_checkpoint_path="external/Grounded_Sam_Lite/weights/sam_vit_h_4b8939.pth")
        mask, found = model.greedy_mask_predict(image, "building . road . tree .")
        mask = np.asarray(mask)
        if not found or mask.shape != image.shape[:2] or not mask.any():
            raise RuntimeError("SAM+DINO did not return a nonempty image-sized mask")
        report["segmentation"] = {"mask_pixels": int(mask.sum()), "shape": list(mask.shape),
                                  "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        import clip
        torch.cuda.reset_peak_memory_stats()
        model, transform = clip.load("ViT-L/14", device="cuda",
            download_root=str(ROOT / "external/Grounded_Sam_Lite/weights/clip"))
        with torch.no_grad():
            visual = model.encode_image(transform(Image.fromarray(image)).unsqueeze(0).cuda())
            text = model.encode_text(clip.tokenize(["a city street", "a kitchen"]).cuda())
        if not torch.isfinite(visual).all() or not torch.isfinite(text).all():
            raise RuntimeError("CLIP returned non-finite features")
        report["clip"] = {"image_feature_shape": list(visual.shape), "text_feature_shape": list(text.shape),
                          "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}
        report.update(passed=True, elapsed_seconds=time.perf_counter() - start)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    (ROOT / "output/data-setup/navigation-model-smoke.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
