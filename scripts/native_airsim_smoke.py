"""Read-only AirSim RGB/depth smoke check; does not move the vehicle."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import airsim
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--vehicle", default="")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(__file__).resolve().parents[1] / "output" / "native-smoke" / stamp
    output.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "camera": args.camera, "port": args.port,
              "vehicle": args.vehicle, "output": str(output)}
    try:
        client = airsim.VehicleClient(ip="127.0.0.1", port=args.port, timeout_value=60)
        report["ping"] = client.ping()
        report["vehicles"] = client.listVehicles()
        requests = [airsim.ImageRequest(args.camera, airsim.ImageType.Scene, False, True),
                    airsim.ImageRequest(args.camera, airsim.ImageType.DepthPlanar, True, False),
                    airsim.ImageRequest(args.camera, airsim.ImageType.DepthPerspective, True, False),
                    airsim.ImageRequest(args.camera, airsim.ImageType.DepthVis, False, True)]
        # The initial capture also lets Unreal initialize its camera render targets.
        client.simGetImages(requests, vehicle_name=args.vehicle)
        responses = client.simGetImages(requests, vehicle_name=args.vehicle)
        if len(responses) != 4:
            raise RuntimeError(f"Expected 4 image responses, received {len(responses)}")
        report["images"] = {}
        for name, response in zip(("rgb", "depth_planar", "depth_perspective", "depth_vis"), responses):
            if response.width <= 0 or response.height <= 0 or response.message:
                raise RuntimeError(f"{name}: {response.message or 'empty image'}")
            stats = {"width": response.width, "height": response.height}
            if name in ("rgb", "depth_vis"):
                raw = bytes(response.image_data_uint8)
                (output / f"{name}.png").write_bytes(raw)
                pixels = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if pixels is None:
                    raise RuntimeError("Cannot decode RGB PNG")
                stats["unique_colors"] = int(np.unique(pixels.reshape(-1, 3), axis=0).shape[0])
                stats["channel_std"] = pixels.std(axis=(0, 1)).tolist()
                if name == "rgb":
                    stats["passed"] = stats["unique_colors"] > 100 and max(stats["channel_std"]) > 1
                else:
                    # Match this repository's env_1/env_7 preprocessing; this is
                    # a normalized 8-bit observation, not validated metric depth.
                    normalized = pixels[:, :, 1].astype(np.float32) / 255
                    np.save(output / "depth_vis_normalized.npy", normalized)
                    stats["unique_gray_values"] = int(np.unique(pixels[:, :, 1]).size)
                    stats["passed"] = stats["unique_gray_values"] > 10 and float(normalized.std()) > 0.01
                    stats["representation"] = "8-bit green channel / 255; env_1/env_7 observation"
            else:
                depth = np.asarray(response.image_data_float, dtype=np.float32).reshape(response.height, response.width)
                np.save(output / f"{name}.npy", depth)
                valid = depth[np.isfinite(depth) & (depth > 0)]
                stats["positive_finite_fraction"] = float(valid.size / depth.size)
                if valid.size:
                    stats["min"] = float(valid.min())
                    stats["max"] = float(valid.max())
                    stats["percentiles_5_50_95"] = np.percentile(valid, [5, 50, 95]).tolist()
                    stats["unique_values"] = int(np.unique(valid).size)
                    stats["fraction_equal_one"] = float(np.mean(depth == 1.0))
                    stats["passed"] = stats["unique_values"] > 100 and stats["max"] - stats["min"] > 0.01
                    if stats["max"] <= 1.0 and stats["fraction_equal_one"] > 0.5:
                        stats["passed"] = False
                        stats["warning"] = "Depth appears capped at 1.0; metric depth needs further validation."
                else:
                    stats["passed"] = False
            report["images"][name] = stats
        report["passed"] = bool(report["ping"] and all(s["passed"] for s in report["images"].values()))
        report["env1_rgb_depthvis_nonconstant"] = bool(report["images"]["rgb"]["passed"] and report["images"]["depth_vis"]["passed"])
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
