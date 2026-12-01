"""Check metric depth geometry; optional cube calibration changes only a test scene."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import uuid

import airsim
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=41452)
    parser.add_argument("--calibrate", action="store_true",
                        help="Spawn a temporary cube and set camera pitch to zero, then restore settings.")
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / "output/depth-validation" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "port": args.port, "output": str(output)}
    client = airsim.VehicleClient(port=args.port, timeout_value=45)
    camera, vehicle = "front_0", "Drone_1"
    requests = [airsim.ImageRequest(camera, t, True, False) for t in (1, 2, 3)]

    def capture():
        responses = client.simGetImages(requests, vehicle_name=vehicle)
        return [np.asarray(r.image_data_float, dtype=np.float32).reshape(r.height, r.width) for r in responses]

    try:
        if not client.ping() or vehicle not in client.listVehicles():
            raise RuntimeError("Expected Drone_1 test scene")
        capture()
        planar, perspective, vis = capture()
        for name, data in (("planar", planar), ("perspective", perspective), ("depth_vis", vis)):
            np.save(output / f"{name}.npy", data)
        height, width = planar.shape
        fov = client.simGetCameraInfo(camera, vehicle).fov
        focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
        y, x = np.mgrid[:height, :width]
        expected_ratio = np.sqrt(1 + ((x + 0.5 - width / 2) / focal)**2 + ((y + 0.5 - height / 2) / focal)**2)
        mask = (planar > 1) & (planar < 500) & (perspective > 1) & (perspective < 800)
        if mask.sum() < 100:
            raise RuntimeError("Insufficient non-saturated geometry pixels")
        errors = np.abs(perspective[mask] / planar[mask] - expected_ratio[mask]) / expected_ratio[mask]
        report["geometry"] = {
            "valid_pixels": int(mask.sum()),
            "relative_error_50_95_99_max": np.percentile(errors, [50, 95, 99, 100]).tolist(),
            "planar_range_m": [float(planar.min()), float(planar.max())],
            "perspective_range_m": [float(perspective.min()), float(perspective.max())],
        }
        report["passed"] = float(np.percentile(errors, 99)) < 0.01
        if args.calibrate:
            # Intended for the independent scene using native_airsim_settings.json.
            # The original camera's configured relative pitch is -10 degrees.
            settings = json.loads(client.getSettingsString())
            config = settings["Vehicles"][vehicle]["Cameras"][camera]
            restore = airsim.Pose(
                airsim.Vector3r(config.get("X", 0), config.get("Y", 0), config.get("Z", 0)),
                airsim.to_quaternion(*[np.deg2rad(config.get(k, 0)) for k in ("Pitch", "Roll", "Yaw")]),
            )
            name = None
            try:
                client.simSetCameraPose(camera, airsim.Pose(), vehicle_name=vehicle)
                info = client.simGetCameraInfo(camera, vehicle)
                # Camera/vehicle poses use the vehicle's local NED origin;
                # spawned actors use global NED (the configured Z=-10 differs).
                local_vehicle = client.simGetVehiclePose(vehicle).position
                global_vehicle = client.simGetObjectPose(vehicle).position
                position = info.pose.position + global_vehicle - local_vehicle
                # A standard Unreal Cube is one metre wide before scaling.
                name = client.simSpawnObject("CityNavDepthCalibration_" + uuid.uuid4().hex[:8], "Cube",
                    airsim.Pose(airsim.Vector3r(position.x_val + 5, position.y_val, position.z_val)),
                    airsim.Vector3r(0.1, 10, 10), physics_enabled=False)
                if not name:
                    raise RuntimeError("Failed to spawn calibration cube")
                report["calibration"] = []
                for distance in (5, 10, 20):
                    pose = airsim.Pose(airsim.Vector3r(position.x_val + distance, position.y_val, position.z_val))
                    if not client.simSetObjectPose(name, pose, teleport=True):
                        raise RuntimeError("Could not move calibration cube")
                    capture()
                    depth, _, _ = capture()
                    h, w = depth.shape
                    measured = float(np.median(depth[h//2-4:h//2+4, w//2-4:w//2+4]))
                    expected = distance - 0.05
                    report["calibration"].append({"expected_front_face_m": expected,
                        "measured_planar_m": measured, "absolute_error_m": abs(measured - expected)})
                report["passed"] = report["passed"] and all(x["absolute_error_m"] < 0.05 for x in report["calibration"])
            finally:
                if name:
                    client.simDestroyObject(name)
                client.simSetCameraPose(camera, restore, vehicle_name=vehicle)
    except Exception as error:
        report["passed"] = False
        report["error"] = f"{type(error).__name__}: {error}"
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
