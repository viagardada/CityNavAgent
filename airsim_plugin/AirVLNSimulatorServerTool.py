import argparse
import socket
import airsim
import threading
import msgpackrpc
from pathlib import Path
import glob
import time
import os
import json
import sys
import subprocess
import errno
import signal
import copy


AIRSIM_SETTINGS_TEMPLATE = {
    "SeeDocsAt": "https://github.com/Microsoft/AirSim/blob/master/docs/settings.md",
    "SettingsVersion": 1.2,
    "SimMode": "ComputerVision", # ComputerVision / Multirotor
    "ViewMode": "NoDisplay", # Fpv / NoDisplay
    "ClockSpeed": 1,
    # "LocalHostIp": "127.0.0.1",
    # "ApiServerPort": 10000,
    "CameraDefaults": {
        "CaptureSettings": [
            {
                "ImageType": 0,
                "Width": 512,
                "Height": 512,
                "FOV_Degrees": 90,
                "AutoExposureMaxBrightness": 1,
                "AutoExposureMinBrightness": 0.03
            },
            {
                "ImageType": 2,
                "Width": 512,
                "Height": 512,
                "FOV_Degrees": 90,
                "AutoExposureMaxBrightness": 1,
                "AutoExposureMinBrightness": 0.03
            },
            {
                "ImageType": 3,
                "Width": 512,
                "Height": 512,
                "FOV_Degrees": 90,
                "AutoExposureMaxBrightness": 1,
                "AutoExposureMinBrightness": 0.03
            }
        ],
        "X": 0,
        "Y": 0,
        "Z": 0,
        "Pitch": 0,
        "Roll": 0,
        "Yaw": 0
    },
    "Recording": {
        "RecordInterval": 0.001,
        "Enabled": False,
        "Cameras": []
    },
    "SubWindows": [],
    "Vehicles": {}
}


def create_drones(drone_num_per_env=1, show_scene=False, uav_mode=False, image_width=512, image_height=512) -> dict:
    img_height = image_height
    img_width = image_width
    FOV = 90

    print("drone created!")

    airsim_settings = copy.deepcopy(AIRSIM_SETTINGS_TEMPLATE)

    if show_scene == True:
        airsim_settings['ViewMode'] = 'Fpv'
    else:
        airsim_settings['ViewMode'] = 'NoDisplay'

    if uav_mode == True:
        airsim_settings['SimMode'] = 'Multirotor'
        airsim_settings['PhysicsEngineName'] = 'ExternalPhysicsEngine'
    else:
        airsim_settings['SimMode'] = 'ComputerVision'


    # create drone objects
    for i in range(drone_num_per_env):
        drone_name = 'Drone_' + str(i+1)

        airsim_settings['Vehicles'][str(drone_name)] = {}

        drone = {
            "VehicleType": "ComputerVision",
            "Cameras": {
                "front_0": {
                    "CaptureSettings": [
                        {
                            "ImageType": 0,
                            "Width": img_width,
                            "Height": img_height,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        },
                        {
                            "ImageType": 1,
                            "Width": img_width,
                            "Height": img_height,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        },
                        {
                            "ImageType": 2,
                            "Width": img_width,
                            "Height": img_height,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        },
                        {
                            "ImageType": 3,
                            "Width": img_width,
                            "Height": img_height,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        }
                    ],
                    "X": 0, "Y": 0, "Z": 0,
                    "Pitch": 0, "Roll": 0, "Yaw": 0
                },
                "back_0": {
                    "CaptureSettings": [
                        {
                            "ImageType": 0,
                            "Width": 320,
                            "Height": 240,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        },
                        {
                            "ImageType": 2,
                            "Width": 320,
                            "Height": 240,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        },
                        {
                            "ImageType": 3,
                            "Width": 320,
                            "Height": 240,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        }
                    ],
                    "X": -0.5, "Y": 0, "Z": 0,
                    "Pitch": 0, "Roll": 0, "Yaw": 180
                },
                "bottom_0": {
                    "CaptureSettings": [
                        {
                            "ImageType": 0,
                            "Width": 640,
                            "Height": 480,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        },
                        {
                            "ImageType": 2,
                            "Width": 640,
                            "Height": 480,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        },
                        {
                            "ImageType": 3,
                            "Width": 640,
                            "Height": 480,
                            "FOV_Degrees": FOV,
                            "AutoExposureMaxBrightness": 1,
                            "AutoExposureMinBrightness": 0.03
                        }
                    ],
                    "X": 0, "Y": 0, "Z": 0,
                    "Pitch": -90, "Roll": 0, "Yaw": 0
                },
            },
            "X": 0, "Y": 0, "Z": 0,
            "Pitch": 0, "Roll": 0, "Yaw": 0
        }

        if airsim_settings['SimMode'] == 'ComputerVision':
            drone['VehicleType'] = 'ComputerVision'
        elif airsim_settings['SimMode'] == 'Multirotor':
            drone['VehicleType'] = 'SimpleFlight'
        else:
            raise NotImplementedError

        airsim_settings['Vehicles'][str(drone_name)] = copy.deepcopy(drone)
    return airsim_settings


class EventHandler:
    def __init__(self):
        self.scene_processes = {}
        self.scene_logs = {}
        self.scene_used_ports = []

    def ping(self):
        return True

    def _close_owned_scenes(self):
        for process in self.scene_processes.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for stream in self.scene_logs.values():
            stream.close()
        self.scene_processes.clear()
        self.scene_logs.clear()
        self.scene_used_ports.clear()

    def close_scenes(self, ip):
        self._close_owned_scenes()
        return True

    def reopen_scenes(self, ip, scen_ids):
        self._close_owned_scenes()
        ports = []
        try:
            candidate = args.port + 1
            for index, scene in enumerate(scen_ids):
                while True:
                    with socket.socket() as probe:
                        try:
                            probe.bind(('127.0.0.1', candidate))
                        except OSError:
                            candidate += 1
                            continue
                    break
                port = candidate
                candidate += 1
                ports.append(port)
                if scene is None or str(scene).lower() == 'none':
                    continue
                scene_id = int(scene)
                directory = SEARCH_ENVs_PATH / f'env_{scene_id}' / 'LinuxNoEditor'
                binary = directory / 'AirVLN/Binaries/Linux/AirVLN-Linux-Shipping'
                if not binary.is_file():
                    raise FileNotFoundError(f'Scene executable missing: {binary}')
                settings = create_drones(image_width=args.image_width, image_height=args.image_height)
                settings['ApiServerPort'] = port
                settings_path = CWD_DIR / 'airsim_plugin/settings' / str(port) / 'settings.json'
                settings_path.parent.mkdir(parents=True, exist_ok=True)
                settings_path.write_text(json.dumps(settings), encoding='utf-8')
                engine_args = ['-vulkan', '-RenderOffscreen', '-NoSound',
                               f'-GraphicsAdapter={GPU_IDS[index % len(GPU_IDS)]}']
                if scene_id == 1:
                    command = [sys.executable, str(CWD_DIR / 'scripts/run_env1_depth_hdr.py'),
                               *engine_args, '--settings', str(settings_path)]
                else:
                    command = [str(binary), 'AirVLN', *engine_args, '--settings', str(settings_path)]
                log_path = CWD_DIR / 'output/simulator' / f'env_{scene_id}_{port}.log'
                log_path.parent.mkdir(parents=True, exist_ok=True)
                stream = log_path.open('w', buffering=1)
                self.scene_logs[port] = stream
                process = subprocess.Popen(command, cwd=CWD_DIR, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT)
                self.scene_processes[port] = process
                deadline = time.monotonic() + args.startup_timeout
                client = None
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f'Scene exited {process.returncode}; see {log_path}')
                    with socket.socket() as probe:
                        probe.settimeout(0.2)
                        connected = probe.connect_ex(('127.0.0.1', port)) == 0
                    if connected:
                        try:
                            client = client or airsim.VehicleClient(ip='127.0.0.1', port=port, timeout_value=2)
                            if client.ping() and 'Drone_1' in client.listVehicles():
                                break
                        except Exception:
                            pass
                    time.sleep(0.2)
                else:
                    raise TimeoutError(f'Scene startup timed out; see {log_path}')
                self.scene_used_ports.append(port)
                print(f'Ready: env_{scene_id}, RPC {port}, log {log_path}', flush=True)
            return True, (ip, ports)
        except Exception as error:
            print(f'Scene startup failed: {error}', flush=True)
            self._close_owned_scenes()
            return False, None


def serve():
    handler = EventHandler()
    server = msgpackrpc.Server(handler)
    server.listen(msgpackrpc.Address('127.0.0.1', args.port))
    def shutdown(signum, frame):
        handler._close_owned_scenes()
        server.close()
        raise SystemExit(0)
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    print(f'Simulator control listening on 127.0.0.1:{args.port}', flush=True)
    try:
        server.start()
    finally:
        handler._close_owned_scenes()
        server.close()


if __name__ == '__main__':
    import socket
    import airsim
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--port', type=int, default=30000)
    parser.add_argument('--env-root', type=Path)
    parser.add_argument('--image-width', type=int, default=256)
    parser.add_argument('--image-height', type=int, default=256)
    parser.add_argument('--startup-timeout', type=float, default=60)
    args = parser.parse_args()
    CWD_DIR = Path(__file__).resolve().parents[1]
    SEARCH_ENVs_PATH = (args.env_root or CWD_DIR / 'ENVs').resolve()
    GPU_IDS = [int(gpu.strip()) for gpu in args.gpus.split(',')]
    if not SEARCH_ENVs_PATH.is_dir():
        parser.error(f'Environment directory missing: {SEARCH_ENVs_PATH}')
    serve()
