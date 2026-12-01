"""Run the prepared env_3 episode and clean up the owned simulator server."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from dotenv import load_dotenv


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-id", default="39OWYR0EPTP8S0UVO2ERQR5AHEQFYA")
    parser.add_argument("--max-nav-steps", type=int, default=60)
    parser.add_argument("--server-port", type=int, default=30000)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.max_nav_steps < 1 or args.image_size < 1:
        parser.error("Step limit and image size must be positive")
    load_dotenv(root / ".env", override=False)
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("MPLCONFIGDIR", str(root / "output/matplotlib-cache"))
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("CITYNAV_DINO_CPU_OFFLOAD", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    command = [sys.executable, str(root / "SimRun.py"), "--scene-id", "3",
               "--episode-id", args.episode_id, "--max-episodes", "1", "--vlm", "sam",
               "--max-nav-steps", str(args.max_nav_steps), "--simulator_tool_port", str(args.server_port)]
    for option in ("--Image_Width_RGB", "--Image_Height_RGB", "--Image_Width_DEPTH", "--Image_Height_DEPTH"):
        command.extend([option, str(args.image_size)])
    subprocess.run([*command, "--preflight"], cwd=root, env=env, check=True)
    if args.preflight:
        return 0
    if not env.get("OPENAI_API_KEY"):
        parser.error("Configure OPENAI_API_KEY locally before navigation")
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", args.server_port))
        except OSError:
            parser.error("Control port is occupied; choose --server-port or close the existing server")
    output = root / "output/simulator"
    output.mkdir(parents=True, exist_ok=True)
    log = (output / f"server_{args.server_port}.log").open("w")
    server = subprocess.Popen([sys.executable, str(root / "airsim_plugin/AirVLNSimulatorServerTool.py"),
        "--port", str(args.server_port), "--image-width", str(args.image_size),
        "--image-height", str(args.image_size)], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        import msgpackrpc
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"Simulator server exited; inspect {log.name}")
            with socket.socket() as probe:
                probe.settimeout(0.2)
                if probe.connect_ex(("127.0.0.1", args.server_port)) == 0:
                    break
            time.sleep(0.2)
        else:
            raise TimeoutError("Simulator control server did not start")
        return subprocess.run(command, cwd=root, env=env).returncode
    finally:
        if server.poll() is None:
            try:
                control = msgpackrpc.Client(msgpackrpc.Address("127.0.0.1", args.server_port), timeout=10)
                control.call("close_scenes", "127.0.0.1")
                control.close()
            except Exception:
                pass
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
