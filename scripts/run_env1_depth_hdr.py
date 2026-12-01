"""Start the verified env_1 binary with a process-local float depth fix."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=root / "scripts/native_airsim_settings.json")
    parser.add_argument("--build-only", action="store_true")
    args, engine_args = parser.parse_known_args()
    binary = root / "ENVs/env_1/LinuxNoEditor/AirVLN/Binaries/Linux/AirVLN-Linux-Shipping"
    expected = "67d7c4e12c8211257d660e63817d887aab48d68e798114b654d59b5c8a202770"
    digest = hashlib.sha256()
    with binary.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        parser.error("Unsupported simulator binary; this fix is specific to the verified env_1 build.")
    settings = args.settings.resolve()
    if not settings.is_file():
        parser.error(f"Settings file does not exist: {settings}")
    source = root / "scripts/native/depth_hdr.c"
    build = root / "output/native-depth-hdr"
    build.mkdir(parents=True, exist_ok=True)
    library = build / "libcitynav_depth_hdr.so"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    stamp = build / "source.sha256"
    if not library.exists() or not stamp.exists() or stamp.read_text() != source_hash:
        compiler = shutil.which("gcc") or str(Path.home() / "miniconda3/envs/citynavagent/bin/x86_64-conda-linux-gnu-gcc")
        subprocess.run([compiler, "-shared", "-fPIC", "-O2", "-Wall", "-Wextra",
                        "-Werror", str(source), "-o", str(library)], check=True)
        stamp.write_text(source_hash)
    if args.build_only:
        print(f"Verified simulator; built {library}")
        return
    env = os.environ.copy()
    env["CITYNAV_DEPTH_HDR"] = "1"
    env["LD_PRELOAD"] = str(library) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    os.chdir(root)
    # This packaged AirSim parser consumes the tail following --settings.
    command = [str(binary), "AirVLN", "-vulkan", "-NoSound", *engine_args, "--settings", str(settings)]
    os.execve(binary, command, env)


if __name__ == "__main__":
    main()
