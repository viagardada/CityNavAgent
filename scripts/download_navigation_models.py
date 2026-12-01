"""Download the official SAM/CLIP checkpoints with resumable transfers."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
CLIP_SHA = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
MODELS = [
    {"name": "SAM ViT-H", "path": "external/Grounded_Sam_Lite/weights/sam_vit_h_4b8939.pth",
     "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
     "bytes": 2564550879},
    {"name": "CLIP ViT-L/14", "path": "external/Grounded_Sam_Lite/weights/clip/ViT-L-14.pt",
     "url": f"https://openaipublic.blob.core.windows.net/clip/models/{CLIP_SHA}/ViT-L-14.pt",
     "sha256": CLIP_SHA},
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parallel_clip_transfer(item, partial):
    with urllib.request.urlopen(urllib.request.Request(item["url"], method="HEAD"), timeout=30) as response:
        total = int(response.headers["Content-Length"])
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > total:
        raise RuntimeError("Partial file exceeds checkpoint size")
    if offset == total:
        return
    width = (total - offset + 3) // 4
    segments = [(start, min(start + width, total) - 1) for start in range(offset, total, width)]

    def transfer(segment):
        start, end = segment
        path = partial.with_name(f"{partial.name}.range-{start}-{end}")
        for attempt in range(5):
            done = path.stat().st_size if path.exists() else 0
            if done == end - start + 1:
                return path
            try:
                request = urllib.request.Request(item["url"], headers={"Range": f"bytes={start + done}-{end}"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start + done}-{end}/{total}":
                        raise RuntimeError("Incorrect segment response")
                    with path.open("ab") as stream:
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                if path.stat().st_size != end - start + 1:
                    raise RuntimeError("Incomplete segment")
                print(f"CLIP segment complete: {start}-{end}", flush=True)
                return path
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(transfer, segments))
    with partial.open("ab") as stream:
        for path in paths:
            with path.open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    stream.write(chunk)
    for path in paths:
        path.unlink()


def download(item):
    target = ROOT / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        digest = sha256(target)
        if ((not item.get("bytes") or target.stat().st_size == item["bytes"])
                and (not item.get("sha256") or digest == item["sha256"])):
            return dict(item, actual_bytes=target.stat().st_size, actual_sha256=digest)
        raise RuntimeError(f"Existing checkpoint failed validation: {target}")
    partial = target.with_name(target.name + ".part")
    if item.get("sha256") == CLIP_SHA:
        parallel_clip_transfer(item, partial)
        digest = sha256(partial)
        if digest != CLIP_SHA:
            raise RuntimeError("Official CLIP SHA256 mismatch")
        partial.replace(target)
        print(f"Verified {item['name']}: {target.stat().st_size} bytes", flush=True)
        return dict(item, actual_bytes=target.stat().st_size, actual_sha256=digest)
    for attempt in range(5):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            request = urllib.request.Request(item["url"], headers={"Range": f"bytes={offset}-"} if offset else {})
            with urllib.request.urlopen(request, timeout=30) as response:
                if offset and response.status != 206:
                    offset = 0
                if offset and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise RuntimeError("Incorrect resume offset")
                length = response.headers.get("Content-Length")
                expected = offset + int(length) if length else item.get("bytes")
                if item.get("bytes") and expected and expected != item["bytes"]:
                    raise RuntimeError("Unexpected official checkpoint size")
                previous = offset // (64 * 1024 * 1024)
                with partial.open("ab" if offset else "wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                        offset += len(chunk)
                        progress = offset // (64 * 1024 * 1024)
                        if progress != previous:
                            print(f"{item['name']}: {offset / 1024**2:.0f} MiB", flush=True)
                            previous = progress
            if expected and partial.stat().st_size != expected:
                raise RuntimeError("Incomplete checkpoint")
            digest = sha256(partial)
            if item.get("sha256") and digest != item["sha256"]:
                raise RuntimeError("Official CLIP SHA256 mismatch")
            partial.replace(target)
            print(f"Verified {item['name']}: {target.stat().st_size} bytes", flush=True)
            return dict(item, actual_bytes=target.stat().st_size, actual_sha256=digest)
        except Exception as error:
            print(f"Retry {item['name']} ({attempt + 1}): {type(error).__name__}: {error}", flush=True)
            if attempt == 4:
                raise
            time.sleep(min(attempt + 1, 3))


if __name__ == "__main__":
    records = []
    destination = ROOT / "output/data-setup/navigation-models.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(download, item) for item in MODELS]):
            records.append(future.result())
            destination.write_text(json.dumps(records, indent=2))
