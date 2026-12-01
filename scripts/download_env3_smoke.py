"""Download the reviewed env_3 single-task manifest and verify scene CRC32C."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    plan = json.loads((root / "output/data-setup/env3-download-plan.json").read_text())
    if not args.download:
        print(json.dumps(plan, indent=2))
        return
    import gdown
    import google_crc32c

    destination = root / "output/data-setup/env3-download-results.json"
    records = json.loads(destination.read_text()) if destination.exists() else []
    completed = {entry["path"]: entry for entry in records}

    def file_hashes(path):
        sha, md5, crc = hashlib.sha256(), hashlib.md5(), google_crc32c.Checksum()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                sha.update(chunk)
                md5.update(chunk)
                crc.update(chunk)
        return {"sha256": sha.hexdigest(), "md5": base64.b64encode(md5.digest()).decode(),
                "crc32c": base64.b64encode(crc.digest()).decode()}

    def scene_file(item):
        relative = Path(item["name"]).relative_to("env_3")
        target = root / "ENVs" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        url = "https://www.kaggle.com/api/v1/datasets/download/shuboliu/aerialvln-simulators?" + urllib.parse.urlencode({"fileName": item["name"]})
        partial = target.with_name(target.name + ".part")
        previous = completed.get(str(target.relative_to(root)))
        if previous and target.is_file() and target.stat().st_size == item["bytes"] and file_hashes(target)["sha256"] == previous["sha256"]:
            print(f"Reusing verified {relative}", flush=True)
            return previous
        # Kaggle serves some large files as a one-file ZIP. Its storage hash
        # describes the archive; the listing's size describes the unpacked file.
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            header_hashes = dict(part.strip().split("=", 1) for part in response.headers.get("x-goog-hash", "").split(",") if "=" in part)
            content_range = response.headers.get("Content-Range")
            transfer_size = int(content_range.rsplit("/", 1)[1]) if content_range else int(response.headers["Content-Length"])
            response.read(1)
        if not any(k in header_hashes for k in ("md5", "crc32c")):
            raise RuntimeError(f"Missing official storage hash: {item['name']}")

        def matches_transfer(path):
            if not path.is_file() or path.stat().st_size != transfer_size:
                return False
            values = file_hashes(path)
            return all(values[k] == v for k, v in header_hashes.items() if k in ("md5", "crc32c"))

        for attempt in range(3):
            try:
                if not matches_transfer(partial):
                    with urllib.request.urlopen(url, timeout=30) as response, partial.open("wb") as stream:
                        shutil.copyfileobj(response, stream, 1024 * 1024)
                if not matches_transfer(partial):
                    raise RuntimeError(f"Transfer size/storage hash mismatch: {item['name']}")
                if zipfile.is_zipfile(partial):
                    unpacked = target.with_name(target.name + ".unpacked")
                    with zipfile.ZipFile(partial) as archive:
                        infos = archive.infolist()
                        if len(infos) != 1 or Path(infos[0].filename).name != target.name or infos[0].file_size != item["bytes"]:
                            raise RuntimeError(f"Unexpected ZIP contents: {item['name']}")
                        with archive.open(infos[0]) as source, unpacked.open("wb") as stream:
                            shutil.copyfileobj(source, stream, 1024 * 1024)
                    unpacked.replace(target)
                    archives = root / "output/data-setup/archives"
                    archives.mkdir(exist_ok=True)
                    partial.replace(archives / (target.name + ".zip"))
                else:
                    partial.replace(target)
                if target.stat().st_size != item["bytes"]:
                    raise RuntimeError(f"Unpacked size mismatch: {item['name']}")
                if target.suffix in (".sh", ".so") or target.name == "AirVLN-Linux-Shipping":
                    target.chmod(target.stat().st_mode | 0o111)
                print(f"Verified {relative}: {item['bytes']} bytes", flush=True)
                return {"path": str(target.relative_to(root)), "bytes": item["bytes"],
                        "sha256": file_hashes(target)["sha256"], "official_transfer_hashes": header_hashes, "source": url}
            except Exception as error:
                if attempt == 2:
                    raise
                print(f"Retry {relative}: {error}", flush=True)
                time.sleep(attempt + 1)

    # Independent scene files may be transferred concurrently.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(scene_file, item) for item in plan["scene_files"]]
        for future in as_completed(futures):
            entry = future.result()
            records = [r for r in records if r["path"] != entry["path"]] + [entry]
            destination.write_text(json.dumps(records, indent=2))
    for item in plan["google_files"]:
        target = root / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if item["path"].endswith("val_seen_landmk.json"):
            shutil.copyfile(root / "output/data-setup/env3_val_seen_landmk.json", partial)
        elif not gdown.download(id=item["id"], output=str(partial), quiet=True):
            raise RuntimeError(f"Google Drive download failed: {item['path']}")
        if partial.stat().st_size != item["bytes"]:
            raise RuntimeError(f"Google Drive file size mismatch: {item['path']}")
        digest = hashlib.sha256(partial.read_bytes()).hexdigest()
        partial.replace(target)
        records.append({"path": item["path"], "bytes": item["bytes"], "sha256": digest,
                        "source": f"https://drive.google.com/file/d/{item['id']}/view"})
        destination.write_text(json.dumps(records, indent=2))
        print(f"Verified size: {item['path']}", flush=True)
    print(f"Downloaded {len(records)} files for episode {plan['episode_id']}", flush=True)


if __name__ == "__main__":
    main()
