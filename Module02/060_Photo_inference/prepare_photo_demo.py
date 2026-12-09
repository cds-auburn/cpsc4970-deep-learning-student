"""Download the model weights (about 10 MB). Run it once.

This is the only step that needs the network. The file is checked against its
SHA-256 hash in metadata.json.
"""
import hashlib
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent


def main():
    item = json.loads((HERE / "metadata.json").read_text())["weights"]
    path = HERE / item["path"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(item["url"], headers={"User-Agent": "CPSC4970-demo"})
        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(f"Download checksum mismatch: {path.name}")
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_bytes(content)
        temporary.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != item["sha256"]:
        raise ValueError(f"Cached file checksum mismatch: {path.name}")
    print(path.name, digest)


if __name__ == "__main__":
    main()
