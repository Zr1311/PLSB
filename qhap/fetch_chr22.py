#!/usr/bin/env python3
"""Restore the HG002 chromosome 22 alignment used by the PLSB phasing benchmark."""

import argparse
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.request import Request, urlopen


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "chr22"
BUFFER_SIZE = 4 * 1024 * 1024


def verified(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]


def copy_and_hash(source, destination, digests):
    size = 0
    while block := source.read(BUFFER_SIZE):
        destination.write(block)
        for digest in digests:
            digest.update(block)
        size += len(block)
    return size


def download_part(record, cache):
    path = cache / record["name"]
    if verified(path, record):
        return path
    for attempt in range(3):
        temp = None
        try:
            request = Request(record["url"], headers={"User-Agent": "PLSB-chr22-data"})
            with NamedTemporaryFile(dir=cache, delete=False) as output:
                temp = Path(output.name)
                checksum = hashlib.sha256()
                with urlopen(request, timeout=90) as response:
                    size = copy_and_hash(response, output, [checksum])
            if size != record["bytes"] or checksum.hexdigest() != record["sha256"]:
                raise ValueError(f"Invalid size or SHA-256 for {path.name}")
            temp.replace(path)
            return path
        except (OSError, IncompleteRead, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, help="Assemble parts downloaded from the PLSB data release.")
    parser.add_argument("--check", action="store_true", help="Verify all four local inputs without downloading.")
    args = parser.parse_args()
    manifest = json.loads((DATA_DIR / "inputs.json").read_text(encoding="utf-8"))
    bam = manifest["bam"]
    target = DATA_DIR / bam["file"]
    for name, record in manifest["included"].items():
        if not verified(DATA_DIR / name, record):
            parser.exit(1, f"Missing or incorrect input: {name}\n")
    if verified(target, bam):
        print(f"Verified all four inputs, including {target}.")
        return
    if args.check:
        parser.exit(1, f"Missing or incorrect BAM: {target}\n")
    cache = DATA_DIR / ".downloads"
    if args.parts_dir is None:
        cache.mkdir(exist_ok=True)
    temp = None
    cached_parts = []
    try:
        with NamedTemporaryFile(dir=DATA_DIR, suffix=".partial", delete=False) as output:
            temp = Path(output.name)
            total = 0
            complete = hashlib.sha256()
            for record in bam["parts"]:
                print(f"Restoring {record['name']}", flush=True)
                if args.parts_dir is None:
                    path = download_part(record, cache)
                    cached_parts.append(path)
                else:
                    path = args.parts_dir / record["name"]
                part = hashlib.sha256()
                with path.open("rb") as source:
                    size = copy_and_hash(source, output, [part, complete])
                if size != record["bytes"] or part.hexdigest() != record["sha256"]:
                    raise ValueError(f"Invalid BAM part: {path.name}")
                total += size
        if total != bam["bytes"] or complete.hexdigest() != bam["sha256"]:
            raise ValueError("The assembled BAM failed verification.")
        temp.replace(target)
        for cached in cached_parts:
            cached.unlink(missing_ok=True)
        print(f"Verified all four inputs, including {target}.")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
