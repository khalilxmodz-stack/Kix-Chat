"""Download large Arabic/English Wikimedia article dumps with resume support.

The download is source acquisition only. It does NOT approve training rights.
The importer creates a report with rights_confirmed=false and retains attribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://dumps.wikimedia.org/{code}wiki/latest/{code}wiki-latest-pages-articles-multistream.xml.bz2"
USER_AGENT = "KixChatDatasetFetcher/1.0 (open-source research; contact: repository maintainer)"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(code: str, output_dir: Path, max_bytes: int = 0, force: bool = False) -> dict:
    if code not in {"ar", "en"}:
        raise ValueError("Only ar and en Wikipedia dumps are supported")
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{code}wiki-latest-pages-articles-multistream.xml.bz2"
    target = output_dir / filename
    partial = output_dir / (filename + ".part")
    url = BASE_URL.format(code=code)

    if target.is_file() and not force:
        digest = sha256_file(target)
        return write_metadata(code, target, url, digest, reused=True)

    if force:
        partial.unlink(missing_ok=True)
        target.unlink(missing_ok=True)

    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=90)
            status = getattr(response, "status", response.getcode())
            if offset and status != 206:
                response.close()
                partial.unlink(missing_ok=True)
                continue
            if offset:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    response.close()
                    raise RuntimeError("Server returned an invalid Content-Range for resume.")
            remaining_header = response.headers.get("Content-Length")
            remaining = int(remaining_header) if remaining_header else None
            if max_bytes and ((offset + remaining) if remaining is not None else offset) > max_bytes:
                response.close()
                raise RuntimeError(
                    f"{code} dump exceeds --max-bytes={max_bytes}; no partial file was accepted."
                )
            free = shutil.disk_usage(output_dir).free
            if remaining is not None and free < remaining + 512 * 1024 * 1024:
                response.close()
                raise RuntimeError("Not enough free disk space for this dump plus a 512 MiB safety margin.")

            mode = "ab" if offset else "wb"
            downloaded = offset
            next_report = ((downloaded // (256 * 1024 * 1024)) + 1) * (256 * 1024 * 1024)
            with response, partial.open(mode) as stream:
                while True:
                    chunk = response.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    downloaded += len(chunk)
                    if max_bytes and downloaded > max_bytes:
                        raise RuntimeError("Download crossed --max-bytes limit; partial file retained for inspection.")
                    if downloaded >= next_report:
                        print(f"{code}: downloaded {downloaded:,} bytes")
                        next_report += 256 * 1024 * 1024
            if remaining is not None and downloaded != offset + remaining:
                raise RuntimeError(
                    f"Incomplete HTTP response: expected {offset + remaining:,}, got {downloaded:,} bytes."
                )
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == 4:
                raise RuntimeError(f"Failed to download {code} after 5 attempts: {error}") from error
            delay = 2 ** attempt
            print(f"{code}: network error ({error}); retrying in {delay}s")
            time.sleep(delay)

    if not partial.is_file() or partial.stat().st_size == 0:
        raise RuntimeError(f"No data downloaded for {code}")
    partial.replace(target)
    digest = sha256_file(target)
    metadata = write_metadata(code, target, url, digest, reused=False)
    print(f"{code}: saved {target} ({target.stat().st_size:,} bytes)")
    return metadata


def write_metadata(code: str, path: Path, url: str, digest: str, reused: bool) -> dict:
    record = {
        "dataset": f"{code}wiki-latest-pages-articles-multistream",
        "language": code,
        "source_url": url,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_file": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "license_candidate": "CC-BY-SA-4.0",
        "terms_url": "https://foundation.wikimedia.org/wiki/Terms_of_Use",
        "rights_confirmed": False,
        "review_required": True,
        "attribution_required": True,
        "note": "Review current terms, third-party material, exceptions and share-alike obligations before training.",
        "reused_existing_file": reused,
    }
    metadata_path = path.with_suffix(path.suffix + ".source.json")
    metadata_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", choices=("ar", "en"), default=("ar", "en"))
    parser.add_argument("--output-dir", type=Path, default=Path("training/data/downloads"))
    parser.add_argument("--max-bytes", type=int, default=0,
                        help="Maximum bytes per dump; 0 means unlimited.")
    parser.add_argument("--force", action="store_true", help="Redownload and replace existing files.")
    args = parser.parse_args()
    if args.max_bytes < 0:
        parser.error("--max-bytes cannot be negative")
    for code in args.languages:
        download_one(code, args.output_dir, args.max_bytes, args.force)


if __name__ == "__main__":
    main()
