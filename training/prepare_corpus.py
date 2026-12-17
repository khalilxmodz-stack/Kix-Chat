"""Stream provenance-verified UTF-8 datasets into a single corpus."""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
from pathlib import Path
from typing import Any

ACCEPTED_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "Public-Domain",
}
SUPPORTED_LANGUAGES = {"ar", "en", "mixed"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_corpus(manifest_path: Path, data_root: Path, output: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("datasets"), list):
        raise ValueError("Manifest must contain a 'datasets' array")

    root = data_root.resolve(strict=True)
    verified: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.unlink(missing_ok=True)

    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as combined:
            for index, item in enumerate(manifest["datasets"]):
                if not isinstance(item, dict):
                    raise ValueError(f"Dataset record {index} must be an object")
                required = ("path", "source", "license", "language", "sha256", "rights_confirmed")
                missing = [field for field in required if field not in item]
                if missing:
                    raise ValueError(f"Dataset record {index} is missing: {', '.join(missing)}")
                if item["rights_confirmed"] is not True:
                    raise ValueError(f"Rights are not confirmed for dataset record {index}")
                if item["license"] not in ACCEPTED_LICENSES:
                    raise ValueError(
                        f"License '{item['license']}' is not in the reviewed allowlist; "
                        "review terms before adding it."
                    )
                if item["language"] not in SUPPORTED_LANGUAGES:
                    raise ValueError(f"Unsupported language tag: {item['language']}")
                if not isinstance(item["source"], str) or not item["source"].strip():
                    raise ValueError("Each dataset requires a source URL or provenance description")

                relative = Path(str(item["path"]))
                if relative.is_absolute():
                    raise ValueError("Dataset paths must be relative to the data root")
                source_path = (root / relative).resolve(strict=True)
                try:
                    source_path.relative_to(root)
                except ValueError as error:
                    raise ValueError("Dataset path escapes the configured data root") from error
                if not source_path.is_file():
                    raise ValueError(f"Dataset source is not a regular file: {relative}")
                normalized_path = relative.as_posix()
                if normalized_path in seen_paths:
                    raise ValueError(f"Duplicate dataset path: {normalized_path}")
                seen_paths.add(normalized_path)

                digest = hashlib.sha256()
                decoder = codecs.getincrementaldecoder("utf-8")("strict")
                has_content = False
                with source_path.open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        text = decoder.decode(chunk)
                        if text.strip():
                            has_content = True
                        combined.write(text)
                tail = decoder.decode(b"", final=True)
                if tail:
                    combined.write(tail)
                    has_content = has_content or bool(tail.strip())
                if not has_content:
                    raise ValueError(f"Dataset is empty: {normalized_path}")

                actual_hash = digest.hexdigest()
                expected_hash = str(item["sha256"]).lower()
                if len(expected_hash) != 64 or actual_hash != expected_hash:
                    raise ValueError(f"SHA-256 mismatch for {normalized_path}")
                combined.write("\n\n")

                record = {
                    "path": normalized_path,
                    "source": item["source"],
                    "license": item["license"],
                    "language": item["language"],
                    "sha256": actual_hash,
                    "bytes": source_path.stat().st_size,
                }
                if item.get("attribution_path"):
                    attr_rel = Path(str(item["attribution_path"]))
                    if attr_rel.is_absolute():
                        raise ValueError("Attribution paths must be relative to the data root")
                    attr_path = (root / attr_rel).resolve(strict=True)
                    try:
                        attr_path.relative_to(root)
                    except ValueError as error:
                        raise ValueError("Attribution path escapes the configured data root") from error
                    if not attr_path.is_file():
                        raise ValueError("Attribution path is not a regular file")
                    attr_hash = sha256_file(attr_path)
                    expected_attr_hash = str(item.get("attribution_sha256", "")).lower()
                    if attr_hash != expected_attr_hash:
                        raise ValueError("Attribution SHA-256 mismatch")
                    record["attribution_path"] = attr_rel.as_posix()
                    record["attribution_sha256"] = attr_hash
                verified.append(record)

        if not verified:
            raise ValueError(
                "No datasets were supplied. Add reviewed Arabic/English text sources "
                "to the manifest before preparing a training corpus."
            )
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    report = {
        "format": "kix-dataset-report-v1",
        "dataset_count": len(verified),
        "total_bytes": output.stat().st_size,
        "corpus_sha256": sha256_file(output),
        "datasets": verified,
    }
    report_path = output.with_suffix(output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("training/data/dataset_manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("training/data/sources"))
    parser.add_argument("--output", type=Path, default=Path("training/data/curated_corpus.txt"))
    args = parser.parse_args()
    report = prepare_corpus(args.manifest, args.data_root, args.output)
    print(
        f"Prepared {report['dataset_count']} verified dataset(s), "
        f"{report['total_bytes']:,} bytes. Report: {args.output}.report.json"
    )


if __name__ == "__main__":
    main()
