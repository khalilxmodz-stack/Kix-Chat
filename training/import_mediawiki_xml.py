"""Stream a Wikimedia XML dump into UTF-8 text plus per-page attribution metadata.

This script does not download data. Supply an official dump file you have reviewed.
It creates a manifest suggestion with rights_confirmed=false; a maintainer must
review the terms and attribution obligations before the data pipeline will accept it.
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote
from typing import BinaryIO


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if local_name(child.tag) == name:
            return child.text or ""
    return ""


def open_dump(path: Path) -> BinaryIO:
    if path.suffix.lower() == ".bz2":
        return bz2.open(path, "rb")
    if path.suffix.lower() in {".gz", ".gzip"}:
        return gzip.open(path, "rb")
    return path.open("rb")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_dump(
    dump: Path,
    output: Path,
    attribution_output: Path,
    wiki_code: str,
    source_url: str,
    license_id: str,
) -> dict[str, object]:
    if wiki_code not in {"ar", "en"}:
        raise ValueError("wiki-code must be ar or en")
    if license_id != "CC-BY-SA-4.0":
        raise ValueError("This import profile currently requires a reviewed CC-BY-SA-4.0 source")
    if not source_url.startswith("https://"):
        raise ValueError("source-url must be an HTTPS source URL")

    output.parent.mkdir(parents=True, exist_ok=True)
    attribution_output.parent.mkdir(parents=True, exist_ok=True)
    pages = 0
    total_chars = 0

    with open_dump(dump) as source, output.open("w", encoding="utf-8", newline="\n") as text_out, \
            attribution_output.open("w", encoding="utf-8", newline="\n") as attribution_out:
        events = ET.iterparse(source, events=("start", "end"))
        first_event, root = next(events)
        if first_event != "start":
            raise ValueError("Invalid MediaWiki XML: root element is missing")

        for event, page in events:
            if event != "end" or local_name(page.tag) != "page":
                continue

            title = child_text(page, "title").strip()
            namespace = child_text(page, "ns").strip()
            page_id = child_text(page, "id").strip()
            redirect = any(local_name(child.tag) == "redirect" for child in page)
            revisions = [child for child in page if local_name(child.tag) == "revision"]
            revision = revisions[-1] if revisions else None

            if namespace == "0" and not redirect and revision is not None:
                revision_id = child_text(revision, "id").strip()
                text_node = next(
                    (node for node in revision.iter() if local_name(node.tag) == "text"),
                    None,
                )
                body = (text_node.text or "").strip() if text_node is not None else ""
                body = body.replace("\r\n", "\n").replace("\r", "\n")
                body = re.sub(r"\n{4,}", "\n\n\n", body)
                if body:
                    text_out.write(title + "\n" + body + "\n\n")
                    page_url = (
                        f"https://{wiki_code}.wikipedia.org/wiki/"
                        f"{quote(title.replace(' ', '_'))}?oldid={quote(revision_id)}"
                    )
                    attribution_out.write(json.dumps({
                        "wiki": wiki_code,
                        "page_id": page_id,
                        "revision_id": revision_id,
                        "title": title,
                        "revision_url": page_url,
                        "license": license_id,
                        "source_dump": source_url,
                    }, ensure_ascii=False) + "\n")
                    pages += 1
                    total_chars += len(body)

            # Clear the page and detach accumulated children from the root so
            # memory usage stays bounded when processing multi-gigabyte dumps.
            page.clear()
            root.clear()

    if pages == 0:
        output.unlink(missing_ok=True)
        attribution_output.unlink(missing_ok=True)
        raise ValueError("No main-namespace, non-redirect pages with text were found")

    report = {
        "format": "kix-wikimedia-import-v1",
        "wiki": wiki_code,
        "source_dump": source_url,
        "source_dump_sha256": sha256_file(dump),
        "license": license_id,
        "rights_confirmed": False,
        "pages": pages,
        "text_characters": total_chars,
        "text_file": str(output),
        "text_sha256": sha256_file(output),
        "attribution_file": str(attribution_output),
        "attribution_sha256": sha256_file(attribution_output),
        "terms_url": "https://foundation.wikimedia.org/wiki/Terms_of_Use",
        "review_required": True,
    }
    report_path = output.with_suffix(output.suffix + ".import-report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True, help="Local .bz2, .gz, or XML dump")
    parser.add_argument("--wiki-code", choices=("ar", "en"), required=True)
    parser.add_argument("--source-url", required=True, help="Official dump URL used to obtain this file")
    parser.add_argument("--license", default="CC-BY-SA-4.0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attribution-output", type=Path, required=True)
    args = parser.parse_args()

    report = extract_dump(
        args.dump, args.output, args.attribution_output,
        args.wiki_code, args.source_url, args.license,
    )
    print(
        f"Extracted {report['pages']:,} {args.wiki_code} pages "
        f"({report['text_characters']:,} characters). Rights review is still required."
    )


if __name__ == "__main__":
    main()
