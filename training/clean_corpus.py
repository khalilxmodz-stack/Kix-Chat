"""Clean and deduplicate large corpora with bounded document memory.

Documents are streamed to disk. Exact hashes and SimHash bands are stored in a
temporary SQLite database instead of an ever-growing Python set/dictionary.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sqlite3
import tempfile
import unicodedata
from pathlib import Path
from typing import Iterable

DEFAULT_UNSAFE = (
    re.compile(r"\b(?:how to make|instructions for making) (?:a )?(?:bomb|explosive)\b", re.I),
    re.compile(r"\b(?:instructions for|steps to) (?:commit )?suicide\b", re.I),
    re.compile(r"\bhow to (?:make|synthesize) (?:methamphetamine|fentanyl)\b", re.I),
)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)")
CARD = re.compile(r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)")
SECRET = re.compile(r"(?i)\b(?:api[_ -]?key|secret[_ -]?key|password)\s*[:=]\s*\S+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_documents(path: Path, max_chars: int = 50000) -> Iterable[str | None]:
    """Yield one document at a time; None represents a document over max_chars."""
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                if len(line) > max_chars * 2:
                    yield None
                    continue
                item = json.loads(line)
                if isinstance(item, dict):
                    value = item.get("text", item.get("content", item.get("wikitext", "")))
                    if isinstance(value, str):
                        yield value if len(value) <= max_chars else None
    else:
        buffer: list[str] = []
        length = 0
        oversized = False
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    if buffer or oversized:
                        yield None if oversized else "".join(buffer)
                    buffer.clear()
                    length = 0
                    oversized = False
                    continue
                length += len(line)
                if length > max_chars:
                    buffer.clear()
                    oversized = True
                elif not oversized:
                    buffer.append(line)
        if buffer or oversized:
            yield None if oversized else "".join(buffer)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = re.sub(r"(?is)<(ref|gallery|math|script|style)\b[^>]*>.*?</\1\s*>", " ", text)
    text = re.sub(r"(?is)<[^>]{1,500}>", " ", text)
    text = re.sub(r"\[\[(?:File|Image):[^]]*\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[([^]|]+)\|([^]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^]]+)\]\]", r"\1", text)
    text = re.sub(r"\[(?:https?://)?[^ ]+ ([^]]+)\]", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\{\{[^{}]{0,2000}\}\}", " ", text)
    text = text.replace("'''", "").replace("''", "")
    text = text.replace("\u0640", "")
    text = "".join(ch if ch in "\n\t" or unicodedata.category(ch)[0] != "C" else " " for ch in text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line for line in lines if line)).strip()


def language_hint(text: str) -> str:
    arabic = len(re.findall(r"[\u0600-\u06ff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    total = arabic + latin
    if total == 0:
        return "unknown"
    if arabic / total >= 0.75:
        return "ar"
    if latin / total >= 0.75:
        return "en"
    return "mixed"


def simhash(text: str) -> int:
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    if len(words) < 5:
        words = list(text.casefold())
    features = [" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))]
    bits = [0] * 64
    for feature in features[:12000]:
        digest = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            bits[bit] += 1 if (digest >> bit) & 1 else -1
    return sum((1 << bit) for bit, value in enumerate(bits) if value >= 0)


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def clean_corpus(
    input_path: Path,
    output_path: Path,
    min_chars: int = 80,
    max_chars: int = 50000,
    near_distance: int = 3,
    unsafe_patterns: tuple[re.Pattern[str], ...] = DEFAULT_UNSAFE,
) -> dict:
    if min_chars < 1 or max_chars < min_chars:
        raise ValueError("invalid min/max document length")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_output.unlink(missing_ok=True)
    stats = {
        "seen": 0, "kept": 0, "too_short": 0, "too_long": 0,
        "pii_or_secret": 0, "unsafe_heuristic": 0, "exact_duplicate": 0,
        "near_duplicate": 0, "unknown_language": 0,
    }

    with tempfile.TemporaryDirectory(prefix="kix-dedup-") as temp_dir:
        database = Path(temp_dir) / "dedup.sqlite"
        connection = sqlite3.connect(database)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("CREATE TABLE exact (digest TEXT PRIMARY KEY)")
        connection.execute(
            "CREATE TABLE bands (slot INTEGER NOT NULL, band INTEGER NOT NULL, fingerprint BLOB NOT NULL)"
        )
        connection.execute("CREATE INDEX bands_lookup ON bands(slot, band)")
        try:
            with temporary_output.open("w", encoding="utf-8", newline="\n") as output:
                for raw in source_documents(input_path, max_chars=max_chars):
                    stats["seen"] += 1
                    if raw is None:
                        stats["too_long"] += 1
                        continue
                    text = clean_text(raw)
                    if len(text) < min_chars:
                        stats["too_short"] += 1
                        continue
                    if len(text) > max_chars:
                        stats["too_long"] += 1
                        continue
                    if EMAIL.search(text) or PHONE.search(text) or CARD.search(text) or SECRET.search(text):
                        stats["pii_or_secret"] += 1
                        continue
                    if any(pattern.search(text) for pattern in unsafe_patterns):
                        stats["unsafe_heuristic"] += 1
                        continue
                    if language_hint(text) == "unknown":
                        stats["unknown_language"] += 1
                        continue

                    digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
                    if connection.execute(
                        "SELECT 1 FROM exact WHERE digest = ?", (digest,)
                    ).fetchone():
                        stats["exact_duplicate"] += 1
                        continue

                    fingerprint = simhash(text)
                    fingerprint_bytes = fingerprint.to_bytes(8, "big")
                    parts = [(fingerprint >> (16 * slot)) & 0xFFFF for slot in range(4)]
                    if near_distance >= 0:
                        candidates: set[int] = set()
                        for slot, part in enumerate(parts):
                            rows = connection.execute(
                                "SELECT fingerprint FROM bands WHERE slot=? AND band=? LIMIT 1000",
                                (slot, part),
                            )
                            candidates.update(int.from_bytes(row[0], "big") for row in rows)
                        if any(hamming(fingerprint, old) <= near_distance for old in candidates):
                            stats["near_duplicate"] += 1
                            continue

                    connection.execute("INSERT INTO exact(digest) VALUES (?)", (digest,))
                    if near_distance >= 0:
                        connection.executemany(
                            "INSERT INTO bands(slot, band, fingerprint) VALUES (?, ?, ?)",
                            [(slot, part, fingerprint_bytes) for slot, part in enumerate(parts)],
                        )
                    output.write(text + "\n\n")
                    stats["kept"] += 1
                    if stats["kept"] % 10000 == 0:
                        connection.commit()
                        print(f"Cleaned {stats['seen']:,} documents; kept {stats['kept']:,}")

                connection.commit()
            if not stats["kept"]:
                raise ValueError("No documents survived cleaning; inspect input or lower --min-chars.")
            temporary_output.replace(output_path)
        except Exception:
            temporary_output.unlink(missing_ok=True)
            raise
        finally:
            connection.close()

    report = {
        "format": "kix-clean-corpus-report-v2",
        "input": str(input_path),
        "output": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "output_sha256": sha256_file(output_path),
        "min_chars": min_chars, "max_chars": max_chars,
        "near_duplicate_hamming_threshold": near_distance,
        "deduplication_storage": "temporary SQLite database on disk",
        "filter_note": "PII and unsafe-content filtering use transparent heuristics; manually audit samples.",
        **stats,
    }
    output_path.with_suffix(output_path.suffix + ".clean-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("training/data/curated_corpus.txt"))
    parser.add_argument("--output", type=Path, default=Path("training/data/clean_corpus.txt"))
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=50000)
    parser.add_argument("--near-distance", type=int, default=3)
    args = parser.parse_args()
    if args.min_chars < 1 or args.max_chars < args.min_chars:
        parser.error("invalid min/max document length")
    report = clean_corpus(args.input, args.output, args.min_chars, args.max_chars,
                          args.near_distance)
    print("Clean corpus:", report)


if __name__ == "__main__":
    main()
