# Arabic and English source-data track

## Large source candidate: Wikimedia Wikipedia dumps

Kix now includes a downloader for the official current-article XML dumps.

    python training/download_wikimedia.py --languages ar en

The command downloads the latest Arabic and English pages-articles-multistream
files to training/data/downloads/. It resumes an interrupted .part file when
the server supports HTTP Range, checks available disk space, computes SHA-256,
and writes a .source.json provenance record. The dumps are intentionally kept
outside Git; they are multi-gigabyte source files and should live on a data disk.

The downloader is acquisition only. It sets rights_confirmed=false and records
the review requirement; it does not silently grant permission to train. Wikipedia
contributor text is generally offered under CC BY-SA 4.0 (with GFDL terms and
applicable exceptions), but articles can quote third-party material. Review the
current terms and the actual snapshot before setting any manifest entry to
rights_confirmed=true.

- Dump index: https://dumps.wikimedia.org/
- Data-dump overview: https://meta.wikimedia.org/wiki/Data_dumps
- Terms of Use: https://foundation.wikimedia.org/wiki/Terms_of_Use

## Import the downloaded dumps

After downloading, stream each XML dump into UTF-8 text and a per-page attribution
JSONL file:

    python training/import_mediawiki_xml.py \
      --dump training/data/downloads/arwiki-latest-pages-articles-multistream.xml.bz2 \
      --wiki-code ar \
      --source-url https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles-multistream.xml.bz2 \
      --license CC-BY-SA-4.0 \
      --output training/data/sources/arwiki.txt \
      --attribution-output training/data/sources/arwiki.attribution.jsonl

    python training/import_mediawiki_xml.py \
      --dump training/data/downloads/enwiki-latest-pages-articles-multistream.xml.bz2 \
      --wiki-code en \
      --source-url https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream.xml.bz2 \
      --license CC-BY-SA-4.0 \
      --output training/data/sources/enwiki.txt \
      --attribution-output training/data/sources/enwiki.attribution.jsonl

Each import writes a report containing source, dump, text and attribution hashes.
It always sets rights_confirmed=false. Inspect the source terms, attribution
metadata, exceptions and share-alike implications. After that review, register
the exact file hashes and paths in training/data/dataset_manifest.json; include
attribution_path and attribution_sha256 for the page-level metadata. The corpus
builder verifies both text and attribution hashes and rejects unconfirmed rights.

## Prepare a reviewed corpus

    python training/prepare_corpus.py
    python training/clean_corpus.py \
      --input training/data/curated_corpus.txt \
      --output training/data/clean_corpus.txt

The preparation step now copies source files in 1 MiB chunks instead of loading
all source files into Python strings. The cleaner streams one document at a time
and stores exact/near-duplicate indexes in a temporary SQLite database on disk.
It still uses heuristic PII/unsafe-content screening, not a semantic safety
classifier; manually inspect samples and all rights records.

training/data/source_catalog.json lists the supported large source candidates.
It is a source registry, not a rights approval.
training/data/downloads/ and training/data/sources/ are git-ignored to avoid
committing huge data or accidental user files.
