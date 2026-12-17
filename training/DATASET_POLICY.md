# Kix training-data policy

Kix Chat does not silently collect or download text. The maintainer supplies local
files and records provenance before they enter a training corpus.

## Accepted source records

Each entry in `training/data/dataset_manifest.json` must include:

- `path`: relative path below `training/data/sources/`;
- `source`: source URL or traceable provenance description;
- `license`: one of the currently reviewed identifiers in `prepare_corpus.py`;
- `language`: `ar`, `en`, or `mixed`;
- `sha256`: SHA-256 checksum of the exact source file;
- `rights_confirmed`: boolean true, after a maintainer has read and confirmed the
  rights to use the data for model training.

Current allowlist: CC0-1.0, CC-BY-4.0, CC-BY-SA-4.0, and Public-Domain. This is a
conservative project policy, not legal advice. Share-alike, attribution, database,
privacy, and jurisdictional conditions must still be reviewed for each source.

## Wikimedia XML dumps

See [Arabic/English source-data track](../docs/AR_EN_DATA_SOURCES.md). The streaming
importer writes extracted wikitext plus a per-page revision/URL attribution file.
Its import report sets `rights_confirmed=false`; a maintainer must review the
current Wikimedia terms, exceptions, attribution, and share-alike obligations
before manually confirming the resulting source record.

## Prepare the corpus

Place source files in `training/data/sources/`, add their manifest records, then run:

```sh
python training/prepare_corpus.py
```

The script verifies paths, license identifiers, rights confirmation, SHA-256
checksums, UTF-8 decoding, and non-empty input. It writes the combined corpus and
a JSON report listing each source and checksum.

## Current repository data

The bootstrap corpus is only a tiny software smoke-test corpus. It is not a large
licensed dataset and must not be used to claim that Kix has broad language
knowledge. The manifest deliberately starts empty until actual sources have been
reviewed and supplied.
