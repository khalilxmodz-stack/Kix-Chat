# Arabic and English source-data track

## Candidate: Wikimedia Wikipedia dumps

Wikimedia publishes monthly project dumps, including Arabic and English Wikipedia
content. The dumps are downloadable and reusable, but are large, are not guaranteed
to be complete or internally consistent, and should be treated as source material
rather than a finished model-training corpus.

- Dump index: https://dumps.wikimedia.org/
- Data-dump overview: https://meta.wikimedia.org/wiki/Data_dumps
- Terms of Use and content licensing: https://foundation.wikimedia.org/wiki/Terms_of_Use

The Wikimedia Terms of Use state that contributor-authored text is licensed under
CC BY-SA 4.0 and the GFDL, subject to the applicable terms and exceptions. Review
the current legal terms and the specific dump's metadata before selecting the
license identifier used in a Kix manifest. Wikimedia articles can also quote
third-party material, so license review and filtering remain necessary.

## Import a local dump

The repository includes a streaming importer for current-revision pages-articles
XML dumps compressed as bz2/gzip or uncompressed XML. It retains page/revision URLs
in a separate JSONL attribution file and ignores talk namespaces and redirects.

Example after downloading an Arabic dump:

```sh
python training/import_mediawiki_xml.py \
  --dump /data/arwiki-pages-articles.xml.bz2 \
  --wiki-code ar \
  --source-url https://dumps.wikimedia.org/arwiki/<dump-date>/arwiki-<dump-date>-pages-articles.xml.bz2 \
  --license CC-BY-SA-4.0 \
  --output training/data/sources/arwiki.txt \
  --attribution-output training/data/sources/arwiki.attribution.jsonl
```

Repeat for English with `--wiki-code en` and separate output paths. Replace the
illustrative dump-date path with the exact URL and date actually downloaded.

The importer writes an import report with dump/text/attribution SHA-256 values and
sets `rights_confirmed=false`. This is intentional: a maintainer must review the
source, current license, exceptions, and attribution/share-alike obligations before
manually adding the resulting text file to `dataset_manifest.json` with
`rights_confirmed=true`. The corpus-preparation step rejects unreviewed inputs.

No Wikimedia dump is checked into this repository, and no large dataset has yet
been downloaded or trained. This avoids embedding multi-gigabyte source data in Git
and avoids claiming that unreviewed data has cleared rights review.
