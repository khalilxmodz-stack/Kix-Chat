# Kix GPU training

Kix trains from random initialization; it does not silently import another
model's weights. The repository contains a tested training pipeline and source
acquisition tools, but no GPU-produced checkpoint or pre-cleared, multi-gigabyte
corpus is committed to Git.

## 1. Acquire Arabic and English data

    python training/download_wikimedia.py --languages ar en

This downloads the current Arabic and English Wikipedia article dumps with
resume support. See Arabic/English data sources for import commands, provenance
files and licensing review.

Important: Wikimedia is a large candidate source, not an automatically approved
dataset. The importer keeps per-page revision attribution and writes
rights_confirmed=false. A maintainer must review the current terms, third-party
material, attribution and share-alike obligations before changing the manifest.
Do not train on unreviewed dumps.

## 2. Import, review, prepare and clean

Use training/import_mediawiki_xml.py for each downloaded dump. After a human
rights review, register the exact text and attribution paths/hashes in
training/data/dataset_manifest.json, setting rights_confirmed=true only when
that review is complete.

    python training/prepare_corpus.py
    python training/clean_corpus.py \
      --input training/data/curated_corpus.txt \
      --output training/data/clean_corpus.txt

The preparation stage streams file bytes in 1 MiB chunks. The cleaning stage
streams documents to disk and uses temporary SQLite tables for duplicate indexes,
so corpus size no longer requires a second in-memory copy of all documents.
Its PII and unsafe-topic rules are heuristics and must be supplemented by manual
quality and safety review.

## 3. Pretrain with measured validation

Install a CUDA-enabled PyTorch build matching the runner's driver. The UTF-8
byte tokenizer maps directly to file bytes, so training memory-maps the corpus
instead of making a Python string, a Python integer list and a full LongTensor
copy.

    python -m pip install -r training/requirements.txt
    python training/train.py --data training/data/clean_corpus.txt \
      --device cuda --require-cuda --precision bf16 --sdpa \
      --gradient-checkpointing --steps 100000 --batch-size 8 \
      --block-size 256 --gradient-accumulation 4 \
      --checkpoint-interval 500 --log-interval 100 \
      --metrics artifacts/kix-training-metrics.jsonl \
      --output artifacts/kix-pretrain.pt

The --sdpa option lets PyTorch select a fused or memory-efficient attention
backend when the device supports one. --gradient-checkpointing recomputes block
activations during backward to reduce activation VRAM at the cost of extra
compute. On small GPUs, reduce --batch-size first and increase
--gradient-accumulation to retain a larger effective batch.

Every log record includes optimizer step, batch/train/validation loss, best
validation loss, elapsed time, process peak RSS, CUDA peak allocated memory and
CUDA reserved memory. The JSONL metrics file is uploaded with the checkpoint by
the self-hosted GPU workflow. This is the evidence of an actual run; adding
scripts or downloading data alone is not model training.

Resume with the same data and model dimensions:

    python training/train.py --data training/data/clean_corpus.txt \
      --resume artifacts/kix-pretrain.pt --device cuda --require-cuda \
      --precision bf16 --sdpa --gradient-checkpointing \
      --steps 200000 --output artifacts/kix-pretrain.pt

--steps is the total target optimizer step. Checkpoints preserve model and
optimizer states, AMP scaler state, Python/NumPy/PyTorch RNG states, current step
and best validation loss.

## 4. Run from GitHub Actions

The Kix GPU training (self-hosted) workflow still requires a registered
self-hosted Linux x64 runner labelled gpu and a corpus already reviewed and
cleaned on that runner. Standard GitHub-hosted jobs are not treated as GPU
training. The workflow enables SDPA and gradient checkpointing and uploads both
the checkpoint and measured metrics.

## 5. Limitations

The Android phone is an inference target, not a realistic place to pretrain a
large Transformer from scratch. The current model remains byte-tokenized and
experimental. Training a useful assistant requires substantially more licensed
data, longer GPU runs, held-out evaluation, instruction tuning and quality/safety
benchmarks. A lower validation loss alone does not prove factuality or good chat
behavior.
