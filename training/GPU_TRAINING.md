# Kix GPU training

Kix trains from random initialization; it does not silently import another model's
weights. The repository contains scripts and a smoke-test corpus, not a large
pre-cleared Arabic/English dataset or a GPU machine.

## Data gates

1. Obtain Arabic and English text from sources whose terms explicitly permit the
   intended model-training use.
2. Keep the original dump/source, URL, retrieval date, license, SHA-256, language,
   attribution requirements and any share-alike conditions.
3. Import Wikimedia XML with `import_mediawiki_xml.py`; it preserves page/revision
   metadata and intentionally leaves `rights_confirmed=false`.
4. After a human rights review, put source files under
   `training/data/sources/`, and add their exact hashes to the manifest.
5. Build the provenance-checked corpus, then clean and deduplicate it:

```sh
python training/prepare_corpus.py
python training/clean_corpus.py --input training/data/curated_corpus.txt
```

The cleaner applies Unicode normalization, HTML/Wiki markup cleanup, PII/secret
screening, conservative unsafe-topic heuristics, exact SHA-256 deduplication and
near-duplicate SimHash screening. It writes a machine-readable report. These
heuristics are not a guarantee of safety or quality: manually review samples and
source licenses before training.

## Pretraining from scratch

Install a CUDA-enabled PyTorch build for the target GPU, then:

```sh
python -m pip install -r training/requirements.txt
python training/train.py --data training/data/clean_corpus.txt \
  --device cuda --require-cuda --precision bf16 \
  --steps 100000 --batch-size 16 --block-size 256 \
  --gradient-accumulation 4 --checkpoint-interval 500 \
  --output artifacts/kix-pretrain.pt
```

Checkpoints include model weights, optimizer state, training step, RNG state and
best observed validation loss. Resume by passing `--resume artifacts/kix-pretrain.pt`;
`--steps` remains the total target optimizer step.

## Instruction tuning

Prepare reviewed JSONL records with one conversation per line:

```json
{"messages":[{"role":"user","content":"ما عاصمة الجزائر؟"},{"role":"assistant","content":"الجزائر العاصمة."}]}
{"messages":[{"role":"user","content":"What is KIX?"},{"role":"assistant","content":"KIX is an experimental language model project."}]}
```

Only assistant response bytes contribute to the supervised loss:

```sh
python training/instruction_tune.py --data training/data/instructions.jsonl \
  --base-checkpoint artifacts/kix-pretrain.pt --device cuda --require-cuda \
  --steps 5000 --output artifacts/kix-instruct.pt
```

Do not use private conversations, personal data, or examples without rights and
consent. Review and curate safety-sensitive examples before training.

## Hardware and limitations

The Android phone is an inference target, not a realistic place to pretrain a
large Transformer from scratch. The training code requires a CUDA-capable GPU for
GPU mode. GitHub-hosted CI does not provide the project's training GPU. The
optional GPU workflow expects a self-hosted Linux runner labeled `gpu`; it will
not start unless such a runner is registered. This model is still byte-tokenized
and experimental; scaling data, model size, evaluation and tokenizer quality all
matter.
