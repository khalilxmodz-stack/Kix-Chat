# Kix model format — draft

The first training script exports a PyTorch checkpoint for research use. It is not yet the final Android model format.

## Current checkpoint fields

- format: checkpoint identifier, currently kix-byte-transformer-v1
- model_config: vocabulary size, context length, Transformer dimensions, and dropout
- model_state_dict: learned parameter tensors
- training_steps: number of optimizer steps completed
- tokenizer: utf8-byte-v1

## Requirements for the native format

The eventual Kix model file must include:
- magic bytes and a format version;
- explicit tensor names, data types, shapes, and bounded offsets;
- tokenizer identifier and vocabulary metadata;
- architecture configuration;
- checksums for payload integrity;
- strict bounds checks before allocation;
- documented endianness and alignment.

The C++ loader must reject unknown versions, invalid dimensions, overlapping or out-of-range tensor ranges, and files exceeding configured memory limits.

Do not load untrusted model files in a privileged process. Model files are data, never executable code.
