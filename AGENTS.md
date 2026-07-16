# Project instructions

- This repository is the standalone model-production subproject for AI translate. Do not add a relative or nested dependency on the main project.
- Run every Python command through `./dev.sh`; do not invoke a bare Python, pip, pytest, ruff, or mypy command.
- Keep the source and converter revisions in `config/source-lock.json` fixed unless a new conversion task explicitly changes them.
- The first production artifact is FP16 only. Do not add quantization flags or quantized outputs.
- Never commit `.venv`, upstream clones, Hugging Face downloads, converted artifacts, wheels, test audio, references, reports, credentials, signed URLs, or machine identifiers.
- Stop after a failed revision, structure, hash, or offline check. Do not export a partially verified model.

