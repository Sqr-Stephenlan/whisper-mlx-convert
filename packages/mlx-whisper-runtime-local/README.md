# mlx-whisper-runtime-local

Locally built, PyTorch-free runtime package for the pinned MLX Whisper source used by this project.

- Upstream repository: `ml-explore/mlx-examples`
- Upstream revision: `796f5b53cab69a3d48a44233ce21aae889e94a08`
- Upstream `mlx_whisper` version: `0.4.3`
- Local distribution version: `0.4.3+runtime.1`
- Supported Python: `>=3.10,<3.12` (the conversion environment remains Python 3.11)

The build script copies only the runtime modules and required tokenizer/Mel assets from the verified, clean upstream checkout. It excludes `torch_whisper.py`, `convert.py`, upstream test audio, conversion dependencies, and all model weights.
