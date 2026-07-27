# mlx-whisper-runtime-local

Locally built, PyTorch-free runtime package for the pinned MLX Whisper source used by this project.

- Upstream repository: `ml-explore/mlx-examples`
- Upstream revision: `796f5b53cab69a3d48a44233ce21aae889e94a08`
- Upstream `mlx_whisper` version: `0.4.3`
- Local distribution version: `0.4.3+runtime.4`
- Supported Python: `>=3.10,<3.12` (the conversion environment remains Python 3.11)

The build script first copies only the runtime modules and required tokenizer/Mel assets from the
verified, clean upstream checkout. It then copies the local `_fallback_policy.py` overlay and applies
the tracked `0001-fallback-diagnostics.patch` only to build staging after `git apply --check` passes.
The upstream checkout and upstream `mlx_whisper.__version__` remain unchanged.

Runtime results retain `text`, `segments`, and `language`, and add schema-versioned runtime
diagnostics. Schema version 2 fixes the sampling seed per request, records bounded per-attempt hashes
and optional debug excerpts/token IDs, and captures real content and padding frames plus seek
transitions. Runtime 4 bounds decoded timestamp tokens to the real unpadded content before raw
segments and timestamp diagnostics are created; the padded 30-second Mel window remains unchanged.
A high no-speech probability preserves the upstream override behavior and is not marked exhausted.

Generated provenance records the local distribution version and the tracked patch SHA-256. Wheel
inspection requires both the policy module and diagnostics patch while continuing to exclude
`torch_whisper.py`, `convert.py`, upstream test audio, conversion dependencies, caches, and model
weights.
