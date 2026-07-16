# whisper-mlx-convert

Standalone, reproducible production project for converting the pinned ChickenRice Japanese-to-Chinese Whisper large-v2 model from Hugging Face BF16 weights to MLX FP16.

The authoritative workflow is [MLX_MODEL_CONVERSION_EXECUTION_PLAN.md](MLX_MODEL_CONVERSION_EXECUTION_PLAN.md). Source downloads, converted weights, wheels, reports, and test audio are local assets and are excluded from Git.

## Pinned inputs

- Source: `chickenrice0721/whisper-large-v2-translate-zh-v0.2-st` at `cc6f01704d188c6ed2d1ab84b83734f964c9a45a`
- Converter: `ml-explore/mlx-examples` at `796f5b53cab69a3d48a44233ce21aae889e94a08`
- Python: arm64 3.11
- MLX: 0.32.0
- Output: FP16 only

## Commands

```bash
./dev.sh bootstrap
./dev.sh doctor
./dev.sh lock
./dev.sh fetch-upstream
./dev.sh download
./dev.sh convert
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ./dev.sh verify
./dev.sh smoke test-audio/stage7-90s.mp3
./dev.sh compare test-audio/stage7-90s.mp3 test-audio/stage7-90s.srt
./dev.sh build-runtime
./dev.sh test-runtime
./dev.sh export '/Users/stephenlan/Documents/AI translate'
```

The implemented smoke command performs the stage-seven local MLX GPU inference in strict offline mode and writes an ignored `smoke-result.json` report. The pinned `mlx_whisper` 0.4.3 raises `NotImplementedError` for every non-null `beam_size`; the requested width-one beam is therefore recorded and executed with the equivalent single-group greedy decoder by omitting that unsupported option. The stage-eight compare command aligns a CT2 SRT reference with the matching smoke report and writes an ignored `ct2-comparison.md` for human acceptance. Stage nine builds a pure-Python runtime wheel from the verified upstream checkout and tests it in clean Python 3.10 without PyTorch. Stage ten exports only the verified FP16 artifact to the exact ignored main-project model directory; it refuses non-empty destinations and records an ignored export report.

## Local output

The stage-six artifact is written to:

```text
artifacts/chickenrice-large-v2-translate-zh/fp16/
```

It contains `model.safetensors`, `config.json`, `conversion-manifest.json`, and source metadata. None of these files are committed.

## Upstream license

The pinned converter source is MIT licensed. Its license text is preserved in `LICENSES/MLX_EXAMPLES_MIT.txt`; the ignored upstream clone remains the authoritative source used by the conversion command.
