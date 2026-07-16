# MLX 模型转换独立项目执行方案

> 项目名称：whisper-mlx-convert  
> 项目性质：独立 Git 项目，不属于 AI translate 主项目  
> 编制日期：2026-07-15  
> 目标模型：ChickenRice 日译中 Whisper large-v2  
> 输出策略：只生成 FP16，不生成 Q8/Q4 等量化版本  
> 目标设备：Apple M5 Pro，20 核 GPU、48 GB 统一内存

## 1. 目标

建立一个完全独立、可复现的模型转换项目，负责：

- 下载固定 revision 的 Hugging Face 原始模型。
- 固定并获取 MLX Whisper 官方转换器源码。
- 将 Hugging Face BF16 Whisper 权重转换为 MLX FP16。
- 生成来源、版本、命令和哈希清单。
- 完成结构、离线加载、短音频和质量对照验证。
- 构建不包含 PyTorch 的 runtime-only wheel。
- 将通过验收的模型资产交付给 AI translate 主项目。

该项目不负责字幕扫描、VAD、切块、字幕写入或 .app UI。它只负责模型资产和 MLX runtime 的生产与验证。

## 2. 关键决策

### 2.1 独立项目

项目建议建立在：

~~~text
/Users/stephenlan/Documents/whisper-mlx-convert
~~~

不得建立在 AI translate 主项目内部。两者只通过明确的交付步骤连接，主项目不得通过相对路径依赖转换项目。

### 2.2 FP16 单一路线

首期只输出 FP16：

- 本机具有 48 GB 统一内存，模型容量不是主要约束。
- 目标是日语音频直接生成中文，翻译质量比极限压缩更重要。
- 不做量化可以减少转换候选、质量矩阵和维护成本。
- 性能优化优先放在模型常驻、GPU 选择、切块粒度和同步开销上。
- 后续若需要量化，必须建立新的任务和验收标准。

转换脚本不得接受 --quantize、--q-bits 或 --q-group-size 作为首期项目参数。

### 2.3 两套环境

独立项目包含两个逻辑环境：

1. 转换环境：允许 PyTorch，用于读取和转换 Hugging Face 权重。
2. 正式 runtime wheel：不包含 PyTorch，只保留 MLX 推理模块。

转换环境不会复制进主项目。

## 3. 固定输入与输出

### 3.1 输入锁定

| 项目 | 固定值 |
|---|---|
| 源模型仓库 | chickenrice0721/whisper-large-v2-translate-zh-v0.2-st |
| 源模型 revision | cc6f01704d188c6ed2d1ab84b83734f964c9a45a |
| 源架构 | WhisperForConditionalGeneration |
| 源 dtype | BF16 |
| 源参数规模 | 1,609,692,160 |
| 转换器仓库 | https://github.com/ml-explore/mlx-examples.git |
| 转换器 revision | 796f5b53cab69a3d48a44233ce21aae889e94a08 |
| mlx-whisper 源码版本 | 0.4.3 |
| MLX 首期版本 | 0.32.0 |
| Python | arm64 Python 3.11 |
| 任务 | translate |
| 输入语言 | ja |

### 3.2 输出合同

正式模型资产：

~~~text
artifacts/
└── chickenrice-large-v2-translate-zh/
    └── fp16/
        ├── model.safetensors
        ├── config.json
        ├── conversion-manifest.json
        └── metadata/
            ├── generation_config.source.json
            ├── tokenizer_config.source.json
            ├── special_tokens_map.source.json
            └── source-files.sha256
~~~

正式 runtime 产物：

~~~text
dist/
└── mlx_whisper_runtime_local-0.4.3+runtime.1-py3-none-any.whl
~~~

模型权重、原始下载、构建缓存和 wheel 默认不进入 Git。

## 4. 独立项目目录

~~~text
whisper-mlx-convert/
├── AGENTS.md
├── README.md
├── LICENSES/
│   └── MLX_EXAMPLES_MIT.txt
├── .gitignore
├── pyproject.toml
├── uv.lock
├── dev.sh
├── config/
│   ├── source-lock.json
│   └── expected-model.json
├── scripts/
│   ├── fetch_upstream.sh
│   ├── download_source.py
│   ├── convert_fp16.py
│   ├── build_manifest.py
│   ├── verify_structure.py
│   ├── smoke_transcribe.py
│   ├── compare_with_ct2.py
│   ├── build_runtime_wheel.py
│   └── export_to_main.py
├── packages/
│   └── mlx-whisper-runtime-local/
│       ├── pyproject.toml
│       └── README.md
├── upstream/                 # ignored
├── hf-source/                # ignored
├── artifacts/                # ignored
├── build/                    # ignored
├── dist/                     # ignored
├── test-audio/               # ignored
├── reference-output/         # ignored
└── reports/                  # ignored
~~~

## 5. Git 与本地资产规则

### 5.1 应提交

- 环境和依赖定义。
- 固定 revision 配置。
- 下载、转换、验证和导出脚本。
- runtime-only wheel 的构建定义。
- 上游许可证和来源说明。
- 不含机器路径和敏感信息的示例 manifest。
- README 和执行说明。

### 5.2 不应提交

- .venv、upstream、hf-source、artifacts、build、dist。
- test-audio、reference-output、reports。
- 模型和 wheel。
- Hugging Face token。
- 设备序列号、硬件 UUID 或用户缓存。

### 5.3 建议 .gitignore

~~~gitignore
.venv/
upstream/
hf-source/
artifacts/
build/
dist/
test-audio/
reference-output/
reports/
*.safetensors
*.npz
*.pt
*.bin
*.whl
__pycache__/
.pytest_cache/
.ruff_cache/
.DS_Store
~~~

## 6. 项目命令入口

独立项目应提供自己的 dev.sh，所有 Python 命令都通过它运行。

~~~text
./dev.sh bootstrap
./dev.sh doctor
./dev.sh lock
./dev.sh download
./dev.sh convert
./dev.sh verify
./dev.sh smoke <audio-path>
./dev.sh compare <audio-path> <ct2-output>
./dev.sh build-runtime
./dev.sh test-runtime
./dev.sh export <AI-translate-root>
./dev.sh all <audio-path> <ct2-output>
~~~

规则：

- bootstrap 只在 .venv 不存在时创建环境。
- convert 只生成 FP16。
- verify 不执行下载。
- export 默认拒绝覆盖非空目标目录。
- all 在任一步失败时停止，不交付半成品。

## 7. 阶段一：创建项目骨架

### 7.1 创建目录和 Git 项目

~~~bash
mkdir -p /Users/stephenlan/Documents/whisper-mlx-convert
cd /Users/stephenlan/Documents/whisper-mlx-convert
git init -b main
~~~

不要从主项目复制 .venv、models 或缓存。

### 7.2 创建独立环境

~~~bash
/opt/homebrew/bin/uv venv --python 3.11 .venv
/opt/homebrew/bin/uv sync --python .venv/bin/python
~~~

环境检查：

~~~text
platform.machine() == arm64
Python 3.11.x
mlx 可导入
torch 可在转换环境导入
至少 15 GB 可用磁盘
~~~

### 7.3 依赖分组

转换依赖：

- mlx
- torch
- huggingface_hub
- safetensors
- tqdm

开发依赖：

- pytest
- ruff
- mypy
- build

模型推理的 runtime-only 依赖在单独 package 定义中维护。

## 8. 阶段二：获取固定上游转换器

scripts/fetch_upstream.sh 应：

1. 克隆 ml-explore/mlx-examples。
2. checkout 固定 revision。
3. 验证实际 HEAD 完全相等。
4. 验证 whisper/convert.py 存在。
5. 要求上游工作区干净。

等价命令：

~~~bash
git clone https://github.com/ml-explore/mlx-examples.git upstream/mlx-examples
git -C upstream/mlx-examples checkout 796f5b53cab69a3d48a44233ce21aae889e94a08
git -C upstream/mlx-examples rev-parse HEAD
~~~

不得直接使用浮动 main 执行正式转换。

## 9. 阶段三：下载固定源模型

### 9.1 下载脚本要求

scripts/download_source.py 必须：

- 使用固定 repo ID 和 revision。
- 输出到 hf-source/chickenrice-translate。
- 不读取主项目模型目录。
- 下载后生成文件列表与 SHA-256。
- 检查必需资产。
- 重复运行时验证，而不是无条件重下。

核心调用：

~~~python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="chickenrice0721/whisper-large-v2-translate-zh-v0.2-st",
    revision="cc6f01704d188c6ed2d1ab84b83734f964c9a45a",
    local_dir="hf-source/chickenrice-translate",
)
~~~

### 9.2 必需文件

- model.safetensors
- config.json
- generation_config.json
- tokenizer.json
- tokenizer_config.json
- special_tokens_map.json
- added_tokens.json
- merges.txt
- vocab.json
- normalizer.json
- preprocessor_config.json

### 9.3 源配置检查

| 字段 | 期望值 |
|---|---:|
| architectures[0] | WhisperForConditionalGeneration |
| model_type | whisper |
| d_model | 1280 |
| encoder_layers | 32 |
| decoder_layers | 32 |
| encoder_attention_heads | 20 |
| decoder_attention_heads | 20 |
| vocab_size | 51865 |
| num_mel_bins | 80 |
| max_source_positions | 1500 |
| max_target_positions | 448 |
| torch_dtype | bfloat16 |

任务元数据：

~~~text
language = ja
task = translate
no_timestamps_token_id = 50363
~~~

## 10. 阶段四：执行 FP16 转换

### 10.1 转换命令

~~~bash
CONVERTER=upstream/mlx-examples/whisper/convert.py
SOURCE=hf-source/chickenrice-translate
OUTPUT=artifacts/chickenrice-large-v2-translate-zh/fp16
./dev.sh python "$CONVERTER" --torch-name-or-path "$SOURCE" --mlx-path "$OUTPUT" --dtype float16
~~~

禁止附加：

~~~text
--quantize
--q-bits
--q-group-size
~~~

### 10.2 包装脚本要求

scripts/convert_fp16.py 应在调用上游转换器前后：

- 验证源模型和转换器 revision。
- 清晰打印输入、输出目录。
- 输出目录已存在时默认拒绝覆盖。
- 失败时不把目录标记为完成。
- 成功后验证 model.safetensors 和 config.json。
- 将源 metadata 复制到输出 metadata 目录。
- 原子写入最终 manifest。

### 10.3 预期输出

~~~text
model.safetensors
config.json
~~~

正式 config.json 不应包含 quantization 字段。

## 11. 阶段五：生成转换清单

conversion-manifest.json 至少包含：

~~~json
{
  "schema_version": 1,
  "artifact": "chickenrice-large-v2-translate-zh-fp16",
  "source_repo": "chickenrice0721/whisper-large-v2-translate-zh-v0.2-st",
  "source_revision": "cc6f01704d188c6ed2d1ab84b83734f964c9a45a",
  "converter_repo": "ml-explore/mlx-examples",
  "converter_revision": "796f5b53cab69a3d48a44233ce21aae889e94a08",
  "mlx_whisper_version": "0.4.3",
  "mlx_version": "0.32.0",
  "python_version": "3.11.x",
  "platform": "arm64",
  "dtype": "float16",
  "quantization": null,
  "language": "ja",
  "task": "translate",
  "files": {
    "model.safetensors": "sha256:<digest>",
    "config.json": "sha256:<digest>"
  }
}
~~~

manifest 不得包含硬件序列号、Hardware UUID、访问 token 或缓存中的签名 URL。

## 12. 阶段六：结构验证

scripts/verify_structure.py 必须离线检查：

- model.safetensors 存在且非空。
- config.json 合法。
- model_type 为 whisper。
- n_audio_state 为 1280。
- n_audio_layer 和 n_text_layer 均为 32。
- n_audio_head 和 n_text_head 均为 20。
- n_vocab 为 51865。
- n_mels 为 80。
- 不存在 quantization 配置。
- manifest 哈希与当前文件一致。
- metadata 中任务为 translate、语言为 ja。

~~~bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ./dev.sh verify
~~~

## 13. 阶段七：MLX 冒烟测试

### 13.1 测试音频

准备 30-90 秒清晰日语音频：

- 有人工确认的日语内容。
- 有 CT2 当前中文输出作为参考。
- 无版权或隐私传播风险。
- 不提交到 Git。

### 13.2 推理参数

~~~python
result = mlx_whisper.transcribe(
    audio_path,
    path_or_hf_repo=model_path,
    language="ja",
    task="translate",
    beam_size=1,
    condition_on_previous_text=False,
    word_timestamps=False,
)
~~~

### 13.3 冒烟门槛

- MLX 实际默认设备为 GPU。
- 离线加载成功。
- 输出文本和 segments 非空。
- 输出主体为中文。
- 时间戳非负、单调且不越界。
- 不出现明显重复循环。
- 不错误地输出大量日语原文。

## 14. 阶段八：与 CT2 对照

scripts/compare_with_ct2.py 生成：

- 规范化后的全文。
- 按时间段并排显示 CT2 与 MLX。
- 文本长度比例。
- 空段、重复段、重叠段统计。
- 专有名词差异列表。
- 人工评价字段。

人工检查：

- 中文完整性与语义。
- 专有名词。
- 数字、日期和单位。
- 长句连贯性。
- 幻觉、重复和漏译。
- 标点与断句。

只有人工确认无重大质量退化才能交付主项目。

## 15. 阶段九：构建 Runtime-only wheel

### 15.1 目的

官方 mlx-whisper 安装元数据声明 PyTorch 依赖，但正式推理路径不需要转换模块。独立项目从固定上游 revision 构建裁剪 wheel，使主项目不安装 PyTorch。

### 15.2 包含内容

- mlx_whisper 的运行模块：audio、decoding、load_models、timing、tokenizer、transcribe、whisper。
- __init__.py、_version.py。
- 必需 assets。
- 上游 MIT LICENSE。

### 15.3 排除内容

- torch_whisper.py。
- convert.py。
- 测试音频。
- PyTorch 依赖。
- 模型权重。

### 15.4 运行依赖

~~~text
mlx==0.32.0
numpy
numba
tqdm
more-itertools
tiktoken
huggingface_hub
scipy
~~~

### 15.5 构建与验证

~~~bash
./dev.sh build-runtime
./dev.sh test-runtime
~~~

test-runtime 必须在干净临时环境中：

- 安装新 wheel。
- 执行 pip check。
- 确认 import mlx_whisper 成功。
- 确认 torch 未安装。
- 离线加载 FP16 模型。
- 对短音频完成一次 GPU 推理。

wheel 必须记录上游仓库、revision 和本地 runtime 包版本。

## 16. 阶段十：向主项目交付

### 16.1 模型目标

~~~text
/Users/stephenlan/Documents/AI translate/models/mlx/translate/fp16/
~~~

交付：

- model.safetensors
- config.json
- conversion-manifest.json
- metadata/

### 16.2 Runtime wheel 安装

~~~bash
cd '/Users/stephenlan/Documents/AI translate'
WHEEL=/Users/stephenlan/Documents/whisper-mlx-convert/dist/mlx_whisper_runtime_local-0.4.3+runtime.1-py3-none-any.whl
./dev.sh pip install "$WHEEL"
~~~

### 16.3 安全导出规则

scripts/export_to_main.py 必须：

- 验证目标是预期主项目。
- 只允许 models/mlx/translate/fp16。
- 默认拒绝覆盖已有非空目录。
- 复制后重新计算哈希。
- 不复制环境、缓存或测试音频。
- 输出导出报告。

### 16.4 主项目验收

~~~bash
./dev.sh python -m pip check
./dev.sh python -c "import mlx, mlx_whisper; print(mlx.__version__, mlx_whisper.__version__)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ./dev.sh python infer.py --help
~~~

随后由主项目 MLX backend 集成测试消费模型资产。

## 17. 报告与可复现性

每次正式转换生成：

~~~text
reports/<UTC-date>-<source-short-sha>-<converter-short-sha>/
~~~

报告包括：

- environment.txt
- dependencies.txt
- source-files.sha256
- artifact-files.sha256
- conversion-command.txt
- conversion-timing.json
- structure-verification.json
- smoke-result.json
- ct2-comparison.md
- runtime-wheel-verification.json
- export-report.json

报告中的个人路径应规范化，避免传播本机私有信息。

## 18. 失败处理

| 失败点 | 处理 |
|---|---|
| 上游 revision 不匹配 | 立即停止，不使用浮动 main |
| HF 下载不完整 | 重新验证或重下缺失文件 |
| 转换中断 | 隔离未完成输出，不生成完成 manifest |
| config 结构不符 | 停止，不导出 |
| 离线加载失败 | 检查 runtime assets，禁止主项目接入 |
| 输出不是中文 | 检查 language、task 和 tokenizer |
| 时间轴异常 | 保存结果，停止交付 |
| runtime wheel 仍需要 torch | 修正包边界，禁止安装到主项目 |
| 目标目录已存在 | 默认拒绝覆盖，要求显式替换决策 |

## 19. 完成定义

- 项目是独立 Git 仓库，与主项目无嵌套关系。
- 所有命令通过本项目 dev.sh 执行。
- 源模型和转换器 revision 均固定并验证。
- 只生成一个 FP16 正式模型。
- 正式模型不存在量化配置。
- 转换 manifest 和 SHA-256 完整。
- 模型可在离线模式下由 MLX GPU 加载。
- 短音频日译中冒烟测试通过。
- 与 CT2 的人工质量对照通过。
- runtime-only wheel 不包含 PyTorch。
- wheel 在干净环境中通过 pip check 和推理测试。
- 模型和 wheel 可安全交付主项目。
- 原始权重、转换产物和测试音频均未进入 Git。

## 20. 推荐提交顺序

1. chore: initialize standalone MLX conversion project
2. build: pin conversion and development dependencies
3. feat: fetch pinned MLX Whisper converter source
4. feat: download and verify pinned ChickenRice source model
5. feat: convert ChickenRice model to MLX FP16
6. feat: generate reproducible conversion manifest
7. test: verify offline MLX model loading and timestamps
8. feat: build PyTorch-free MLX Whisper runtime wheel
9. feat: add guarded export to AI translate project
10. docs: record conversion and acceptance workflow

## 21. 参考资料

- MLX Whisper 官方说明：<https://github.com/ml-explore/mlx-examples/tree/main/whisper>
- MLX Whisper 转换器：<https://github.com/ml-explore/mlx-examples/blob/main/whisper/convert.py>
- ChickenRice 原始模型：<https://huggingface.co/chickenrice0721/whisper-large-v2-translate-zh-v0.2-st>
- MLX 统一内存：<https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html>
- mlx-whisper PyPI：<https://pypi.org/project/mlx-whisper/>
- MLX PyPI：<https://pypi.org/project/mlx/>
