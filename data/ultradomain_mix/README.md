# UltraDomain-Mix 数据获取与论文复现口径

PAGE-RAG 使用 UltraDomain 的 Mix 子集评估跨文档、全局 sensemaking 能力。该数据不是 PAGE-RAG 代码仓库的一部分；请从上游公开来源获取，并遵守其许可证和使用条款。

## 上游来源

- 数据集：[TommyChien/UltraDomain](https://huggingface.co/datasets/TommyChien/UltraDomain)
- 上游项目：[MemoRAG](https://github.com/qhjqhj00/MemoRAG)
- 论文使用的固定 revision：`aa8a51d523f8fc3c5a0ab90dd16b7f6b9dbb5d0d`
- 上游声明许可证：Apache-2.0

## 下载与校验

安装 Hugging Face CLI 后，下载该 revision 的数据集快照：

```bash
huggingface-cli download TommyChien/UltraDomain \
  --repo-type dataset \
  --revision aa8a51d523f8fc3c5a0ab90dd16b7f6b9dbb5d0d \
  --local-dir data/ultradomain_mix/upstream
```

在下载结果中定位 `mix.jsonl`，并将其保存在你自己的本地实验目录。论文使用的原始 Mix 快照具有以下 SHA-256：

```text
3E438F40C91A183A246446DD8435A8C1F0DE004533E9E90F97DDF862D5C39BC9
```

可使用下列命令校验：

```bash
sha256sum path/to/mix.jsonl
```

在 Windows PowerShell 中：

```powershell
Get-FileHash path\to\mix.jsonl -Algorithm SHA256
```

## 论文口径

固定快照包含 130 条 QA 记录、61 个唯一文档上下文；使用官方 GPT-2 tokenizer 复计为 619,009 tokens。原始 130 条 QA 可用于带参考答案的局部或多跳分析。

PAGE-RAG 主文对 UltraDomain-Mix 使用的是独立冻结的 125 条 global-sensemaking 问题，而不是将原始 QA 直接作为主评价问题。这一题集按照 5 位用户、5 类任务、每类 5 题构成，采用 reference-free、双位置的 pairwise LLM judging；质量维度为 comprehensiveness、diversity、empowerment 与 directness。

要严格复现论文结果，除下载相同的 Mix 快照外，还需要使用论文发布时一并提供的冻结问题文件、问题生成元数据、评测提示词和 judge 配置。它们应被视为实验 artifact，而非由本代码包在运行时重新生成；重新生成问题会改变评测分布，不能与论文表格直接比较。

## 数据边界

不要将下载的 Mix 快照、派生缓存、模型回答或评测日志提交到此代码仓库。`data/` 默认忽略这些文件，只跟踪本说明文件。
