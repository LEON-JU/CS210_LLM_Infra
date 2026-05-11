# SUT 后端原理说明

本文档说明当前 `mixtral-8x7b` benchmark 中 SUT 后端的工作方式，并区分原版 HuggingFace 后端和我们已经添加的优化。这个后端适合作为课程作业中的 baseline，用来和后续 vLLM、TensorRT-LLM 等高性能后端对比。

## 1. SUT 在 benchmark 中的位置

SUT 是 System Under Test，即被 MLPerf LoadGen 调用的推理系统。

当前 benchmark 主流程是：

```text
main.py
  -> 创建 Dataset / QSL
  -> 创建 SUT
  -> LoadGen StartTestWithLogSettings(...)
  -> LoadGen 调用 SUT.issue_queries(...)
  -> SUT 执行模型推理
  -> SUT 调用 QuerySamplesComplete(...)
  -> LoadGen 记录输出、延迟和吞吐
```

LoadGen 不关心模型具体用什么后端。它只要求 SUT 在收到 query 后，最终调用：

```python
lg.QuerySamplesComplete(response)
```

accuracy 模式下，LoadGen 会把输出 token 写到：

```text
mlperf_log_accuracy.json
```

后续再由：

```text
evaluate-accuracy.py
```

计算 OpenOrca / GSM8K / MBXP 指标。

## 2. 原版后端的基本结构

原版后端是一个 HuggingFace Transformers 后端。

核心文件：

```text
main.py
SUT.py
dataset.py
```

### 2.1 `main.py`

`main.py` 负责：

- 解析命令行参数
- 创建 LoadGen settings
- 判断是 Offline 还是 Server
- 判断是 AccuracyOnly 还是 PerformanceOnly
- 创建对应的 SUT
- 启动 LoadGen

核心逻辑：

```text
Offline -> SUT
Server  -> SUTServer
```

当前我们主要使用：

```text
Offline + AccuracyOnly
```

### 2.2 `Dataset`

原始数据已经预处理成 pkl 文件：

```text
09292024_mixtral_15k_mintoken2_v1.pkl
```

其中包含：

- `input`: prompt 文本
- `tok_input`: tokenized 输入
- `gt_output`: ground truth
- `dataset`: 数据集类别，包含 GSM8K / OpenOrca / MBXP

原版实现会在初始化时加载 pkl，并保存输入文本、输入长度和数据集类别。

### 2.3 `SUT`

Offline 场景使用 `SUT` 类。

原版执行流程：

```text
LoadGen 发来 query_samples
  -> SUT.issue_queries(...)
  -> query 被切成 batch 后放入 queue
  -> worker 线程 process_queries(...)
  -> 取出 prompt 文本
  -> tokenizer.batch_encode_plus(...)
  -> model.generate(...)
  -> postProcess(...)
  -> QuerySamplesComplete(...)
```

在原版实现里，模型推理直接使用：

```python
AutoModelForCausalLM.from_pretrained(...)
model.generate(...)
```

这是一条通用 HuggingFace 推理路径，优点是简单、容易验证正确性；缺点是性能不是重点。

## 3. 原版后端的性能特点

这个后端是功能性参考实现，不是高性能推理后端。

主要特点：

- 使用 HuggingFace `generate()`。
- 默认没有 Tensor Parallel。
- batching 由 SUT 简单按 `batch_size` 切分 query。
- 没有 continuous batching。
- 没有 paged KV cache。
- 没有专门的 MoE kernel 调度优化。
- 每个 batch 完成后会进行 Python postprocess。
- accuracy 模式会写出每个 batch 的 `run_outputs/q*.pkl`。

因此，它适合作为 baseline：

- 易于理解
- 易于修改
- 输出格式直接兼容 LoadGen
- 方便验证 accuracy

但不适合作为最终性能最优实现。

## 4. 原版 Offline 后端流程

Offline 模式下，LoadGen 会一次性给 SUT 很多 query。

当前 SUT 的处理方式是：

```text
issue_queries(query_samples)
  -> 按 batch_size 切分
  -> 放入 queue

process_queries()
  -> 每次从 queue 取一个 batch
  -> 收集 batch 内的 prompt 文本
  -> tokenizer 做 padding 和编码
  -> batch tensor 放到输入设备
  -> model.generate(...)
  -> 从输出中裁掉 prompt 部分
  -> 按 MBXP stop sequence 做截断
  -> 写 run_outputs/q*.pkl
  -> QuerySamplesComplete
```

这里的速度主要取决于：

- `batch_size`
- `max_new_tokens`
- 模型后端是否能充分利用 GPU
- KV cache 管理效率
- 两卡并行方式

## 5. 原版 Server 后端流程

Server 模式使用 `SUTServer`。

它额外使用 `FirstTokenStreamer`，用于上报首 token：

```text
model.generate(..., streamer=tokens_streamer)
  -> FirstTokenComplete(...)
  -> QuerySamplesComplete(...)
```

Server 模式更接近在线服务，需要关注：

- 首 token 延迟
- 单请求完成延迟
- QPS

不过 README 中说明 Server GPU 路径没有充分验证，因此当前课程实验建议优先使用 Offline。

## 6. 我们已经添加的优化

在保留原版 HuggingFace SUT 架构的前提下，我们做了几类优化。

### 6.1 显式两卡模型分层

原版使用 `device_map="auto"` 时，可能把部分参数 offload 到 CPU。

我们改成了手写 `device_map`：

```text
model.embed_tokens  -> cuda:0
model.layers.0-15   -> cuda:0
model.layers.16-31  -> cuda:1
model.norm          -> cuda:1
lm_head             -> cuda:1
```

这是一种 layer-level model parallel。

它的作用：

- 避免单卡显存不足
- 尽量让全部权重留在两张 GPU 上
- 保持 HuggingFace 后端不大改

它不是 tensor parallel。单个 token 经过模型时，大致是：

```text
cuda:0 计算前 16 层
  -> hidden states 传到 cuda:1
cuda:1 计算后 16 层和 lm_head
```

因此 batch 太小时，两张 GPU 的并行度不高。

### 6.2 无 CPU / disk offload 校验

加载完成后会检查：

- `hf_device_map` 中不能有 `cpu`
- 不能有 `disk`
- 参数和 buffer 不能留在 `meta`
- 所有参数和 buffer 必须在 `cuda:0` 或 `cuda:1`

如果发现 offload，程序直接报错。

这样可以确保测试时模型权重真的在 GPU 上，不会因为 CPU offload 导致速度异常慢。

### 6.3 bf16 权重加载

当前加载时显式指定：

```python
torch_dtype=torch.bfloat16
```

Mixtral-8x7B 本地 safetensors 权重约 87 GiB，bf16 是合适的加载格式。

### 6.4 Flash Attention 2

新增参数：

```bash
--attn-implementation {flash_attention_2,sdpa,eager}
```

默认：

```bash
--attn-implementation flash_attention_2
```

启用 FA2 前会检查：

```python
is_flash_attn_2_available()
```

Flash Attention 2 的作用：

- 减少 attention 计算过程中的临时显存
- 提升 attention kernel 效率
- 对长序列和较大 batch 更有帮助

但它不会减少：

- 模型权重大小
- KV cache 大小

### 6.5 Dataset 不占 GPU 显存

原先 dataset 初始化时可能把预处理 token tensor 放到 `cuda:0`。

现在改为：

- pkl 加载到 CPU
- `tok_input` 保留为 CPU Python list
- dataset 初始化后不占 GPU 显存

这样 GPU 显存主要留给：

- 模型权重
- KV cache
- 运行时 activation

### 6.6 进度条和日志

新增了 `tqdm` 进度显示：

- `Dataset load`
- `Model load`
- checkpoint shard 加载进度
- `Test progress`

加载后还会打印：

- 最终 `hf_device_map`
- 每张 GPU 的已用 / 空闲显存

## 7. 当前后端为什么还是慢

虽然加了上述优化，但它仍然不是高性能后端。

主要原因：

1. `device_map` 是分层切分，不是 Tensor Parallel。
2. HuggingFace `generate()` 是通用实现。
3. 没有 continuous batching。
4. 没有 paged KV cache。
5. MoE 路由和 expert 计算没有专门优化。
6. batch 太小时 GPU 利用率很低。

之前观察到：

```text
BATCH_SIZE=1
每条样本约 11-12 秒
GPU 利用率约 16%-23%
```

这说明慢的主要原因不是显存，而是当前后端没有充分利用 GPU。

提高 `BATCH_SIZE` 可以显著改善利用率，但不会改变这个后端的基本性质。

## 8. 作为课程作业 baseline 的价值

当前 SUT 后端适合作为 baseline，因为它：

- 使用 MLPerf 原始参考实现思路
- 基于 HuggingFace，代码直观
- 能清楚展示 LoadGen 和 SUT 如何交互
- 能生成标准 accuracy log
- 容易做增量优化对比

可以把实验分成几档：

```text
Baseline 1: 原版 HF SUT + device_map auto
Baseline 2: 显式两卡分层 + 无 offload
Baseline 3: 显式两卡分层 + Flash Attention 2
Baseline 4: 提高 batch size
Optimized: vLLM / TensorRT-LLM / SGLang 后端
```

对比指标可以包括：

- 模型是否成功加载
- 是否发生 CPU / disk offload
- 单样本平均耗时
- 总吞吐
- GPU 利用率
- 峰值显存
- accuracy 是否达标

## 9. 和 vLLM 后端的区别

如果切换到 vLLM，架构通常会变成：

```text
vLLM server 单独部署
  -> SUT 通过 HTTP / OpenAI-compatible API 发请求
  -> vLLM 生成文本
  -> SUT 把输出转成 token ids
  -> QuerySamplesComplete
```

vLLM 的优势：

- tensor parallel
- continuous batching
- paged KV cache
- 更高 GPU 利用率
- 更适合大 batch / 高并发生成

因此，vLLM 更适合作为优化后端；当前 HuggingFace SUT 更适合作为 baseline。

