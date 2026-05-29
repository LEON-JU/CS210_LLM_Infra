# Quant Compare

本目录承载本轮 `bnb-4bit` 与 `GPTQ INT4 / W4A16` 的量化和对比实验。

## 目录说明

- `scripts/`: 量化脚本、评测脚本、公共环境脚本
- `manifests/`: 量化配置、校准抽样清单、运行元数据
- `results/`: 两个模型的 accuracy / performance 输出

## 环境要求

现有推理环境不要直接污染。新环境和 cache 都放到数据盘：

```bash
source /root/miniconda3/bin/activate base
conda create -p /root/autodl-tmp/envs/mixtral-gptq --clone /root/miniconda3/envs/mixtral-fa2 -y
conda activate /root/autodl-tmp/envs/mixtral-gptq

export CACHE_ROOT=/root/autodl-tmp/cache
export HF_HOME=/root/autodl-tmp/cache/huggingface
export HF_DATASETS_CACHE=/root/autodl-tmp/cache/huggingface/datasets
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/cache/huggingface/hub
export XDG_CACHE_HOME=/root/autodl-tmp/cache/xdg
export PIP_CACHE_DIR=/root/autodl-tmp/cache/pip
export TMPDIR=/root/autodl-tmp/tmp

python -m pip install --no-cache-dir auto-gptq peft==0.10.0
```

说明：

- 当前仓库最终采用 `auto_gptq` 直连量化路径。
- `transformers 4.46.2 + optimum` 这条 GPTQ 量化链在当前版本组合下不稳定，因此不作为本实验默认方案。

## 量化命令

```bash
source /root/miniconda3/bin/activate /root/autodl-tmp/envs/mixtral-gptq
cd /root/mixtral-8x7b/experiments/quant_compare
./scripts/run_quantize_gptq_int4.sh
```

输出模型固定为：

```text
/root/autodl-fs/model-gptq-int4-w4a16-g128
```

当前脚本默认使用 `256` 条校准样本，以优先保证量化完成速度和稳定性。

## 评测命令

`bnb-4bit` 精度：

```bash
source /root/miniconda3/bin/activate /root/autodl-tmp/envs/mixtral-gptq
cd /root/mixtral-8x7b/experiments/quant_compare
MODE=accuracy ./scripts/run_eval_bnb4bit.sh
```

`bnb-4bit` 性能：

```bash
source /root/miniconda3/bin/activate /root/autodl-tmp/envs/mixtral-gptq
cd /root/mixtral-8x7b/experiments/quant_compare
MODE=performance ./scripts/run_eval_bnb4bit.sh
```

`GPTQ INT4 / W4A16` 精度：

```bash
source /root/miniconda3/bin/activate /root/autodl-tmp/envs/mixtral-gptq
cd /root/mixtral-8x7b/experiments/quant_compare
MODE=accuracy ./scripts/run_eval_gptq_int4.sh
```

`GPTQ INT4 / W4A16` 性能：

```bash
source /root/miniconda3/bin/activate /root/autodl-tmp/envs/mixtral-gptq
cd /root/mixtral-8x7b/experiments/quant_compare
MODE=performance ./scripts/run_eval_gptq_int4.sh
```

## 回传结果

跑完后把下面整个目录交给我分析：

```text
/root/mixtral-8x7b/experiments/quant_compare/results
```

至少应包含：

- `results/bnb4bit/accuracy`
- `results/bnb4bit/performance`
- `results/gptq-int4-w4a16/accuracy`
- `results/gptq-int4-w4a16/performance`

其中每个子目录内应保留：

- accuracy: `loadgen_logs/`、`offline_accuracy_log.log`、`offline_accuracy_eval.log`、`run_outputs/`
- performance: `loadgen_logs/`、主日志、`gpu_profile/`
