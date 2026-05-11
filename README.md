# CS210 LLM Infra

CS210 LLM Infra optimizes a Mixtral-8x7B MLPerf Inference benchmark workflow for a specific model and system cluster to improve LLM inference efficiency.

## Repository Layout

```text
.
├── environment.yml
├── language/mixtral-8x7b/
├── loadgen/
└── output/                 # local benchmark outputs, ignored by git
```

## Create the Base Conda Environment

`environment.yml` contains the base Python, PyTorch, Transformers, dataset, and evaluation packages. It intentionally does not include FlashAttention, MLPerf LoadGen, or MBXP/mxeval because those are installed separately.

```bash
conda env create -f environment.yml
conda activate mixtral-fa2
```

If the environment already exists:

```bash
conda env update -n mixtral-fa2 -f environment.yml
conda activate mixtral-fa2
```

## Install FlashAttention 2

Download the FlashAttention 2 wheel that matches your Python, CUDA, PyTorch, and CXX ABI from:

https://github.com/zipzou/flash-attention/releases

Then install the downloaded wheel:

```bash
pip install /path/to/flash_attn-*.whl
```

## Install MLPerf LoadGen

Build and install the local LoadGen package from this repository:

```bash
pip install -e ./loadgen
```

You can verify the Python binding with:

```bash
python -c "import mlperf_loadgen as lg; print(lg.__file__)"
```

## Install MBXP Evaluation Dependencies

Install the Python MBXP evaluator dependency:

```bash
pip install --no-build-isolation \
  "git+https://github.com/amazon-science/mxeval.git@e09974f990eeaf0c0e8f2b5eaff4be66effb2c86"
```

MBXP also executes generated code in multiple languages. The original benchmark Dockerfile installs the following Ubuntu packages:

```bash
sudo apt-get update
sudo apt-get install -y \
  git wget curl build-essential autoconf bison \
  libssl-dev libreadline-dev zlib1g-dev libyaml-dev \
  libncurses5-dev libffi-dev libgdbm-dev \
  software-properties-common ca-certificates lsb-release apt-transport-https \
  openjdk-8-jdk npm scala dotnet6 zip unzip
```

For PHP 8.0, the original Dockerfile uses the `ondrej/php` PPA:

```bash
sudo add-apt-repository ppa:ondrej/php
sudo apt-get update
sudo apt-get install -y php8.0
```

The original mxeval setup script also installs/configures language runtimes. If you need full MBXP language coverage, clone mxeval and run its Ubuntu setup script:

```bash
git clone https://github.com/amazon-science/mxeval.git /tmp/mxeval
cd /tmp/mxeval
sed -i 's/sudo//g' language_setup/ubuntu.sh
sed -i 's/source/PS1=1 source/g' language_setup/ubuntu.sh
sed -i 's/npx tsc/tsc/g' mxeval/execution.py
PATH="$HOME/.rbenv/bin:$PATH" bash language_setup/ubuntu.sh
```

## Run the Mixtral Benchmark

Use the scripts under `language/mixtral-8x7b/`. Local model and dataset paths can be overridden through environment variables, for example:

```bash
cd language/mixtral-8x7b
CHECKPOINT_PATH=/path/to/Mixtral-8x7B-Instruct-v0.1 \
DATASET_PATH=/path/to/09292024_mixtral_15k_mintoken2_v1.pkl \
bash run_offline_performance_local.sh
```

Benchmark outputs should stay under `output/` or another ignored local output directory.
