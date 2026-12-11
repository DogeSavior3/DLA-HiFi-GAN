# HiFi-GAN Neural Vocoder with PyTorch

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## About

This project implements HiFi-GAN in PyTorch for the [HSE Deep Learning in Audio course](https://github.com/markovka17/dla). The vocoder reconstructs 22.05 kHz speech waveforms from log-mel spectrograms and is trained on [LJSpeech](https://keithito.com/LJ-Speech-Dataset/).

## Installation

### Installation with uv

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies.

1. Install uv using the [official instructions](https://docs.astral.sh/uv/getting-started/installation/). On Linux or macOS, you can run

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository and install the locked dependencies.

   ```bash
   git clone https://github.com/DogeSavior3/DLA-HiFi-GAN.git
   cd DLA-HiFi-GAN
   uv sync --locked --python 3.13
   ```

   uv creates a `.venv` environment and downloads Python 3.13 if needed. Dependencies are declared in [pyproject.toml](pyproject.toml) and pinned in [uv.lock](uv.lock).

### Installation with pip

With Python 3.13 installed, clone the repository and install the project in a virtual environment.

```bash
git clone https://github.com/DogeSavior3/DLA-HiFi-GAN.git
cd DLA-HiFi-GAN
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --force-reinstall --no-cache-dir --no-deps "packaging==26.2"
```

In Colab, run the two installation commands with `%pip` from the repository root, then restart the session before importing NeMo. The second command installs the version verified in Colab despite Lightning's declared upper bound on `packaging`.

## How To Use

Run the commands from the repository root.

### Training

Download and extract LJSpeech. The dataset directory should contain `metadata.csv` and `wavs/`. Set `COMET_API_KEY` in your environment to log the run to Comet ML.

**With uv**, run the final training preset on a CUDA GPU.

```bash
uv run python train.py -cn ljspeech_final \
  datasets.train.data_dir=/path/to/LJSpeech-1.1 \
  trainer.save_dir=saved
```

**With pip**, activate the virtual environment and run the same preset with Python.

```bash
source .venv/bin/activate
python train.py -cn ljspeech_final \
  datasets.train.data_dir=/path/to/LJSpeech-1.1 \
  trainer.save_dir=saved
```

The general training command is

```bash
python train.py -cn=CONFIG_NAME HYDRA_CONFIG_ARGUMENTS
```

`CONFIG_NAME` is a config from [src/configs](src/configs), and `HYDRA_CONFIG_ARGUMENTS` are optional overrides. Use `ljspeech_baseline` for the baseline run and `ljspeech_final` for the final training preset.

### Inference

Set `checkpoint.repo_id` and `checkpoint.filename` in [src/configs/hifigan_inference.yaml](src/configs/hifigan_inference.yaml) to select the Hugging Face weights used by inference and the notebook. Set `HF_TOKEN` for a private repository. For local weights, set `inferencer.from_pretrained` for `inference.py` or `from_pretrained` in the synthesis config.

Use [synthesize.py](synthesize.py) with a dataset directory containing `transcriptions/<utterance_id>.txt` or with a single prompt. The dataset command preserves utterance IDs, and the prompt command saves `prompt.wav`.

```bash
python synthesize.py /path/to/test --output-dir synthesized
python synthesize.py --text "Hello, world." --output-dir synthesized
python resynthesize.py /path/to/test/audio --output-dir resynthesized
```

[resynthesize.py](resynthesize.py) takes a directory of original WAV files and reconstructs each one using its log-mel spectrogram. Both scripts accept `--config` to select another synthesis config.

See [demo.ipynb](demo.ipynb) for downloading the final checkpoint, reproducing the reported results, and running synthesis on a sample dataset or your own text.

### Evaluation

Use [calc_metrics.py](calc_metrics.py) to evaluate generated WAV files against reference audio. During training, the audio metrics config enables PESQ and STOI on validation data. The final training preset also logs a sampled UTMOS estimate.

## Credits

- This repository is based on Petr Grinberg's [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).
- The vocoder is based on HiFi-GAN by Jungil Kong, Jaehyeon Kim, and Jaekyoung Bae. [Paper](https://arxiv.org/pdf/2010.05646)

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
