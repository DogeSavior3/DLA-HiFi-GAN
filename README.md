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

Try text-to-speech in the [Colab demo](demo.ipynb) or see the [report](hifi-gan-vocoder.pdf) for training results and audio comparisons.

## Installation

### Install with uv (recommended)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
git clone https://github.com/DogeSavior3/DLA-HiFi-GAN.git
cd DLA-HiFi-GAN
uv sync
```

uv creates a `.venv` and finds or downloads a compatible Python 3.13 interpreter. It reads the project requirements from [pyproject.toml](pyproject.toml) and uses the versions recorded in [uv.lock](uv.lock).

> To reproduce the dependency versions from the checked-out commit, run `uv sync --locked --python 3.13`. With `--locked`, uv stops if the lockfile needs to change. Regular setup uses `uv sync`.

### Install with pip (Colab or an existing environment)

Use this route if you already have a Python 3.13 environment. pip resolves the dependencies in `requirements.txt` independently of `uv.lock`. The commands below create a virtual environment for a fresh local setup.

```bash
git clone https://github.com/DogeSavior3/DLA-HiFi-GAN.git
cd DLA-HiFi-GAN
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps "packaging==26.2"
```

In Colab, run the two installation commands with `%pip` from the repository root, then restart the session before importing NeMo. The last command applies the same `packaging` override as the uv setup. Run it after installing the requirements because Lightning 2.4 declares an older upper bound.

## How To Use

Run the commands from the repository root. For the commands shown with plain `python`, activate `.venv` first or use `uv run python` if you installed with uv.

### Training

Download and extract LJSpeech. The dataset directory should contain `metadata.csv` and `wavs/`.

**With uv**, run the final training preset on a CUDA GPU.

```bash
uv run python train.py -cn ljspeech_training \
  datasets.train.data_dir=/path/to/LJSpeech-1.1 \
  trainer.save_dir=saved
```

**With pip**, activate the virtual environment and run the same preset with Python.

```bash
source .venv/bin/activate
python train.py -cn ljspeech_training \
  datasets.train.data_dir=/path/to/LJSpeech-1.1 \
  trainer.save_dir=saved
```

[ljspeech_training.yaml](src/configs/ljspeech_training.yaml) selects the model, dataset, and optimizers through Hydra config groups and sets the trainer options. It is the default for `train.py`. Use Hydra overrides for individual fine-tuning stages, and see [the report](hifi-gan-vocoder.pdf) for the sequence of runs behind the published checkpoint.

### Inference

The inference scripts and demo use the Hugging Face checkpoint selected in [ljspeech_inference.yaml](src/configs/ljspeech_inference.yaml). For local weights, set `inferencer.from_pretrained` for `inference.py` or `from_pretrained` in [synth_inference.yaml](src/configs/synth_inference.yaml).

To reconstruct the LJSpeech validation split with the published checkpoint:

```bash
python inference.py -cn ljspeech_inference datasets.val.data_dir=/path/to/LJSpeech-1.1
```

Use [synthesize.py](synthesize.py) with a dataset directory containing `transcriptions/<utterance_id>.txt` or with a single prompt. The dataset command preserves utterance IDs, and the prompt command saves `prompt.wav`.

```bash
python synthesize.py /path/to/test --output-dir synthesized
python synthesize.py --text "Hello, world." --output-dir synthesized
python resynthesize.py /path/to/test/audio --output-dir resynthesized
```

[resynthesize.py](resynthesize.py) takes a directory of original WAV files and reconstructs each one using its log-mel spectrogram. Both scripts accept `--config` to select another synthesis config.

### Evaluation

Use [calc_metrics.py](calc_metrics.py) to score generated WAV files. Pass a reference directory with matching filenames to add PESQ and STOI to the UTMOS results.

```bash
python calc_metrics.py resynthesized --reference-dir /path/to/test/audio --csv metrics.csv
```

During training, the audio metrics config enables PESQ and STOI on validation data. The training config also logs a sampled UTMOS estimate.

## Credits

- This repository is based on Petr Grinberg's [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).
- The vocoder is based on HiFi-GAN by Jungil Kong, Jaehyeon Kim, and Jaekyoung Bae. [Paper](https://arxiv.org/pdf/2010.05646)

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
