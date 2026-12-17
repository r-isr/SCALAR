
# [NeurIPS 2026] Controlling Temporal Pseudo-Label Marginals for Stable Online Test-Time Adaptation

**Rani Amar, Ofir Lindenbaum**  
Faculty of Engineering, Bar-Ilan University

**NeurIPS 2026**

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/abs/2611.12242)
[![Project Page](https://img.shields.io/badge/Project-Page-006b54)](https://r-isr.github.io/SCALAR/)
[![Poster](https://img.shields.io/badge/Poster-PDF-blue)](https://r-isr.github.io/SCALAR/static/pdfs/SCALAR_poster.pdf)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official PyTorch implementation of **SCALAR** (Sinkhorn Class-Marginal Regularization).

## Overview

Continual test-time adaptation (CTTA) allows models to adapt online to changing data distributions without labels. However, adaptation can become unstable when early prediction biases are reinforced, causing pseudo-labels to concentrate on a few classes and leading to drift or collapse.

**SCALAR** is a lightweight, plug-and-play module that controls the pseudo-label class distribution over a short temporal window using Sinkhorn balancing.

![SCALAR overview](figures/scalar-overview.png)

SCALAR's benefit is largest when class usage contracts and adaptation becomes unstable.

For example, under fixed label skew and high adaptation speed on ImageNet-C, SCALAR with a uniform target prior:

- Reduces mean corruption error from **86.8% to 48.1%**.
- Reduces collapsed runs from **2/3 to 0/3**.

SCALAR can be integrated into existing test-time adaptation methods without modifying the model architecture.

Visit our [project page](https://r-isr.github.io/SCALAR/) for more results, visualizations, and an explanation of the method.

## Installation

Tested with Python 3.8, PyTorch 1.13.1 and CUDA 11.7. The main dependencies are listed in `requirements.txt`.

```bash
conda create -n scalar python=3.8
conda activate scalar
pip install torch==1.13.1 torchvision==0.14.1 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
```

## Data and models

Datasets (ImageNet-C, CIFAR-10-C, CIFAR-100-C), source checkpoints and the expected folder layout are described in [DATA.md](DATA.md).

Datasets and checkpoints are obtained from their original sources and are subject to their respective licenses.

## Usage

Run the scripts in `bash/` from the repository root. Paths are set with `DATA_DIR` (default `./data`) and, for `scalar.sh` and `scalar_skew.sh`, `CKPT` (default: the ViT checkpoint in `./ckpt`).

```bash
bash bash/scalar.sh            # SCALAR on ImageNet-C (ViT-B/16)
bash bash/scalar_skew.sh       # SCALAR (ViT-B/16), fixed label skew, high adaptation speed
bash bash/eata_scalar.sh       # EATA with SCALAR (ViT-B/16), dynamic label skew, aggressive adaptation
bash bash/tent_cnn.sh          # Tent (ResNet-50)
```

Main options of `main.py` (set inside the scripts):

| Option | Values | Description |
|---|---|---|
| `--prior_mode` | `base`, `uniform`, `correct` | Set in the scripts with `PRIOR_MODE` (default `uniform`). `base`: no SCALAR; `uniform`: uniform target prior; `correct`: true class prior of the stream (requires `--skew`; with `--skew none` it acts as `uniform`) |
| `--tau` | float | temperature of the logit window before Sinkhorn |
| `--window` | int | size of the FIFO logit window |
| `--skew` | `none`, `fixed`, `dynamic` | label skew of the test stream (default: `none`) |
| `--data_set` | `imagenet`, `cifar10`, `cifar100` | dataset |

## Citation

If you find SCALAR useful in your research, please consider citing our work:

```bibtex
@article{amar2026scalar,
  title={Controlling Temporal Pseudo-Label Marginals for Stable Online Test-Time Adaptation},
  author={Amar, Rani and Lindenbaum, Ofir},
  journal={arXiv preprint arXiv:2611.12242},
  year={2026}
}
```

## Questions and feedback

Questions, feedback, and contributions are welcome. Feel free to open a [GitHub issue](https://github.com/r-isr/SCALAR/issues).

## Acknowledgement

This code builds on [Tent](https://github.com/DequanWang/tent), [EATA](https://github.com/mr-eggplant/EATA),
[CoTTA](https://github.com/qinenergy/cotta), [ViDA](https://github.com/Yangsenqiao/vida)
(code base, adapted RobustBench copy and CIFAR source checkpoints) and [RobustBench](https://github.com/RobustBench/robustbench).

## License

MIT, see [LICENSE](LICENSE).
