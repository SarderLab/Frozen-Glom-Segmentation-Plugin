# DigitAb_DA
Domain Adaptive Glom Segmentation Plugin

## Contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Models](#models)
- [Evaluation](#evaluation)
- [Examples](#examples)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Overview

DigitAb_DA Glom Segmentation is a Slicer CLI Plugin for domain-adaptive glomerulus segmentation in histopathology images. It provides preprocessing, model zoo integration, domain adaptation training routines, and evaluation utilities to transfer segmentation models between staining protocols, scanners, or institutions. This plugin is deployed on [Computational Microscopy Imaging Lab](https://cmilab.nephrology.medicine.ufl.edu/)'s DSA[Digital Slide Archive](https://github.com/DigitalSlideArchive). 

## Installation

Prerequisites:
- Python 3.11+
- CUDA 12+ (optional, for GPU)


Deploying in DSA
```bash
docker build -t [image_name]:[tag]
docker push [image_name]:[tag]
```
Then go onto DSA and import plugin by specifying the `image_name:tag`

Running Locally with GPU as SLURM Job
```bash
cd FrozenGlomSegmentation/DigitAb_DA
sbatch s_run.sh
```

## Usage
Configuration:
- FrozenGlomSegmentation/DigitAb_DA/exps/*.yaml define dataset paths, augmentation, model, optimizer, scheduler, and domain adaptation hyperparameters. Specify the path to this `yaml` in the SLURM script
- Use reproducible seeds and explicit device selection (CPU/GPU) in configs.

## Dataset

Supported formats: TIFF, SVS, TIF, SCN, CZI for Whole Slide Images.
Preprocessing steps handled by the plugin:

Specify path to the dataset with all images in the directory. Also include a txt file with paths to all these images and keep this text file also in the directory.

## Models

Included model architectures:

Model selection example in config:
```yaml
model:
    name: unet
    encoder: resnet34
    pretrained: true
    input_channels: 3
    classes: 2
```

Checkpointing:
- Automatic saving of best checkpoint by validation metric
- Resume training from checkpoint supported

## Evaluation

Metrics provided:
- Dice coefficient / F1
- IoU
- Precision, Recall
- Average Hausdorff distance (optional)

## Contributing

Contributions welcome. Suggested workflow:
- Fork the repo and create a feature branch
- Write tests for new functionality
- Follow project coding style (black, flake8)
- Open a pull request with description and reference issues

Code of conduct: be respectful and provide reproducible changes.

## License

MIT License — see LICENSE file for full terms.

## Contact

Project maintainer: anishtatke@ufl.edu
For issues and feature requests: https://github.com/SarderLab/DigitAb_DA/issues