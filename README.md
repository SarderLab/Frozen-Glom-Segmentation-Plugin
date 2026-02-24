# Frozen Glom Segmentation

**Semi-Supervised Domain-Adaptive Glomerulus Segmentation for Whole Slide Images**

Developed by the [Sarder Lab](https://cmilab.nephrology.medicine.ufl.edu/) at the University of Florida. Deployed on the [Digital Slide Archive (DSA)](https://github.com/DigitalSlideArchive) and available for local execution without DSA/Girder.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Repository Structure](#repository-structure)
- [Deployment Modes](#deployment-modes)
  - [DSA / Girder (Production)](#1-dsa--girder-production)
  - [Local / Notebook (Development)](#2-local--notebook-development)
- [Supported Formats](#supported-formats)
- [Configuration](#configuration)
- [Output](#output)
- [License](#license)
- [Contact](#contact)

---

## Overview

Frozen Glom Segmentation is a Slicer CLI plugin that segments glomeruli in frozen tissue Whole Slide Images (WSI) using a semi-supervised domain adaptation framework. The model transfers learned representations across staining protocols, scanners, and institutions without requiring fully annotated target-domain data.

The plugin ships with a pre-trained checkpoint (`FUSION_FGS_Frozen_v1.pth`) and supports two execution paths:

| Mode | Entry Point | Requires Girder? | GPU |
|------|-------------|-----------------|-----|
| DSA / Girder | `GlomSeg.py` | Yes | NVIDIA CUDA |
| Local / Notebook | `GlomSegLocal.py` | No | Optional (CPU/MPS fallback) |

---

## Architecture

- **Encoder:** ResNet-50 with dilated convolutions and FPN
- **Decoder:** DeepLabV3+ with ASPP (dilations 6, 12, 18)
- **Training:** Semi-supervised domain adaptation with EMA teacher, adversarial discriminators, and hardness-aware pseudo-labeling
- **Inference:** Sliding-window patch prediction over full WSI with high-confidence thresholding

---

## Repository Structure

```
DigitAb_DA/
├── FrozenGlomSegmentation/
│   ├── cli/
│   │   └── GlomSeg/
│   │       ├── GlomSeg.py           # DSA entry point (Girder-coupled)
│   │       ├── GlomSegLocal.py      # Local entry point (Girder-free)
│   │       └── GlomSeg.xml          # Slicer CLI parameter schema
│   └── DigitAb_DA/
│       ├── predict_semi.py          # Inference pipeline
│       ├── train_DA_test.py         # Domain adaptation training
│       └── imas/
│           ├── models/              # ResNet encoder, DeepLabV3+ decoder
│           ├── dataset/             # WSI data loaders, XML annotation output
│           └── utils/               # Checkpointing, logging, post-processing
├── Dockerfile                       # Production image (CUDA, DSA deployment)
├── Dockerfile.notebook              # Local image (CPU/MPS, multi-arch)
├── requirements-local.txt           # Dependencies without Girder packages
├── setup.py
└── README.md
```

---

## Deployment Modes

### 1. DSA / Girder (Production)

The plugin runs as a Slicer CLI task inside DSA. Girder handles authentication, file staging, and annotation upload.

**Build and push the Docker image:**
```bash
docker build -t <image_name>:<tag> .
docker push <image_name>:<tag>
```

Then register the image in DSA under **PluginManager** by specifying `image_name:tag`.

**Requirements:**
- NVIDIA GPU with CUDA 12.6+
- Docker with NVIDIA Container Toolkit
- A running DSA instance

**What happens at runtime:**
1. DSA passes a Girder file ID and API token to `GlomSeg.py`
2. The plugin downloads the WSI to `/mnt/girder_worker`
3. Inference runs on the downloaded file
4. Annotation XMLs are converted to JSON and uploaded back to DSA as annotations

---

### 2. Local / Notebook (Development)

Run inference locally without DSA or Girder. All inputs and outputs are plain filesystem paths. Supports **ARM64 (Apple Silicon)** and **AMD64** natively — no `--platform` flag needed.

**Build the image:**
```bash
docker build -f Dockerfile.notebook -t glomseg-notebook .
```

**Run batch prediction:**
```bash
docker run \
  -v /path/to/slides:/workspace/input \
  -v /path/to/model/FUSION_FGS_Frozen_v1.pth:/workspace/model.pth:ro \
  -v /path/to/output:/workspace/output \
  glomseg-notebook \
  python /opt/GlomSegmentation/FrozenGlomSegmentation/cli/GlomSeg/GlomSegLocal.py \
    --input_image /workspace/input/slide.tif \
    --model_file  /workspace/model.pth \
    --output_dir  /workspace/output
```

**Run JupyterLab:**
```bash
docker run -p 8888:8888 \
  -v /path/to/slides:/workspace/input \
  -v /path/to/model:/workspace/model \
  -v /path/to/output:/workspace/output \
  glomseg-notebook
```
Then open `http://localhost:8888` in your browser.

**CLI arguments for `GlomSegLocal.py`:**

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--input_image` | Yes | — | Path to a single WSI file or a directory of WSI files |
| `--model_file` | Yes | — | Path to model checkpoint (`.pth`) |
| `--output_dir` | Yes | — | Directory to write annotation JSONs |
| `--num_workers` | No | `0` | DataLoader worker processes |
| `--batch_size` | No | `2` | Inference batch size |
| `--region_size` | No | `769` | Sliding window patch size (px) |
| `--step_size` | No | `512` | Sliding window step size (px) |
| `--threshold` | No | `0.6` | Confidence threshold for predictions |
| `--num_classes` | No | `2` | Number of segmentation classes |

**Iterating without rebuilding:**

During development, mount `GlomSegLocal.py` directly into the container to test changes instantly without a full rebuild:

```bash
docker run \
  -v /path/to/FrozenGlomSegmentation/cli/GlomSeg/GlomSegLocal.py:/opt/GlomSegmentation/FrozenGlomSegmentation/cli/GlomSeg/GlomSegLocal.py \
  -v /path/to/slides:/workspace/input \
  -v /path/to/model/FUSION_FGS_Frozen_v1.pth:/workspace/model.pth:ro \
  -v /path/to/output:/workspace/output \
  glomseg-notebook \
  python /opt/GlomSegmentation/FrozenGlomSegmentation/cli/GlomSeg/GlomSegLocal.py \
    --input_image /workspace/input/slide.tif \
    --model_file  /workspace/model.pth \
    --output_dir  /workspace/output
```

Only rebuild the image when `Dockerfile.notebook` or `requirements-local.txt` change.

---

## Supported Formats

| Format | Extension | Scanner |
|--------|-----------|---------|
| Aperio SVS | `.svs` | Leica |
| TIFF / BigTIFF | `.tif`, `.tiff` | Various |
| Zeiss CZI | `.czi` | Zeiss |
| Leica SCN | `.scn` | Leica |

---

## Configuration

Inference parameters are controlled via a YAML config generated automatically at runtime. Key fields:

```yaml
net:
  model_file: /path/to/FUSION_FGS_Frozen_v1.pth
  num_classes: 2
  encoder:
    type: FrozenGlomSegmentation.DigitAb_DA.imas.models.resnet.resnet50
  decoder:
    type: FrozenGlomSegmentation.DigitAb_DA.imas.models.decoder.dec_deeplabv3_plus

predictions:
  confidence_threshold: 0.6
  high_confidence: true
  n_calls: 2

dataset:
  region_size: 769
  step_size: 512
```

For training, edit `FrozenGlomSegmentation/DigitAb_DA/exps/citys_semi372/config_semi_wsi_DA.yaml` and submit via SLURM:

```bash
cd FrozenGlomSegmentation/DigitAb_DA
sbatch s_run.sh
```

---

## Output

**DSA mode:** Annotations are uploaded directly to the DSA item as structured polygon annotations viewable in the DSA viewer.

**Local mode:** For each input slide, the following are written to `--output_dir`:

```
output/
└── <slide_name>.json    # Annotation polygons in DSA-compatible JSON format
```

The JSON follows the DSA annotation schema and can be imported into DSA manually if needed. Intermediate files (`pred.txt`, `config_semi_wsi_DA.yaml`) are automatically cleaned up after a successful run.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) for full terms.

---

## Contact

**Maintainer:** Anish Tatke — anish.tatke@ufl.edu
**Contributor:** Durga Sritha Dongla - durgasrit.dongla@ufl.edu
**Lab:** [Sarder Lab, University of Florida](https://cmilab.nephrology.medicine.ufl.edu/)
**Issues & Feature Requests:** https://github.com/SarderLab/DigitAb_DA/issues
