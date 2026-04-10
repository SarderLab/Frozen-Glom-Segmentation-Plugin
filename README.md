# Frozen Glom Segmentation

A semi-supervised, domain-adaptive glomerulus segmentation plugin for frozen-section kidney Whole Slide Images (WSIs). Supports two deployment modes: as a **Girder/DSA plugin** (HistomicsUI) and as a **standalone tool** (local CLI, Docker, or Jupyter notebook).

Developed by the [Sarder Lab](https://cmilab.nephrology.medicine.ufl.edu/) at the University of Florida.

---

## Table of Contents

1. [Overview](#overview)
2. [Segmentation Classes](#segmentation-classes)
3. [Architecture & Flow](#architecture--flow)
4. [Core Processing Pipeline](#core-processing-pipeline)
5. [Project Structure](#project-structure)
6. [Prerequisites](#prerequisites)
7. [Installation](#installation)
8. [Running the Plugin](#running-the-plugin)
9. [Configuration Parameters](#configuration-parameters)
10. [Output Format](#output-format)
11. [Model Weights](#model-weights)
12. [See Also](#see-also)
13. [Contact](#contact)

---

## Overview

Frozen Glom Segmentation takes a frozen-section kidney WSI as input and produces polygon annotations for glomeruli. The model is a DeepLabV3+ segmentation network (ResNet-50 encoder + ASPP decoder) trained with a semi-supervised domain adaptation framework using an EMA teacher-student pair and adversarial discriminators. It processes the slide in 769×769 tiles and merges results back to full-slide coordinates.

The codebase supports two deployment modes:

| Mode | Entry Point | Output |
|---|---|---|
| **Girder plugin** | `GlomSeg.py` (ctk-cli) | Annotations uploaded to DSA/HistomicsUI |
| **Standalone** | `GlomSegLocal.py` | Per-class JSON files saved to disk |

---

## Segmentation Classes

| Class | Color |
|---|---|
| Glomeruli | Green |

---

## Architecture & Flow

### Mode 1 — Girder Plugin (DSA / HistomicsUI)

```
User (HistomicsUI)
    │
    ▼
GlomSeg.py  ── ctk-cli entry point
    ├─ Authenticates with Girder (girderApiUrl + girderToken)
    ├─ Retrieves running job ID and user login from Girder queue
    ├─ Downloads WSI from DSA to /mnt/girder_worker or $TMPDIR
    ├─ Writes pred.txt (slide file list)
    ├─ Calls make_config() → generates config_semi_wsi_DA.yaml at runtime
    └─ Calls predict_semi.predict(args)
            │
            ▼
    predict_semi.py  ── core inference pipeline
            ├─ Load student + EMA teacher model from checkpoint
            ├─ Load discriminators (frozen at inference)
            ├─ Open WSI via TiffSlide
            ├─ Build sliding-window tile grid
            ├─ Run teacher model per tile + confidence thresholding
            ├─ Stitch tile predictions → full-slide mask
            ├─ cleanPostProc() — connected-component label voting
            └─ xml_suey()
                    ├─ cv2.findContours → polygon points
                    ├─ convert_xml_json() → HistomicsTK JSON
                    └─ gc.post('/annotation') → upload to DSA
                            │
                            ▼
                Annotations visible in HistomicsUI
```

### Mode 2 — Standalone (CLI / Docker / Notebook)

```
User (CLI or notebook)
    │
    ▼
GlomSegLocal.py
    ├─ Patch CUDA → MPS / CPU (non-NVIDIA fallback)
    ├─ Patch TiffSlide → OpenSlide C library fallback
    ├─ Scan input path → write pred.txt
    ├─ Calls make_config() → generates config_semi_wsi_DA.yaml at runtime
    └─ Calls predict_semi.predict(args)
            │
            ▼
    predict_semi.py  ── same core pipeline as above
            ├─ Load student + EMA teacher model from checkpoint
            ├─ Load discriminators (frozen at inference)
            ├─ Open WSI via TiffSlide (with OpenSlide fallback)
            ├─ Build sliding-window tile grid
            ├─ Run teacher model per tile + confidence thresholding
            ├─ Stitch tile predictions → full-slide mask
            ├─ cleanPostProc() — connected-component label voting
            └─ xml_suey()
                    ├─ cv2.findContours → polygon points
                    ├─ convert_xml_json() → HistomicsTK JSON
                    └─ Write gloms.json to output_dir/
                            │
                            ▼
                    gloms.json
```

---

## Core Processing Pipeline

![Frozen Glom Segmentation Flow](figures/Frozen_Glom_Workflow.jpg)

Both modes share the same prediction algorithm:

### Step 1 — Runtime Config Generation

Unlike pipelines that load a static config file, the YAML config is **generated at runtime** from CLI arguments via `make_config()`. This ensures the config is always consistent with what was passed — there is no risk of stale config file state.

```python
cfg["dataset"]["region_size"] = getattr(args, 'region_size', 769)  # patch size
cfg["dataset"]["step_size"]   = getattr(args, 'step_size', 512)    # sliding window stride
cfg["net"]["num_classes"]     = getattr(args, 'num_classes', 2)    # background + glomeruli
cfg["net"]["ema_decay"]       = 0.996                              # EMA teacher decay rate
cfg["predictions"] = {
    "n_calls": 2,
    "high_confidence": True,
    "confidence_threshold": getattr(args, 'threshold', 0.6)
}
yaml.dump(cfg, open("config_semi_wsi_DA.yaml", "w"))
```

### Step 2 — Model Initialization

Two copies of the same architecture are built: a **student** model and a frozen **EMA teacher** model. Only the teacher is used during inference, as it accumulates a temporally-smoothed version of the student's weights and is more stable.

```python
model         = ModelBuilder(cfg["net"])          # ResNet-50 + DeepLabV3+
model_teacher = ModelBuilder(cfg["net"])
for p in model_teacher.parameters():
    p.requires_grad = False                       # teacher never updated at inference

# Both loaded from the same checkpoint file
model         = load_state(checkpoint, model,         key="model_state")
model_teacher = load_state(checkpoint, model_teacher, key="teacher_state")

# Discriminators also loaded but frozen
model_D = torch.nn.ModuleList([
    FCDiscriminator(num_classes=1024),            # intermediate feature-space
    OutspaceDiscriminator(num_classes=2)          # output-space
])
```

### Step 3 — WSI Loading

```python
wsi          = openslide.OpenSlide(slide_path)
dim_y, dim_x = wsi.dimensions                    # full-resolution pixel dimensions

# Pre-allocate the full-slide prediction accumulation mask
wsiMask = np.zeros([n_calls, dim_x, dim_y], dtype=np.uint8)
```

Slides are read using **TiffSlide**. In standalone mode, an automatic **OpenSlide C library fallback** is applied for formats TiffSlide cannot read (e.g. NDPI, VSI).

Supported formats: `.svs`, `.tif`, `.tiff`, `.czi`, `.scn`

### Step 4 — Tile Grid Creation

The WSI is divided into a grid of `769 × 769` tiles (default) with a `512` pixel step. The full set of `(x_start, y_start)` coordinates is pre-computed and fed into a `SequentialSampler` DataLoader — ensuring every tile is visited in order with none dropped.

```python
region = wsi.read_region((x_start, y_start), level, (patch_width, patch_width))
region = region.resize((region_size, region_size))   # resize to 769×769
region = np.array(region)[:, :, :3]                  # drop alpha channel
```

When `step_size < region_size`, tiles overlap and `bordercrop = (region_size - step_size) // 2` pixels are trimmed from each tile's prediction edge before compositing to prevent artifacts.

### Step 5 — Per-Tile Inference

```python
with torch.no_grad():
    logits, _, _ = model_teacher(image_tile, model_D, domain='target')

probs = F.softmax(logits, dim=1)
# probs[:, 0] = P(background),  probs[:, 1] = P(glomerulus)

top2_probs, top2_classes = torch.topk(probs, k=2, dim=1)

# Confidence check: if top prediction = background with low confidence,
# override to the 2nd-best class (glomerulus) to reduce false negatives
low_conf_bg = (top2_classes[:, 0] == 0) & (probs[:, 0] < 0.6)
prediction  = top2_classes[:, 0]
prediction[low_conf_bg] = top2_classes[:, 1][low_conf_bg]

# Paste into full-slide mask at correct coordinates
wsiMask[:, x : x + tile_h, y : y + tile_w] = prediction
```

### Step 6 — Post-Processing

`cleanPostProc()` resolves tile-boundary conflicts by running connected-component analysis on the full-slide mask and assigning the **plurality class** (majority vote) to all pixels within each connected region.

```python
labeled = skimage.measure.label(mask > 0)
for region in regionprops(labeled, intensity_image=mask):
    values, counts = np.unique(region.image_intensity[region.image > 0],
                               return_counts=True)
    dominant_class = values[np.argmax(counts)]
    clean[bbox[0]:bbox[2], bbox[1]:bbox[3]] = (region.image > 0) * dominant_class
```

### Step 7 — Contour Extraction & Output Generation

```python
contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_TC89_KCOS)
for contour in contours:
    if cv2.contourArea(contour) < 5000:   # filter small regions
        continue
    points = contour[::4]                 # subsample every 4th point
    # scale back to slide coordinates and write to XML
```

- XML annotation tree is built from the contour polygons
- Converted to HistomicsTK JSON via `convert_xml_json()`
- **Girder mode:** uploaded directly to DSA via `gc.post('/annotation')`
- **Standalone mode:** written as `gloms.json` to `output_dir/`

---

## Project Structure

```
Frozen-Glom-Segmentation-Plugin/
├── FrozenGlomSegmentation/
│   ├── cli/
│   │   └── GlomSeg/
│   │       ├── GlomSeg.py              # Girder plugin entry point (ctk-cli)
│   │       ├── GlomSeg.xml             # Slicer CLI parameter schema
│   │       └── GlomSegLocal.py         # Standalone CLI entry point (argparse)
│   └── DigitAb_DA/
│       ├── predict_semi.py             # Core inference pipeline
│       ├── train_DA_test.py            # Domain adaptation training script
│       ├── exps/
│       │   └── citys_semi372/
│       │       └── config_semi_wsi_DA.yaml   # Reference training config
│       └── imas/
│           ├── models/
│           │   ├── resnet.py           # ResNet-50 encoder with FPN
│           │   ├── decoder.py          # DeepLabV3+ decoder (ASPP)
│           │   ├── discriminator.py    # FCDiscriminator, OutspaceDiscriminator
│           │   ├── gradientReversal.py # Gradient Reversal Layer (GRL)
│           │   └── model_helper.py     # ModelBuilder — assembles full model
│           ├── dataset/
│           │   ├── wsi_dataset.py      # WSI patch DataLoader
│           │   ├── image_utils.py      # TiffSlide patch extraction
│           │   └── xml_output.py       # Contour extraction + XML/JSON output
│           └── utils/
│               ├── cleanSegmentation.py   # Connected-component post-processing
│               ├── utils.py               # Checkpoint loading, seeding, logging
│               └── loss_helper.py         # OHEM loss, unsupervised loss
├── Dockerfile                          # Girder plugin image (CUDA 12.6)
├── Dockerfile.notebook                 # Standalone image (CPU/MPS, JupyterLab)
├── setup.py                            # Package definition with Girder deps
├── requirements-local.txt              # Deps without Girder (notebook image)
└── README.md
```

---

## Prerequisites

**Hardware**
- NVIDIA GPU with CUDA 12.6 support (recommended; MPS and CPU fallback available in standalone mode)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/) for GPU access inside Docker

**Software**
- Docker (for containerized runs)
- Python 3.12 + pip (for local installs)
- PyTorch with CUDA 12.6
- TiffSlide, OpenCV, scikit-image, lxml (see `requirements-local.txt` for the full list)

---

## Installation

### Docker — Girder plugin image

```bash
docker build --platform=linux/amd64 -t sarderlab/fusion1.0:frozen_glom_segmentation .
```

### Docker — Standalone / notebook image

```bash
docker build --platform=linux/amd64 -f Dockerfile.notebook -t sarderlab/fusion1.0_decoupled:frozen_glom_segmentation .
```

---

## Running the Plugin

### 1. Girder / DSA Plugin (HistomicsUI)

* **Step 1:** Select the "Frozen Glom Segmentation" analysis from the HistomicsUI Analysis panel

![Step 1](figures/Girder_Step_1.png)

* **Step 2:** Select the input WSI and model checkpoint file, then submit the job

![Step 2](figures/Girder_Step_2.png)

* **Step 3:** The glomerulus annotation appear under **Segmented FTU** once the job completes. It is skipped if it is not present in the image.

![Step 3](figures/Girder_Step_3.png)

---

### 2. Standalone / Local Mode

* **Step 1:** Run the Multicompartment Segmentation using the notebook mode by following the input steps as shown in the image.

![Step 1](figures/Notebook_Step_1.png)

* **Step 2:** On successfully running, this will create a folder called “Segmented FTU” which will contain the annotation in the form of a JSON file

![Step 2](figures/Notebook_Step_2.png)

---

## Configuration Parameters

All parameters apply to both standalone and Girder modes unless noted.

| Parameter | Default | Description |
|---|---|---|
| `--input_image` | *(required)* | Path to a single WSI file (`.svs`, `.tif`, `.czi`, `.scn`) or a directory of WSI files |
| `--model_file` | *(required)* | Path to the pretrained model checkpoint (`.pth`) |
| `--output_dir` | Directory to write annotation JSONs (standalone mode only). Default is already configured |
| `--region_size` | `769` | Sliding-window tile size in pixels |
| `--step_size` | `512` | Sliding-window stride in pixels. Values less than `region_size` create overlapping tiles |
| `--threshold` | `0.6` | Confidence threshold for background predictions. Pixels predicted as background below this confidence are re-classified as glomeruli to reduce false negatives |
| `--num_classes` | `2` | Number of segmentation classes (background + glomeruli) |
| `--batch_size` | `2` | Number of tiles processed per inference step |
| `--num_workers` | `0` | Number of DataLoader worker processes for tile reading |

**Border cropping:** When `step_size < region_size`, the outer `bordercrop = (region_size - step_size) // 2` pixels of each tile's prediction are zeroed before compositing to suppress tile-edge artifacts. With defaults (`region_size=769`, `step_size=512`), `bordercrop = 128 px`.

---

## Output Format

One JSON file is written per detected class. Classes with no contours above the 5,000-pixel area threshold are skipped automatically.

```
output/
└── gloms.json
```

Each file follows the [HistomicsTK annotation schema](https://digitalslidearchive.github.io/HistomicsTK/):

```json
{
  "annotation": {
    "name": "gloms",
    "elements": [
      {
        "type": "polyline",
        "closed": true,
        "points": [[x1, y1, 0], [x2, y2, 0], "..."],
        "lineColor": "rgb(0, 255, 128)",
        "fillColor": "rgba(0, 255, 128, 0.4)",
        "lineWidth": 2,
        "group": "Segmented FTU",
        "label": {"value": "default polygon 1"}
      }
    ],
    "attributes": {
      "job_id": "<girder job id or local UUID>",
      "plugin": "Frozen Glom Segmentation",
      "user": "<login or 'local'>"
    }
  }
}
```

These JSON files can be imported directly into HistomicsUI or processed programmatically.

---

## Model Weights

The pretrained weights file (`FUSION_MCS_Frozen_v1.pth`) is stored in FusionPub under:

```
Collections/models/segmentation_models/
```

---

## See Also

- [Multi-Compartment Segmentation Plugin (MultiC)](https://github.com/SarderLab/MultiC) — companion plugin for segmenting 6 kidney FTU compartments in H&E WSIs using Detectron2 Panoptic FPN
- [Digital Slide Archive (DSA)](https://github.com/DigitalSlideArchive/digital_slide_archive) — the web platform this plugin is deployed on
- [HistomicsUI](https://github.com/DigitalSlideArchive/HistomicsUI) — the browser-based viewer where annotations are rendered
- [HistomicsTK](https://github.com/DigitalSlideArchive/HistomicsTK) — the annotation JSON format used for output

---

## Contact

Anish Tatke (SDE): anish.tatke@ufl.edu  
Durga Sritha Dongla (SDE): durgasrit.dongla@ufl.edu  