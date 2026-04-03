import os, sys, glob, yaml, json, argparse, uuid, time
import torch
import torch.storage


def _log(msg):
    """Print a timestamped progress message and flush immediately."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _patch_tiffslide_openslide_fallback():
    """For files tiffslide can't read (e.g. non-TIFF WSI formats like NDPI, VSI),
    transparently fall back to the OpenSlide C library without modifying predict_semi.py."""
    import tiffslide as _ts
    _OrigSlide = _ts.TiffSlide

    class _RobustSlide:
        def __new__(cls, path, *args, **kwargs):
            try:
                return _OrigSlide(path, *args, **kwargs)
            except Exception:
                try:
                    import openslide
                    _log(f"tiffslide could not read {path} — falling back to OpenSlide C library.")
                    return openslide.OpenSlide(str(path))
                except ImportError:
                    raise RuntimeError(
                        f"tiffslide cannot read {path} and openslide-python is not installed."
                    )

    _ts.OpenSlide = _RobustSlide
    _ts.TiffSlide = _RobustSlide


def _patch_cuda_for_non_gpu():
    """Redirect .cuda() calls to MPS or CPU when no NVIDIA GPU is available.
    This lets predict_semi.py run unmodified on Mac / CPU-only machines."""
    if torch.cuda.is_available():
        return
    device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    print(f"No CUDA GPU detected — redirecting .cuda() calls to: {device}")

    # Tensor and Module level
    torch.Tensor.cuda = lambda self, *args, **kwargs: self.to(device)
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self.to(device)

    # Storage level — used by torch.load(map_location=map_func) in utils.py
    if hasattr(torch.storage, 'UntypedStorage'):
        torch.storage.UntypedStorage.cuda = lambda self, *args, **kwargs: self.cpu()
    if hasattr(torch.storage, 'TypedStorage'):
        torch.storage.TypedStorage.cuda = lambda self, *args, **kwargs: self.cpu()


NAMES = ['gloms']
TITLE = 'Frozen Glom Segmentation'


def get_file_list(path, out, exts=['svs', 'tif', 'tiff', 'czi', 'scn']):
    """Walk path and write matching WSI file paths to out."""
    exts = {e.strip().lower().lstrip(".") for e in exts if e.strip()}
    with open(out, "w") as out_f:
        for dirpath, _, filenames in os.walk(path):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower().lstrip(".") in exts:
                    out_f.write(os.path.abspath(os.path.join(dirpath, fn)) + "\n")
    return out


def make_config(args, base_dir, data_list):
    """Build YAML config and write it to base_dir. Mirrors GlomSeg.py make_config."""
    cfg = {}
    cfg.setdefault("dataset", {})
    cfg.setdefault("trainer", {})
    cfg.setdefault("saver", {})
    cfg.setdefault("criterion", {})
    cfg.setdefault("adversarial", {})
    cfg.setdefault("predictions", {})
    cfg.setdefault("net", {})

    cfg["dataset"]["type"] = "wsi_semi"
    cfg["dataset"]["train"] = {
        "data_list": data_list,
        "data_root": base_dir,
        "flip": True,
        "rand_resize": False,
        "color_norm": True,
        "blur": True,
        "downsample": [0.5, 0.75, 1.0, 1.25, 1.5],
        "resize_base_size": [1024, 2048],
        "strong_aug": {
            "num_augs": 1
        },
        "hardness_aware": {
            "flag_using_v1": True,
            "flag_hardness_weighted_loss": False,
            "flag_cal_iou_weighted": True,
            "flag_cal_iou_ignore_bg": True,
            "flag_cmix_trigger_by_hard": False,
            "flag_augs_mixup_by_hard": False,
            "flag_mapping_random": False,
            "flag_mapping_gaussian": False,
        },
        "crop": {
            "type": "rand",
            "size": [769, 769]
        }
    }

    cfg["dataset"]["val"] = {
        "data_list": data_list,
        "data_root": base_dir,
        "n_steps": 100,
        "crop": {
            "type": "rand",
            "size": [769, 769]
        }
    }

    cfg["dataset"]["workers"] = getattr(args, 'num_workers', 0)
    cfg["dataset"]["batch_size"] = getattr(args, 'batch_size', 2)
    cfg["dataset"]["mean"] = [0.485, 0.456, 0.406]
    cfg["dataset"]["std"] = [0.229, 0.224, 0.225]
    cfg["dataset"]["ignore_label"] = 255
    cfg["dataset"]["region_size"] = getattr(args, 'region_size', 769)
    cfg["dataset"]["step_size"] = getattr(args, 'step_size', 512)

    cfg['trainer'] = {
        "epochs": 400,
        "n_steps": 50,
        "sup_only_epoch": 400,
        "optimizer": {
            "type": "adam",
            "kwargs": {
                "lr": 0.000214,
                "weight_decay": 0.0001
            }
        },
        "lr_scheduler": {
            "mode": "poly",
            "kwargs": {
                "targetlr": 0.0001,
                "power": 0.9,
                "milestones": [30, 60]
            }
        },
        "unsupervised": {
            "flag_ema_pseudo": True,
            "threshold": 0.7,
            "use_cutmix": False,
            "use_cutmix_beta": False,
            "use_cutmix_range": [0.1, 0.9],
            "use_cutmix_trigger_prob": 0.0,
            "loss_weight": 1.0
        }
    }

    cfg["saver"] = {
        "pretrain": '',
        "use_tb": False,
        "auto_resume": True
    }

    cfg["criterion"] = {
        "type": "ohem",
        "kwargs": {
            "min_kept": 100000,
            "thresh": 0.7,
            "use_weight": False
        }
    }

    cfg["adversarial"]["type"] = True

    cfg["predictions"] = {
        "n_calls": 2,
        "thorough": False,
        "high_confidence": True,
        "confidence_threshold": getattr(args, 'threshold', 0.6),
        "rm_background": True,
    }

    cfg["net"] = {
        "model_file": args.model_file,
        "num_classes": getattr(args, 'num_classes', 2),
        "sync_bn": False,
        "ema_decay": 0.996,
        "lambda": 1.15,
        "aux_loss": {
            "aux_plane": 1024,
            "loss_weight": 0.4
        },
        "encoder": {
            "type": "FrozenGlomSegmentation.DigitAb_DA.imas.models.resnet.resnet50",
            "kwargs": {
                "multi_grid": True,
                "zero_init_residual": True,
                "fpn": True,
                "att": False,
                "replace_stride_with_dilation": [False, False, True]
            }
        },
        "decoder": {
            "type": "FrozenGlomSegmentation.DigitAb_DA.imas.models.decoder.dec_deeplabv3_plus",
            "kwargs": {
                "rep_head": False,
                "inner_planes": 256,
                "low_conv_planes": 256,
                "dilations": [6, 12, 18]
            }
        }
    }

    cfg["xml"] = {
        "downsample": 1,
        "glob_offset": [0, 0],
        "xml_color": [16711680, 16740608, 16769792, 5635840, 65422, 50943, 22015, 1835263, 9240831, 16711935]
    }

    yaml_config_path = os.path.join(base_dir, "config_semi_wsi_DA.yaml")
    with open(yaml_config_path, "w") as yaml_file:
        yaml.dump(cfg, yaml_file, default_flow_style=False)
    print(f"Wrote config to {yaml_config_path}")
    return yaml_config_path


def main(args):
    _log("Starting Frozen Glom Segmentation (local mode)")
    _patch_cuda_for_non_gpu()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    _log(f"Output directory: {output_dir}")

    # Build pred.txt from local input path
    data_list_path = os.path.join(output_dir, "pred.txt")
    input_path = os.path.abspath(args.input_image)

    if os.path.isfile(input_path):
        with open(data_list_path, "w") as f:
            f.write(input_path + "\n")
        _log(f"Single input file: {input_path}")
    elif os.path.isdir(input_path):
        get_file_list(input_path, data_list_path)
        _log(f"Scanned directory for WSI files: {input_path}")
    else:
        raise FileNotFoundError(f"input_image path not found: {input_path}")

    # Build YAML config
    _log("Building YAML config...")
    cfg_path = make_config(args, output_dir, data_list_path)

    # File lives at <project_root>/FrozenGlomSegmentation/cli/GlomSeg/GlomSegLocal.py
    # so project root is 3 levels up
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
    )
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # predict_semi.py imports DigitAb_DA directly (not as FrozenGlomSegmentation.DigitAb_DA),
    # so FrozenGlomSegmentation/ itself must also be on sys.path
    frozen_pkg_path = os.path.join(project_root, 'FrozenGlomSegmentation')
    if frozen_pkg_path not in sys.path:
        sys.path.insert(0, frozen_pkg_path)

    _patch_tiffslide_openslide_fallback()
    _log("Importing prediction pipeline (this may take a moment)...")
    from FrozenGlomSegmentation.DigitAb_DA.predict_semi import predict
    from FrozenGlomSegmentation.DigitAb_DA.imas.dataset.xml_output import read_xml, convert_xml_json
    _log("Pipeline imported successfully.")

    setattr(args, 'config', cfg_path)
    setattr(args, 'seed', 0)

    _log("Loading model and running prediction — tqdm progress bars will appear below...")
    t0 = time.time()
    predict(args)
    _log(f"Prediction complete in {time.time() - t0:.1f}s.")

    # Save annotation JSONs to output_dir (no Girder upload)
    _log("Converting XML annotations to JSON...")
    job_id = str(uuid.uuid4())
    with open(data_list_path, "r") as f:
        image_paths = [line.strip() for line in f if line.strip()]

    for image_path in image_paths:
        xml_file = os.path.splitext(image_path)[0] + '.xml'
        if not os.path.exists(xml_file):
            _log(f"Warning: no XML annotation found for {image_path}, skipping.")
            continue
        root = read_xml(xml_file)
        annots = convert_xml_json(root, NAMES)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        # Mirror Girder exactly: one file per annotation group, posted individually
        # File: <slide_name>_<annot_name>.json  e.g. V10S14-085_XY01_20-0038_gloms.json
        for annot in annots:
            if not annot.get("elements"):
                _log(f"No {annot['name']} detected in {os.path.basename(image_path)} — skipping {annot['name']}.json")
                continue
            annot['attributes'] = {
                "job_id": job_id,
                "plugin": TITLE,
                "user": "local"
            }
            json_path = os.path.join(output_dir, f"{annot['name']}.json")
            with open(json_path, "w") as f:
                json.dump({"annotation": annot}, f, indent=2)
            _log(f"Saved annotation JSON: {json_path}")

    # Remove all intermediate files — only the _gloms.json annotation files are kept
    # 1. pred.txt and config YAML in output_dir
    for tmp in [data_list_path, cfg_path]:
        if os.path.exists(tmp):
            os.remove(tmp)

    # 2. XML files written next to each input image by predict_semi.py
    for image_path in image_paths:
        xml_file = os.path.splitext(image_path)[0] + '.xml'
        if os.path.exists(xml_file):
            os.remove(xml_file)

    # 3. Log directory written to output_dir by the prediction logger
    log_dir = os.path.join(output_dir, "log")
    if os.path.isdir(log_dir):
        import shutil
        shutil.rmtree(log_dir)

    _log("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Frozen Glom Segmentation - Local Runner (no Girder/DSA required)"
    )
    parser.add_argument(
        "--input_image", required=True,
        help="Path to a single WSI file (.svs/.tif/.tiff/.czi/.scn) or a directory containing WSI files"
    )
    parser.add_argument(
        "--model_file", required=True,
        help="Path to the model checkpoint (.pth)"
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Directory to write config YAML, logs, and annotation JSONs"
    )
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (default: 0)")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size (default: 2)")
    parser.add_argument("--region_size", type=int, default=769, help="WSI region/patch size (default: 769)")
    parser.add_argument("--step_size", type=int, default=512, help="Sliding window step size (default: 512)")
    parser.add_argument("--threshold", type=float, default=0.6, help="Confidence threshold for predictions (default: 0.6)")
    parser.add_argument("--num_classes", type=int, default=2, help="Number of segmentation classes (default: 2)")

    main(parser.parse_args())
