import os, sys
from subprocess import call
from girder_client import GirderClient
from ctk_cli import CLIArgumentParser
import yaml
from pathlib import Path


def print_args(args):
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")
    print("\n")

def get_girder_client(args):
    gc = GirderClient(apiUrl=args.girderApiUrl)
    gc.setToken(args.girderToken)
    return gc

def download_image(gc, image_id, dir):
    try:
        file_info = gc.getFile(image_id)
        gc.downloadFile(image_id, os.path.join(dir, file_info['name']))
        print(f"Downloaded {file_info['name']} to {dir}")
    except Exception as e:
        print(f"Error downloading file {image_id}: {e}")

def download_images(gc, input_image_info, base_dir):
    input_id = input_image_info['_id']
    input_name = input_image_info['name']
    local_input_path = "{}/{}".format(base_dir, input_name)
    try:
        gc.downloadFile(input_id, local_input_path)
        print(f"Downloaded {input_name} files to {local_input_path}")
    except Exception as e:
        print(f"Error downloading file {input_name}: {e}")

def get_file_list(path, out, exts = ['svs,tif,tiff,czi,scn']):
    exts = {e.strip().lower().lstrip(".") for e in exts.split(",") if e.strip()}
    with open(out, "w") as out_f:
        for dirpath, _, filenames in os.walk(path):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower().lstrip(".") in exts:
                    out_f.write(os.path.abspath(os.path.join(dirpath, fn)) + "\n")

def make_config(args, data_dir, data_list):
    cfg = {}
    # Ensure expected top-level keys exist
    cfg.setdefault("dataset", {})
    cfg.setdefault("trainer", {})
    cfg.setdefault("saver", {})
    cfg.setdefault("criterion", {})
    cfg.setdefault("adversarial", {})
    cfg.setdefault("predictions", {})
    cfg.setdefault("net", {})

    # Populate config from runtime args / discovered paths
    cfg["dataset"]["type"] = "wsi_semi"
    cfg["dataset"]["train"] = {
        "data_list": data_list,
        "data_root": data_dir,
        "batch_size": 8,
        "flip": True,
        "rand_resize": False,
        "color_norm": True,
        "blur": True,
        "downsample": [0.5,0.75,1.0,1.25,1.5],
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
        "data_root": data_dir,
        "batch_size": 4,
        "n_steps": 100,
        "crop": {
            "type": "rand",
            "size": [769, 769]
        }
    }

    cfg["dataset"]["workers"] = 1
    cfg["dataset"]["mean"] = [0.485, 0.456, 0.406]
    cfg["dataset"]["std"] = [0.229, 0.224, 0.225]
    cfg["dataset"]["ignore_label"] = 255
    cfg["dataset"]["region_size"] = 769
    cfg["dataset"]["step_size"] = 512

    


    print("Final config keys:", list(cfg.keys()))

def main(args):
    print(sys.executable)
    print_args(args)

    if os.path.exists("/mnt/girder_worker"):
        print("Using /mnt/girder_worker as working directory")
        base_dir = '{}/{}'.format('/mnt/girder_worker', os.listdir('/mnt/girder_worker')[0])
    else:
        print("Using /tmp/ as working directory")
        base_dir = os.getenv("TMPDIR")

    gc = get_girder_client(args)
    data_dir = os.path.join(base_dir, "images")

    os.makedirs(data_dir, exist_ok=True)
    download_image(gc, args.input_image, data_dir)

    data_list = get_file_list(data_dir, "pred.txt")



    # sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
    # from GlomSegmentation.DigitAb_DA.predict_semi import main as predict_main
    # predict_main(cfg)


if __name__ == "__main__":
    main(CLIArgumentParser().parse_args())