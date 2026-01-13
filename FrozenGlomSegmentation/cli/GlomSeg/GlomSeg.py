import os, sys, glob, yaml, json, tempfile
from girder_client import GirderClient
from ctk_cli import CLIArgumentParser

NAMES = ['gloms']

def print_args(args):
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")
    print("\n")

def get_girder_client(args):
    gc = GirderClient(apiUrl=args.girderApiUrl)
    gc.setToken(args.girderToken)
    return gc

def download_image(gc, file_id, dir):
    try:
        file_info = gc.getFile(file_id)
        gc.downloadFile(file_id, os.path.join(dir, file_info['name']))
        print(f"Downloaded {file_info['name']} to {dir}")
    except Exception as e:
        print(f"Error downloading file {file_id}: {e}")

def download_image_from_item(gc, item, base_dir):
    item_name = item['name']
    for file in gc.listFile(item['_id']):
        if item_name == file['name']:
            download_image(gc, file['_id'], base_dir)

def get_file_list(path, out, exts = ['svs','tif','tiff','czi','scn']):
    exts = {e.strip().lower().lstrip(".") for e in exts if e.strip()}
    with open(out, "w") as out_f:
        for dirpath, _, filenames in os.walk(path):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower().lstrip(".") in exts:
                    out_f.write(os.path.abspath(os.path.join(dirpath, fn)) + "\n")
    return out

def make_config(args, base_dir, data_list):
    cfg = {}
    # Ensure expected top-level keys exist
    cfg.setdefault("dataset", {})
    cfg.setdefault("trainer", {})
    cfg.setdefault("saver", {})
    cfg.setdefault("criterion", {})
    cfg.setdefault("adversarial", {})
    cfg.setdefault("predictions", {})
    cfg.setdefault("net", {})

    # Dataset Configurations
    cfg["dataset"]["type"] = "wsi_semi"
    cfg["dataset"]["train"] = {
        "data_list": data_list,
        "data_root": base_dir,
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
        "data_root": base_dir,
        "n_steps": 100,
        "crop": {
            "type": "rand",
            "size": [769, 769]
        }
    }

    cfg["dataset"]["workers"] = args.num_workers
    cfg["dataset"]["batch_size"] = args.batch_size
    cfg["dataset"]["mean"] = [0.485, 0.456, 0.406]
    cfg["dataset"]["std"] = [0.229, 0.224, 0.225]
    cfg["dataset"]["ignore_label"] = 255
    cfg["dataset"]["region_size"] = args.region_size
    cfg["dataset"]["step_size"] = args.step_size

    # Trainer Configurations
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
                "milestones": [30,60]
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

    # Saver Configurations
    cfg["saver"] = {
        "pretrain": '',
        "use_tb": False,
        "auto_resume": True
    }

    # Criterion Configurations
    cfg["criterion"] = {
        "type": "ohem",
        "kwargs": {
            "min_kept": 100000,
            "thresh": 0.7,
            "use_weight": False
        }
    }

    # Adversarial Configurations
    cfg["adversarial"]["type"] = True

    # Predictions Configurations
    cfg["predictions"] = {
        "n_calls": 2,
        "thorough": False,
        "high_confidence": True,
        "confidence_threshold": args.threshold,
        "rm_background": True,
    }

    # Network Configurations
    cfg["net"] = {
        "model_file": args.model_file,
        "num_classes": args.num_classes,
        "sync_bn": False,
        "ema_decay": 0.996,
        "lambda": 1.15,
        "aux_loss": {
            "aux_plane": 1024,
            "loss_weight": 0.4
        },
        "encoder": {
            "type": "GlomSegmentation.DigitAb_DA.imas.models.resnet.resnet50",
            "kwargs": {
                "multi_grid": True,
                "zero_init_residual": True,
                "fpn": True,
                "att": False,
                "replace_stride_with_dilation": [False, False, True]
            }
        },
        "decoder": {
            "type": "GlomSegmentation.DigitAb_DA.imas.models.decoder.dec_deeplabv3_plus",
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
    print_args(args)

    ## Set up working directory
    base_dir = None
    # folder_id = args.input_image_dir.split('/')[-2] if "input_image_dir" in args else None

    if os.path.exists("/mnt/girder_worker"):
        entries = [e for e in os.listdir('/mnt/girder_worker') if not e.startswith('.')]
        if entries:
            base_dir = os.path.join('/mnt/girder_worker', entries[0])
            print(f"Using /mnt/girder_worker as working directory: {base_dir}")
    if not base_dir:
        # Prefer TMPDIR/TEMP when available; otherwise create a temp dir
        base_dir = os.getenv("TMPDIR")
        print(f"Using temp working directory: {base_dir}")
        
    os.makedirs(base_dir, exist_ok=True)

    ## Set up Girder client
    gc = get_girder_client(args)

    ## Download input image
    file_info = gc.getFile(args.input_image)
    item_info = gc.getItem(file_info['itemId'])
    image, ext = os.path.splitext(item_info['name'])
    print(f"Downloading input image: {image}")
    download_image(gc, args.input_image, base_dir)

    # ## Download input image folder
    # for item in gc.listFolder(folder_id):
    #     ext = os.path.splitext(item['name'])[1]
    #     if ext.lower() in ['.svs', '.tif', '.tiff', '.czi', '.scn']:
    #         print(f"Downloading image file from folder: {item['name']}")
    #         download_image_from_item(gc, item, base_dir)

    ## Create data list
    data_list_path = os.path.join(base_dir, "pred.txt")
    data_list = get_file_list(base_dir, data_list_path)

    ## Set up config
    cfg_path = make_config(args, base_dir, data_list)

    sys.path.append("..")
    from FrozenGlomSegmentation.DigitAb_DA.predict_semi import predict
    from FrozenGlomSegmentation.DigitAb_DA.imas.dataset.xml_output import read_xml, convert_xml_json

    setattr(args, 'config', cfg_path)
    setattr(args, 'seed', 0)
    
    predict(args)

    ## Process prediction XMLs and upload as annotations
    prediction_xmls = glob.glob(os.path.join(base_dir, "*.xml"))
    for xml_file in prediction_xmls:
        print(f"Processing prediction XML: {xml_file}")
        image_name = os.path.basename(xml_file).rsplit(".", 1)[0] + ext
        if image_name == image + ext:
            root = read_xml(xml_file)
            annots = convert_xml_json(root, NAMES)
            for annot in annots:
                _ = gc.post(path='/annotation', data=json.dumps(annot), parameters={
                    'itemId': item_info['_id'],
                    'name': annot['name'],
                    })
                print(f"Uploaded annotation: {NAMES[0]} to item: {image}")

if __name__ == "__main__":
    main(CLIArgumentParser().parse_args())
