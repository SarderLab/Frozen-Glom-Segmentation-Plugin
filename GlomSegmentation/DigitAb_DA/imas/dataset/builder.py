import logging

from .cityscapes import build_city_semi_loader, build_cityloader
from .pascal_voc import build_voc_semi_loader, build_vocloader
from .wsi_dataset import build_wsi_semi_loader,build_wsi_loader,build_wsi_pred_loader
from .inpainting_dataset import build_ip_semi_loader, build_ip_loader, build_ip_pred_loader

import cProfile

logger = logging.getLogger("global")

def get_loader_pred(cfg,seed=0):
    cfg_dataset = cfg["dataset"]

    if cfg_dataset["type"] == "wsi_semi":

        pred_loader = build_wsi_pred_loader("pred",cfg)
        logger.info("Get loader Done...")
        return pred_loader
    else:
        raise NotImplementedError(
            "dataset type {} is not supported".format(cfg_dataset)
        )



def get_loader(cfg, epoch,seed=0):
    cfg_dataset = cfg["dataset"]

    if cfg_dataset["type"] == "cityscapes_semi":
        train_loader_sup, train_loader_unsup = build_city_semi_loader(
            "train", cfg, seed=seed
        )
        val_loader = build_cityloader("val", cfg)
        logger.info("Get loader Done...")
        return train_loader_sup, train_loader_unsup, val_loader

    elif cfg_dataset["type"] == "cityscapes":
        train_loader_sup = build_cityloader("train", cfg, seed=seed)
        val_loader = build_cityloader("val", cfg)
        logger.info("Get loader Done...")
        return train_loader_sup, val_loader

    elif cfg_dataset["type"] == "pascal_semi":
        train_loader_sup, train_loader_unsup = build_voc_semi_loader(
            "train", cfg, seed=seed
        )
        val_loader = build_vocloader("val", cfg)
        logger.info("Get loader Done...")
        return train_loader_sup, train_loader_unsup, val_loader

    elif cfg_dataset["type"] == "pascal":
        train_loader_sup = build_vocloader("train", cfg, seed=seed)
        val_loader = build_vocloader("val", cfg)
        logger.info("Get loader Done...")
        return train_loader_sup, val_loader

    elif cfg_dataset["type"] == "wsi_semi":
        train_loader_sup, train_loader_unsup = build_wsi_semi_loader(
            "train",cfg,epoch,seed=seed
        )
        val_loader = build_wsi_loader("val", cfg)
        # pred_loader = build_wsi_pred_loader("pred",cfg)
        logger.info("Get loader Done...")
        return train_loader_sup,train_loader_unsup,val_loader#,pred_loader
    elif cfg_dataset["type"] == "wsi_inpainting":
        train_loader_sup, train_loader_unsup = build_ip_semi_loader(
            "train",cfg,epoch,seed=seed
        )
        val_loader = build_ip_loader("val",cfg)
        logger.info("Get loader Done...")
        return train_loader_sup,train_loader_unsup,val_loader
    else:
        raise NotImplementedError(
            "dataset type {} is not supported".format(cfg_dataset)
        )
