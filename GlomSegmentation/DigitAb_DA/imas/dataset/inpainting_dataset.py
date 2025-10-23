import copy
import math
import os
import os.path
import random
import pickle
import cProfile
# from .hardness import HardnessWrite

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from transformers import Mask2FormerImageProcessor

# from . import augmentation as psp_trsform
from . import augmentations as img_trsform
from .base import BaseDataset, BaseDatasetPred
from .image_utils import *

# https://pytorch.org/docs/stable/notes/randomness.html
def seed_worker_random(epoch):
    cur_seed = np.random.get_state()[1][0]
    # cur_seed += worker_id
    # rand_seed = np.random.randint(0,100000)
    np.random.seed(epoch)#cur_seed
    random.seed(epoch)#cur_seed

def seed_worker(worker_id):
    cur_seed = np.random.get_state()[1][0]
    cur_seed += worker_id
    np.random.seed(cur_seed)#cur_seed
    random.seed(cur_seed)#cur_seed

def seed_worker_constant(rand_int):
    np.random.seed(rand_int)
    random.seed(rand_int)

class ip_set_pred(BaseDataset):
    def __init__(
        self, data_root, data_list, trs_form,combos,region_size,downsample = [1,2,3,4],trs_form_strong=None,
        seed=0, n_sup=1, split="pred",
        flag_hardness=False, hardness_file=None, flag_semi=False,
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    ):
        super(ip_set_pred, self).__init__(data_list)
        self.data_root = data_root
        self.transform_weak = trs_form
        self.transform_strong = trs_form_strong
        self.flag_hardness = flag_hardness
        self.hardness_file = hardness_file
        self.flag_semi = flag_semi
        self.split = split
        self.downsample = downsample
        self.combos = combos
        self.region_size = region_size
        # random.seed(seed) # set on the top level

        self.trf_normalize = self._get_to_tensor_and_normalize(mean, std)


        # oversamplying labeled data for semi-supervised training
        if len(self.list_sample) >= n_sup and split == "train":
            self.list_sample_new = random.sample(self.list_sample, n_sup)
        elif len(self.list_sample) < n_sup and split == "pred":
            num_repeat = math.ceil(n_sup / len(self.list_sample))
            self.list_sample = self.list_sample * num_repeat
            self.list_sample_new = random.sample(self.list_sample, n_sup)
            # print(self.list_sample_new)
            # exit()
        else:
            self.list_sample_new = self.list_sample

        # print(len(self.list_sample))
        # # ADD: shuffle the image list ===> not neccesary, random.sample also shuffle it.
        # if split == "train":
        #     np.random.shuffle(self.list_sample)

    @staticmethod
    def _get_to_tensor_and_normalize(mean, std):
        return img_trsform.ToTensorAndNormalize(mean, std)

    def _load_hardness(self, s_key, default_value=0.99):
        if self.split == "val":
            return default_value
        if self.split == "pred":
            return default_value
        if not self.flag_hardness:
            return default_value
        if not os.path.exists(self.hardness_file):
            return default_value
        with open(self.hardness_file, 'rb') as f:
            tmp_dict = pickle.load(f)
        return tmp_dict.get(s_key, default_value)

    def __getitem__(self, index):
        # load image and its label
        image_path = os.path.join(self.data_root, self.list_sample_new[index][0])
        label_path = os.path.join(self.data_root, self.list_sample_new[index][1])


        image,x_start,y_start,patch_width,patch_size = get_wsi_patch_pred(image_path,[1],self.combos[index][1],self.combos[index][0],self.region_size)
        label = np.zeros((self.region_size,self.region_size))
        label = label.astype(np.uint8)


        image,label = self.trf_normalize(image,label)

        return (x_start,y_start),index,image,label

    def __len__(self):
        return len(self.list_sample_new)


class ip_set(BaseDataset):
    def __init__(
        self, data_root, data_list, trs_form, downsample = [1,2],trs_form_strong=None,
        seed=0, n_sup=1, split="val",
        flag_hardness=False, hardness_file=None, flag_semi=False,
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], n_classes=2,region_size=769,h_size=50
    ):
        super(ip_set, self).__init__(data_list)
        self.data_root = data_root
        self.transform_weak = trs_form
        self.transform_strong = trs_form_strong
        self.flag_hardness = flag_hardness
        self.hardness_file = hardness_file
        self.flag_semi = flag_semi
        self.split = split
        self.downsample = downsample
        self.n_classes = n_classes
        self.region_size = region_size
        self.mask_size=h_size
        self.h_mask_size=self.mask_size//2
        # random.seed(seed) # set on the top level

        self.trf_normalize = self._get_to_tensor_and_normalize(mean, std)


        # oversamplying labeled data for semi-supervised training
        if len(self.list_sample) >= n_sup and split == "train":
            self.list_sample_new = random.sample(self.list_sample, n_sup)
        elif len(self.list_sample) < n_sup and split == "train":
            num_repeat = math.ceil(n_sup / len(self.list_sample))
            self.list_sample = self.list_sample * num_repeat
            self.list_sample_new = random.sample(self.list_sample, n_sup)
        elif len(self.list_sample) < n_sup and split == "val":
            num_repeat = math.ceil(n_sup / len(self.list_sample))
            self.list_sample = self.list_sample * num_repeat
            self.list_sample_new = random.sample(self.list_sample, n_sup)
        else:
            self.list_sample_new = self.list_sample

        # # ADD: shuffle the image list ===> not neccesary, random.sample also shuffle it.
        # if split == "train":
        #     np.random.shuffle(self.list_sample)

    @staticmethod
    def _get_to_tensor_and_normalize(mean, std):
        return img_trsform.ToTensorAndNormalize(mean, std)

    def _load_hardness(self, s_key, default_value=0.99):
        if self.split == "val":
            return default_value
        if self.split == "pred":
            return default_value
        if not self.flag_hardness:
            return default_value
        if not os.path.exists(self.hardness_file):
            return default_value
        with open(self.hardness_file, 'rb') as f:
            tmp_dict = pickle.load(f)
        return tmp_dict.get(s_key, default_value)

    def __getitem__(self, index):
        # load image and its label

        image_path = os.path.join(self.data_root, self.list_sample_new[index][0])
        label_path = os.path.join(self.data_root, self.list_sample_new[index][1])

        image,x_start,y_start,patch_width,patch_size = get_wsi_patch(image_path,self.downsample,self.flag_semi,self.split,self.n_classes,self.region_size)

        # label = get_wsi_label(label_path,x_start,y_start,patch_width,patch_size,self.flag_semi)
        label = np.zeros((self.region_size,self.region_size))
        label = Image.fromarray(label)

        if self.transform_strong is None:
            # if self.transform_weak is not None:
            image, label = self.transform_weak(image, label)
            image = np.asarray(image)
            # print(image.shape, label.shape)

            center = random.sample(range(self.h_mask_size+1,
                                     self.region_size - self.h_mask_size-1), 2)

            # print(f'Center no strong! {center}')

            masked_area = np.copy(image[center[0] - self.h_mask_size:
                                  center[0] + self.h_mask_size,
                                  center[1] - self.h_mask_size:
                                  center[1] + self.h_mask_size, :])

            # masked_area = np.transpose(masked_area,(2,0,1))
            masked_area = Image.fromarray(masked_area)
            masked_area,_ = self.trf_normalize(masked_area,label)

            image[center[0] - self.h_mask_size: center[0] + self.h_mask_size,
            center[1] - self.h_mask_size: center[1] + self.h_mask_size, :] = 0


            image = Image.fromarray(image)
            image, label = self.trf_normalize(image, label)


            if not self.flag_semi:
                return index, image, masked_area
            else:
                return index, image, image.clone(), masked_area
        else:

            # load hardness
            # modifer = self._load_hardness(index)
            modifer = 0.999
            # apply augmentation

            image_weak, label = self.transform_weak(image, label)

            image_strong = self.transform_strong(image_weak, modifer)

            center = random.sample(range(self.h_mask_size+1,
                                     self.region_size - self.h_mask_size-1), 2)

            # print(f'Center strong! {center}')

            image_strong = np.asarray(image_strong)
            image_strong = image_strong.copy()

            masked_area_strong = np.copy(image_strong[center[0] - self.h_mask_size:
                                  center[0] + self.h_mask_size,
                                  center[1] - self.h_mask_size:
                                  center[1] + self.h_mask_size, :])

            masked_area_strong = Image.fromarray(masked_area_strong)
            masked_area_strong,_ = self.trf_normalize(masked_area_strong,label)
            # masked_area = np.transpose(masked_area,(2,0,1))

            image_strong_masked = image_strong.copy()
            image_strong_masked[center[0] - self.h_mask_size: center[0] + self.h_mask_size,
            center[1] - self.h_mask_size: center[1] + self.h_mask_size, :] = 0


            image_strong = Image.fromarray(image_strong)
            image_strong_masked = Image.fromarray(image_strong_masked)

            image_weak = np.asarray(image_weak)
            image_weak = image_weak.copy()

            masked_area_weak = np.copy(image_weak[center[0] - self.h_mask_size:
                                  center[0] + self.h_mask_size,
                                  center[1] - self.h_mask_size:
                                  center[1] + self.h_mask_size, :])

            masked_area_weak = Image.fromarray(masked_area_weak)
            masked_area_weak,_ = self.trf_normalize(masked_area_weak,label)


            image_weak_masked = image_weak.copy()

            image_weak_masked[center[0] - self.h_mask_size: center[0] + self.h_mask_size,
            center[1] - self.h_mask_size: center[1] + self.h_mask_size, :] = 0

            image_weak_masked = Image.fromarray(image_weak_masked)
            image_weak = Image.fromarray(image_weak)


            image_weak, label = self.trf_normalize(image_weak, label)
            image_strong, _ = self.trf_normalize(image_strong, label)
            image_strong_masked,_ =self.trf_normalize(image_strong_masked,label)
            image_weak_masked,_ = self.trf_normalize(image_weak_masked,label)

            # print(index, image_weak.shape, image_strong.shape,label.shape)
            if not self.flag_semi:
                if np.random.rand() < 0.5:
                    return index,image_strong_masked,image_strong,center
                else:
                    return index,image_weak_masked,image_weak,center
            else:
                return index, image_weak, image_strong, masked_area_strong

    def __len__(self):
        return len(self.list_sample_new)


def build_additional_strong_transform(cfg):
    assert cfg.get("strong_aug", False) != False
    strong_aug_nums = cfg["strong_aug"]["num_augs"]
    strong_img_aug = img_trsform.strong_img_aug(strong_aug_nums)
    # if not cfg.get("hardness_aware", False):
    #     strong_img_aug = img_trsform.strong_img_aug(strong_aug_nums)
    # else:
    #     flag_random=cfg["hardness_aware"].get("flag_mapping_random", True)
    #     flag_gaussian=cfg["hardness_aware"].get("flag_mapping_gaussian", False)
    #     strong_img_aug = img_trsform.strong_img_aug(strong_aug_nums, flag_map_random=flag_random, flag_map_gaussian=flag_gaussian)
    return strong_img_aug

def build_additional_strong_transform_sup(cfg):
    assert cfg.get("strong_aug", False) != False
    strong_aug_nums = cfg["strong_aug"]["num_augs"]
    strong_img_aug = img_trsform.strong_img_aug_sup(strong_aug_nums)
    # if not cfg.get("hardness_aware", False):
    #     strong_img_aug = img_trsform.strong_img_aug(strong_aug_nums)
    # else:
    #     flag_random=cfg["hardness_aware"].get("flag_mapping_random", True)
    #     flag_gaussian=cfg["hardness_aware"].get("flag_mapping_gaussian", False)
    #     strong_img_aug = img_trsform.strong_img_aug(strong_aug_nums, flag_map_random=flag_random, flag_map_gaussian=flag_gaussian)
    return strong_img_aug


def build_basic_transfrom(cfg, split="val", mean=[0.485, 0.456, 0.406]):
    ignore_label = cfg["ignore_label"]
    trs_form = []
    if split != "val":
        if cfg.get("rand_resize", False):
            trs_form.append(img_trsform.Resize(cfg.get("resize_base_size", 600), cfg["rand_resize"]))

        if cfg.get("flip", False):
            trs_form.append(img_trsform.RandomFlip(prob=0.5, flag_hflip=True))

        if cfg.get("flip",False):
            trs_form.append(img_trsform.RandomFlip(prob=0.5, flag_hflip=False))

        if cfg.get("color_norm",False):
            trs_form.append(img_trsform.ColorAug(prob=0.25))#0.4
        if cfg.get("blur",False):
            trs_form.append(img_trsform.Weak_Blur(prob=0.25))#0.3

    # crop also sometime for cityscape

    if cfg.get("crop", False):
        crop_size, crop_type = cfg["crop"]["size"], cfg["crop"]["type"]

        if split!="val":
            trs_form.append(img_trsform.Crop(crop_size, crop_type=crop_type, mean=mean, ignore_value=ignore_label))

    return img_trsform.Compose(trs_form)


def build_ip_loader(split, all_cfg, seed=0):
    # extract augs config from "train"/"val" into the higher level.
    cfg_dset = all_cfg["dataset"]
    cfg = copy.deepcopy(cfg_dset)
    cfg.update(cfg.get(split, {}))

    # set up workers and batchsize
    workers = cfg.get("workers", 2)
    batch_size = cfg.get("batch_size", 1)
    n_sup = cfg["val"]["n_steps"]

    region_size = cfg["region_size"]

    # build transform
    mean, std = cfg["mean"], cfg["std"]
    trs_form = build_basic_transfrom(cfg, split=split, mean=mean)

    n_classes = all_cfg["net"]["num_classes"]
    # create dataset
    dset = ip_set(cfg["data_root"], cfg["data_list"], trs_form, [1],None,
        seed, n_sup, mean=mean, std=std,n_classes=n_classes,region_size=region_size,h_size=all_cfg["h_size"])
    # build sampler
    sample = DistributedSampler(dset)

    loader = DataLoader(
        dset,
        batch_size=batch_size,
        num_workers=workers,
        sampler=sample,
        shuffle=False,
        pin_memory=True,
        worker_init_fn=seed_worker_constant(420),
        # prefetch_factor=2,
    )
    return loader

def build_ip_pred_loader(split,all_cfg,seed=0):

    cfg_dset = all_cfg["dataset"]
    cfg = copy.deepcopy(cfg_dset)
    cfg.update(cfg.get(split, {}))

    # set up workers and batchsize
    workers = cfg.get("workers", 2)
    batch_size = cfg.get("batch_size", 2)
    batch_size = 2

    mean, std = cfg["mean"], cfg["std"]

    trs_form_weak = build_basic_transfrom(cfg, split=split, mean=mean)
    data_list_pred = cfg["train"]["data_list"].replace("labeled.txt", "pred_temp.txt")

    n_sup,combos = get_num_patches_pred(data_list_pred,cfg,all_cfg)

    print('\n---')
    print(n_sup)
    print('---')

    data_root = cfg["train"]["data_root"]

    dset = ip_set_pred(data_root, data_list_pred, None,combos,cfg["region_size"], [1],None,
                    seed, n_sup, split=split, mean=mean, std=std)

    sample = DistributedSampler(dset)
    loader = DataLoader(
        dset,
        batch_size=batch_size,
        num_workers=workers,
        sampler=sample,
        shuffle=False,
        pin_memory=False,
        drop_last=False,
        worker_init_fn=seed_worker,
    )
    return loader



def build_ip_semi_loader(split, all_cfg, epoch,seed=0):
    # split = "train"
    # extract augs config from "train" into the higher level.
    cfg_dset = all_cfg["dataset"]
    cfg = copy.deepcopy(cfg_dset)
    cfg.update(cfg.get(split, {}))

    # set up workers and batchsize
    workers = cfg.get("workers", 2)
    batch_size = cfg.get("batch_size", 2)


    n_sup= all_cfg["trainer"]["n_steps"] * batch_size

    # build transform
    mean, std = cfg["mean"], cfg["std"]
    trs_form_weak = build_basic_transfrom(cfg, split=split, mean=mean)
    if cfg.get("strong_aug", False):
        trs_form_strong = build_additional_strong_transform(cfg)
        trs_form_strong_sup = build_additional_strong_transform_sup(cfg)
    else:
        trs_form_strong = None

    flag_hardness = False
    if cfg.get("hardness_aware", False):
        flag_hardness = True


    # create dataset
    if flag_hardness:
        hardness_path = cfg["hardness_aware"].get("data_hardness", None)
    else:
        hardness_path = None

    # print(cfg["data_list"])
    n_classes = all_cfg["net"]["num_classes"]
    region_size = cfg["region_size"]

    dset = ip_set(cfg["data_root"], cfg["data_list"], trs_form_weak,cfg["downsample"],trs_form_strong_sup,#HARD AUGMENTATIONS
                    seed, n_sup, split=split, mean=mean, std=std,n_classes=n_classes,region_size=region_size,h_size=all_cfg["h_size"])
    sample_sup = DistributedSampler(dset)

    data_list_unsup = cfg["data_list"].replace("labeled.txt", "unlabeled.txt")
    # print(data_list_unsup)
    # exit()
    dset_unsup = ip_set(cfg["data_root"], data_list_unsup, trs_form_weak, cfg["downsample"],trs_form_strong,
                            seed, n_sup, split,
                            flag_hardness=flag_hardness,
                            hardness_file=hardness_path,
                            flag_semi=True,
                            mean=mean, std=std,n_classes=n_classes,region_size=region_size,h_size=all_cfg["h_size"])
    sample_unsup = DistributedSampler(dset_unsup)

    # create dataloader
    loader_sup = DataLoader(
        dset,
        batch_size=batch_size,
        num_workers=workers,
        sampler=sample_sup,
        shuffle=False,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker_random(epoch),
        # prefetch_factor=3,
    )
    loader_unsup = DataLoader(
        dset_unsup,
        batch_size=batch_size,
        num_workers=workers,
        sampler=sample_unsup,
        shuffle=False,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker_random(epoch),
        # prefetch_factor=3,
    )
    return loader_sup, loader_unsup
