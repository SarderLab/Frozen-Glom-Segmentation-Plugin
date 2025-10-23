import argparse
import yaml
import os, sys
import os.path as osp
import pprint
import time
import pickle

import random
import numpy as np
import pandas as pd
from PIL import Image
from glob import glob
import tifffile as ti
from skimage.color import rgb2hsv
from skimage.filters import gaussian
from scipy.ndimage.morphology import binary_fill_holes
from tqdm import tqdm
import tiffslide as openslide
#
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from transformers import Mask2FormerImageProcessor
from imas.dataset import augmentations as img_trsform
from imas.models.discriminator import FCDiscriminator,OutspaceDiscriminator
from imas.dataset.xml_output import xml_suey
from imas.dataset.cutmix_tensor import cut_mix, cut_mix_using_v, cut_mix_by_hardness_for_prob, cut_mix_by_hardness, cut_mix_by_hardness_beta
from imas.dataset.builder import get_loader,get_loader_pred
from imas.dataset.image_utils import decode_output,crop_output
from imas.models.model_helper import ModelBuilder
from imas.utils.dist_helper import setup_distributed
from imas.utils.loss_helper import get_criterion, compute_unsupervised_loss_by_threshold, compute_ulb_hardness_all
from imas.utils.lr_helper import get_optimizer, get_scheduler
from imas.utils.utils import AverageMeter, intersectionAndUnion, load_state, label_onehot
from imas.utils.utils import init_log, get_rank, get_world_size, set_random_seed, setup_default_logging
from imas.utils.cleanSegmentation import cleanPostProc
# from imas.dataset.hardness import HardnessWrite

import warnings
warnings.filterwarnings('ignore')


def coordinate_pairs(v1,v2):
    for i in v1:
        for j in v2:
            yield i,j

def main(args):
    if args.seed is not None:
        # print("set random seed to", args.seed)
        set_random_seed(args.seed, deterministic=True)
        # set_random_seed(args.seed)
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    pred_dir = args.pred_dir
    slides = glob(pred_dir + '*.svs')
    # cudnn.enabled = True
    # cudnn.benchmark = True
    rank, word_size = setup_distributed(port=args.port)

    ###########################
    # 1. output settings
    ###########################
    cfg["exp_path"] = cfg["dataset"]["train"]["data_root"]
    cfg["save_path"] = osp.join(cfg["exp_path"], cfg["saver"]["snapshot_dir"])
    cfg["log_path"] = osp.join(cfg["exp_path"], "log")
#
    flag_use_tb = cfg["saver"]["use_tb"]
    if not os.path.exists(cfg["log_path"]) and rank == 0:
        os.makedirs(cfg["log_path"])
    if not osp.exists(cfg["save_path"]) and rank == 0:
        os.makedirs(cfg["save_path"])
    # setup logger and csv paths
    if rank == 0:
        logger, curr_timestr = setup_default_logging("global", cfg["log_path"])
        csv_path = os.path.join(cfg["log_path"], "seg_{}_stat.csv".format(curr_timestr))
        csv_path_for_hardness = os.path.join(cfg["log_path"], "seg_{}_hardness.csv".format(curr_timestr))
    else:
        logger, curr_timestr = None, ""
        csv_path, csv_path_for_hardness = None, None
    # make sure all folders and csv handler are correctly created on rank == 0.
    dist.barrier()

    # create hardness instance
    if "pascal" in cfg["dataset"]["type"]:
        num_ulb = 10582 - cfg["dataset"]["n_sup"]
    elif "cityscapes" in cfg["dataset"]["type"]:
        num_ulb = 2975 - cfg["dataset"]["n_sup"]
    else:
        num_ulb = cfg["trainer"]["n_steps"]
        ValueError

    if rank == 0:
        logger.info("{}".format(pprint.pformat(cfg)))
        if flag_use_tb:
            tb_logger = SummaryWriter(
                osp.join(cfg["log_path"], "events_seg",curr_timestr)
            )
        else:
            tb_logger = None
    else:
        tb_logger = None

    ###########################
    # 2. prepare model 1
    ###########################
    model = ModelBuilder(cfg["net"])
    modules_back = [model.encoder]
    if cfg["net"].get("aux_loss", False):
        modules_head = [model.auxor, model.decoder]
    else:
        modules_head = [model.decoder]

    if cfg["net"].get("sync_bn", True):
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model.cuda()


    ###########################
    # 3. data
    ###########################
    sup_loss_fn = get_criterion(cfg)

    train_loader_sup, train_loader_unsup, val_loader = get_loader(cfg, 0,seed=args.seed)


    ##############################
    # 4. optimizer & scheduler
    ##############################
    cfg_trainer = cfg["trainer"]
    cfg_optim = cfg_trainer["optimizer"]
    times = 10 if "pascal" in cfg["dataset"]["type"] else 1

    params_list = []
    for module in modules_back:
        params_list.append(
            dict(params=module.parameters(), lr=cfg_optim["kwargs"]["lr"])
        )
    for module in modules_head:
        params_list.append(
            dict(params=module.parameters(), lr=cfg_optim["kwargs"]["lr"] * times)
        )

    optimizer = get_optimizer(params_list, cfg_optim)

    ###########################
    # 5. prepare model more
    ###########################
    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=False,
    )

    # Teacher model
    model_teacher = ModelBuilder(cfg["net"])
    model_teacher.cuda()
    model_teacher = torch.nn.parallel.DistributedDataParallel(
        model_teacher,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=False,
    )

    for p in model_teacher.parameters():
        p.requires_grad = False

    # initialize teacher model -- not neccesary if using warmup
    with torch.no_grad():
        for t_params, s_params in zip(model_teacher.parameters(), model.parameters()):
            t_params.data = s_params.data

    num_class_list = [1024,cfg["net"]["num_classes"]]
    model_D = torch.nn.ModuleList([FCDiscriminator(num_classes=num_class_list[i]) if i<1 else OutspaceDiscriminator(num_classes=num_class_list[i]) for i in range(2)])
    # model_D = OutspaceDiscriminator(num_classes=num_class_list[1])
    model_D.cuda()
    model_D = torch.nn.parallel.DistributedDataParallel(
        model_D,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=False,
    )
    for p in model_D.parameters():
        p.requires_grad=False

    optimizer_D = torch.optim.Adam(model_D.parameters(),lr = 0.0001,betas=(0.9,0.99))
    optimizer_D.zero_grad()

    # from torchviz import make_dot
    # x = torch.randn(4,3,769,769).cuda()
    #
    # out,_,_ = model(x,model_D,'source')
    # params = dict(model.named_parameters())
    #
    #
    #
    # dot = make_dot(out, params=None)
    #
    # # dot.attr(size="6,6")  # Shrink size
    # # dot.attr(dpi="300")   # Increase resolution
    # # dot.graph_attr.update(rankdir="LR")
    #
    # dot.render('cnn_diagram', format='png')
    #
    # raise SystemExit()

    ######################################
    # 6. resume
    ######################################
    last_epoch = 0
    best_prec = 0
    best_epoch = -1
    best_prec_stu = 0
    best_epoch_stu = -1
    # auto_resume > pretrain
    if cfg["saver"].get("auto_resume", False):
        lastest_model = os.path.join(cfg["save_path"], "ckpt_best.pth")#
        if not os.path.exists(lastest_model):
            "No checkpoint found in '{}'".format(lastest_model)
        else:
            print(f"Resume model from: '{lastest_model}'")
            best_prec, last_epoch = load_state(
                lastest_model, model, optimizer=optimizer, key="model_state"
            )
            _, _ = load_state(
                lastest_model, model_teacher, optimizer=optimizer, key="teacher_state"
            )

            # _, _ = load_state(
            #     lastest_model, model_D, optimizer_D=optimizer_D, key="disc_state"
            # )

    optimizer_start = get_optimizer(params_list, cfg_optim)
    lr_scheduler = get_scheduler(
        cfg_trainer, len(train_loader_sup), optimizer_start, start_epoch=last_epoch
    )



    region_size = int(cfg["dataset"]["region_size"])
    step = int(cfg["dataset"]["region_size"])
    bordercrop = (region_size - step)//2


    mean=[0.485, 0.456, 0.406]
    std=[0.229, 0.224, 0.225]
    #THE MODELS HAVE BEEN LOADED BY THIS POINT
    data_list_pred = cfg["dataset"]["train"]["data_list"].replace("labeled.txt", "pred.txt")
    data_list_pred_temp = data_list_pred.replace("pred.txt","pred_temp.txt")
    file_open = open(data_list_pred,'r')

    pred_idx=0

    for lines in tqdm(file_open.readlines(),desc='Dataset'):
        temp_open = open(data_list_pred_temp,'w')
        temp_open.write(lines)
        lines = lines.rstrip('\n')
        
        # output_dir = '/blue/sarder-hubmap/nlucarelli/LN/'
        # tif_write = output_dir+lines.split('/')[-1].split('.svs')[0] + '_prediction.tif'
        # conf_write = output_dir+lines.split('/')[-1].split('.svs')[0] + '_confidence.tif'
        
        tif_write = lines.rsplit(".", 1)[0]+'_prediction.tif'
        conf_write = lines.rsplit(".",1)[0]+'_confidence.tif'

        wsi = openslide.OpenSlide(lines)
        offsetx=0
        offsety=0
        dim_y,dim_x = wsi.dimensions
        wsi.close()
        temp_open.close()

        num_calls = cfg["predictions"].get("n_calls",1)
        num_classes = cfg["net"]["num_classes"]

        if cfg["dataset"]["val"].get("crop", False):
            crop_size,_ = cfg["dataset"]["val"]["crop"].get("size", [769, 769])
        else:
            crop_size = 769

        wsiMask = np.zeros([num_calls,dim_x, dim_y]).astype(np.uint8)
        wsiConf = np.zeros([dim_x,dim_y]).astype(np.uint8)

        pred_loader = get_loader_pred(cfg,seed=args.seed)

        loader_l_iter = iter(pred_loader)

        model.eval()
        model_teacher.eval()

        for step in tqdm(range(len(pred_loader)),desc='Slide'):
            # try:
            #     indices,the_index, image_l, label_l = loader_l_iter.next()
            # except:
            indices,the_index, image_l, label_l = next(loader_l_iter)
            batch_size, _, h, w = image_l.shape

            with torch.no_grad():

                if cfg["predictions"].get("thorough",False):



                    final = torch.zeros(batch_size, num_classes, h, w).cuda()
                    row = 0
                    while row < h:
                        col = 0
                        while col < w:
                            try:
                                pred, _, _ = model(image_l.detach()[:, :, row: min(h, row + crop_size), col: min(w, col + crop_size)],model_D,'source')
                                final[:, :, row: min(h, row + crop_size), col: min(w, col + crop_size)] += pred.softmax(dim=1)
                            except:
                                pass
                            col += int(crop_size * 2 / 3)
                        row += int(crop_size * 2 / 3)
                    # get the output
                    maskpart = final.cpu()
                    maskpart = F.softmax(maskpart, dim=1)

                else:
                    if pred_idx < 1:
                        maskpart, _, raw = model_teacher(image_l.detach(),model_D,'target')
                    else:
                        maskpart, _, raw = model_teacher(image_l.detach(),model_D,'target')

                    maskpart = F.softmax(maskpart, dim=1)


            if cfg["vit"].get("type"):
                inputs = []
                for imno in range(image_l.shape[0]):
                    inputs.append(processor(images=image_l[imno,:,:,:],segmentation_maps=label_l[imno,:,:,]))

                maskpart = torch.stack(processor.post_process_semantic_segmentation(raw,target_sizes=[(224,224)]),dim=0)
                maskpart = maskpart.unsqueeze(0)
                maskpart = maskpart.cpu()

            else:
                for prediction in range(maskpart.shape[0]):
                    if maskpart.shape[0]>1:
                        cropped_index_second = indices[0][prediction]
                        cropped_index_first = indices[1][prediction]
                    else:
                        cropped_index_second = indices[0]
                        cropped_index_first = indices[1]




                #HERE's WHERE WE FIND OUT WHICH ONES ARE NOT CONFIDENT

                # print(torch.max(maskpart))

                #ADD A PART HERE WITH CONFIDENCE

                if cfg["predictions"].get("high_confidence",False):

                    mask_value , mask_index = torch.topk(maskpart, k=num_calls, dim=1)
                    sm = maskpart.clone()
                    #
                    unconfident = (mask_index[:,0,:,:]==0) & (maskpart[:,0,:,:] < cfg["predictions"].get("confidence_threshold",0.5))
                    top_choice = mask_index[:,0,:,:]
                    top_choice[unconfident>0] = mask_index[:,1,:,:][unconfident>0]
                    mask_index[:,0,:,:] = top_choice

                    # thresholds = torch.tensor(np.array([[[0.36]],[[0.07]],[[0.04]],[[0.3]],[[0.04]],[[0.02]],[[0.25]],[[0.04]],[[0.06]],[[0.01]],[[0.05]]])).cuda()#KPMP
                    # thresholds = torch.tensor(np.array([[[0.5]],[[0.7]],[[0.9]],[[0.01]],[[0.01]],[[0.01]],[[0.3]],[[0.05]],[[0.2]],[[0.5]],[[0.2]]])).cuda()#Vandy?
                    # # thresholds = torch.tensor(np.array([[[0.36]],[[0.11]],[[0.04]],[[0.3]],[[0.3]],[[0.7]],[[0.2]],[[0.04]],[[0.08]],[[0.02]],[[0.04]]])).cuda()#HRT
                    # thresholds = torch.tensor(np.array([[[0.66]],[[0.3]],[[0.3]],[[0.1]],[[0.25]],[[0.08]],[[0.5]],[[0.06]],[[0.06]],[[0.06]],[[0.06]]])).cuda()
                    # # print(thresholds.shape)              #BG     IMM      ENDO     SMC     GLOM      PEC     PT        TL       TAL     DCT       CD
                    #
                    # zeros = 255*(maskpart[:,0,:,:] > thresholds[0]).to(torch.uint8)
                    # gloms = 255*(maskpart[:,4,:,:] > thresholds[4]).to(torch.uint8)
                    # maskpart = maskpart / thresholds
                    #
                    # maskpart[:,4,:,:] = gloms
                    # maskpart[:,0,:,:] = zeros
                    # mask_value , mask_index = torch.topk(maskpart, k=num_calls, dim=1)

                else:
                    mask_value , mask_index = torch.topk(maskpart, k=num_calls, dim=1)


                maskpart = mask_index.cpu()

                mask_value = (mask_value*100).int()
                mask_value = mask_value.cpu()

                sm = (sm*100).int()
                sm = sm.cpu()

            for prediction in range(maskpart.shape[0]):
                if maskpart.shape[0]>1:
                    if num_calls > 1:
                        maskpart2 = maskpart[prediction,:,:,:]
                    else:
                        maskpart2 = maskpart[prediction,:,:]
                    cropped_index_second = indices[0][prediction]
                    cropped_index_first = indices[1][prediction]
                else:
                    if num_calls > 1:
                        maskpart2 = maskpart[prediction,:,:,:]
                    else:
                        maskpart2 = maskpart[prediction,:,:]
                    cropped_index_second = indices[0]
                    cropped_index_first = indices[1]

                # maskpart2 = maskpart2[border]#FIX BORDER CROPPING ISSUE
                maskpart2 = maskpart2[:,bordercrop:region_size-bordercrop,bordercrop:region_size-bordercrop]
                cropped_index_first += bordercrop
                cropped_index_second += bordercrop


                mask_value2 = mask_value[prediction,0,:,:]
                sm2 = sm[prediction,1,:,:]

                try:
                    wsiMask[:,cropped_index_first:cropped_index_first+region_size-(2*bordercrop),cropped_index_second:cropped_index_second+region_size-(2*bordercrop)] = maskpart2
                    wsiConf[cropped_index_first:cropped_index_first+region_size-(2*bordercrop),cropped_index_second:cropped_index_second+region_size-(2*bordercrop)] = sm2
                except:

                    len_x = dim_x - cropped_index_first if cropped_index_first + region_size-(2*bordercrop) > dim_x else region_size-(2*bordercrop)
                    len_y = dim_y - cropped_index_second if cropped_index_second + region_size-(2*bordercrop) > dim_y else region_size-(2*bordercrop)

                    wsiMask[:,cropped_index_first:cropped_index_first+len_x,cropped_index_second:cropped_index_second+len_y] = maskpart2[:,:len_x,:len_y]
                    wsiConf[cropped_index_first:cropped_index_first+len_x,cropped_index_second:cropped_index_second+len_y] = sm2[:len_x,:len_y]



        wsiMask = cleanPostProc(wsiMask)
        logger.info("Saving: {}".format(tif_write))

        if cfg["predictions"]["output_fm"] == 'tif':

            ti.imwrite(tif_write,wsiMask,photometric='minisblack')
            ti.imwrite(conf_write,wsiConf,photometric='minisblack')

        elif cfg["predictions"]["output_fm"] == 'xml':
            xml_suey(wsiMask=wsiMask, dirs=tif_write, classNum=num_classes, downsample=1,glob_offset=[0,0])
        else:
            op = cfg["predictions"]["output_fm"]
            print(f"Selected output {op} not available (tif/xml)")
            raise SystemExit
        pred_idx+=1
        continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semi-Supervised Semantic Segmentation")
    parser.add_argument("--config", type=str, default="./exps/citys_semi372/config_semi_wsi.yaml")
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", default=None, type=int)
    parser.add_argument("--pred_dir",default='/blue/pinaki.sarder/nlucarelli/BL_segmentation/eval_IU/',type=str)
    args = parser.parse_args()
    main(args)
