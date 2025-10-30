import argparse
import yaml
import os
import os.path as osp
import pprint

import numpy as np
from tqdm import tqdm
import tiffslide as openslide
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from imas.models.discriminator import FCDiscriminator,OutspaceDiscriminator
from imas.dataset.xml_output import xml_suey
from imas.dataset.builder import get_loader_pred
from imas.models.model_helper import ModelBuilder
from imas.utils.dist_helper import setup_distributed
from imas.utils.utils import load_state, set_random_seed, setup_default_logging
from imas.utils.cleanSegmentation import cleanPostProc

import warnings
warnings.filterwarnings('ignore')


def coordinate_pairs(v1,v2):
    for i in v1:
        for j in v2:
            yield i,j

def main(args):
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=True)
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

    rank, world_size = setup_distributed(port=args.port)

    ###########################
    # 1. output settings
    ###########################
    cfg["exp_path"] = cfg["dataset"]["train"]["data_root"]
    cfg["log_path"] = osp.join(cfg["exp_path"], "log")
#
    flag_use_tb = cfg["saver"]["use_tb"]
    if not os.path.exists(cfg["log_path"]) and rank == 0:
        os.makedirs(cfg["log_path"])

    ###########################
    # setup logger and csv paths
    ###########################
    if rank == 0:
        logger, curr_timestr = setup_default_logging("global", cfg["log_path"])
    else:
        logger, curr_timestr = None, ""

    dist.barrier()
    if rank == 0:
        logger.info("{}".format(pprint.pformat(cfg)))
        if flag_use_tb:
            tb_logger = SummaryWriter(
                osp.join(cfg["log_path"], "events_seg", curr_timestr)
            )
        else:
            tb_logger = None
    else:
        tb_logger = None

    ###########################
    # 2. prepare model 1
    ###########################
    model = ModelBuilder(cfg["net"])
    if cfg["net"].get("sync_bn", True):
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model.cuda()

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

    num_class_list = [1024, cfg["net"]["num_classes"]]
    model_D = torch.nn.ModuleList(
        [FCDiscriminator(num_classes=num_class_list[i]) if i<1 else OutspaceDiscriminator(num_classes=num_class_list[i]) for i in range(2)]
    )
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


    ######################################
    # 6. model load
    ######################################
    if cfg["saver"].get("auto_resume", False):
        lastest_model = cfg['net'].get('model_file', osp.join(cfg["exp_path"], "checkpoints", "ckpt-best.pth"))
        if not os.path.exists(lastest_model):
            logger.info("No checkpoint found in '{}'".format(lastest_model))
        else:
            logger.info(f"Load model from: '{lastest_model}'")
            model = load_state(
                lastest_model, model, key="model_state"
            )
            model_teacher = load_state(
                lastest_model, model_teacher, key="teacher_state"
            )

    region_size = int(cfg["dataset"]["region_size"])
    step = int(cfg["dataset"]["region_size"])
    bordercrop = (region_size - step)//2

    #THE MODELS HAVE BEEN LOADED BY THIS POINT
    data_list_pred = cfg["dataset"]["train"]["data_list"]
    file_open = open(data_list_pred,'r')

    ######################################
    # 7. Prediction loop
    ######################################

    pred_idx=0
    for lines in tqdm(file_open.readlines(),desc='Dataset'):
        temp_open = open(data_list_pred,'w')
        temp_open.write(lines)
        lines = lines.rstrip('\n')
        
        xml_write = os.path.join(lines.rsplit(".",1)[0]+'.xml')

        wsi = openslide.OpenSlide(lines)
        dim_y,dim_x = wsi.dimensions
        wsi.close()
        temp_open.close()

        num_calls = cfg["predictions"].get("n_calls", 1)
        num_classes = cfg["net"]["num_classes"]

        if cfg["dataset"]["val"].get("crop", False):
            crop_size,_ = cfg["dataset"]["val"]["crop"].get("size", [769, 769])
        else:
            crop_size = 769

        wsiMask = np.zeros([num_calls, dim_x, dim_y]).astype(np.uint8)
        wsiConf = np.zeros([dim_x, dim_y]).astype(np.uint8)

        pred_loader = get_loader_pred(cfg, seed=args.seed)

        loader_l_iter = iter(pred_loader)

        model.eval()
        model_teacher.eval()

        for step in tqdm(range(len(pred_loader)), desc='Slide'):
            indices, the_index, image_l, label_l = next(loader_l_iter)
            batch_size, _, h, w = image_l.shape

            with torch.no_grad():
                if cfg["predictions"].get("thorough", False):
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


            for prediction in range(maskpart.shape[0]):
                if maskpart.shape[0]>1:
                    cropped_index_second = indices[0][prediction]
                    cropped_index_first = indices[1][prediction]
                else:
                    cropped_index_second = indices[0]
                    cropped_index_first = indices[1]

            #ADD A PART HERE WITH CONFIDENCE
            if cfg["predictions"].get("high_confidence", False):

                mask_value , mask_index = torch.topk(maskpart, k=num_calls, dim=1)
                sm = maskpart.clone()
                #
                unconfident = (mask_index[:,0,:,:]==0) & (maskpart[:,0,:,:] < cfg["predictions"].get("confidence_threshold",0.5))
                top_choice = mask_index[:,0,:,:]
                top_choice[unconfident>0] = mask_index[:,1,:,:][unconfident>0]
                mask_index[:,0,:,:] = top_choice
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
        
        xml_suey(wsiMask=wsiMask, dirs=xml_write, classNum=num_classes, downsample=1,glob_offset=[0,0])
        logger.info("Saving: {}".format(xml_write))

        pred_idx+=1
        continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semi-Supervised Semantic Segmentation")
    parser.add_argument("--config", type=str, default="./exps/citys_semi372/config_semi_wsi.yaml", required=True)
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", default=None, type=int, help="port number for distributed training", required=False)
    args = parser.parse_args()
    main(args)
