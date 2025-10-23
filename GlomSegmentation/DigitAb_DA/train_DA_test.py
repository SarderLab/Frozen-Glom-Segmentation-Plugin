import argparse
import yaml
import os, sys
import os.path as osp
import pprint
import time
import pickle
#
import random
import numpy as np
import pandas as pd
from PIL import Image
from collections import deque
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn.functional as F
import cProfile
from torch.utils.tensorboard import SummaryWriter
from transformers import Mask2FormerImageProcessor
#
from imas.dataset.cutmix_tensor import cut_mix, cut_mix_using_v, cut_mix_by_hardness_for_prob, cut_mix_by_hardness, cut_mix_by_hardness_beta
from imas.dataset.builder import get_loader
from imas.models.model_helper import ModelBuilder
from imas.models.discriminator import FCDiscriminator,OutspaceDiscriminator
# from imas.models.GCN import SimpleGCN,AdvancedGCN,get_edge_index,extract_node_features
from imas.utils.dist_helper import setup_distributed
from imas.utils.loss_helper import get_criterion, compute_unsupervised_loss_by_threshold, compute_unsupervised_loss_by_flexible,compute_ulb_hardness_all, DomainContrastiveLoss,DiceLoss,ContrastiveLossNtXent, NTXent, gradient_penalty, MMDLoss, MaximumMeanDiscrepancyLoss
from imas.utils.lr_helper import get_optimizer, get_scheduler
from imas.utils.utils import AverageMeter, intersectionAndUnion, sensitivities, load_state, label_onehot
from imas.utils.utils import init_log, get_rank, get_world_size, set_random_seed, setup_default_logging
# from imas.dataset.hardness import HardnessWrite

import warnings
warnings.filterwarnings('ignore')
torch.cuda.empty_cache()
#
def main(in_args):
    args = in_args
    # zz=0
    if args.seed is not None:
        # print("set random seed to", args.seed)
        set_random_seed(args.seed, deterministic=True)
        # set_random_seed(args.seed)
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    # torch.autograd.set_detect_anomaly(True)

    # cudnn.enabled = True
    # cudnn.benchmark = True
    rank, word_size = setup_distributed(port=args.port)

    ###########################
    # 1. output settings
    ###########################
    cfg["exp_path"] = cfg["dataset"]["train"]["data_root"]
    cfg["save_path"] = osp.join(cfg["exp_path"], cfg["saver"]["snapshot_dir"])
    cfg["log_path"] = osp.join(cfg["exp_path"], "log")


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
    # make sure all folders and csv handler are correctly created on rank ==0.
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

    for param in model.parameters():
        param.requires_grad=True

    num_class_list = [1024,cfg["net"]["num_classes"]]
    model_D = torch.nn.ModuleList([FCDiscriminator(num_classes=num_class_list[i]) if i<1 else OutspaceDiscriminator(num_classes=num_class_list[i]) for i in range(2)])
    # model_D = OutspaceDiscriminator(num_classes=num_class_list[1])
    # model_G = AdvancedGCN(256,512,256)

    ###########################
    # 3. data
    ###########################
    num_classes, ignore_label = (
        cfg["net"]["num_classes"],
        cfg["dataset"]["ignore_label"],
    )

    sup_loss_fn = get_criterion(cfg)
    sup_loss_fn_2 = MaximumMeanDiscrepancyLoss()
    # sup_loss_fn = DiceLoss(num_classes)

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


    # for params in model_G.parameters():
    #     params_list.append(
    #         dict(params=params, lr=cfg_optim["kwargs"]["lr"])
    #     )

    # for param in model_D.parameters():
    #     param = torch.nn.init.normal_(param,std=0.02)

    optimizer = get_optimizer(params_list, cfg_optim)

    optimizer_D = torch.optim.AdamW(model_D.parameters(),lr = 7.8e-6,betas=(0.9,0.99))#0000 zeros usually1.2e-6
    optimizer_D.zero_grad()


    # optimizer_G = torch.optim.AdamW(model_G.parameters(),lr = 0.00001,betas=(0.9,0.99))
    # optimizer_G.zero_grad()

    # exit()

    source_label = 0.1
    target_label = 0.9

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

    def convert_syncbn_to_gn(model, num_groups=32):
        for name, module in model.named_children():
            if isinstance(module, torch.nn.SyncBatchNorm):
                setattr(model, name, torch.nn.GroupNorm(num_groups=num_groups, num_channels=module.num_features))
            else:
                convert_syncbn_to_gn(module, num_groups)

    # convert_syncbn_to_gn(model)
    # convert_syncbn_to_gn(model_teacher)

    for p in model_teacher.parameters():
        p.requires_grad = False

    # initialize teacher model -- not neccesary if using warmup
    with torch.no_grad():
        for t_params, s_params in zip(model_teacher.parameters(), model.parameters()):
            t_params.data = s_params.data

    model_D.cuda()
    model_D = torch.nn.parallel.DistributedDataParallel(
        model_D,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=False,
    )
    for p in model_D.parameters():
        p.requires_grad=False

    # model_G.cuda()
    # model_G = torch.nn.parallel.DistributedDataParallel(
    #     model_G,
    #     device_ids=[local_rank],
    #     output_device=local_rank,
    #     find_unused_parameters=False,
    # )
    # for p in model_G.parameters():
    #     p.requires_grad=False

    ######################################
    # 6. resume
    ######################################
    last_epoch = 0
    best_prec = 0
    best_epoch = -1
    best_prec_stu = 0
    best_epoch_stu = -1
    best_avg_acc = 0
    val_acc_history = deque(maxlen=5)
    # auto_resume > pretrain
    if cfg["saver"].get("auto_resume", False):
        lastest_model = os.path.join(cfg["save_path"], "ckpt.pth")
        if not os.path.exists(lastest_model):
            "No checkpoint found in '{}'".format(lastest_model)
        else:
            print(f"Resume model from: '{lastest_model}'")
            try:
                best_prec, last_epoch = load_state(
                    lastest_model, model, optimizer=optimizer, key="model_state"
                )
            except:
                load_state(
                    lastest_model, model, optimizer=None, key="model_state"
                )
            try:
                _, _ = load_state(
                    lastest_model, model_teacher, optimizer=optimizer,key="teacher_state"
                )
            except:
                load_state(
                    lastest_model, model_teacher, optimizer=None,key="model_state"
                )
            try:
                _,_ = load_state(
                    lastest_model, model_D, optimizer_D=optimizer_D, key="disc_state"
                )
            except:
                # load_state(
                #     lastest_model, model_D, optimizer_D=None, key="disc_state"
                # )
                pass
            # _,_ = load_state(
            #     lastest_model, model_G, optimizer_G=optimizer_G,key="gcn_state"
            # )

    optimizer_start = get_optimizer(params_list, cfg_optim)
    lr_scheduler = get_scheduler(
        cfg_trainer, len(train_loader_sup), optimizer_start, start_epoch=last_epoch
    )
    lr_scheduler_D = get_scheduler(cfg_trainer,len(train_loader_sup),optimizer_D,start_epoch=last_epoch)
    # lr_scheduler_D = torch.optim.lr_scheduler.CyclicLR(optimizer_D, base_lr=1e-6, max_lr=1e-5, step_size_up=10, mode='triangular2',cycle_momentum=False)
    # lr_scheduler_G = get_scheduler(cfg_trainer,len(train_loader_sup),optimizer_G,start_epoch=last_epoch)

    ######################################
    # 7. training loop
    ######################################
    if rank == 0:
        logger.info('-------------------------- start training --------------------------')
    # Start to train model
    for epoch in range(last_epoch, cfg_trainer["epochs"]):
        # Training
        # profiler=cProfile.Profile()
        # profiler.enable()
        res_loss_sup, res_loss_unsup, res_hardness_dict = train(
            model,
            model_teacher,
            model_D,
            # model_G,
            optimizer,
            optimizer_D,
            # optimizer_G,
            lr_scheduler,
            lr_scheduler_D,
            # lr_scheduler_G,
            sup_loss_fn,
            sup_loss_fn_2,
            train_loader_sup,
            train_loader_unsup,
            epoch,
            tb_logger,
            logger,
            cfg
        )
        # profiler.disable()
        # profiler.print_stats(sort='cumulative')
        # exit()

        # Update hardness
        if rank == 0 and epoch > cfg["trainer"].get("sup_only_epoch", 0):
            # record hardness for further analysis
            tmp_lst_hardness = {str(x):res_hardness_dict.get(x, None) for x in range(num_ulb)}
            tmp_df_hardness = pd.DataFrame(data=tmp_lst_hardness, index=range(epoch, epoch+1))
            if epoch > 0 and osp.exists(csv_path_for_hardness):
                tmp_df_hardness.to_csv(csv_path_for_hardness, mode='a', header=None, index_label='epoch')
            else:
                tmp_df_hardness.to_csv(csv_path_for_hardness, index_label='epoch')
        # # make sure hardness is updated!!
        # dist.barrier()

        _,_, val_loader = get_loader(cfg, 0,seed=args.seed)
        # Validation
        # prec_stu = validate(model, val_loader, epoch, logger, cfg)
        # prec_tea = validate(model_teacher, val_loader, epoch, logger, cfg)
        prec_stu = validate_citys(model, model_D, val_loader, epoch, logger, cfg)
        prec_tea = validate_citys(model_teacher, model_D,val_loader, epoch, logger, cfg)

        prec = prec_tea
        #Which one should we have here? Idk

        if rank == 0:
            state = {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "teacher_state": model_teacher.state_dict(),
                "disc_state": model_D.state_dict(),
                # "gcn_state": model_G.state_dict(),
                "optimizer_D_state": optimizer_D.state_dict(),
                "best_miou": best_prec,
            }

            val_acc_history.append(prec)
            avg_acc = np.mean(val_acc_history)

            if prec_stu > best_prec_stu:
                best_prec_stu = prec_stu
                best_epoch_stu = epoch

            # if prec > best_prec:
            if avg_acc > best_avg_acc:
                best_avg_acc = avg_acc
                best_prec = prec
                best_epoch = epoch
                state["best_miou"] = prec
                torch.save(state, osp.join(cfg["save_path"], "ckpt_best.pth"))

            torch.save(state, osp.join(cfg["save_path"], "ckpt.pth"))
            
            if epoch % 50 == 0:
                torch.save(state, osp.join(cfg["save_path"], f"ckpt_{epoch}.pth"))
            # save statistics
            tmp_results = {
                        'loss_lb': res_loss_sup,
                        'loss_ub': res_loss_unsup,
                        'miou_stu': prec_stu,
                        'miou_tea': prec_tea,
                        "best": best_prec,
                        "best-stu":best_prec_stu}
            data_frame = pd.DataFrame(data=tmp_results, index=range(epoch, epoch+1))
            if epoch > 0 and osp.exists(csv_path):
                data_frame.to_csv(csv_path, mode='a', header=None, index_label='epoch')
            else:
                data_frame.to_csv(csv_path, index_label='epoch')

            logger.info(" <<Test>> - Epoch: {}.  MIoU: {:.2f}/{:.2f}.  \033[34mBest-STU:{:.2f}/{}  \033[31mBest-EMA: {:.2f}/{}\033[0m".format(epoch,
                prec_stu * 100, prec_tea * 100, best_prec_stu * 100, best_epoch_stu, best_prec * 100, best_epoch))
            if tb_logger is not None:
                tb_logger.add_scalar("mIoU val", prec, epoch)

def save_img(img,idx,save_path):
    img = img.cpu().detach().numpy()
    img = img[idx,:,:,:]
    img = np.transpose(img,(1,2,0))
    img = np.multiply(img,[.229,.224,.225])
    img = img + [.485,.456,.406]
    img = img*255
    img = img.astype(np.uint8)
    img = Image.fromarray(img)
    img.save(save_path)

def save_mask(img,save_path):
    img = img.cpu().detach().numpy()
    img = img[0,:,:]
    img = img*(255 // np.max(img))
    img = img.astype(np.uint8)
    img = Image.fromarray(img)
    img.save(save_path)

def train(
    model,
    model_teacher,
    model_D,
    # model_G,
    optimizer,
    optimizer_D,
    # optimizer_G,
    lr_scheduler,
    lr_scheduler_D,
    # lr_scheduler_G,
    sup_loss_fn,
    sup_loss_fn_2,
    loader_l,
    loader_u,
    epoch,
    tb_logger,
    logger,
    cfg,
):

    bce_loss1 = torch.nn.MSELoss()
    bce_loss2 = torch.nn.MSELoss(reduce=False,reduction='none')

    ema_decay_origin = cfg["net"]["ema_decay"]
    rank, world_size = dist.get_rank(), dist.get_world_size()
    model.train()
    rand_seed = np.random.randint(0,100000)
    loader_l, loader_u, _ = get_loader(cfg, epoch,seed=rand_seed)
    # data loader
    loader_l.sampler.set_epoch(epoch)
    loader_u.sampler.set_epoch(epoch)
    loader_l_iter = iter(loader_l)
    loader_u_iter = iter(loader_u)
    assert len(loader_l) == len(
        loader_u
    ), f"labeled data {len(loader_l)} unlabeled data {len(loader_u)}, imbalance!"

    # metric indicators
    sup_losses = AverageMeter(20)
    sup_losses_2 = AverageMeter(20)
    uns_losses = AverageMeter(20)
    dcs_losses1 = AverageMeter(20)
    d_source_losses1 = AverageMeter(20)
    d_target_losses1 = AverageMeter(20)
    dcs_losses2 = AverageMeter(20)
    d_source_losses2 = AverageMeter(20)
    d_target_losses2 = AverageMeter(20)
    batch_times = AverageMeter(20)
    learning_rates = AverageMeter(20)
    meter_high_pseudo_ratio = AverageMeter(20)

    # print freq 4 times for a epoch
    print_times = 5
    print_freq = len(loader_u) // print_times # 8 for semi 4 for sup
    print_freq_lst = [i * print_freq for i in range(1,print_times)]
    print_freq_lst.append(len(loader_u) -1)

    # create the hardness return
    dict_hardness = dict()

    # start iterations
    model.train()
    model_teacher.eval()
    # model_G.train()
    print(len(loader_l))
    for step in range(len(loader_l)):
        # with torch.autograd.profiler.profile(use_cuda=False) as prof:
        with torch.autograd.detect_anomaly():
            optimizer.zero_grad()
            optimizer_D.zero_grad()

            for p in model_D.parameters():
                p.requires_grad=False

            batch_start = time.time()
            i_iter = epoch * len(loader_l) + step # total iters till now
            lr = lr_scheduler.get_lr()
            learning_rates.update(lr[0])
            lr_scheduler.step() # lr is updated at the iteration level

            lr_D = lr_scheduler_D.get_lr()
            lr_scheduler_D.step()

            # lr_G = lr_scheduler_G.get_lr()
            # lr_scheduler_G.step()

            # obtain labeled and unlabeled data
            try:
                _, image_l, label_l = loader_l_iter.next()
            except:
                _,image_l,label_l = next(loader_l_iter)


            batch_size, h, w = label_l.size()
            image_l, label_l = image_l.cuda(), label_l.cuda()

            try:
                index_u, image_u_weak, image_u_aug, _ = loader_u_iter.next()#need this
            except:
                index_u,image_u_weak,image_u_aug,_  = next(loader_u_iter)

            # for bruh in range(batch_size):
            #     save_img(image_u_weak,bruh,'/blue/sarder-hubmap/nlucarelli/im_'+str(bruh)+'.png')
            # exit()


            index_u, image_u_weak, image_u_aug = index_u.cuda(), image_u_weak.cuda(), image_u_aug.cuda()#need this

            # start the training
            if (epoch < cfg["trainer"].get("sup_only_epoch", 0)):
                # forward
                # unused_indices = [195, 196, 197, 198, 199]  # Indices of parameters that didn't receive gradients
                # for idx, (name, param) in enumerate(model.named_parameters()):
                #     if idx in unused_indices:
                #         print(f"Parameter Index: {idx}, Name: {name}, Shape: {param.shape}, Requires Grad: {param.requires_grad}")
                #
                # print(f'Aux Loss???: {"aux_loss" in cfg["net"].keys()}')
                # print(f'STEP: {step}')
                # pred, aux, feat_l = model(image_l,model_D,'source')
                # emb_x, emb_y, edge_index = extract_node_features(emb,label_l)

                # pred_gcn = model_G(emb_x, edge_index)




                # supervised loss
                # if "aux_loss" in cfg["net"].keys():
                #     sup_loss = sup_loss_fn([pred, aux], label_l)
                #     optimizer.zero_grad()
                #
                #     sup_loss.backward()
                #
                #     # sup_loss_2 = sup_loss_fn_2(pred_gcn,emb_y)
                #
                #     # sup_loss = sup_loss + sup_loss_2
                #     # del aux
                # else:
                #
                #
                #     sup_loss = sup_loss_fn([pred,aux], label_l)
                    # del pred

                #Adversarial
                if cfg["adversarial"].get("type"):
                    num_labeled = len(image_l)
                    pred_all, aux_all, feat_all = model(torch.cat((image_l, image_u_weak), dim=0),model_D,'combined',num_labeled)
                    aux = aux_all[:num_labeled]
                    # aux_u = aux_all[num_labeled:]
                    pred = pred_all[:num_labeled]
                    pred_u = pred_all[num_labeled:2*num_labeled]

                    feat_l = feat_all[2][:num_labeled,:,:,:]
                    feat_u = feat_all[2][num_labeled:2*num_labeled,:,:,:]

                    # pred,aux,_ = model(image_l,model_D,'source',num_labeled)


                    sup_loss = sup_loss_fn([pred, aux], label_l)
                    # sup_loss.backward()

                    # optimizer_D.zero_grad()

                    source_label = 0
                    target_label = 1

                    # pred_u, _,_ = model(image_u_weak,model_D,'target',num_labeled)

                    # D_out1 = model_D(pred_u.detach())
                    # loss_adv1 = 0.01*bce_loss1(D_out1,torch.FloatTensor(D_out1.data.size()).fill_(source_label).cuda())
                    # D_out1 = model_D(pred_u)  # Without .detach()
                    # loss_adv1 = 0.00863669 * bce_loss1(D_out1, torch.FloatTensor(D_out1.data.size()).fill_(source_label).cuda())
                    # # loss_adv1.backward()
                    # loss = sup_loss + loss_adv1
                    # loss.backward()
                    #
                    # optimizer.step()
                    #
                    # for param in model_D.parameters():
                    #     param.requires_grad=True
                    #
                    # D_out_source = model_D(pred.detach())
                    # loss_D_source = 0.811687*bce_loss1(D_out_source, torch.FloatTensor(D_out_source.data.size()).fill_(source_label).cuda())
                    # loss_D_source.backward()
                    #
                    # # train with target
                    # D_out_target = model_D(pred_u.detach())
                    # loss_D_target = 0.000640807*bce_loss1(D_out_target, torch.FloatTensor(D_out_target.data.size()).fill_(target_label).cuda())
                    # loss_D_target.backward()
                    #
                    #
                    # optimizer_D.step()
                    #
                    # if step%10==0:
                    #     print(f'Step {step}: SupLoss={sup_loss}, Adv1={loss_adv1}, S1={loss_D_source}, T1={loss_D_target}')


                    # if aux is not None:
                    #     aux = aux_all[:num_labeled]
                    # feat_l = feat_all[2][:num_labeled,:,:,:]
                    # feat_u = feat_all[2][num_labeled:,:,:,:]

                # no unlabeled data during the warmup period
                unsup_loss = torch.tensor(0.0).cuda()
                tensor_hardness = None
                pseduo_high_ratio = torch.tensor(0.0).cuda()

            else:
                # 1. generate pseudo labels and hardness firstly
                p_threshold = cfg["trainer"]["unsupervised"].get("threshold", 0.95)
                with torch.no_grad():
                    model.eval()
                    pred_u_stu, _, feat_u_stu = model(image_u_weak.detach(),model_D,'target')

                    model_teacher.eval()
                    pred_u, _, feat_u = model_teacher(image_u_weak.detach(),model_D,'target')

                    pred_u_d = pred_u_stu
                    feat_u_d = feat_u_stu
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
                    if cfg["dataset"]["train"].get("hardness_aware", False):

                        # flag_using_hardnness = True
                        flag_using_hardnness = False
                        # setup detials of using hardness
                        flag_cal_iou_weighted = cfg["dataset"]["train"]["hardness_aware"].get("flag_cal_iou_weighted", True)
                        flag_cal_iou_ignore_bg = cfg["dataset"]["train"]["hardness_aware"].get("flag_cal_iou_ignore_bg", True)
                        flag_using_v1 = cfg["dataset"]["train"]["hardness_aware"].get("flag_using_v1", True)
                        flag_hardness_weighted_loss = cfg["dataset"]["train"]["hardness_aware"].get("flag_hardness_weighted_loss", True)
                        flag_cmix_trigger_by_hard = cfg["dataset"]["train"]["hardness_aware"].get("flag_cmix_trigger_by_hard", False)
                        flag_augs_mixup_by_hard = cfg["dataset"]["train"]["hardness_aware"].get("flag_augs_mixup_by_hard", False)
                        flag_mapping_random = cfg["dataset"]["train"]["hardness_aware"].get("flag_mapping_random", False)
                        flag_mapping_gaussian = cfg["dataset"]["train"]["hardness_aware"].get("flag_mapping_gaussian", False)
                    else:
                        flag_using_hardnness = False
                        # still record hardness even if not using hardness
                        flag_cal_iou_weighted = True
                        flag_cal_iou_ignore_bg = True
                        flag_using_v1 = True
                        flag_hardness_weighted_loss = False
                        flag_cmix_trigger_by_hard = False
                        flag_augs_mixup_by_hard = False
                        flag_mapping_gaussian = False
                        flag_mapping_random = False

                    hardness_v1, hardness_v2, hardness_ratio = compute_ulb_hardness_all(pred_u_stu, pred_u, p_threshold,
                        flag_using_cls_weighted_iou=flag_cal_iou_weighted,
                        flag_ignoring_background=flag_cal_iou_ignore_bg)
                    pseduo_high_ratio = hardness_ratio.mean()

                    if cfg["trainer"]["unsupervised"].get("flag_ema_pseudo", True):
                        pred_u = F.softmax(pred_u, dim=1)
                        logits_u_aug, label_u_aug = torch.max(pred_u, dim=1)
                        logits_unsup, label_unsup = logits_u_aug.clone(), label_u_aug.clone()

                        del pred_u, pred_u_stu

                    else:
                        pred_u_stu = F.softmax(pred_u_stu, dim=1)
                        logits_u_aug, label_u_aug = torch.max(pred_u_stu, dim=1)
                        del pred_u, pred_u_stu

                    # pred_u = F.softmax(pred_u, dim=1)
                    # pred_u_stu = F.softmax(pred_u_stu, dim=1)
                    # # pred_u_mix = 0.5 * pred_u + 0.5 * pred_u_stu
                    # pred_u_mix = ema_decay_origin * pred_u + (1 - ema_decay_origin) * pred_u_stu
                    # logits_u_aug, label_u_aug = torch.max(pred_u_mix, dim=1)
                    # del pred_u, pred_u_stu, pred_u_mix

                model.train()
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

                # 2. obtain curr and hist hardness
                if flag_using_v1:
                    tensor_hardness = hardness_v1
                else:
                    tensor_hardness = hardness_v2
                cur_hardness = tensor_hardness.detach().cpu().numpy().tolist()
                hardness_avg = np.mean(cur_hardness)

                # 3. apply mixup between strong and weak
                flag_loss_intensity_aug = False
                if cfg["dataset"]["train"].get("strong_aug", False):
                    flag_loss_intensity_aug = True
                    if flag_using_hardnness:
                        if flag_augs_mixup_by_hard:
                            mixup_ratio = np.array(cur_hardness)
                            mixup_ratio = mixup_ratio.reshape((-1,1,1,1)).astype(np.float32)
                            mixup_ratio = torch.from_numpy(mixup_ratio).cuda()
                            # image_u_weak ==> cur, image_u_aug ===> past
                            image_u_aug = image_u_aug * mixup_ratio + image_u_weak * (1.0 - mixup_ratio)
                        else:
                            cur_hardness_arr = np.array(cur_hardness)
                            generate_radomness = np.random.uniform(size=cur_hardness_arr.shape)
                            mask = generate_radomness < cur_hardness_arr
                            mask_float = mask.reshape((-1,1,1,1)).astype(np.float32)
                            mask_float = torch.from_numpy(mask_float).cuda()
                            image_u_aug = image_u_aug * mask_float + image_u_weak * (1.0 - mask_float)

                # 4. apply cutmix on image_u_weak
                flag_loss_cutmix_aug = False
                if flag_cmix_trigger_by_hard:
                    trigger_prob = hardness_avg
                else:
                    trigger_prob = cfg["trainer"]["unsupervised"].get("use_cutmix_trigger_prob", 1.0)
                if np.random.uniform(0, 1) < trigger_prob and cfg["trainer"]["unsupervised"].get("use_cutmix", False):
                    flag_loss_cutmix_aug = True
                    if cfg["trainer"]["unsupervised"].get("use_cutmix_beta", False):
                            image_u_aug_cm, label_u_aug_cm, logits_u_aug_cm = cut_mix(
                                image_u_weak,
                                label_u_aug,
                                logits_u_aug,
                            )
                    else:
                        c_range = cfg["trainer"]["unsupervised"].get("use_cutmix_range", [0.3, 1/3])
                        if flag_using_hardnness:
                            image_u_aug_cm, label_u_aug_cm, logits_u_aug_cm = cut_mix_by_hardness(
                            image_u_weak,
                            label_u_aug,
                            logits_u_aug,
                            hardness=cur_hardness,
                            scale=c_range,
                            flag_hardness_random=flag_mapping_random,
                            flag_hardness_gaussion=flag_mapping_gaussian)
                        else:
                            image_u_aug_cm, label_u_aug_cm, logits_u_aug_cm = cut_mix_using_v(
                                image_u_weak,
                                label_u_aug,
                                logits_u_aug,
                                scale=c_range
                            )

                # 5. forward concated labeled + unlabeld into student networks
                num_labeled = len(image_l)
                # print('Labeled: {}'.format(num_labeled))
                if flag_loss_cutmix_aug:
                    if flag_loss_intensity_aug:
                        pred_all, aux_all, feat_all = model(torch.cat((image_l, image_u_weak, image_u_aug_cm, image_u_aug), dim=0),model_D,'combined',num_labeled)
                        del image_l, image_u_weak, image_u_aug_cm, image_u_aug
                        pred_l= pred_all[:num_labeled]
                        pred_u_weak, pred_u_strong_cm, pred_u_strong = pred_all[num_labeled:].chunk(3)

                        feat_l = [feat_all[x][:num_labeled] for x in range(4)]
                        feat_u_weak = [feat_all[x][num_labeled:2*num_labeled] for x in range(4)]
                        feat_u_strong_cm = [feat_all[x][2*num_labeled:3*num_labeled] for x in range(4)]
                        feat_u_strong = [feat_all[x][3*num_labeled:4*num_labeled] for x in range(4)]


                        # loss_cont = sup_loss_fn_2(feat_u_weak,feat_u_strong)

                        del pred_all
                    else:
                        pred_all, aux_all, feat_all = model(torch.cat((image_l, image_u_weak, image_u_aug_cm), dim=0),model_D,'combined',num_labeled)
                        del image_l, image_u_weak, image_u_aug_cm
                        pred_l= pred_all[:num_labeled]
                        pred_u_weak, pred_u_strong_cm = pred_all[num_labeled:].chunk(2)

                        feat_l = [feat_all[x][:num_labeled] for x in range(4)]
                        feat_u_weak = [feat_all[x][num_labeled:2*num_labeled] for x in range(4)]
                        feat_u_strong_cm = [feat_all[x][2*num_labeled:3*num_labeled] for x in range(4)]

                        # loss_cont = sup_loss_fn_2(feat_u_weak,feat_u_strong)

                        del pred_all
                else:
                    pred_all, aux_all, feat_all = model(torch.cat((image_l, image_u_weak, image_u_aug), dim=0),model_D,'combined',num_labeled)

                    del image_l, image_u_weak, image_u_aug
                    pred_l= pred_all[:num_labeled]
                    pred_u_weak, pred_u_strong = pred_all[num_labeled:].chunk(2)

                    feat_l = [feat_all[x][:num_labeled,:,:,:] for x in range(4)]
                    feat_u_weak = [feat_all[x][(num_labeled):(2*num_labeled),:,:,:] for x in range(4)]
                    feat_u_strong = [feat_all[x][(2*num_labeled):(3*num_labeled),:,:,:] for x in range(4)]

                    # loss_cont = sup_loss_fn_2(feat_u_weak,feat_u_strong)

                    del pred_all

                # 6. supervised loss
                if "aux_loss" in cfg["net"].keys():
                    aux = aux_all[:num_labeled]
                    sup_loss = sup_loss_fn([pred_l, aux], label_l)
                    # sup_loss += loss_cont
                    del aux_all, aux
                else:
                    sup_loss = sup_loss_fn(pred_l, label_l)
                    # sup_loss += loss_cont

                # 7. unsupervised loss
                if flag_hardness_weighted_loss:
                    input_hardness = tensor_hardness
                else:
                    input_hardness = None


                if flag_loss_cutmix_aug and flag_loss_intensity_aug:
                    unsup_loss_aug = compute_unsupervised_loss_by_threshold(
                            pred_u_strong, label_u_aug.detach(),
                            logits_u_aug.detach(), thresh=p_threshold, hardness_tensor=input_hardness)
                    unsup_loss_cm = compute_unsupervised_loss_by_threshold(
                            pred_u_strong_cm, label_u_aug_cm.detach(),
                            logits_u_aug_cm.detach(), thresh=p_threshold, hardness_tensor=input_hardness)
                    unsup_loss = (unsup_loss_aug + unsup_loss_cm) * 0.5

                    # del pred_u_strong, label_u_aug, logits_u_aug, label_u_aug_cm, logits_u_aug_cm
                elif flag_loss_cutmix_aug:
                    unsup_loss = compute_unsupervised_loss_by_threshold(
                            pred_u_strong_cm, label_u_aug_cm.detach(),
                            logits_u_aug_cm.detach(), thresh=p_threshold, hardness_tensor=input_hardness)
                    # del label_u_aug, logits_u_aug, label_u_aug_cm, logits_u_aug_cm

                elif flag_loss_intensity_aug:
                    unsup_loss = compute_unsupervised_loss_by_threshold(
                            pred_u_strong, label_u_aug.detach(),#NORMALLY PRED_U_STRONG
                            logits_u_aug.detach(), thresh=p_threshold, hardness_tensor=input_hardness)
                    # del pred_u_strong, label_u_aug, logits_u_aug
                else:
                    unsup_loss = compute_unsupervised_loss_by_threshold(
                            pred_u_weak, label_u_aug.detach(),#NORMALLY PRED_U_STRONG
                            logits_u_aug.detach(), thresh=p_threshold, hardness_tensor=input_hardness)
                    del pred_u_strong, label_u_aug, logits_u_aug


                unsup_loss *= cfg["trainer"]["unsupervised"].get("loss_weight", 1.0)


            if epoch < cfg["trainer"].get("sup_only_epoch", 0):
                #MMD

                #ADVERSARIAL
                if cfg["adversarial"].get("type"):

                    # optimizer.step()
                    # loss.backward()
                    ####

                    if (epoch % 9999999999) == 0:
                        loss = sup_loss
                        # loss2 = sup_loss_fn_2(feat_l,feat_u)

                        # print(feat_u.shape)
                        # print(pred_u.shape)
                        # print(feat_l.shape)
                        # print(pred.shape)
                        # exit()

                        source_label = np.random.uniform(low=0.01,high=0.05)
                        target_label = np.random.uniform(low=0.95,high=0.99)

                        # loss_coeff = min(2.0+(epoch-1)*0.04,5.0)#WE GOTTA MAKE THIS EVEN HIGHER, IM AFRAID
                        loss_coeff = 0.0216
                        # loss_coeff = .126



                        D_out1 = model_D.module[0](feat_u)
                        loss_adv1 = bce_loss1(D_out1,torch.FloatTensor(D_out1.data.size()).fill_(target_label).cuda())
                        D_out2 = model_D.module[1](F.softmax(pred_u,dim=1))#softmax, dim1
                        loss_adv2 = bce_loss1(D_out2,torch.FloatTensor(D_out2.data.size()).fill_(source_label).cuda())
                        loss_adv = loss_adv1*loss_coeff + loss_adv2*loss_coeff

                        # D_out12 = model_D.module[0](feat_l)
                        # loss_adv12 = bce_loss1(D_out12,torch.FloatTensor(D_out12.data.size()).fill_(source_label).cuda())
                        # D_out22 = model_D.module[1](F.softmax(pred,dim=1))#softmax, dim1
                        # loss_adv22 = bce_loss1(D_out22,torch.FloatTensor(D_out22.data.size()).fill_(source_label).cuda())
                        # loss2 = loss_adv12*loss_coeff + loss_adv22*loss_coeff


                        loss_all = loss + loss_adv# + loss2

                        loss_all.backward()

                        optimizer.step()


                        loss2 = torch.tensor(0.0).cuda()
                        dcl_loss_value1 = loss_adv1
                        d_source_value1 = torch.tensor(0.0).cuda()
                        d_target_value1 = torch.tensor(0.0).cuda()

                        dcl_loss_value2 = loss_adv2
                        d_source_value2 = torch.tensor(0.0).cuda()
                        d_target_value2 = torch.tensor(0.0).cuda()

                    else:


                        loss = sup_loss
                        # loss2 = sup_loss_fn_2(feat_l,feat_u)

                        source_label = np.random.uniform(low=0.01,high=0.05)
                        target_label = np.random.uniform(low=0.95,high=0.99)

                        # loss_coeff = min(2.0+(epoch-1)*0.04,5.0)#WE GOTTA MAKE THIS EVEN HIGHER, IM AFRAID
                        loss_coeff = 0.0216
                        # loss_coeff = 0.03
                        # loss_coeff = 0.126

                        # print(feat_u.shape)
                        # print(pred_u.shape)
                        # print(feat_l.shape)
                        # print(pred.shape)
                        # exit()

                        D_out1 = model_D.module[0](feat_u)
                        loss_adv1 = bce_loss1(D_out1,torch.FloatTensor(D_out1.data.size()).fill_(target_label).cuda())
                        D_out2 = model_D.module[1](F.softmax(pred_u,dim=1))#softmax, dim1
                        loss_adv2 = bce_loss1(D_out2,torch.FloatTensor(D_out2.data.size()).fill_(source_label).cuda())
                        loss_adv = loss_adv1*loss_coeff + loss_adv2*loss_coeff

                        # D_out12 = model_D.module[0](feat_l)
                        # loss_adv12 = bce_loss1(D_out12,torch.FloatTensor(D_out12.data.size()).fill_(target_label).cuda())
                        # D_out22 = model_D.module[1](F.softmax(pred,dim=1))#softmax, dim1
                        # loss_adv22 = bce_loss1(D_out22,torch.FloatTensor(D_out22.data.size()).fill_(source_label).cuda())
                        # loss2 = loss_adv12*loss_coeff + loss_adv22*loss_coeff


                        loss_all = loss + loss_adv
                        loss2 = torch.tensor(0.0).cuda()

                        loss_all.backward()

                        optimizer.step()


                        for param in model_D.parameters():
                            param.requires_grad=True

                            #Try getting rid of the softmax?


                        D_out_source1 = model_D.module[0](feat_l.detach())
                        loss_D_source1 = bce_loss1(D_out_source1, torch.FloatTensor(D_out_source1.data.size()).fill_(source_label).cuda())
                        D_out_source2 = model_D.module[1](F.softmax(pred.detach(),dim=1))#softmax
                        loss_D_source2 = bce_loss1(D_out_source2, torch.FloatTensor(D_out_source2.data.size()).fill_(source_label).cuda())
                        loss_D_source = 0.2524*(loss_D_source1 + loss_D_source2)#.2524,0.15,.294
                        loss_D_source.backward()

                        # train with target
                        D_out_target1 = model_D.module[0](feat_u.detach())
                        loss_D_target1 = bce_loss1(D_out_target1, torch.FloatTensor(D_out_target1.data.size()).fill_(target_label).cuda())
                        D_out_target2 = model_D.module[1](F.softmax(pred_u.detach(),dim=1))#softmax
                        loss_D_target2 = bce_loss1(D_out_target2, torch.FloatTensor(D_out_target2.data.size()).fill_(target_label).cuda())
                        loss_D_target = 0.2524*(loss_D_target1 + loss_D_target2)
                        loss_D_target.backward()

                        optimizer_D.step()

                        # D_out1 = model_D(pred_u.detach())
                        # loss_adv1 = 0.01*bce_loss1(D_out1,torch.FloatTensor(D_out1.data.size()).fill_(source_label).cuda())
                        # loss_adv1.backward()
                        #
                        # optimzer.step()
                        #
                        # D_out_source = model_D(pred.detach())
                        # loss_D_source = 0.5*bce_loss1(D_out_source, torch.FloatTensor(D_out_source.data.size()).fill_(source_label).cuda())
                        # loss_D_source.backward()
                        #
                        # # train with target
                        # D_out_target = model_D(pred_u.detach())
                        # loss_D_target = 0.5*bce_loss1(D_out_target, torch.FloatTensor(D_out_target1.data.size()).fill_(target_label).cuda())
                        # loss_D_target.backward()
                        #
                        # optimizer_D.step()
                        dcl_loss_value1 = loss_adv1
                        d_source_value1 = loss_D_source1
                        d_target_value1 = loss_D_target1

                        dcl_loss_value2 = loss_adv2
                        d_source_value2 = loss_D_source2
                        d_target_value2 = loss_D_target2


                else:
                    dcl_loss_value = torch.tensor(0.0).cuda()


            else:

                #ADVERSARIAL
                if cfg["adversarial"].get("type"):

                    optimizer.zero_grad()
                    loss = sup_loss
                    optimizer_D.zero_grad()

                    ####

                    pred_u_weak = F.softmax(pred_u_weak, dim=1)

                    # logits_u, label_u = torch.max(pred_u_weak, dim=1)

                    unsup_loss = compute_unsupervised_loss_by_flexible(
                            pred_u_weak, label_unsup,
                            logits_unsup, thresh=p_threshold, hardness_tensor=input_hardness)

                    source_label = 0
                    target_label = 1
                    D_out1 = model_D.module[0](feat_all[2][num_labeled:2*num_labeled,:,:,:].detach())
                    loss_adv1 = bce_loss1(D_out1,torch.FloatTensor(D_out1.data.size()).fill_(source_label).cuda())
                    D_out2 = model_D.module[1](F.softmax(pred_u_weak.detach(),dim=1))
                    loss_adv2 = bce_loss2(D_out2,torch.FloatTensor(D_out2.data.size()).fill_(source_label).cuda())
                    loss_adv = loss_adv1*0.01 + loss_adv2.mean()*0.01 + unsup_loss*cfg["trainer"]["unsupervised"].get("loss_weight", 1.0)
                    loss_all = loss + loss_adv
                    loss_all.backward()

                    optimizer.step()

                    for param in model_D.parameters():
                        param.requires_grad=True

                    D_out_source1 = model_D.module[0]((feat_all[2][0:num_labeled,:,:,:]).detach())
                    loss_D_source1 = bce_loss1(D_out_source1, torch.FloatTensor(D_out_source1.data.size()).fill_(source_label).cuda())
                    D_out_source2 = model_D.module[1](F.softmax(pred_l.detach(),dim=1))
                    loss_D_source2 = bce_loss1(D_out_source2, torch.FloatTensor(D_out_source2.data.size()).fill_(source_label).cuda())
                    loss_D_source = loss_D_source1 + loss_D_source2
                    loss_D_source.backward()

                    # train with target
                    D_out_target1 = model_D.module[0]((feat_all[2][num_labeled:2*num_labeled,:,:,:]).detach())
                    loss_D_target1 = bce_loss1(D_out_target1, torch.FloatTensor(D_out_target1.data.size()).fill_(target_label).cuda())
                    D_out_target2 = model_D.module[1](F.softmax(pred_u_weak.detach(),dim=1))
                    weight_target = bce_loss2(D_out_target2, torch.FloatTensor(D_out_target2.data.size()).fill_(target_label).cuda())
                    loss_D_target2 = weight_target.mean()
                    loss_D_target = loss_D_target1 + loss_D_target2
                    loss_D_target.backward()

                    optimizer_D.step()

                    # print(step)
                    # if step > 10:
                    #     exit()

                    dcl_loss_value = loss_adv
                    d_source_value = loss_d_source
                    d_target_value = loss_d_target
                else:
                    dcl_loss_value = torch.tensor(0.0).cuda()


            loss = sup_loss + dcl_loss_value1 + unsup_loss
            #
            # # 8. update student model
            if not cfg["adversarial"].get("type"):

                optimizer.zero_grad()
                loss.backward()
                #
                # for name, param in model_G.named_parameters():
                #     if param.grad is None:
                #         print(f"Parameter {name} has no gradient.")
                #     else:
                #         print(f"Gradient of {name}: {param.grad.abs().mean()}")
                #
                #     print(param.data)

                #
                # for name, param in model.named_parameters():
                #     if param.grad is None:
                #         print(f"Parameter {name} has no gradient.")
                #     else:
                #         print(f"Gradient of {name}: {param.grad.abs().mean()}")
                #     print(param.data)



                optimizer.step()




                # loss.backward()
            ####

            # 9. update teacher model with EMA
            with torch.no_grad():
                if epoch > cfg["trainer"].get("sup_only_epoch", 0):
                    ema_decay = min(
                        1
                        - 1
                        / (
                            i_iter
                            - len(loader_l) * cfg["trainer"].get("sup_only_epoch", 0)
                            + 1
                        ),
                        ema_decay_origin,
                    )
                else:
                    ema_decay = 0.0
                # print("="*20, i_iter, ema_decay)
                # update bn of teachers
                for param_train, param_eval in zip(model.parameters(), model_teacher.parameters()):
                    # param_eval.copy_(param_eval * ema_decay + param_train.detach() * (1 - ema_decay))
                    param_eval.data = param_eval.data * ema_decay + param_train.data * (1 - ema_decay)

                for buffer_train, buffer_eval in zip(model.buffers(), model_teacher.buffers()):
                    # buffer_eval.copy_(buffer_train)
                    buffer_eval.data = buffer_eval.data * ema_decay + buffer_train.data * (1 - ema_decay)
                    # buffer_eval.data = buffer_train.data

            # 10. gather all loss from different gpus
            reduced_sup_loss = sup_loss.clone().detach()
            dist.all_reduce(reduced_sup_loss)
            sup_losses.update(reduced_sup_loss.item() / world_size)

            reduced_sup_loss_2 = loss2.clone().detach()
            dist.all_reduce(reduced_sup_loss_2)
            sup_losses_2.update(reduced_sup_loss_2.item() / world_size)

            reduced_uns_loss = unsup_loss.clone().detach()
            dist.all_reduce(reduced_uns_loss)
            uns_losses.update(reduced_uns_loss.item() / world_size)

            reduced_dcs_loss1 = dcl_loss_value1.clone().detach()
            dist.all_reduce(reduced_dcs_loss1)
            dcs_losses1.update(reduced_dcs_loss1.item() / world_size)

            reduced_source_loss1 = d_source_value1.clone().detach()
            dist.all_reduce(reduced_source_loss1)
            d_source_losses1.update(reduced_source_loss1.item() / world_size)

            reduced_target_loss1 = d_target_value1.clone().detach()
            dist.all_reduce(reduced_target_loss1)
            d_target_losses1.update(reduced_target_loss1.item() / world_size)

            reduced_dcs_loss2 = dcl_loss_value2.clone().detach()
            dist.all_reduce(reduced_dcs_loss2)
            dcs_losses2.update(reduced_dcs_loss2.item() / world_size)

            reduced_source_loss2 = d_source_value2.clone().detach()
            dist.all_reduce(reduced_source_loss2)
            d_source_losses2.update(reduced_source_loss2.item() / world_size)

            reduced_target_loss2 = d_target_value2.clone().detach()
            dist.all_reduce(reduced_target_loss2)
            d_target_losses2.update(reduced_target_loss2.item() / world_size)


            reduced_pseudo_high_ratio = pseduo_high_ratio.clone().detach()
            dist.all_reduce(reduced_pseudo_high_ratio)
            meter_high_pseudo_ratio.update(reduced_pseudo_high_ratio.item() / world_size)

            # 11. gather all hardness from different gpus
            log_hardness_avg = 0.0
            if tensor_hardness is not None:
                index_u_all = [torch.zeros_like(index_u) for _ in range(world_size)]
                dist.all_gather(index_u_all, index_u)
                hardness_all = [torch.zeros_like(tensor_hardness) for _ in range(world_size)]
                dist.all_gather(hardness_all, tensor_hardness)
                if rank == 0:
                    # print("="*50)
                    # print(len(index_u_all), index_u_all[0].shape)
                    # print(index_u_all)
                    index_u_all = torch.cat(index_u_all)
                    hardness_all = torch.cat(hardness_all)
                    log_hardness_avg = hardness_all.mean().item()
                    # print(index_u_all.shape, hardness_all.shape)
                    # print(index_u_all)
                    # print(hardness_all)
                    # print("="*50)
                    index_u_all = index_u_all.cpu().numpy().tolist()
                    hardness_all = hardness_all.cpu().numpy().tolist()
                    tmp_dict = {x:y for x,y in zip(index_u_all, hardness_all)}
                    dict_hardness.update(tmp_dict)

            # 12. print log information
            batch_end = time.time()
            batch_times.update(batch_end - batch_start)
            # if i_iter % 10 == 0 and rank == 0:
            if step in print_freq_lst and rank == 0:
                logger.info(
                    "Epoch/Iter [{}:{:3}/{:3}].  "
                    "AvgHard:{:.3}.  "
                    "Sup:{sup_loss.val:.3f}({sup_loss.avg:.3f})  "
                    "Sup2:{sup_loss_2.val:.3f}({sup_loss_2.avg:.3f})  "
                    "Uns:{uns_loss.val:.3f}({uns_loss.avg:.3f})  "
                    "DCS1:{dcs_loss1.val:.3f}({dcs_loss1.avg:.3f})  "
                    "DCS2:{dcs_loss2.val:.3f}({dcs_loss2.avg:.3f})  "
                    "DSo1:{d_so_1.val:.3f}({d_so_1.avg:.3f})  "
                    "DSo2:{d_so_2.val:.3f}({d_so_2.avg:.3f})  "
                    "DTa1:{d_ta_1.val:.3f}({d_ta_1.avg:.3f})  "
                    "DTa2:{d_ta_2.val:.3f}({d_ta_2.avg:.3f})  "
                    "Pseudo:{high_ratio.val:.3f}({high_ratio.avg:.3f})  "
                    "Time:{batch_time.avg:.2f}  "
                    "LR:{lr.val:.5f}".format(
                        cfg["trainer"]["epochs"], epoch, step,
                        log_hardness_avg,
                        # i_iter, cfg["trainer"]["epochs"] * len(loader_l),
                        sup_loss=sup_losses,
                        sup_loss_2=sup_losses_2,
                        uns_loss=uns_losses,
                        dcs_loss1=dcs_losses1,
                        dcs_loss2=dcs_losses2,
                        d_so_1=d_source_losses1,
                        d_so_2=d_source_losses2,
                        d_ta_1=d_target_losses1,
                        d_ta_2=d_target_losses2,
                        high_ratio=meter_high_pseudo_ratio,
                        batch_time=batch_times,
                        lr=learning_rates,
                    )
                )
                if tb_logger is not None:
                    tb_logger.add_scalar("lr", learning_rates.avg, i_iter)
                    tb_logger.add_scalar("Sup Loss", sup_losses.avg, i_iter)
                    tb_logger.add_scalar("Sup Loss2",sup_losses_2.avg, i_iter)
                    tb_logger.add_scalar("Uns Loss", uns_losses.avg, i_iter)
                    tb_logger.add_scalar("DCS Loss1", dcs_losses1.avg, i_iter)
                    tb_logger.add_scalar("DCS Loss2", dcs_losses2.avg, i_iter)
                    tb_logger.add_scalar("Source Loss1", source_losses1.avg, i_iter)
                    tb_logger.add_scalar("Source Loss2", source_losses2.avg, i_iter)
                    tb_logger.add_scalar("Target Loss1", target_losses1.avg, i_iter)
                    tb_logger.add_scalar("Target Loss2", target_losses2.avg, i_iter)
                    tb_logger.add_scalar("Pseudo ratio", meter_high_pseudo_ratio.avg, i_iter)
#indent here
        # print(prof.key_averages().table(sort_by="cpu_time_total"))
        # exit()

    return sup_losses.avg, uns_losses.avg, dict_hardness


def validate(
    model,
    data_loader,
    epoch,
    logger,
    cfg
):
    model.eval()
    data_loader.sampler.set_epoch(epoch)

    num_classes, ignore_label = (
        cfg["net"]["num_classes"],
        cfg["dataset"]["ignore_label"],
    )
    rank, world_size = dist.get_rank(), dist.get_world_size()

    intersection_meter = AverageMeter()
    union_meter = AverageMeter()

    for step, batch in enumerate(data_loader):
        _, images, labels = batch
        images = images.cuda()
        labels = labels.long().cuda()

        with torch.no_grad():
            output, _,_ = model(images,model_D,'target')

        # get the output produced by model_teacher
        output = output.data.max(1)[1].cpu().numpy()
        target_origin = labels.cpu().numpy()

        # start to calculate miou
        # intersection, union, target = intersectionAndUnion(
        #     output, target_origin, num_classes, ignore_label
        # )

        tps,fns = sensitivities(
            output,target_origin,num_classes,ignore_label
        )
        reduced_intersection = torch.from_numpy(tps).cuda()
        reduced_union = torch.from_numpy(fns).cuda()

        # gather all validation information
        # reduced_intersection = torch.from_numpy(intersection).cuda()
        # reduced_union = torch.from_numpy(union).cuda()
        # reduced_target = torch.from_numpy(target).cuda()

        dist.all_reduce(reduced_intersection)
        dist.all_reduce(reduced_union)
        # dist.all_reduce(reduced_target)

        intersection_meter.update(reduced_intersection.cpu().numpy())
        union_meter.update(reduced_union.cpu().numpy())



    iou_class = intersection_meter.sum / (intersection_meter.sum + union_meter.sum + 1e-10)
    mIoU = np.mean(iou_class[1:])

    if rank == 0:
        for i, iou in enumerate(iou_class):
            logger.info(" [Test] -  class [{}] Sensitivity {:.2f}".format(i, iou * 100))

    return mIoU


def validate_citys(
    model,
    model_D,
    data_loader,
    epoch,
    logger,
    cfg
):
    model.eval()
    data_loader.sampler.set_epoch(epoch)

    num_classes = cfg["net"]["num_classes"]
    ignore_label = cfg["dataset"]["ignore_label"]
    if cfg["dataset"]["val"].get("crop", False):
        crop_size,_ = cfg["dataset"]["val"]["crop"].get("size", [769, 769])
    else:
        crop_size = 769


    rank, world_size = dist.get_rank(), dist.get_world_size()

    intersection_meter = AverageMeter()
    union_meter = AverageMeter()

    for step, batch in enumerate(data_loader):
        _, images, labels = batch
        images = images.cuda()
        labels = labels.long()
        batch_size, h, w = labels.shape
        # save_img(images,'/blue/pinaki.sarder/nlucarelli/im_'+str(step)+'.png')

        with torch.no_grad():
            final = torch.zeros(batch_size, num_classes, h, w).cuda()
            # row = 0
            # while row < h:
            #     col = 0
            #     while col < w:
            #         try:
            #             pred, _, _ = model(images[:, :, row: min(h, row + crop_size), col: min(w, col + crop_size)],model_D,'source')
            #             final[:, :, row: min(h, row + crop_size), col: min(w, col + crop_size)] += pred.softmax(dim=1)
            #         except:
            #             pass
            #         col += int(crop_size * 2 / 3)
            #     row += int(crop_size * 2 / 3)
            # get the output
            pred,_,_ = model(images,model_D,'target')
            final += pred.softmax(dim=1)
            output = final.argmax(dim=1).cpu().numpy()
            target_origin = labels.numpy()
            # print("="*50, output.shape, output.dtype, target_origin.shape, target_origin.dtype)

        # start to calculate miou
        # intersection, union, target = intersectionAndUnion(
        #     output, target_origin, num_classes, ignore_label
        # )
        tps,fns = sensitivities(
            output,target_origin,num_classes,ignore_label
        )
        reduced_intersection = torch.from_numpy(tps).cuda()
        reduced_union = torch.from_numpy(fns).cuda()

        # # return ndarray, b*clas
        # print("="*20, type(intersection), type(union), type(target), intersection, union, target)

        # gather all validation information
        # reduced_intersection = torch.from_numpy(intersection).cuda()
        # reduced_union = torch.from_numpy(union).cuda()
        # reduced_target = torch.from_numpy(target).cuda()

        dist.all_reduce(reduced_intersection)
        dist.all_reduce(reduced_union)
        # dist.all_reduce(reduced_target)

        intersection_meter.update(reduced_intersection.cpu().numpy())
        union_meter.update(reduced_union.cpu().numpy())

    iou_class = intersection_meter.sum / (intersection_meter.sum + union_meter.sum + 1e-10)
    mIoU = np.mean(iou_class[1:])

    if rank == 0:
        for i, iou in enumerate(iou_class):
            logger.info(" [Test] -  class [{}] Sensitivity {:.2f}".format(i, iou * 100))
        # logger.info(" - <<Test>> - epoch {} mIoU {:.2f}".format(epoch, mIoU * 100))

    return mIoU



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semi-Supervised Semantic Segmentation")
    parser.add_argument("--config", type=str, default="./exps/citys_semi372/config_semi_wsi.yaml")
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", default=None, type=int)
    args = parser.parse_args()
    main(args)
