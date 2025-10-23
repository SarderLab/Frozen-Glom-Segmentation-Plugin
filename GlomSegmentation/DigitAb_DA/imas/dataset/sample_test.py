#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#x_range: 0 28595
#y_range: 0 58326

from tqdm import tqdm
from image_utils import get_wsi_patch
import matplotlib.pyplot as plt
import numpy as np
import random

file_paths = [
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V19S25-019_XY03_M61.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S21-388_XY02_20-0071.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S21-388_XY03_20-0072.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-086_XY01_21-0055.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S21-388_XY04_20-0073.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-086_XY03_21-0063.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-087_XY03_21-0064.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-085_XY03_21-0056.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-085_XY01_20-0038.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-087_XY01_21-0061.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S15-102_XY03_IU-21-015-2.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-086_XY02_20-0039.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-087_XY02_21-0063.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S14-086_XY04_21-0066.svs',
    '/blue/sarder-hubmap/nlucarelli/Glom_Seg/V10S15-102_XY02_IU-21-019-5.svs',
    ]

downsample = [0.5,1,1.5]

xs = []
ys = []

for i in tqdm(range(1)):
    file_path = random.choice(file_paths)
    region,x_start,y_start,patch_width,patch_size = get_wsi_patch(file_path,downsample,flag_semi=False,split ="val",patch_size=769)
    xs.append(x_start)
    ys.append(y_start)

# xs = [28595 - x for x in xs]
# plt.scatter(ys,xs)
# plt.xlim(0, 58325)  # Set the X-axis limits from 0 to 6
# plt.ylim(0, 28595)
# plt.show()
plt.imshow(np.array(region))

#MMD Loss Saver
# feature_batch = feat_all[0].shape[0]
# domain_labels = torch.cat((torch.ones(num_labeled),torch.zeros(feature_batch-num_labeled)))
#
# sup_feat_1 = (feat_all[0][0:num_labeled,:,:,:]).view(num_labeled,256,-1)
# sup_feat_2 = (feat_all[1][0:num_labeled,:,:,:]).view(num_labeled,512,-1)
# sup_feat_3 = (feat_all[2][0:num_labeled,:,:,:]).view(num_labeled,1024,-1)
# sup_feat_4 = (feat_all[3][0:num_labeled,:,:,:]).view(num_labeled,2048,-1)
# unsup_feat_1 = (feat_all[0][num_labeled:2*num_labeled,:,:,:]).view(num_labeled,256,-1)
# unsup_feat_2 = (feat_all[1][num_labeled:2*num_labeled,:,:,:]).view(num_labeled,512,-1)
# unsup_feat_3 = (feat_all[2][num_labeled:2*num_labeled,:,:,:]).view(num_labeled,1024,-1)
# unsup_feat_4 = (feat_all[3][num_labeled:2*num_labeled,:,:,:]).view(num_labeled,2048,-1)
#
# sup_feat_1 = torch.mean(sup_feat_1,-1)
# sup_feat_2 = torch.mean(sup_feat_2,-1)
# sup_feat_3 = torch.mean(sup_feat_3,-1)
# sup_feat_4 = torch.mean(sup_feat_4,-1)
# unsup_feat_1 = torch.mean(unsup_feat_1,-1)
# unsup_feat_2 = torch.mean(unsup_feat_2,-1)
# unsup_feat_3 = torch.mean(unsup_feat_3,-1)
# unsup_feat_4 = torch.mean(unsup_feat_4,-1)
#
# dcl_lambda = torch.tensor(10.0).cuda()
# dcl_loss = MaximumMeanDiscrepancyLoss()
#
# dcl_loss_value1 = dcl_lambda*dcl_loss(sup_feat_1,unsup_feat_1)
# dcl_loss_value2 = dcl_lambda*dcl_loss(sup_feat_2,unsup_feat_2)
# dcl_loss_value3 = dcl_lambda*dcl_loss(sup_feat_3,unsup_feat_3)
# dcl_loss_value4 = dcl_lambda*dcl_loss(sup_feat_4,unsup_feat_4)
# dcl_loss_value = dcl_loss_value4#dcl_loss_value1+dcl_loss_value2+dcl_loss_value3+dcl_loss_value4
