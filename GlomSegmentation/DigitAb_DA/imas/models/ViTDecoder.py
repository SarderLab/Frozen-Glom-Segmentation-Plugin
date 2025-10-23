import copy
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SegmentationDecoder(nn.Module):
    def __init__(self, embed_dim=2048, num_classes=11,in_planes=1024,sync_bn=False):
        super(SegmentationDecoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def forward(self, x):
        return self.decoder(x)



class ViTDecoding(nn.Module):
    def __init__(self,embed_dim = 2048,num_classes=11,in_planes=1024,sync_bn=False):
        super(ViTDecoding,self).__init__()

        # self.decoder = nn.Conv2d(3,num_classes,kernel_size=1)

    def _get_logits(self,outputs):

        masks_queries_logits = outputs.masks_queries_logits# Shape: [8,100,256,256]
        class_queries_logits = outputs.class_queries_logits

        class_probs = nn.functional.softmax(class_queries_logits, dim=-1)  # Shape: [8, 100, 11]

        # Step 2: Reshape class probabilities for broadcasting
        class_probs = class_probs.unsqueeze(3).unsqueeze(4)  # Shape: [8, 100, 11, 1, 1]

        # Step 3: Multiply class probabilities with mask queries logits
        combined_logits = class_probs * masks_queries_logits.unsqueeze(2)  # Shape: [8, 100, 11, 256, 256]

        # Step 4: Sum across the query dimension
        semantic_logits = combined_logits.sum(dim=1)

        return semantic_logits

    def forward(self,x):
        return self._get_logits(x)
#
