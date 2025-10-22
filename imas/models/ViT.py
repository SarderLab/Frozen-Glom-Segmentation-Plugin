from detectron2.modeling.meta_arch import build_model
from detectron2.config import get_cfg
import timm
import torch
import torch.nn as nn
import os
from torchvision import transforms
from huggingface_hub import login, hf_hub_download
from PIL import Image
import numpy as np
from torchvision.models.segmentation.deeplabv3 import DeepLabHead
from detectron2 import model_zoo

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

login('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')

local_dir = "/blue/pinaki.sarder/nlucarelli/iMAS/models/"
hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
model = timm.create_model(
    "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
)
model.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=True)
model = model.cuda()

model.eval()
transform = transforms.Compose(
    [
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)

class ViT_Backbone(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224', pretrained=True):
        super(ViT_Backbone, self).__init__()
        self.vit = timm.create_model(
            "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True, global_pool='map'
        )
        self.vit.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=True)
        self.adapter = nn.Conv2d(1,256,kernel_size=1)

    def forward(self,x):
        B,C,H,W = x.shape
        x = self.vit(x)
        print(x.shape)
        exit()
        x = x.reshape(B,1,32,32)
        x = self.adapter(x)

        return x

def setup_mask2former_config():
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("maskformer2_R50_bs16_50ep.yaml"))
    cfg.MODEL.DEVICE = "cuda"
    return cfg




class DLV3_ViT(nn.Module):
    def __init__(self, num_classes, model_name='fun', pretrained=True):
        super(DLV3_ViT, self).__init__()
        self.backbone = ViT_Backbone()
        # self.decoder = self._build_decoder(num_classes)
        self.decoder = DeepLabHead(256, num_classes)

    def _build_decoder(self, num_classes):
        cfg = setup_mask2former_config()
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = num_classes
        model = build_model(cfg)
        return model

    def forward(self,x):
        x = self.backbone(x)
        x = self.decoder(x)
        return x


model_full = DLV3_ViT(num_classes=8)
model_full = model_full.cuda()
model_full.eval()

im = Image.open('/home/nlucarelli/iMAS/imas/models/crop.png')
im = transform(im).unsqueeze(dim=0)
im = im.cuda()

emb = model_full(im)

print(emb.shape)
