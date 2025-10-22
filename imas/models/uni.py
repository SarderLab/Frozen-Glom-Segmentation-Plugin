import timm
import torch
import torch.nn as nn
import os
from torchvision import transforms
from huggingface_hub import login, hf_hub_download
from PIL import Image
import numpy as np
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor, AutoImageProcessor
from .vit_adapter_module import ViTAdapter

def vit_adapter(pretrained=False,pretrain_model_url=None, **kwargs):

    model = ViTAdapterNet()

    return model


class AdapterLayer(nn.Module):
    def __init__(self,hidden_dim,adapter_dim):
        super(AdapterLayer, self).__init__()
        self.adapter = nn.Sequential(
            nn.Linear(hidden_dim,adapter_dim),
            nn.ReLU(),
            nn.Linear(adapter_dim,hidden_dim)

        )

    def forward(self, x):
        return x + self.adapter(x)


class ViT_Features(nn.Module):
    def __init__(self, out_channels_list = [192, 384, 768, 1536], num_features=4, model_name='vit_base_patch16_224', pretrained=True):
        super(ViT_Features, self).__init__()
        login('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')
        local_dir = "/blue/pinaki.sarder/nlucarelli/iMAS/models/"

        timm_kwargs = {
            'model_name': 'vit_giant_patch14_224',
            'img_size': 224,
            'patch_size': 14,
            'depth': 24,
            'num_heads': 24,
            'init_values': 1e-5,
            'embed_dim': 1536,
            'mlp_ratio': 2.66667*2,
            'num_classes': 0,
            'no_embed_class': True,
            'mlp_layer': timm.layers.SwiGLUPacked,
            'act_layer': torch.nn.SiLU,
            'reg_tokens': 8,
            'dynamic_img_size': True
        }


        # hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
        # self.vit = timm.create_model(
        #     "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
        # )
        hf_hub_download("MahmoodLab/UNI2-h", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
        self.vit = timm.create_model(
            pretrained=False, **timm_kwargs
        )

        missing_keys, unexpected_keys = self.vit.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=False)

    def forward(self,x):
        x = self.vit(x)

        return x

class ViT_Backbone(nn.Module):
    def __init__(self, out_channels_list = [192, 384, 768, 1536], num_features=4, model_name='vit_base_patch16_224', pretrained=True):
        super(ViT_Backbone, self).__init__()
        # login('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')
        # local_dir = "/blue/pinaki.sarder/nlucarelli/iMAS/models/"
        # hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
        # self.vit = timm.create_model(
        #     "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True, features_only=True
        # )
        #
        # missing_keys, unexpected_keys = self.vit.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=False)




        login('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')
        local_dir = "/blue/pinaki.sarder/nlucarelli/iMAS/models/"

        timm_kwargs = {
            'model_name': 'vit_giant_patch14_224',
            'img_size': 224,
            'patch_size': 14,
            'depth': 24,
            'num_heads': 24,
            'init_values': 1e-5,
            'embed_dim': 1536,
            'mlp_ratio': 2.66667*2,
            'num_classes': 0,
            'no_embed_class': True,
            'mlp_layer': timm.layers.SwiGLUPacked,
            'act_layer': torch.nn.SiLU,
            'reg_tokens': 8,
            'dynamic_img_size': True,
            # 'features_only': True,
        }


        # hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
        # self.vit = timm.create_model(
        #     "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
        # )
        hf_hub_download("MahmoodLab/UNI2-h", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
        self.vit = timm.create_model(
            pretrained=False, **timm_kwargs
        )

        missing_keys, unexpected_keys = self.vit.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=False)

        feature_info = self.vit.feature_info.get_dicts()

        self.adapter_all = ViTAdapter()


        self.num_features = num_features

        self.adapter1 = nn.Sequential(
                nn.Conv2d(1024,192,kernel_size=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=4),
                nn.Conv2d(192,192,kernel_size=1),
                nn.ReLU()
                )
        self.adapter2 = nn.Sequential(
                nn.Conv2d(1024,384,kernel_size=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.Conv2d(384,384,kernel_size=1),
                nn.ReLU()
                )
        self.adapter3 = nn.Sequential(
                nn.Conv2d(1024,768,kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(768,768,kernel_size=1),
                nn.ReLU()
                )
        self.adapter4 = nn.Sequential(
                nn.Conv2d(1024,1536,kernel_size=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=0.5),
                nn.Conv2d(1536,1536,kernel_size=1),
                nn.ReLU()
                )

        self.processor = Mask2FormerImageProcessor(
        reduce_labels=False,
        do_resize=False,
        ignore_index=255,
        do_rescale=False,
        do_normalize=False,
        size={"height":224,"width":224},
        num_labels=10,
        )


    def forward(self,x):
        # x = self._unprocess_image(x)

        x = self.vit(x)

        print(x[0].shape)

        x = self.adapter_all(x)

        print(len(x))
        print(x[0].shape)
        exit()
        # B,N = x.shape
        x1 = x[0]
        x2 = x[1]
        x3 = x[2]

        x4 = self.adapter4(x3)
        x3 = self.adapter3(x3)
        x2 = self.adapter2(x2)
        x1 = self.adapter1(x1)
        #
        # # x = x.unsqueeze(1)
        # # x = x.expand(-1, 100, -1)
        # # x = x.permute(1,0,2)
        #
        # #
        multi_scale_features = []
        # #
        # for adapter in self.adapters:
        #     multi_scale_features.append(adapter(x))
        # upsample1 = nn.Upsample(scale_factor=6)
        # upsample2 = nn.Upsample(scale_factor=5)
        # upsample3 = nn.Upsample(scale_factor=4)
        # upsample4 = nn.Upsample(scale_factor=3)
        # x1 = upsample1(x1.view(B, 192, 1, 1))
        # x2 = upsample2(x2.view(B, 384, 1, 1))
        # x3 = upsample3(x3.view(B, 768, 1, 1))
        # x4 = upsample4(x4.view(B, 1536, 1, 1))
        #
        multi_scale_features = [x1,x2,x3,x4]

        return type('FeatureMaps', (), {'feature_maps': multi_scale_features})()

    def get_outplanes(self):
        return 1024



class ViTAdapterNet(nn.Module):
    def __init__(self, out_channels_list = [ 192, 384, 768, 1536], num_features=4, num_classes=11, model_name='vit_base_patch16_224', pretrained=True):
        super(ViTAdapterNet, self).__init__()
        self.vit = self.load_model()
        # self.processor = AutoImageProcessor(num_labels=11).from_pretrained("facebook/mask2former-swin-large-ade-semantic")
        self.processor = Mask2FormerImageProcessor(
        reduce_labels=True,
        do_resize=True,
        ignore_index=255,
        size={"height":224,"width":224},
        num_labels=11,
        )

        # self.decoder = nn.Sequential(
        #     nn.Conv2d(256, 64, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     # nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        #     nn.Conv2d(64, num_classes, kernel_size=1)
        # )


    def forward(self,x):

        x = self.vit(x)

        # x = self._get_logits(x)

        # x = self.decoder(x)
        # print(x.shape)
        # exit()

        return x

    def _get_logits(self,outputs):

        masks_queries_logits = outputs.masks_queries_logits
        class_queries_logits = outputs.class_queries_logits

        class_probs = nn.functional.softmax(class_queries_logits, dim=-1)  # Shape: [8, 100, 151]

        # Step 2: Reshape class probabilities for broadcasting
        class_probs = class_probs.unsqueeze(3).unsqueeze(4)  # Shape: [8, 100, 151, 1, 1]

        # Step 3: Multiply class probabilities with mask queries logits
        combined_logits = class_probs * masks_queries_logits.unsqueeze(2)  # Shape: [8, 100, 151, 128, 128]

        # Step 4: Sum across the query dimension
        semantic_logits = combined_logits.sum(dim=1)

        return semantic_logits


    def load_model(self,num_classes=10):
        # image_processor = Mask2FormerImageProcessor(
        # reduce_labels=True,
        # do_resize=True,
        # ignore_index=255,
        # size={"height":224,"width":224}
        # )
        model_config = Mask2FormerConfig().from_pretrained("facebook/mask2former-swin-large-ade-semantic")

        model_config.num_labels = num_classes
        model_config.id2label = {"Class 0": 0,
            "Class 1": 1,
            "Class 2": 2,
            "Class 3": 3,
            "Class 4": 4,
            "Class 5": 5,
            "Class 6": 6,
            "Class 7": 7,
            "Class 8": 8,
            "Class 9": 9}#,
            # "Class 10":10}

        model_config.label2id = {0: "Class 0",
            1: "Class 1",
            2: "Class 2",
            3: "Class 3",
            4: "Class 4",
            5: "Class 5",
            6: "Class 6",
            7: "Class 7",
            8: "Class 8",
            9: "Class 9"}#,
            #10: "Class 10"}


        login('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')

        model = Mask2FormerForUniversalSegmentation(model_config)

        model.apply(self._weights_init)

        # for layer in model.children():
        #    if hasattr(layer, 'reset_parameters'):
        #        layer.reset_parameters()

        model.model.pixel_level_module.encoder = ViT_Backbone()

        total_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"total trainable parameters: {total_parameters:,}")

        return model


    def get_outplanes(self):
        return 1024

    def _weights_init(self,m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)



#












#
