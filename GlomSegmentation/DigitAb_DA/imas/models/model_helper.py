import importlib

import torch
import torch.nn as nn
from torch.nn import functional as F

from .decoder import Aux_Module


class ModelBuilder(nn.Module):
    def __init__(self, net_cfg):
        super(ModelBuilder, self).__init__()
        self._sync_bn = net_cfg["sync_bn"]
        self._num_classes = net_cfg["num_classes"]

        self.encoder = self._build_encoder(net_cfg["encoder"])
        self.decoder = self._build_decoder(net_cfg["decoder"])

        # self.GCN = self._build_GCN(net_cfg["GCN"])
        self.GRL = self._build_GRL(lambda_=net_cfg["lambda"])

        self._use_auxloss = True if net_cfg.get("aux_loss", False) else False
        self.fpn = True if net_cfg["encoder"]["kwargs"].get("fpn", False) else False
        if self._use_auxloss:
            cfg_aux = net_cfg["aux_loss"]
            self.loss_weight = cfg_aux["loss_weight"]
            self.auxor = Aux_Module(
                cfg_aux["aux_plane"], self._num_classes, self._sync_bn
            )

    def _build_encoder(self, enc_cfg):
        enc_cfg["kwargs"].update({"sync_bn": self._sync_bn})
        pretrained_model_url = enc_cfg["pretrain"] if "pretrain" in enc_cfg else None
        if pretrained_model_url is None:
            enc_cfg["kwargs"]["pretrained"] = False
        encoder = self._build_module(enc_cfg["type"], enc_cfg["kwargs"], pretrain_model_url=pretrained_model_url)
        return encoder

    def _build_decoder(self, dec_cfg):
        dec_cfg["kwargs"].update(
            {
                "in_planes": self.encoder.get_outplanes(),
                "sync_bn": self._sync_bn,
                "num_classes": self._num_classes,
            }
        )
        decoder = self._build_module(dec_cfg["type"], dec_cfg["kwargs"])
        return decoder

    def _build_GCN(self,kwargs):
        module = importlib.import_module('imas.models.GCN')
        cls = getattr(module, 'SimpleGCN')
        return cls(**kwargs)

    def _build_GRL(self,lambda_):
        module = importlib.import_module('imas.models.gradientReversal')
        cls = getattr(module,'GradientReversalLayer')
        return cls(lambda_)

    def _build_module(self, mtype, kwargs, pretrain_model_url=None):
        module_name, class_name = mtype.rsplit(".", 1)
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        if pretrain_model_url is None:
            return cls(**kwargs)
        else:
            return cls(pretrain_model_url=pretrain_model_url, **kwargs)

    def _discriminate(self, x4, D):
        # Support both plain ModuleList and DDP-wrapped discriminators
        disc = getattr(D, "module", D)
        a4 = disc[0](x4)
        tanh = nn.Tanh()
        a4 = tanh(a4)
        a4 = torch.abs(a4)
        a4_big = a4.expand(x4.size())
        x4_a4 = a4_big * x4 + x4

        return x4_a4

    def forward(self, x, D, domain, num_images = 8):
        h, w = x.shape[-2:]
        if self._use_auxloss:
            if self.fpn:
                # feat1 used as dsn loss as default, f1 is layer2's output as default
                f1, f2, feat1, feat2 = self.encoder(x, D, domain, num_images)

                # if domain == 'target':
                #     x3_a3 = self._discriminate(feat1,D)
                # if domain == 'source':
                #     x3_a3 = feat1
                # if domain == 'combined':
                #     feat_s = feat1[:num_images,:,:,:]
                #     feat_u = feat1[num_images:,:,:,:]
                #     feat_a3_u = self._discriminate(feat_u,D)
                #     x3_a3 = torch.cat((feat_s,feat_a3_u),axis=0)

                # outs,emb = self.decoder([f1, f2, feat1, feat2])
                feat12 = self.GRL(feat1)
                outs = self.decoder([f1, f2, feat1, feat2])

            else:
                feat1, feat2 = self.encoder(x)
                outs = self.decoder(feat2)
            pred_aux = self.auxor(feat1)

            # upsampling
            outs = F.interpolate(outs, (h, w), mode="bilinear", align_corners=True)
            pred_aux = F.interpolate(pred_aux, (h, w), mode="bilinear", align_corners=True)

            # outs.update({"aux": pred_aux})
            return outs, pred_aux,[f1,f2,feat12,feat2]
        else:
            feat = self.encoder(x,D,domain,num_images)
            if self.fpn:
                [f1,f2,feat1,feat2] = feat
                outs = self.decoder(feat)
                outs = F.interpolate(outs, (h, w), mode="bilinear", align_corners=True)

                return outs, None,[f1,f2,feat1,feat2]

            else:
                outs = self.decoder(feat)
                # outs = F.interpolate(outs, (h, w), mode="bilinear", align_corners=True)

                return outs, None, feat
