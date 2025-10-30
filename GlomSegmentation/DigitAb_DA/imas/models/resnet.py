import torch
import torch.nn as nn

from .base import get_syncbn

import os, sys

__all__ = [
    "ResNet",
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnet152",
    "inpainting_resnet50",
]

model_urls = {
    "resnet18": "/path/to/resnet18.pth",
    "resnet34": "/path/to/resnet34.pth",
    "resnet50": "/path/to/resnet50.pth",
    "resnet101": "/path/to/resnet101.pth",
    "resnet152": "/path/to/resnet152.pth",
}


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


#ATTENTION BLOCKS

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // 16, 1, bias=False),
                               nn.ReLU(),
                               nn.Conv2d(in_planes // 16, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class NonLocalBlock(nn.Module):
    def __init__(self, in_channels):
        super(NonLocalBlock, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = in_channels // 2

        # Theta, Phi, and G are the projection layers
        self.theta = nn.Conv2d(in_channels, self.inter_channels, 1)
        self.phi = nn.Conv2d(in_channels, self.inter_channels, 1)
        self.g = nn.Conv2d(in_channels, self.inter_channels, 1)

        # Convolution for the output
        self.conv_out = nn.Conv2d(self.inter_channels, in_channels, 1)

    def forward(self, x):
        batch_size, C, H, W = x.shape
        theta = self.theta(x).view(batch_size, self.inter_channels, -1)  # (B, C//2, H*W)
        phi = self.phi(x).view(batch_size, self.inter_channels, -1)      # (B, C//2, H*W)
        g = self.g(x).view(batch_size, self.inter_channels, -1)          # (B, C//2, H*W)

        attention_map = torch.matmul(theta.permute(0, 2, 1), phi)        # (B, H*W, H*W)
        attention_map = nn.functional.softmax(attention_map, dim=-1)     # Softmax to get attention

        # Apply attention to the g projection
        out = torch.matmul(attention_map, g.permute(0, 2, 1))            # (B, H*W, C//2)
        out = out.view(batch_size, self.inter_channels, H, W)            # (B, C//2, H, W)

        out = self.conv_out(out)                                         # Restore channels
        return x + out  # Residual connection


#END OF ATTENTION BLOCKS


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes,
        planes,
        stride=1,
        downsample=None,
        groups=1,
        base_width=64,
        dilation=1,
        norm_layer=None,
        att=False,
    ):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride
        self.att = att

        self.ca = ChannelAttention(planes)
        self.sa = SpatialAttention()

    def forward(self, x):
        identity = x
        #
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.att:
            out = self.ca(out) * out
            out = self.sa(out) * out

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes,
        planes,
        stride=1,
        downsample=None,
        groups=1,
        base_width=64,
        dilation=1,
        norm_layer=nn.BatchNorm2d,
        att=False,
    ):
        super(Bottleneck, self).__init__()
        width = int(planes * (base_width / 64.0)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.att = att

        if self.att:
            self.ca = ChannelAttention(planes * 4)
            self.sa = SpatialAttention()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.att:
            out = self.ca(out) * out
            out = self.sa(out) * out

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class InPaintingResNet(nn.Module):
    def __init__(
        self,
        block,
        layers,
        zero_init_residual=False,
        groups=1,
        width_per_group=64,
        replace_stride_with_dilation=[False, False, False],
        sync_bn=False,
        multi_grid=False,
        fpn=False,
        att=False,
        in_painting=True,
    ):
        super(InPaintingResNet, self).__init__()

        norm_layer = get_syncbn() if sync_bn else nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 128#NORMALLY 128!!!
        # self.inplanes = 64
        self.dilation = 1

        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]

        if len(replace_stride_with_dilation) != 3:
            raise ValueError(
                "replace_stride_with_dilation should be None "
                "or a 3-element tuple, got {}".format(replace_stride_with_dilation)
            )

        self.groups = groups
        self.base_width = width_per_group
        self.fpn = fpn
        self.att = att
        self.ip = in_painting
        self.conv1 = nn.Sequential(
            conv3x3(3, 64, stride=2),
            norm_layer(64),
            nn.ReLU(inplace=True),
            conv3x3(64, 64),
            norm_layer(64),
            nn.ReLU(inplace=True),
            conv3x3(64, self.inplanes),
        )
        #NORMALLY THE LINE ABOVE!!
        # self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
        #                        bias=False)

        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(
            kernel_size=3, stride=2, padding=1, ceil_mode=True
        )  # change

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(
            block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0]
        )
        self.layer3 = self._make_layer(
            block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1]
        )
        self.layer4 = self._make_layer(
            block,
            512,
            layers[3],
            stride=2,
            dilate=replace_stride_with_dilation[2],
            multi_grid=multi_grid,
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.mask_size=50
        self.sigmoid = nn.Sigmoid()
        self.InPainting_head = nn.Linear(2048*64,
                                         3*(self.mask_size**2))

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def get_outplanes(self):
        return self.inplanes

    def get_auxplanes(self):
        return self.inplanes // 2

    def _make_layer(
        self, block, planes, blocks, stride=1, dilate=False, multi_grid=False
    ):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        grids = [1] * blocks
        if multi_grid:
            grids = [2, 2, 4]

        layers = []
        layers.append(
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation * grids[0],
                norm_layer,
                att=self.att,
            )
        )
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation * grids[i],
                    norm_layer=norm_layer,
                    att=self.att,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x, D, domain, num_images=8):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        x4 = nn.functional.avg_pool2d(x4,4)
        x4 = x4.view(x4.size(0),-1)

        inPainting = self.sigmoid(self.InPainting_head(x4))

        output_ip = inPainting.view(x4.size(0), 3,
                                    self.mask_size, self.mask_size)

        return [x4,output_ip,[],[]]



class ResNet(nn.Module):
    def __init__(
        self,
        block,
        layers,
        zero_init_residual=False,
        groups=1,
        width_per_group=64,
        replace_stride_with_dilation=[False, False, False],
        sync_bn=False,
        multi_grid=False,
        fpn=False,
        att=False,
    ):
        super(ResNet, self).__init__()

        norm_layer = get_syncbn() if sync_bn else nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 128#NORMALLY 128!!!
        # self.inplanes = 64
        self.dilation = 1

        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]

        if len(replace_stride_with_dilation) != 3:
            raise ValueError(
                "replace_stride_with_dilation should be None "
                "or a 3-element tuple, got {}".format(replace_stride_with_dilation)
            )

        self.groups = groups
        self.base_width = width_per_group
        self.fpn = fpn
        self.att = att
        # self.ip = in_painting
        self.conv1 = nn.Sequential(
            conv3x3(3, 64, stride=2),
            norm_layer(64),
            nn.ReLU(inplace=True),
            conv3x3(64, 64),
            norm_layer(64),
            nn.ReLU(inplace=True),
            conv3x3(64, self.inplanes),
        )
        #NORMALLY THE LINE ABOVE!!
        # self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
        #                        bias=False)

        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(
            kernel_size=3, stride=2, padding=1, ceil_mode=True
        )  # change

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(
            block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0]
        )
        self.layer3 = self._make_layer(
            block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1]
        )
        self.layer4 = self._make_layer(
            block,
            512,
            layers[3],
            stride=2,
            dilate=replace_stride_with_dilation[2],
            multi_grid=multi_grid,
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _discriminate(self, x4, D):
        disc = getattr(D, "module", D)
        a4 = disc[0](x4)
        tanh = nn.Tanh()
        a4 = tanh(a4)
        a4 = torch.abs(a4)
        a4_big = a4.expand(x4.size())
        x4_a4 = a4_big * x4 + x4

        return x4_a4

    def get_outplanes(self):
        return self.inplanes

    def get_auxplanes(self):
        return self.inplanes // 2

    def _make_layer(
        self, block, planes, blocks, stride=1, dilate=False, multi_grid=False
    ):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        grids = [1] * blocks
        if multi_grid:
            grids = [2, 2, 4]

        layers = []
        layers.append(
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation * grids[0],
                norm_layer,
                att=self.att,
            )
        )
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation * grids[i],
                    norm_layer=norm_layer,
                    att=self.att,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x, D, domain, num_images=8):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)


        if domain == 'target':
            x3_a3 = self._discriminate(x3,D)
        if domain == 'source':
            x3_a3 = x3
        if domain == 'combined':
            feat_s = x3[:num_images,:,:,:]
            feat_u = x3[num_images:,:,:,:]
            feat_a3_u = self._discriminate(feat_u,D)
            x3_a3 = torch.cat((feat_s,feat_a3_u),axis=0)

        # x3_a3 = x3
        x4 = self.layer4(x3_a3)
        #
        # x4 = self.layer4(x3)
        if self.fpn:
            return [x1, x2, x3_a3, x4]#
        else:
            return [x3, x4]


def resnet18(pretrained=True, pretrain_model_url=None, **kwargs):
    """Constructs a ResNet-18 model.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    if pretrained:
        if pretrain_model_url is None:
            model_url = model_urls["resnet18"]
        else:
            model_url = pretrain_model_url
        state_dict = torch.load(model_url)

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(
            f"[Info] Load ImageNet pretrain from '{model_url}'",
            "\nmissing_keys: ",
            missing_keys,
            "\nunexpected_keys: ",
            unexpected_keys,
        )
    return model


def resnet34(pretrained=True, pretrain_model_url=None, **kwargs):
    """Constructs a ResNet-34 model.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
    if pretrained:
        if pretrain_model_url is None:
            model_url = model_urls["resnet34"]
        else:
            model_url = pretrain_model_url

        state_dict = torch.load(model_url)

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(
            f"[Info] Load ImageNet pretrain from '{model_url}'",
            "\nmissing_keys: ",
            missing_keys,
            "\nunexpected_keys: ",
            unexpected_keys,
        )
    return model

def inpainting_resnet50(pretrained=False, pretrain_model_url=None, **kwargs):

    model = InPaintingResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        if pretrain_model_url is None:
            model_url = model_urls["resnet50"]
        else:
            model_url = pretrain_model_url

        state_dict = torch.load(model_url)

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(
            f"[Info] Load ImageNet pretrain from '{model_url}'",
            "\nmissing_keys: ",
            missing_keys,
            "\nunexpected_keys: ",
            unexpected_keys,
        )
    return model


def resnet50(pretrained=True, pretrain_model_url=None, **kwargs):
    """Constructs a ResNet-50 model.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        if pretrain_model_url is None:
            model_url = model_urls["resnet50"]
        else:
            model_url = pretrain_model_url

        state_dict = torch.load(model_url)

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(
            f"[Info] Load ImageNet pretrain from '{model_url}'",
            "\nmissing_keys: ",
            missing_keys,
            "\nunexpected_keys: ",
            unexpected_keys,
        )
    return model


def resnet101(pretrained=True, pretrain_model_url=None, **kwargs):
    """Constructs a ResNet-101 model.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
    if pretrained:
        if pretrain_model_url is None:
            model_url = model_urls["resnet101"]
        else:
            model_url = pretrain_model_url
        state_dict = torch.load(model_url)

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(
            f"[Info] Load ImageNet pretrain from '{model_url}'",
            "\nmissing_keys: ",
            missing_keys,
            "\nunexpected_keys: ",
            unexpected_keys,
        )
    return model


def resnet152(pretrained=True, pretrain_model_url=None, **kwargs):
    """Constructs a ResNet-152 model.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    if pretrained:
        if pretrain_model_url is None:
            model_url = model_urls["resnet152"]
        else:
            model_url = pretrain_model_url
        state_dict = torch.load(model_url)

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(
            f"[Info] Load ImageNet pretrain from '{model_url}'",
            "\nmissing_keys: ",
            missing_keys,
            "\nunexpected_keys: ",
            unexpected_keys,
        )
    return model
