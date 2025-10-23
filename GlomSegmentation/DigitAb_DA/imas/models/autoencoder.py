import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision import transforms

from .base import ASPP, get_syncbn
# import torchvision.models as models

class ResNet50Autoencoder(nn.Module):
    def __init__(self,
        in_planes,
        num_classes=3,
        inner_planes=256,
        sync_bn=False,
        dilations=(12, 24, 36),
        rep_head=False,
        low_conv_planes=48,):
        super(ResNet50Autoencoder, self).__init__()

        norm_layer = get_syncbn() if sync_bn else nn.BatchNorm2d
        self.aspp = ASPP(
            in_planes, inner_planes=inner_planes, sync_bn=sync_bn, dilations=dilations
        )
        self.low_conv = nn.Sequential(
            nn.Conv2d(256, low_conv_planes, kernel_size=1),
            norm_layer(low_conv_planes),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Sequential(
            # nn.Conv2d(
            #     self.aspp.get_outplanes(),
            #     256,
            #     kernel_size=3,
            #     padding=1,
            #     dilation=1,
            #     bias=False,
            # ),
            nn.Conv2d(self.aspp.get_outplanes(), 256, 1, bias=False),  # 这才是常见的写法！！
            norm_layer(256),
            nn.ReLU(inplace=True),
            # nn.Dropout2d(0.1),
        )


        # Decoder to reconstruct the input image
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256+low_conv_planes, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, kernel_size=1),
            # nn.Sigmoid(),  # Normalize output to [0, 1]
            nn.Tanh()
        )


#         self.classifier = nn.Sequential(
# # ！ ！ ！# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
#             # nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.Conv2d(256+int(low_conv_planes), 256, kernel_size=3, stride=1, padding=1, bias=False),#remove the additional term in first argument when not concatenating features
#             norm_layer(256),
#             nn.ReLU(inplace=True),
#             # nn.Dropout2d(0.1),
#             nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
#             norm_layer(256),
#             nn.ReLU(inplace=True),
#             # nn.Dropout2d(0.1),
#             nn.Conv2d(256, num_classes, kernel_size=1, stride=1, padding=0, bias=True),
#         )



        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        self.normalize = transforms.Normalize(mean, std)

        # self.balance_conv = nn.Conv2d(256+low_conv_planes, 256+low_conv_planes, kernel_size=1, bias=False)

    def forward(self, x):

        # Decode
        x1 = self.aspp(x[3])
        x2 = self.low_conv(x[0])

        x1 = self.head(x1)
        h, w = x2.size()[-2:]
        x1 = F.interpolate(
            x1, size=(h, w), mode="bilinear", align_corners=True
        )

        x3 = torch.cat((x2, x1), dim=1)

        #x3 = (BS,304,129,129)
        # x3 = self.balance_conv(x3)

        xf = self.decoder(x3)
        xf = (xf+1)/2
        xf = F.interpolate(
            xf, size=(512, 512), mode="bilinear", align_corners=True
        )
        xf = self.normalize(xf)

        # xs = self.classifier(x3)


        return xf#, xs



#
