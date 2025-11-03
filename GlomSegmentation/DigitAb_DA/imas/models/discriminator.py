import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm

try:
	from base import get_syncbn
except ImportError:
	from .base import get_syncbn

class FCDiscriminator(nn.Module):
	#BATCH NORMALIZATION??? after convolutional but before activation layers
	def __init__(self, num_classes, ndf = 64):
		super(FCDiscriminator, self).__init__()

		self.conv1 = spectral_norm(nn.Conv2d(num_classes, num_classes//2, kernel_size=3, stride=1, padding=1))
		self.conv2 = spectral_norm(nn.Conv2d(num_classes//2, num_classes//4, kernel_size=3, stride=1, padding=1))
		self.conv3 = spectral_norm(nn.Conv2d(num_classes//4, num_classes//8, kernel_size=3, stride=1, padding=1))
		self.classifier = nn.Conv2d(num_classes//8, 1, kernel_size=3, stride=1, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

	def forward(self, x):
		x = self.conv1(x)
		x = self.leaky_relu(x)
		x = self.conv2(x)
		x = self.leaky_relu(x)
		x = self.conv3(x)
		x = self.leaky_relu(x)
		x = self.classifier(x)
		return x




class OutspaceDiscriminator(nn.Module):

	def __init__(self, num_classes, ndf = 64):
		super(OutspaceDiscriminator, self).__init__()

		self.conv1 = spectral_norm(nn.Conv2d(num_classes, ndf, kernel_size=4, stride=2, padding=1))
		self.conv2 = spectral_norm(nn.Conv2d(ndf, ndf*2, kernel_size=4, stride=2, padding=1))
		self.conv3 = spectral_norm(nn.Conv2d(ndf*2, ndf*4, kernel_size=4, stride=2, padding=1))
		self.conv4 = spectral_norm(nn.Conv2d(ndf*4, ndf*8, kernel_size=4, stride=2, padding=1))
		self.classifier = nn.Conv2d(ndf*8, 1, kernel_size=4, stride=2, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

	def forward(self, x):
		x = self.conv1(x)
		x = self.leaky_relu(x)
		x = self.conv2(x)
		x = self.leaky_relu(x)
		x = self.conv3(x)
		x = self.leaky_relu(x)
		x = self.conv4(x)
		x = self.leaky_relu(x)
		x = self.classifier(x)
		return x



class InPaintingDiscriminator(nn.Module):

	def __init__(self, num_classes, ndf = 64):
		super(InPaintingDiscriminator, self).__init__()

		self.conv1 = nn.Conv2d(num_classes, ndf, kernel_size=4, stride=2, padding=1)
		self.conv2 = nn.Conv2d(ndf, ndf*2, kernel_size=4, stride=2, padding=1)
		self.conv3 = nn.Conv2d(ndf*2, ndf*4, kernel_size=4, stride=2, padding=1)
		self.conv4 = nn.Conv2d(ndf*4, ndf*8, kernel_size=4, stride=2, padding=1)
		self.classifier = nn.Conv2d(ndf*8, 1, kernel_size=4, stride=1, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

		norm_layer = get_syncbn()# if sync_bn else nn.BatchNorm2d
		self.sigmoid = nn.Sigmoid()


	def forward(self, x):
		x = self.conv1(x)
		x = self.leaky_relu(x)
		x = self.conv2(x)
		x = self.leaky_relu(x)
		x = self.conv3(x)
		x = self.leaky_relu(x)
		x = self.conv4(x)
		x = self.leaky_relu(x)
		x = self.classifier(x)

		return x

class Thresh(nn.Module):
	def __init__(self, n_classes=11):
		super(Thresh, self).__init__()

		self.vector = torch.rand(11,1,1)

		def forward(self,batch):
			return batch / self.vector


class ThreshDiscriminator(nn.Module):
	def __init__(self, ndf = 32):
		super(ThreshDiscriminator, self).__init__()

		self.conv1 = spectral_norm(nn.Conv2d(ndf, ndf*2, kernel_size=3, stride=1, padding=1))
		self.conv2 = spectral_norm(nn.Conv2d(ndf*2, ndf*4, kernel_size=3, stride=1, padding=1))
		self.conv3 = spectral_norm(nn.Conv2d(ndf*4, ndf*8, kernel_size=3, stride=1, padding=1))
		self.classifier = nn.Conv2d(ndf*8, 1, kernel_size=3, stride=1, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)


	def forward(self, x):
		x = self.conv1(x)
		x = self.leaky_relu(x)
		x = self.conv2(x)
		x = self.leaky_relu(x)
		x = self.conv3(x)
		x = self.leaky_relu(x)
		x = self.classifier(x)

		return x
