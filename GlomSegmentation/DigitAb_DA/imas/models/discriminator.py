import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as spectral_norm
from .base import get_syncbn

class FCDiscriminator(nn.Module):
	#BATCH NORMALIZATION??? after convolutional but before activation layers
	def __init__(self, num_classes, ndf = 64):
		super(FCDiscriminator, self).__init__()

		self.conv1 = spectral_norm(nn.Conv2d(num_classes, num_classes//2, kernel_size=3, stride=1, padding=1))
		self.conv2 = spectral_norm(nn.Conv2d(num_classes//2, num_classes//4, kernel_size=3, stride=1, padding=1))
		self.conv3 = spectral_norm(nn.Conv2d(num_classes//4, num_classes//8, kernel_size=3, stride=1, padding=1))
		# self.conv1 = (nn.Conv2d(num_classes, num_classes//2, kernel_size=3, stride=1, padding=1))
		# self.conv2 = (nn.Conv2d(num_classes//2, num_classes//4, kernel_size=3, stride=1, padding=1))
		# self.conv3 = (nn.Conv2d(num_classes//4, num_classes//8, kernel_size=3, stride=1, padding=1))#Get this commented out for DA.
		self.classifier = nn.Conv2d(num_classes//8, 1, kernel_size=3, stride=1, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
		# self.spectr_norm = spectral_norm()
		#self.up_sample = nn.Upsample(scale_factor=32, mode='bilinear')
		# self.sigmoid = nn.Sigmoid()


	def forward(self, x):
		x = self.conv1(x)
		x = self.leaky_relu(x)
		x = self.conv2(x)
		x = self.leaky_relu(x)
		x = self.conv3(x)
		x = self.leaky_relu(x)
		x = self.classifier(x)
		#x = self.up_sample(x)
		# x = self.sigmoid(x)

		return x

# class FCDiscriminator(nn.Module):
#
# 	def __init__(self, num_classes, ndf = 64):
# 		super(FCDiscriminator, self).__init__()
#
# 		self.conv1 = nn.Conv2d(num_classes, num_classes*2, kernel_size=3, stride=1, padding=1)
# 		self.conv2 = nn.Conv2d(num_classes*2, num_classes*4, kernel_size=3, stride=1, padding=1)
# 		self.conv3 = nn.Conv2d(num_classes*4, num_classes*8, kernel_size=3, stride=1, padding=1)
# 		self.classifier = nn.Conv2d(num_classes*8, 1, kernel_size=3, stride=1, padding=1)
#
# 		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
# 		#self.up_sample = nn.Upsample(scale_factor=32, mode='bilinear')
# 		#self.sigmoid = nn.Sigmoid()
#
#
# 	def forward(self, x):
# 		x = self.conv1(x)
# 		x = self.leaky_relu(x)
# 		x = self.conv2(x)
# 		x = self.leaky_relu(x)
# 		x = self.conv3(x)
# 		x = self.leaky_relu(x)
# 		x = self.classifier(x)
# 		#x = self.up_sample(x)
# 		# x = self.sigmoid(x)
#
# 		return x




class OutspaceDiscriminator(nn.Module):

	def __init__(self, num_classes, ndf = 64):
		super(OutspaceDiscriminator, self).__init__()

		self.conv1 = spectral_norm(nn.Conv2d(num_classes, ndf, kernel_size=4, stride=2, padding=1))
		self.conv2 = spectral_norm(nn.Conv2d(ndf, ndf*2, kernel_size=4, stride=2, padding=1))
		self.conv3 = spectral_norm(nn.Conv2d(ndf*2, ndf*4, kernel_size=4, stride=2, padding=1))
		self.conv4 = spectral_norm(nn.Conv2d(ndf*4, ndf*8, kernel_size=4, stride=2, padding=1))
		# self.conv1 = (nn.Conv2d(num_classes, ndf, kernel_size=4, stride=2, padding=1))
		# self.conv2 = (nn.Conv2d(ndf, ndf*2, kernel_size=4, stride=2, padding=1))
		# self.conv3 = (nn.Conv2d(ndf*2, ndf*4, kernel_size=4, stride=2, padding=1))
		# self.conv4 = (nn.Conv2d(ndf*4, ndf*8, kernel_size=4, stride=2, padding=1))
		self.classifier = nn.Conv2d(ndf*8, 1, kernel_size=4, stride=2, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
		#self.up_sample = nn.Upsample(scale_factor=32, mode='bilinear')
		# self.sigmoid = nn.Sigmoid()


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
		#x = self.up_sample(x)
		# x = self.sigmoid(x)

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
		# self.bn1 = norm_layer(ndf)
		# self.bn2 = norm_layer(ndf*2)
		# self.bn3 = norm_layer(ndf*4)
		# self.bn4 = norm_layer(ndf*8)
		#self.up_sample = nn.Upsample(scale_factor=32, mode='bilinear')
		self.sigmoid = nn.Sigmoid()


	def forward(self, x):
		x = self.conv1(x)
		# x = self.bn1(x)
		x = self.leaky_relu(x)
		x = self.conv2(x)
		# x = self.bn2(x)
		x = self.leaky_relu(x)
		x = self.conv3(x)
		# x = self.bn3(x)
		x = self.leaky_relu(x)
		x = self.conv4(x)
		# x = self.bn4(x)
		x = self.leaky_relu(x)
		x = self.classifier(x)
		#x = self.up_sample(x)
		# x = self.sigmoid(x)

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
		# self.conv1 = (nn.Conv2d(ndf, ndf//2, kernel_size=3, stride=1, padding=1))
		# self.conv2 = (nn.Conv2d(ndf//2, ndf//4, kernel_size=3, stride=1, padding=1))
		# self.conv3 = (nn.Conv2d(ndf//4, ndf//8, kernel_size=3, stride=1, padding=1))#Get this commented out for DA.
		self.classifier = nn.Conv2d(ndf*8, 1, kernel_size=3, stride=1, padding=1)

		self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
		# self.spectr_norm = spectral_norm()
		#self.up_sample = nn.Upsample(scale_factor=32, mode='bilinear')
		# self.sigmoid = nn.Sigmoid()


	def forward(self, x):
		x = self.conv1(x)
		x = self.leaky_relu(x)
		x = self.conv2(x)
		x = self.leaky_relu(x)
		x = self.conv3(x)
		x = self.leaky_relu(x)
		x = self.classifier(x)
		#x = self.up_sample(x)
		# x = self.sigmoid(x)

		return x
