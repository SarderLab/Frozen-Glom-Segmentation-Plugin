import torch
import torch.nn as nn
import torch.nn.functional as F



class MLPClassifier(nn.Module):
	def __init__(self, num_classes, in_features):
		super(MLPClassifier, self).__init__()

		self.layer1 = nn.Linear(in_features, num_classes)

	def forward(self,x):
		batch_size = x.shape[0]
		x = (F.adaptive_avg_pool2d(x, (1, 1))).view(batch_size,-1)
		x = self.layer1(x)

		return x
