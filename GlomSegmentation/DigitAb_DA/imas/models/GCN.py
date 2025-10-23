import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import skimage.measure as measure
from sklearn.metrics import pairwise_distances
from torch_geometric.nn import GCNConv
from torch.nn import Parameter
from torch_geometric.nn import SAGEConv

from torch_geometric.data import InMemoryDataset, Data

class SimpleGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2):
        super(SimpleGCN, self).__init__()
        self.convs = nn.ModuleList()

        # Input layer
        self.convs.append(GCNConv(in_channels, hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

        # Output layer
        self.convs.append(GCNConv(hidden_channels, out_channels))

        # Optional dropout for regularization
        self.dropout = 0.5

    def forward(self, x, edge_index):
        # Iterate through GCN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)  # Pass node features and edge list
            if i != len(self.convs) - 1:  # Apply activation and dropout to all layers except the last
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x  # Output node embeddings


class NormedLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super(NormedLinear, self).__init__()
        self.weight = Parameter(torch.Tensor(in_features, out_features))
        self.weight.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)

    def forward(self, x):
        out = F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))
        return 10 * out

class AdvancedGCN(nn.Module):
    def __init__(self, x_dim, hid_dim, out_dim):
        super(AdvancedGCN, self).__init__()
        self.x_dim = x_dim
        self.conv1 = nn.Linear(x_dim, hid_dim)
        self.conv2 = SAGEConv(hid_dim, hid_dim)
        self.relu = nn.ReLU()
        self.linear = NormedLinear(hid_dim, out_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x)
        feat = x
        x = self.relu(x)
        x = self.conv2(x,edge_index)
        out_feat = x
        out = self.linear(x)
        return out








def extract_node_features(emb,label):
    b,c,h,w = emb.shape

    label_small = torch.squeeze(F.interpolate(
        torch.unsqueeze(label,1).float(), size=(h, w), mode="nearest" #align_corners=True
    ))

    train_X =[]
    pos_X = []
    train_y = []
    regions = []


    for im in range(b):

        binary = measure.label(label_small[im,:,:].cpu().numpy() > 0)
        props = measure.regionprops(binary,intensity_image=label_small[im,:,:].cpu().numpy())

        for nuc in range(len(props)):
            bbox = props[nuc].bbox
            node_feature = (F.adaptive_avg_pool2d(emb[im,:,bbox[0]:bbox[2],bbox[1]:bbox[3]], (1, 1))).view(-1)
            x,y = props[nuc].centroid
            x=int(x)
            y=int(y)
            y_val = label_small[im,x,y]
            if y_val == 0:
                label_im = label_small[im,:,:]
                y_val = int(torch.round(torch.mean(label_im[binary==props[nuc].label])))

            train_X.append(node_feature)
            pos_X.append(torch.Tensor([x,y]))
            train_y.append(torch.tensor([y_val]))
            regions.append(torch.tensor([im]))

    train_X = torch.stack(train_X,axis=0)
    pos_X = torch.stack(pos_X,axis=0)
    train_y = torch.stack(train_y,axis=0)
    regions = torch.stack(regions,axis=0)

    edge_list = get_edge_index(pos_X,regions,12)

    edge_index=torch.LongTensor(edge_list).T

    return train_X, train_y.cuda(), edge_index




def get_edge_index(pos, regions, distance_thres):
    # construct edge indexes when there is region information
    edge_list = []

    regions_unique = np.unique(regions)
    for region in regions_unique:
        locs = np.where(regions == region)[0]
        pos_region = pos[locs, :]
        dists = pairwise_distances(pos_region)
        dists_mask = dists < distance_thres
        np.fill_diagonal(dists_mask, 0)
        region_edge_list = np.transpose(np.nonzero(dists_mask)).tolist()
        for (i, j) in region_edge_list:
            edge_list.append([locs[i], locs[j]])
    return edge_list



# self.labeled_data = Data(x=torch.FloatTensor(labeled_X), edge_index=torch.LongTensor(labeled_edges).T, y=torch.LongTensor(labeled_y))
# self.unlabeled_data = Data(x=torch.FloatTensor(unlabeled_X), edge_index=torch.LongTensor(unlabeled_edges).T)
