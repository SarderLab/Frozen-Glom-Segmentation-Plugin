import numpy as np
import scipy.ndimage as nd
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch import Tensor
from transformers import Mask2FormerImageProcessor
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Optional, Tuple
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # #  1. get training criterion
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
def get_criterion(cfg):
    cfg_criterion = cfg["criterion"]
    aux_weight = (
        cfg["net"]["aux_loss"]["loss_weight"]
        if cfg["net"].get("aux_loss", False)
        else 0
    )
    ignore_index = cfg["dataset"]["ignore_label"]
    n_classes = cfg["net"]["num_classes"]
    if cfg_criterion["type"] == "ohem":
        criterion = CriterionOhem(
            aux_weight, ignore_index=ignore_index, **cfg_criterion["kwargs"]
        )
    elif cfg_criterion["type"] == "recall":
        criterion = RecallCrossEntropy(
            n_classes=n_classes, ignore_index=ignore_index, alpha=cfg_criterion["kwargs"]["alpha"]
        )
    elif cfg_criterion["type"] == "df":
        criterion = DualFocalLoss(
            gamma=cfg_criterion["kwargs"]["gamma"],size_average=True
        )
    elif cfg_criterion["type"] == "dfn":
        criterion = DualFocalLossNew(
            thres=0.001, alpha=1, beta=1, gamma=1, lamda=4, rho=1
        )
    elif cfg_criterion["type"] == "vit":
        criterion = ViTLoss(
            n_classes=n_classes,ignore_index = ignore_index
        )
    else:
        criterion = Criterion(
            aux_weight, ignore_index=ignore_index, **cfg_criterion["kwargs"]
        )

    return criterion

class ViTLossSimplified(nn.Module):
    def __init__(self, n_classes=10, ignore_index=255):
        super(ViTLossSimplified, self).__init__()
        self.n_classes = n_classes

    def forward(self, x, y):
        x_logits = x[0]
        x_raw = x[1]

        y = self._stack_labels(y)

        class_queries_logits = x_raw.class_queries_logits  # [batch_size, num_queries, num_classes+1]
        masks_queries_logits = x_raw.masks_queries_logits  # [batch_size, num_queries, height, width]

        # Scale back to preprocessed image size - (384, 384) for all models
        masks_queries_logits = torch.nn.functional.interpolate(
            masks_queries_logits, size=(224, 224), mode="bilinear", align_corners=False
        )

        # Remove the null class `[..., :-1]`
        masks_classes = class_queries_logits.softmax(dim=-1)[..., :-1]
        masks_probs = masks_queries_logits.sigmoid()  # [batch_size, num_queries, height, width]

        # Semantic segmentation logits of shape (batch_size, num_classes, height, width)
        segmentation = torch.einsum("bqc, bqhw -> bchw", masks_classes, masks_probs)


        class_queries_logits = x_raw.class_queries_logits
        mask_queries_logits = x_raw.masks_queries_logits

        mask_labels, class_labels = y[2], y[3]

        # Compute class loss
        class_loss = self.compute_class_loss(segmentation, y[1])

        # Compute mask loss
        # bce_loss, dice_loss = self.compute_mask_loss(mask_queries_logits, mask_labels)

        # Combine losses
        total_loss = class_loss# + dice_loss.mean() + bce_loss.mean()

        return total_loss

    def _stack_labels(self, y):
        pixel_values = torch.stack([torch.tensor(x.pixel_values[0]) for x in y], axis=0)
        pixel_mask = torch.stack([torch.tensor(x.pixel_mask[0]) for x in y], axis=0)
        mask_labels = [torch.tensor(x.mask_labels[0]) for x in y]
        class_labels = [torch.tensor(x.class_labels[0]) for x in y]

        return (pixel_values, pixel_mask, mask_labels, class_labels)

    def compute_class_loss(self, class_queries_logits, class_labels):
        batch_size, num_classes, h, w = class_queries_logits.shape
        criterion = nn.CrossEntropyLoss()

        logits = class_queries_logits.view(-1, num_classes)
        labels = class_labels.view(-1)
        labels = labels.cuda()
        class_loss = criterion(logits, labels)

        return class_loss

    def compute_mask_loss(self, mask_queries_logits, mask_labels):
        bce_loss = 0
        dice_loss = 0
        batch_size, num_queries, h, w = mask_queries_logits.shape

        for i in range(batch_size):
            # Get the logits and labels for the current batch element
            logits = mask_queries_logits[i]
            labels = mask_labels[i]

            # Ensure the logits and labels are the same size
            # if logits.shape[1:] != labels.shape:
            logits = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear', align_corners=True)

            # Compute binary cross-entropy loss
            bce_loss += F.binary_cross_entropy_with_logits(logits, labels, reduction='none').mean()

            # Compute dice loss
            dice_loss += 1 - (2 * (logits.sigmoid() * labels).sum(dim=(1, 2)) / ((logits.sigmoid() + labels).sum(dim=(1, 2)) + 1e-6)).mean()

        return bce_loss / batch_size, dice_loss / batch_size




class ViTLoss(nn.Module):
    def __init__(self,n_classes=11,ignore_index=255):
        super(ViTLoss,self).__init__()
        self.n_classes = n_classes
        self.num_points = 12544
        self.oversample_ratio = 3.0
        self.importance_sample_ratio = 0.75
        #https://github.com/huggingface/transformers/blob/main/src/transformers/models/mask2former/modeling_mask2former.py#L488
        self.matcher = Mask2FormerHungarianMatcher(
            cost_class=1.0,
            cost_dice=1.0,
            cost_mask=1.0,
            num_points=self.num_points
        )
        self.eos_coef = 0.1
        empty_weight = torch.ones(self.n_classes+1)
        empty_weight[-1] = self.eos_coef
        empty_weight=empty_weight.cuda()
        self.register_buffer("empty_weight", empty_weight)

    def forward(self,x,y):

        # print(x.shape)
        x_logits = x[0]
        x_raw = x[1]


        y = self._stack_labels(y)

        # masks_queries_logits (`torch.Tensor`):
        #     A tensor of dim `batch_size, num_queries, num_labels` with the classification logits.
        # class_queries_logits (`torch.Tensor`):
        #     A tensor of dim `batch_size, num_queries, height, width` with the predicted masks.
        # class_labels (`torch.Tensor`):
        #     A tensor of dim `num_target_boxes` (where num_target_boxes is the number of ground-truth objects in the
        #     target) containing the class labels.
        # mask_labels (`torch.Tensor`):
        #     A tensor of dim `num_target_boxes, height, width` containing the target masks.

        class_queries_logits = x_raw.class_queries_logits
        mask_queries_logits = x_raw.masks_queries_logits

        mask_labels = y[2]
        class_labels = y[3]

        indices =self.matcher(mask_queries_logits,class_queries_logits,mask_labels,class_labels)
        num_masks = self.get_num_masks(class_labels,device=class_labels[0].device)

        class_loss = self.label_loss(class_queries_logits,class_labels,indices)
        mask_loss,dice_loss = self.loss_masks(mask_queries_logits,mask_labels,indices,num_masks)


        total_loss = 2.0*class_loss + 5.0*dice_loss.mean() + 5.0*mask_loss.mean()

        return total_loss

    def _stack_labels(self,y):

        pixel_values = torch.stack([torch.tensor(x.pixel_values[0]) for x in y],axis=0)
        pixel_mask = torch.stack([torch.tensor(x.pixel_mask[0]) for x in y],axis=0)
        mask_labels = [torch.tensor(x.mask_labels[0]) for x in y]
        class_labels = [x.class_labels[0] for x in y]
        #
        # mask_labels = torch.cat(mask_labels, dim=0)
        # class_labels = torch.cat(class_labels, dim=0)


        return (pixel_values,pixel_mask,mask_labels,class_labels)

    def label_loss(self,class_queries_logits, class_labels, indices):

        pred_logits = class_queries_logits
        batch_size, num_queries, _ = pred_logits.shape
        criterion = nn.CrossEntropyLoss(weight=self.empty_weight)
        idx = self._get_predictions_permutation_indices(indices)
        target_classes_o = torch.cat(
            [target[j] for target, (_, j) in zip(class_labels, indices)]
        )  # shape of (batch_size, num_queries)
        target_classes = torch.full(
            (batch_size, num_queries), fill_value=self.n_classes, dtype=torch.int64, device=pred_logits.device
        )

        target_classes_o = target_classes_o.cuda()
        target_classes[idx] = target_classes_o
        # Permute target_classes (batch_size, num_queries, num_labels) -> (batch_size, num_labels, num_queries)
        pred_logits_transposed = pred_logits.transpose(1, 2)

        # pred_logits_transposed = nn.functional.softmax(pred_logits_transposed,dim=1)

        loss_ce = criterion(pred_logits_transposed, target_classes)

        return loss_ce

    def loss_masks(self,mask_queries_logits,mask_labels,indices,num_masks):

        src_idx = self._get_predictions_permutation_indices(indices)
        tgt_idx = self._get_targets_permutation_indices(indices)
        # shape (batch_size * num_queries, height, width)
        pred_masks = mask_queries_logits[src_idx]
        # shape (batch_size, num_queries, height, width)
        # pad all and stack the targets to the num_labels dimension
        target_masks, _ = self._pad_images_to_max_in_batch(mask_labels)
        target_masks = target_masks[tgt_idx]

        # No need to upsample predictions as we are using normalized coordinates
        pred_masks = pred_masks[:, None]
        target_masks = target_masks[:, None]

        # Sample point coordinates
        with torch.no_grad():
            point_coordinates = self.sample_points_using_uncertainty(
                pred_masks,
                lambda logits: self.calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )

            target_masks = target_masks.cuda()
            point_labels = sample_point(target_masks, point_coordinates, align_corners=False).squeeze(1)

        point_logits = sample_point(pred_masks, point_coordinates, align_corners=False).squeeze(1)

        loss_mask = sigmoid_cross_entropy_loss(point_logits, point_labels, num_masks)
        loss_dice = dice_loss(point_logits, point_labels, num_masks)

        del pred_masks
        del target_masks
        return loss_mask,loss_dice
    def get_num_masks(self, class_labels: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Computes the average number of target masks across the batch, for normalization purposes.
        """
        num_masks = sum([len(classes) for classes in class_labels])
        num_masks = torch.as_tensor(num_masks, dtype=torch.float, device=device)
        world_size = 1

        num_masks = torch.clamp(num_masks / world_size, min=1)
        return num_masks

    def _max_by_axis(self, sizes: List[List[int]]) -> List[int]:
        maxes = sizes[0]
        for sublist in sizes[1:]:
            for index, item in enumerate(sublist):
                maxes[index] = max(maxes[index], item)
        return maxes


    def calculate_uncertainty(self, logits: torch.Tensor) -> torch.Tensor:
        """
        In Mask2Former paper, uncertainty is estimated as L1 distance between 0.0 and the logit prediction in 'logits'
        for the foreground class in `classes`.

        Args:
            logits (`torch.Tensor`):
            A tensor of shape (R, 1, ...) for class-specific or class-agnostic, where R is the total number of predicted masks in all images and C is:
            the number of foreground classes. The values are logits.

        Returns:
            scores (`torch.Tensor`): A tensor of shape (R, 1, ...) that contains uncertainty scores with the most
            uncertain locations having the highest uncertainty score.
        """
        uncertainty_scores = -(torch.abs(logits))
        return uncertainty_scores

    def sample_points_using_uncertainty(
        self,
        logits: torch.Tensor,
        uncertainty_function,
        num_points: int,
        oversample_ratio: int,
        importance_sample_ratio: float,
    ) -> torch.Tensor:
        """
        This function is meant for sampling points in [0, 1] * [0, 1] coordinate space based on their uncertainty. The
        uncertainty is calculated for each point using the passed `uncertainty function` that takes points logit
        prediction as input.

        Args:
            logits (`float`):
                Logit predictions for P points.
            uncertainty_function:
                A function that takes logit predictions for P points and returns their uncertainties.
            num_points (`int`):
                The number of points P to sample.
            oversample_ratio (`int`):
                Oversampling parameter.
            importance_sample_ratio (`float`):
                Ratio of points that are sampled via importance sampling.

        Returns:
            point_coordinates (`torch.Tensor`):
                Coordinates for P sampled points.
        """

        num_boxes = logits.shape[0]
        num_points_sampled = int(num_points * oversample_ratio)

        # Get random point coordinates
        point_coordinates = torch.rand(num_boxes, num_points_sampled, 2, device=logits.device)
        # Get sampled prediction value for the point coordinates
        point_logits = sample_point(logits, point_coordinates, align_corners=False)
        # Calculate the uncertainties based on the sampled prediction values of the points
        point_uncertainties = uncertainty_function(point_logits)

        num_uncertain_points = int(importance_sample_ratio * num_points)
        num_random_points = num_points - num_uncertain_points

        idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
        shift = num_points_sampled * torch.arange(num_boxes, dtype=torch.long, device=logits.device)
        idx += shift[:, None]
        point_coordinates = point_coordinates.view(-1, 2)[idx.view(-1), :].view(num_boxes, num_uncertain_points, 2)

        if num_random_points > 0:
            point_coordinates = torch.cat(
                [point_coordinates, torch.rand(num_boxes, num_random_points, 2, device=logits.device)],
                dim=1,
            )
        return point_coordinates

    def _pad_images_to_max_in_batch(self, tensors: List[Tensor]) -> Tuple[Tensor, Tensor]:
        # get the maximum size in the batch
        max_size = self._max_by_axis([list(tensor.shape) for tensor in tensors])
        # compute final size
        batch_shape = [len(tensors)] + max_size
        batch_size, _, height, width = batch_shape
        dtype = tensors[0].dtype
        device = tensors[0].device
        padded_tensors = torch.zeros(batch_shape, dtype=dtype, device=device)
        padding_masks = torch.ones((batch_size, height, width), dtype=torch.bool, device=device)
        # pad the tensors to the size of the biggest one
        for tensor, padded_tensor, padding_mask in zip(tensors, padded_tensors, padding_masks):
            padded_tensor[: tensor.shape[0], : tensor.shape[1], : tensor.shape[2]].copy_(tensor)
            padding_mask[: tensor.shape[1], : tensor.shape[2]] = False

        return padded_tensors, padding_masks

    def _get_predictions_permutation_indices(self, indices):
    # Permute predictions following indices
        batch_indices = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        predictions_indices = torch.cat([src for (src, _) in indices])

        return batch_indices, predictions_indices

    def _get_targets_permutation_indices(self, indices):
        # Permute labels following indices
        batch_indices = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        target_indices = torch.cat([tgt for (_, tgt) in indices])
        return batch_indices, target_indices


class DualFocalLossNew(nn.Module):
    def __init__(self, thres=0.001, alpha=1, beta=1, gamma=1, lamda=0.25, rho=1):
        super(DualFocalLossNew, self).__init__()
        self.thres = thres
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lamda = lamda
        self.rho = rho

    def prevent_approaching_zero(self, z):
        # This function prevents the denominator from approaching zero
        z[z < self.thres] = self.thres
        return z

    def forward(self, Y, T):
        Y_on_positive_classes = self.prevent_approaching_zero(Y)
        Y_on_negative_classes = self.prevent_approaching_zero(self.rho - Y)

        num_classes = Y_on_positive_classes.size(1)

        T_one_hot = torch.nn.functional.one_hot(T.long(), num_classes=num_classes)
        T_one_hot = T_one_hot.permute(0, 3, 1, 2)
        T_one_hot = T_one_hot.cuda()

        # Y_on_positive_classes = Y_on_positive_classes * T_one_hot#torch.sum(Y_on_positive_classes * T_one_hot, dim=1, keepdim=True) #+ 0.001
        # Y_on_negative_classes = Y_on_negative_classes * (T_one_hot)#torch.sum(Y_on_negative_classes * (1 - T_one_hot), dim=1, keepdim=True) #+ 0.001


        loss_dfl = -(T_one_hot * torch.log(Y_on_positive_classes) + (1 - T_one_hot) * torch.log(Y_on_negative_classes) - self.alpha * (torch.abs(T_one_hot - Y)) ** self.gamma)


        class_loss = torch.sum(loss_dfl, dim=1, keepdim=True)
        loss = self.lamda * torch.mean(class_loss)

        return loss



class DualFocalLoss(nn.Module):#CALIBRATION
    def __init__(self, gamma=0, size_average=True):
        super(DualFocalLoss, self).__init__()
        self.gamma = gamma
        self.size_average = size_average


    def forward(self, input, target):
        if input.dim()>2:
            input = input.view(input.size(0),input.size(1),-1)  # N,C,H,W => N,C,H*W
            input = input.transpose(1,2)    # N,C,H*W => N,H*W,C
            input = input.contiguous().view(-1,input.size(2))   # N,H*W,C => N*H*W,C
        target = target.view(-1,1)

        logp_k = F.log_softmax(input, dim=1)
        softmax_logits = logp_k.exp()
        logp_k = logp_k.gather(1, target)
        logp_k = logp_k.view(-1)
        p_k = logp_k.exp()  # p_k: probility at target label
        p_j_mask = torch.lt(softmax_logits, p_k.reshape(p_k.shape[0], 1)) * 1  # mask all logit larger and equal than p_k
        p_j = torch.topk(p_j_mask * softmax_logits, 1)[0].squeeze()


        loss = -1 * (1 - p_k + p_j) ** self.gamma * logp_k

        if self.size_average: return loss.mean()
        else: return loss.sum()



class RecallCrossEntropy(torch.nn.Module):
    def __init__(self, n_classes=13, ignore_index=255,alpha=1,thresh=0.7,min_kept=100000):
        super(RecallCrossEntropy, self).__init__()
        self.n_classes = n_classes
        self.ignore_index = ignore_index
        self.ignore_label = ignore_index
        self.alpha = alpha
        self.thresh=0.7
        self.min_kept=100000

    def find_threshold(self, np_predict, np_target):
        # downsample 1/8
        factor = 8
        predict = nd.zoom(np_predict, (1.0, 1.0, 1.0 / factor, 1.0 / factor), order=1)
        target = nd.zoom(np_target, (1.0, 1.0 / factor, 1.0 / factor), order=0)

        n, c, h, w = predict.shape
        min_kept = self.min_kept // (
            factor * factor
        )  # int(self.min_kept_ratio * n * h * w)

        input_label = target.ravel().astype(np.int32)
        input_prob = np.rollaxis(predict, 1).reshape((c, -1))

        valid_flag = input_label != self.ignore_label
        valid_inds = np.where(valid_flag)[0]
        label = input_label[valid_flag]
        num_valid = valid_flag.sum()
        if min_kept >= num_valid:
            threshold = 1.0
        elif num_valid > 0:
            prob = input_prob[:, valid_flag]
            pred = prob[label, np.arange(len(label), dtype=np.int32)]
            threshold = self.thresh
            if min_kept > 0:
                k_th = min(len(pred), min_kept) - 1
                new_array = np.partition(pred, k_th)
                new_threshold = new_array[k_th]
                if new_threshold > self.thresh:
                    threshold = new_threshold
        return threshold

    def _mask_threshold(self,valid_mask,prob,target):

        b,c,h,w = prob.shape

        prob = (prob.transpose(0,1)).reshape(c,-1)
        prob = prob.masked_fill_(~valid_mask,1)

        mask_prob = prob[target, torch.arange(len(target),dtype=torch.long)]
        threshold = self.thresh

        if self.min_kept > 0:
            _, index = mask_prob.sort()
            threshold_index = index[min(len(index),self.min_kept) - 1]
            if mask_prob[threshold_index] > self.thresh:
                threshold = mask_prob[threshold_index]
            kept_mask = mask_prob.le(threshold)
            target = target * kept_mask.long()
            valid_mask = valid_mask * kept_mask

        return valid_mask


    def forward(self, input_list, target):
        # input (batch,n_classes,H,W)
        # target (batch,H,W)

        if not torch.is_tensor(input_list):
            input,auxor = input_list
            auxor_prob = F.softmax(auxor, dim=1)
        else:
            input = input_list
            auxor = None

        b,c,h,w = input.shape

        input_prob = F.softmax(input, dim=1)
        pred = input_prob.argmax(1)

        target = target.view(-1)
        valid_mask = target.ne(self.ignore_index)
        valid_mask_aux = valid_mask.clone()
        num_valid = valid_mask.sum()

        if num_valid > 0:
            valid_mask = self._mask_threshold(valid_mask,input_prob,target)
            valid_mask_aux = self._mask_threshold(valid_mask_aux,auxor_prob,target)


        target_prob = target.masked_fill_(~valid_mask, self.ignore_index)
        target_prob = target.view(b, h, w)

        target_aux = target.masked_fill_(~valid_mask_aux, self.ignore_index)
        target_aux = target_aux.view(b,h,w)

        idex = (pred != target_prob).view(-1)

        #calculate ground truth counts
        gt_counter = torch.ones((self.n_classes,)).cuda()
        gt_idx, gt_count = torch.unique(target_prob,return_counts=True)

        # map ignored label to an exisiting one
        gt_count_copy = gt_count.clone()
        gt_count[gt_idx==self.ignore_index] = gt_count_copy[1]
        gt_idx[gt_idx==self.ignore_index] = 1
        gt_counter[gt_idx] = gt_count.float()


        #calculate false negative counts
        fn_counter = torch.ones((self.n_classes)).cuda()
        fn = target_prob.view(-1)[idex]
        fn_idx, fn_count = torch.unique(fn,return_counts=True)

        # map ignored label to an exisiting one
        fn_count_copy = fn_count.clone()
        fn_count[fn_idx==self.ignore_index] = fn_count_copy[1]
        fn_idx[fn_idx==self.ignore_index] = 1
        fn_counter[fn_idx] = fn_count.float()


        gt_pct = gt_counter / torch.sum(gt_counter)
        gt_pct = torch.where(gt_pct==0,torch.tensor(0.0).to(gt_pct.device), (torch.tensor(1.0).to(gt_pct.device) / gt_pct))

        weight = self.alpha * fn_counter / gt_counter

        weight = weight * torch.log(gt_pct)

        CE = F.cross_entropy(input_prob, target_prob, reduction='none',ignore_index=self.ignore_index)
        new_target_prob = torch.where(target_prob == self.ignore_index, torch.tensor(0).to(target_prob.device), target_prob)

        # Compute OHEM auxiliary loss for hard examples
        if auxor is not None:
            pred_aux = auxor_prob.argmax(1)
            idex = (pred_aux != target_aux).view(-1)

            #calculate ground truth counts
            gt_counter = torch.ones((self.n_classes,)).cuda()
            gt_idx, gt_count = torch.unique(target_aux,return_counts=True)

            # map ignored label to an exisiting one
            gt_count_copy = gt_count.clone()
            gt_count[gt_idx==self.ignore_index] = gt_count_copy[1]
            gt_idx[gt_idx==self.ignore_index] = 1
            gt_counter[gt_idx] = gt_count.float()

            #calculate false negative counts
            fn_counter = torch.ones((self.n_classes)).cuda()
            fn = target_aux.view(-1)[idex]
            fn_idx, fn_count = torch.unique(fn,return_counts=True)

            # map ignored label to an exisiting one
            fn_count_copy = fn_count.clone()
            fn_count[fn_idx==self.ignore_index] = fn_count_copy[1]
            fn_idx[fn_idx==self.ignore_index] = 1
            fn_counter[fn_idx] = fn_count.float()

            weight_aux = self.alpha * fn_counter / gt_counter

            loss_ohem = F.cross_entropy(auxor_prob,target_aux,reduction='none',ignore_index=self.ignore_index)
            new_target_aux = torch.where(target_aux == self.ignore_index, torch.tensor(0).to(target_aux.device), target_aux)

            # Compute mean of OHEM auxiliary loss
            loss_ohem = weight_aux[new_target_aux]*loss_ohem
            loss_ohem_mean = loss_ohem.mean()

        # Compute mean of regular Cross Entropy Loss for all examples
        loss_ce = weight[new_target_prob] * CE
        loss_ce_mean = loss_ce.mean()

        # Combine regular Cross Entropy Loss and OHEM auxiliary loss
        if auxor is not None:
            loss = loss_ce_mean + 0.4*loss_ohem_mean
        else:
            loss = loss_ce_mean
        # loss =  weight[new_target] * CE

        # print(f'Loss CE: {loss_ce_mean}')
        # print(f'Loss Ohem: {loss_ohem_mean}')
        # print(f'Loss Total: {loss}')
        # print(f'Weight Vector: {weight}')
        # print('----------------------------------------------------------------------------------------------')

        return loss#.mean()




class Criterion(nn.Module):
    def __init__(self, aux_weight, ignore_index=255, use_weight=False):
        super(Criterion, self).__init__()
        self._aux_weight = aux_weight
        self._ignore_index = ignore_index
        self.use_weight = use_weight
        if not use_weight:
            self._criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
        else:
            weights = torch.FloatTensor(
                [
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                ]
            ).cuda()
            self._criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
            self._criterion1 = nn.CrossEntropyLoss(
                ignore_index=ignore_index, weight=weights
            )

    def forward(self, preds, target):
        h, w = target.size(1), target.size(2)
        if self._aux_weight > 0:  # require aux loss
            main_pred, aux_pred = preds
            main_h, main_w = main_pred.size(2), main_pred.size(3)
            aux_h, aux_w = aux_pred.size(2), aux_pred.size(3)
            assert (
                len(preds) == 2
                and main_h == aux_h
                and main_w == aux_w
                and main_h == h
                and main_w == w
            )
            if self.use_weight:
                loss1 = self._criterion(main_pred, target) + self._criterion1(
                    main_pred, target
                )
            else:
                loss1 = self._criterion(main_pred, target)
            loss2 = self._criterion(aux_pred, target)
            loss = loss1 + self._aux_weight * loss2
        else:
            pred_h, pred_w = preds.size(2), preds.size(3)
            assert pred_h == h and pred_w == w
            loss = self._criterion(preds, target)
        return loss


class CriterionOhem(nn.Module):
    def __init__(
        self,
        aux_weight,
        thresh=0.7,
        min_kept=100000,
        ignore_index=255,
        use_weight=False,
        smooth=0.0,
    ):
        super(CriterionOhem, self).__init__()
        self._aux_weight = aux_weight
        self._criterion1 = OhemCrossEntropy2dTensor(
            ignore_index, thresh, min_kept, smooth, use_weight,
        )
        self._criterion2 = OhemCrossEntropy2dTensor(ignore_index, thresh, min_kept)

    def forward(self, preds, target):
        h, w = target.size(1), target.size(2)
        if self._aux_weight > 0:  # require aux loss
            main_pred, aux_pred = preds
            main_h, main_w = main_pred.size(2), main_pred.size(3)
            aux_h, aux_w = aux_pred.size(2), aux_pred.size(3)
            assert (
                len(preds) == 2
                and main_h == aux_h
                and main_w == aux_w
                and main_h == h
                and main_w == w
            )

            loss1 = self._criterion1(main_pred, target)
            loss2 = self._criterion2(aux_pred, target)

            loss = loss1 + self._aux_weight * loss2
        else:
            main_pred = preds#, aux_pred = preds Not sure what's going on here!
            pred_h, pred_w = main_pred.size(2), main_pred.size(3)
            assert pred_h == h and pred_w == w
            loss = self._criterion1(main_pred, target)
        return loss

class DiceLoss(nn.Module):
    def __init__(self, num_classes):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, inputs, targets):
        # Convert one-hot encoded targets to class indices
        # _, targets = targets.max(dim=1)
        # print(inputs.shape)
        # print(targets.shape)
        inputs = F.softmax(inputs, dim=1)

        # Initialize an empty tensor to store the per-class Dice scores
        dice_per_class = torch.zeros(self.num_classes-1, dtype=torch.float, device=inputs.device)

        for class_idx in range(1,self.num_classes):
            # Binary mask for the current class
            class_mask = (targets == class_idx).float()

            # Flatten predictions and targets for the current class
            class_input = inputs[:, class_idx].reshape(-1)
            class_target = class_mask.reshape(-1)

            # Calculate the intersection and union of predictions and targets
            intersection = torch.sum(class_input * class_target)
            union = torch.sum(class_input) + torch.sum(class_target)

            # Calculate the Dice score for the current class
            dice = (2.0 * intersection+1e-7) / (union + 1e-7)  # Add a small constant to avoid division by zero

            # Store the Dice score for the current class
            dice_per_class[class_idx-1] = dice

        # Calculate the average Dice score across all classes
        mean_dice = torch.mean(dice_per_class)

        # Calculate the Dice loss as 1 - mean_dice
        dice_loss = 1.0 - mean_dice

        return dice_loss



class OhemCrossEntropy2d(nn.Module):
    def __init__(self, ignore_label=255, thresh=0.7, min_kept=100000, factor=8):
        super(OhemCrossEntropy2d, self).__init__()
        self.ignore_label = ignore_label
        self.thresh = float(thresh)
        self.min_kept = int(min_kept)
        self.factor = factor
        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=ignore_label)

    def find_threshold(self, np_predict, np_target):
        # downsample 1/8
        factor = self.factor
        predict = nd.zoom(np_predict, (1.0, 1.0, 1.0 / factor, 1.0 / factor), order=1)
        target = nd.zoom(np_target, (1.0, 1.0 / factor, 1.0 / factor), order=0)

        n, c, h, w = predict.shape
        min_kept = self.min_kept // (
            factor * factor
        )  # int(self.min_kept_ratio * n * h * w)

        input_label = target.ravel().astype(np.int32)
        input_prob = np.rollaxis(predict, 1).reshape((c, -1))

        valid_flag = input_label != self.ignore_label
        valid_inds = np.where(valid_flag)[0]
        label = input_label[valid_flag]
        num_valid = valid_flag.sum()

        if min_kept >= num_valid:
            threshold = 1.0
        elif num_valid > 0:
            prob = input_prob[:, valid_flag]
            pred = prob[label, np.arange(len(label), dtype=np.int32)]
            threshold = self.thresh
            if min_kept > 0:
                k_th = min(len(pred), min_kept) - 1
                new_array = np.partition(pred, k_th)
                new_threshold = new_array[k_th]
                if new_threshold > self.thresh:
                    threshold = new_threshold
        return threshold

    def generate_new_target(self, predict, target):
        np_predict = predict.data.cpu().numpy()
        np_target = target.data.cpu().numpy()
        n, c, h, w = np_predict.shape

        threshold = self.find_threshold(np_predict, np_target)

        input_label = np_target.ravel().astype(np.int32)
        input_prob = np.rollaxis(np_predict, 1).reshape((c, -1))

        valid_flag = input_label != self.ignore_label
        valid_inds = np.where(valid_flag)[0]
        label = input_label[valid_flag]
        num_valid = valid_flag.sum()

        if num_valid > 0:
            prob = input_prob[:, valid_flag]
            pred = prob[label, np.arange(len(label), dtype=np.int32)]
            kept_flag = pred <= threshold
            valid_inds = valid_inds[kept_flag]

        label = input_label[valid_inds].copy()
        input_label.fill(self.ignore_label)
        input_label[valid_inds] = label
        new_target = (
            torch.from_numpy(input_label.reshape(target.size()))
            .long()
            .cuda(target.get_device())
        )

        return new_target

    def forward(self, predict, target, weight=None):
        """
        Args:
            predict:(n, c, h, w)
            target:(n, h, w)
            weight (Tensor, optional): a manual rescaling weight given to each class.
                                       If given, has to be a Tensor of size "nclasses"
        """
        assert not target.requires_grad

        input_prob = F.softmax(predict, 1)
        target = self.generate_new_target(input_prob, target)
        return self.criterion(predict, target)


class OhemCrossEntropy2dTensor(nn.Module):
    """
    Ohem Cross Entropy Tensor Version
    """

    def __init__(
        self, ignore_index=255, thresh=0.7, min_kept=256, smooth=0.0, use_weight=False, reduce=False
    ):
        super(OhemCrossEntropy2dTensor, self).__init__()
        self.ignore_index = ignore_index
        self.thresh = float(thresh)
        self.min_kept = int(min_kept)
        self.smooth = float(smooth)
        if use_weight:
            weight = torch.FloatTensor(
                [
                    0.2,
                    2.0,
                    2.0,
                    1.8,
                    1.1,
                    2.0,
                    1.1,
                    2.0,
                    1.1,
                    2.0,
                    1.1,
                ]
                # [
                # 0.2,
                # 2.0,
                # 2.0,
                # 2.0,
                # 2.0,
                # 0.4,
                # ]
            ).cuda()
            #FROZEN = [0.2,1.5,1.5,1.1,1.1,2.0,1.1,1.1,1.1,2.0,1.1]
            # weight = torch.FloatTensor(
            #    [0.4762, 0.5, 0.4762, 1.4286, 1.1111, 0.4762, 0.8333, 0.5, 0.5, 0.8333, 0.5263, 0.5882,
            #    1.4286, 0.5, 3.3333,5.0, 10.0, 2.5, 0.8333]).cuda()
            self.criterion = torch.nn.CrossEntropyLoss(
                reduction="mean", weight=weight, ignore_index=ignore_index#,label_smoothing=smooth
            )
        elif reduce:
            self.criterion = torch.nn.CrossEntropyLoss(
                reduction="none", ignore_index=ignore_index
            )
        else:
            self.criterion = torch.nn.CrossEntropyLoss(
                reduction="mean", ignore_index=ignore_index
            )

    def forward(self, pred, target):
        b, c, h, w = pred.size()
        target = target.view(-1)
        valid_mask = target.ne(self.ignore_index)
        target = target * valid_mask.long()
        num_valid = valid_mask.sum()

        prob = F.softmax(pred, dim=1)
        prob = (prob.transpose(0, 1)).reshape(c, -1)

        if self.min_kept > num_valid:
            print('Labels: {}'.format(num_valid))#
            exit()
            pass

        elif num_valid > 0:
            prob = prob.masked_fill_(~valid_mask, 1)
            mask_prob = prob[target, torch.arange(len(target), dtype=torch.long)]
            threshold = self.thresh
            if self.min_kept > 0:
                _, index = mask_prob.sort()
                threshold_index = index[min(len(index), self.min_kept) - 1]
                if mask_prob[threshold_index] > self.thresh:
                    threshold = mask_prob[threshold_index]
                kept_mask = mask_prob.le(threshold)
                target = target * kept_mask.long()
                valid_mask = valid_mask * kept_mask

        target = target.masked_fill_(~valid_mask, self.ignore_index)
        target = target.view(b, h, w)

        #Smoothing doesn't work because the labels are not in one-hot format!
        #THIS IS WHY IT FAILS I GUESS

        return self.criterion(pred, target)


##################
class Mask2FormerHungarianMatcher(nn.Module):
    """This class computes an assignment between the labels and the predictions of the network.

    For efficiency reasons, the labels don't include the no_object. Because of this, in general, there are more
    predictions than labels. In this case, we do a 1-to-1 matching of the best predictions, while the others are
    un-matched (and thus treated as non-objects).
    """

    def __init__(
        self, cost_class: float = 1.0, cost_mask: float = 1.0, cost_dice: float = 1.0, num_points: int = 12544
    ):
        """Creates the matcher

        Params:
            cost_class (`float`, *optional*, defaults to 1.0):
                Relative weight of the classification error in the matching cost.
            cost_mask (`float`, *optional*,  defaults to 1.0):
                This is the relative weight of the focal loss of the binary mask in the matching cost.
            cost_dice (`float`, *optional*, defaults to 1.0):
                This is the relative weight of the dice loss of the binary mask in the matching cost.
            num_points (`int`, *optional*, defaults to 12544):
                No. of points to sample on which the mask loss will be calculated. The same set of K points are
                uniformly sampled for all prediction and ground truth masks to construct the cost matrix for bipartite
                matching.
        """
        super().__init__()
        if cost_class == 0 and cost_mask == 0 and cost_dice == 0:
            raise ValueError("All costs cant be 0")

        self.num_points = num_points
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def forward(
        self,
        masks_queries_logits: torch.Tensor,
        class_queries_logits: torch.Tensor,
        mask_labels: torch.Tensor,
        class_labels: torch.Tensor,
    ) -> List[Tuple[Tensor]]:
        """
        Params:
            masks_queries_logits (`torch.Tensor`):
                A tensor of dim `batch_size, num_queries, num_labels` with the classification logits.
            class_queries_logits (`torch.Tensor`):
                A tensor of dim `batch_size, num_queries, height, width` with the predicted masks.
            class_labels (`torch.Tensor`):
                A tensor of dim `num_target_boxes` (where num_target_boxes is the number of ground-truth objects in the
                target) containing the class labels.
            mask_labels (`torch.Tensor`):
                A tensor of dim `num_target_boxes, height, width` containing the target masks.

        Returns:
            matched_indices (`List[Tuple[Tensor]]`): A list of size batch_size, containing tuples of (index_i, index_j)
            where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected labels (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes).
        """
        indices: List[Tuple[np.array]] = []

        # iterate through batch size
        batch_size = masks_queries_logits.shape[0]
        for i in range(batch_size):
            pred_probs = class_queries_logits[i].softmax(-1)
            pred_mask = masks_queries_logits[i]

            # Compute the classification cost. Contrary to the loss, we don't use the NLL, but approximate it in 1 - proba[target class]. The 1 is a constant that doesn't change the matching, it can be ommitted.
            cost_class = -pred_probs[:, class_labels[i]]
            target_mask = mask_labels[i].to(pred_mask)
            target_mask = target_mask[:, None]
            pred_mask = pred_mask[:, None]

            # Sample ground truth and predicted masks
            point_coordinates = torch.rand(1, self.num_points, 2, device=pred_mask.device)

            target_coordinates = point_coordinates.repeat(target_mask.shape[0], 1, 1)
            target_mask = sample_point(target_mask, target_coordinates, align_corners=False).squeeze(1)

            pred_coordinates = point_coordinates.repeat(pred_mask.shape[0], 1, 1)
            pred_mask = sample_point(pred_mask, pred_coordinates, align_corners=False).squeeze(1)

            # compute the cross entropy loss between each mask pairs -> shape (num_queries, num_labels)
            cost_mask = pair_wise_sigmoid_cross_entropy_loss(pred_mask, target_mask)
            # Compute the dice loss betwen each mask pairs -> shape (num_queries, num_labels)
            cost_dice = pair_wise_dice_loss(pred_mask, target_mask)
            # final cost matrix
            cost_matrix = self.cost_mask * cost_mask + self.cost_class * cost_class + self.cost_dice * cost_dice
            # eliminate infinite values in cost_matrix to avoid the error ``ValueError: cost matrix is infeasible``
            cost_matrix = torch.minimum(cost_matrix, torch.tensor(1e10))
            cost_matrix = torch.maximum(cost_matrix, torch.tensor(-1e10))
            # do the assigmented using the hungarian algorithm in scipy
            assigned_indices: Tuple[np.array] = linear_sum_assignment(cost_matrix.cpu())
            indices.append(assigned_indices)

        # It could be stacked in one tensor
        matched_indices = [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices
        ]
        return matched_indices

####
#sample_point
def sample_point(
    input_features: torch.Tensor, point_coordinates: torch.Tensor, add_dim=False, **kwargs
) -> torch.Tensor:
    """
    A wrapper around `torch.nn.functional.grid_sample` to support 3D point_coordinates tensors.

    Args:
        input_features (`torch.Tensor` of shape (batch_size, channels, height, width)):
            A tensor that contains features map on a height * width grid
        point_coordinates (`torch.Tensor` of shape (batch_size, num_points, 2) or (batch_size, grid_height, grid_width,:
        2)):
            A tensor that contains [0, 1] * [0, 1] normalized point coordinates
        add_dim (`bool`):
            boolean value to keep track of added dimension

    Returns:
        point_features (`torch.Tensor` of shape (batch_size, channels, num_points) or (batch_size, channels,
        height_grid, width_grid):
            A tensor that contains features for points in `point_coordinates`.
    """
    if point_coordinates.dim() == 3:
        add_dim = True
        point_coordinates = point_coordinates.unsqueeze(2)

    # use nn.function.grid_sample to get features for points in `point_coordinates` via bilinear interpolation
    point_features = torch.nn.functional.grid_sample(input_features, 2.0 * point_coordinates - 1.0, **kwargs)
    if add_dim:
        point_features = point_features.squeeze(3)

    return point_features
#pair_wise_sigmoid_cross_entropy_loss
def sigmoid_cross_entropy_loss(inputs: torch.Tensor, labels: torch.Tensor, num_masks: int) -> torch.Tensor:
    r"""
    Args:
        inputs (`torch.Tensor`):
            A float tensor of arbitrary shape.
        labels (`torch.Tensor`):
            A tensor with the same shape as inputs. Stores the binary classification labels for each element in inputs
            (0 for the negative class and 1 for the positive class).

    Returns:
        loss (`torch.Tensor`): The computed loss.
    """
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    cross_entropy_loss = criterion(inputs, labels)

    loss = cross_entropy_loss.mean(1).sum() / num_masks
    return loss



def pair_wise_sigmoid_cross_entropy_loss(inputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    r"""
    A pair wise version of the cross entropy loss, see `sigmoid_cross_entropy_loss` for usage.

    Args:
        inputs (`torch.Tensor`):
            A tensor representing a mask.
        labels (`torch.Tensor`):
            A tensor with the same shape as inputs. Stores the binary classification labels for each element in inputs
            (0 for the negative class and 1 for the positive class).

    Returns:
        loss (`torch.Tensor`): The computed loss between each pairs.
    """

    height_and_width = inputs.shape[1]

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    cross_entropy_loss_pos = criterion(inputs, torch.ones_like(inputs))
    cross_entropy_loss_neg = criterion(inputs, torch.zeros_like(inputs))

    loss_pos = torch.matmul(cross_entropy_loss_pos / height_and_width, labels.T)
    loss_neg = torch.matmul(cross_entropy_loss_neg / height_and_width, (1 - labels).T)
    loss = loss_pos + loss_neg
    return loss
#pair_wise_dice_loss
def dice_loss(inputs: Tensor, labels: Tensor, num_masks: int) -> Tensor:
    r"""
    Compute the DICE loss, similar to generalized IOU for masks as follows:

    $$ \mathcal{L}_{\text{dice}(x, y) = 1 - \frac{2 * x \cap y }{x \cup y + 1}} $$

    In practice, since `labels` is a binary mask, (only 0s and 1s), dice can be computed as follow

    $$ \mathcal{L}_{\text{dice}(x, y) = 1 - \frac{2 * x * y }{x + y + 1}} $$

    Args:
        inputs (`torch.Tensor`):
            A tensor representing a mask.
        labels (`torch.Tensor`):
            A tensor with the same shape as inputs. Stores the binary classification labels for each element in inputs
            (0 for the negative class and 1 for the positive class).
        num_masks (`int`):
            The number of masks present in the current batch, used for normalization.

    Returns:
        `torch.Tensor`: The computed loss.
    """
    probs = inputs.sigmoid().flatten(1)
    numerator = 2 * (probs * labels).sum(-1)
    denominator = probs.sum(-1) + labels.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    loss = loss.sum() / num_masks
    return loss


def pair_wise_dice_loss(inputs: Tensor, labels: Tensor) -> Tensor:
    """
    A pair wise version of the dice loss, see `dice_loss` for usage.

    Args:
        inputs (`torch.Tensor`):
            A tensor representing a mask
        labels (`torch.Tensor`):
            A tensor with the same shape as inputs. Stores the binary classification labels for each element in inputs
            (0 for the negative class and 1 for the positive class).

    Returns:
        `torch.Tensor`: The computed loss between each pairs.
    """
    inputs = inputs.sigmoid().flatten(1)
    numerator = 2 * torch.matmul(inputs, labels.T)
    # using broadcasting to get a [num_queries, NUM_CLASSES] matrix
    denominator = inputs.sum(-1)[:, None] + labels.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss



# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # #  2. calculate MIOU for each instance
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
class meanIOU:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.hist = np.zeros((num_classes, num_classes))
        self.lst_num_per_cls = np.zeros((num_classes,))

    def _fast_hist(self, label_pred, label_true):
        mask = (label_true >= 0) & (label_true < self.num_classes)
        hist = np.bincount(
            self.num_classes * label_true[mask].astype(int) +
            label_pred[mask], minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)
        return hist

    def _get_num_per_class(self, label_true):
        res = []
        for i in range(0, self.num_classes):
            res.append((label_true==i).sum())
        return np.array(res)

    def add_batch(self, predictions, gts):
        for lp, lt in zip(predictions, gts):
            self.hist += self._fast_hist(lp.flatten(), lt.flatten())
            self.lst_num_per_cls += self._get_num_per_class(lt.flatten())

    def evaluate(self, flag_cls_weight=False, flag_ignore_background=False):
        iu = np.diag(self.hist) / (self.hist.sum(axis=1) + self.hist.sum(axis=0) - np.diag(self.hist))
        if flag_cls_weight:
            if flag_ignore_background:
                tmp_weight = self.lst_num_per_cls
                tmp_weight[0] = 0
                tmp_weight = tmp_weight / (tmp_weight.sum())
            else:
                tmp_weight = self.lst_num_per_cls / (self.lst_num_per_cls.sum())
            return iu, np.nansum(iu * tmp_weight)
        else:
            return iu, np.nanmean(iu)


def obtain_meanIOU_for_each_instance_in_batch(m_pred, m_gt, num_cls, flag_weight=False, flag_ignore_bg=False):
    assert m_pred.shape == m_gt.shape
    res_miou = []
    if len(m_pred.shape) == 3:
        for each_i in range(len(m_pred)):
            tmp_metric = meanIOU(num_cls)
            tmp_metric.add_batch(m_pred[each_i], m_gt[each_i])
            res_miou.append(tmp_metric.evaluate(flag_cls_weight=flag_weight, flag_ignore_background=flag_ignore_bg )[-1])
    else:
        raise ValueError
    # return np.array(res_miou)
    return np.array(res_miou, dtype=np.float32)


def obtain_meanIOU_for_each_instance_in_batch_old(m_pred, m_gt, num_cls):
    assert m_pred.shape == m_gt.shape
    res_miou = []
    if len(m_pred.shape) == 3:
        for each_i in range(len(m_pred)):
            tmp_metric = meanIOU(num_cls)
            tmp_metric.add_batch(m_pred[each_i], m_gt[each_i])
            res_miou.append(tmp_metric.evaluate()[-1])
            del tmp_metric
    else:
        raise ValueError
    # return np.array(res_miou)
    return np.array(res_miou, dtype=np.float32)


def compute_ulb_hardness_miou(current_pred,  teacher_pred, num_class,
            flag_using_cls_weighted_iou=True,
            flag_ignoring_background=True):

    hardness_tea = obtain_meanIOU_for_each_instance_in_batch(current_pred.cpu().numpy(), teacher_pred.cpu().numpy(),
                num_class, flag_weight=flag_using_cls_weighted_iou,
                flag_ignore_bg=flag_ignoring_background)
    hardness_stu = obtain_meanIOU_for_each_instance_in_batch(teacher_pred.cpu().numpy(), current_pred.cpu().numpy(),
                num_class, flag_weight=flag_using_cls_weighted_iou,
                flag_ignore_bg=flag_ignoring_background)
    # if flag_ignoring_background:
    #     hardness_tea[hardness_tea<0.002] = 1.0
    #     hardness_stu[hardness_stu<0.002] = 1.0

    return hardness_tea, hardness_stu

def compute_ulb_hardness_all(stu_outputs, tea_outputs, thresh=0.95,
            flag_using_cls_weighted_iou=True,
            flag_ignoring_background=True):
    batch_size, num_class, h, w = stu_outputs.shape

    with torch.no_grad():
        prob_stu = torch.softmax(stu_outputs.detach(), dim=1)
        prob_tea = torch.softmax(tea_outputs.detach(), dim=1)

        max_prob_stu, pred_labl_stu = torch.max(prob_stu, dim=1)
        max_prob_tea, pred_labl_tea = torch.max(prob_tea, dim=1)

        # hardness 1: iou
        hardness_iou_tea, hardness_iou_stu = compute_ulb_hardness_miou(pred_labl_stu, pred_labl_tea, num_class,
            flag_using_cls_weighted_iou=flag_using_cls_weighted_iou,
            flag_ignoring_background=flag_ignoring_background)

        hardness_iou_tea = torch.from_numpy(hardness_iou_tea).cuda()
        hardness_iou_stu = torch.from_numpy(hardness_iou_stu).cuda()

        # hardness 2: high-ratio
        hardness_ratio_tea = max_prob_tea.ge(thresh).float().mean(dim=[1,2])
        hardness_ratio_stu = max_prob_stu.ge(thresh).float().mean(dim=[1,2])

# =================================================================================================================================================================
        # orginal
        hardness_v1 = (hardness_iou_tea * hardness_ratio_tea + hardness_iou_stu * hardness_ratio_stu)/ 2
        # test new
        # hardness_v1 = (hardness_ratio_tea + hardness_ratio_stu)/ 2
# =================================================================================================================================================================
        tmp_ratio = hardness_ratio_tea + hardness_ratio_stu
        hardness_v2 =  (hardness_ratio_tea / tmp_ratio) * hardness_iou_tea + (hardness_ratio_stu / tmp_ratio) * hardness_iou_stu


    return hardness_v1, hardness_v2, hardness_ratio_stu

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # #  3. calculate unsupervised loss
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def compute_unsupervised_loss_by_flexible(predict, target, logits, thresh=0.9, hardness_tensor=None):
    batch_size, num_class, h, w = predict.shape

    target = target.view(-1)

    valid_mask = target.ne(255) & target.ne(0)
    zeros_mask = (target==0)

    mean_confidence = torch.mean(logits.view(-1)[valid_mask])
    threshold = mean_confidence

    prob = predict
    prob = (prob.transpose(0, 1)).reshape(num_class, -1)
    # prob = prob.view(-1)

    prob = prob.masked_fill_(~valid_mask, 0)
    min_kept = int(0.75*torch.sum(valid_mask))

    mask_prob = prob[target, torch.arange(len(target), dtype=torch.long)]
    _, index = mask_prob.sort()

    threshold_index = index[(min(len(index), min_kept) - 1)]

    kept_mask = mask_prob.ge(threshold)
    thresh_mask = logits.view(-1).ge(thresh).bool() * (target != 255).bool()

    if mask_prob[threshold_index] < thresh:
        thresh = mask_prob[threshold_index]

    target = target * kept_mask.long()
    valid_mask = valid_mask * kept_mask

    valid_mask = valid_mask | thresh_mask

    target[~valid_mask] = 255
    target = target.view(batch_size, h, w)

    valid_pct = torch.sum(valid_mask)
    all_pct = batch_size * h * w
    #
    # print(f'Thresh pct: {torch.sum(thresh_mask) / all_pct}')
    # print(f'Final pct: {valid_pct / all_pct}')

    weight = torch.FloatTensor(
        [
            0.2,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
        ]
    ).cuda()

    # ttt,ccc = torch.unique(target,return_counts=True)
    # confs = [torch.mean(logits[target==x]) for x in ttt]

    # def focal_loss(logits, targets, weight=None, alpha=0.25, gamma=2.0):
    #     probs = F.softmax(logits, dim=1)
    #     probs = probs.gather(1, targets.unsqueeze(1)).squeeze()
    #     focal_term = (1 - probs) ** gamma
    #     ce_loss = -torch.log(probs)
    #     loss = alpha * focal_term * ce_loss
    #     if weight is not None:
    #         loss = loss * weight
    #     return loss.mean()
    # smoothed_labels = (1 - epsilon) * hard_labels + epsilon / num_classes

    loss = F.cross_entropy(predict, target, weight = weight,ignore_index=255, reduction="none")

    if hardness_tensor is None:
        return loss.mean()

    loss = loss.mean(dim=[1,2])

    assert loss.shape == hardness_tensor.shape, "wrong hardness calculation!"
    loss *= hardness_tensor
    return loss.mean()




def compute_unsupervised_loss_by_threshold(predict, target, logits, thresh=0.95, hardness_tensor=None):
    batch_size, num_class, h, w = predict.shape

    thresh_mask = logits.ge(thresh).bool() * (target != 255).bool()
    target[~thresh_mask] = 255

    weight = torch.FloatTensor(
        [
            0.2,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
        ]
    ).cuda()

    # ttt,ccc = torch.unique(target,return_counts=True)
    # confs = [torch.mean(logits[target==x]) for x in ttt]

    loss = F.cross_entropy(predict, target, weight = None,ignore_index=255, reduction="none")

    if hardness_tensor is None:
        return loss.mean()

    loss = loss.mean(dim=[1,2])

    assert loss.shape == hardness_tensor.shape, "wrong hardness calculation!"
    loss *= hardness_tensor
    return loss.mean()


class DomainContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(DomainContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, domain_labels):
        # Normalize the feature representations
        #FIGURE OUT THE SHAPE OF THESE FEATURES FIRST
        #p = exponent in normalization, dim = which dimension to normalize over
        # features = torch.transpose(features, 0, 2)
        features_normalized = torch.nn.functional.normalize(features, p=2, dim=1)

        # Compute cosine similarity matrix
        similarity_matrix = torch.matmul(features_normalized, features_normalized.T)

        #domain labels should be a 0-D tensor of shape [batch_size,]
        # Create mask to filter out same-domain and diagonal entries
        mask = torch.eye(features.size(0)).bool().to(features.device)
        same_domain_mask = (domain_labels.unsqueeze(1) == domain_labels.unsqueeze(0)).bool().to(features.device)#bool()
        mask = mask | same_domain_mask
        # mask = torch.mul(mask,same_domain_mask).bool()

        # Compute log-likelihood loss using contrastive loss

        exponential_similarity = torch.exp(torch.true_divide(similarity_matrix, self.temperature)).clone()
        # exponential_similarity = torch.exp((similarity_matrix - similarity_matrix.max()) / self.temperature)

        contrastive_loss = exponential_similarity.masked_fill_(mask, 0)

        instance_sum = contrastive_loss.sum(1)

        loss = -torch.log(contrastive_loss / instance_sum.view(-1,1)).sum(1).mean()
        # contrastive_loss = torch.log(contrastive_loss.sum(1) / contrastive_loss.size(1))


        return loss

class MMD_squared(nn.Module):
    def __init__(self, kernel='rbf', bandwidth=1.0):
        super(MMD_squared, self).__init__()
        self.kernel = kernel
        self.bandwidth = bandwidth
    def forward(self, source_features, target_features):
        source_features = torch.nn.functional.normalize(source_features, p=2, dim=1)
        target_features = torch.nn.functional.normalize(target_features, p=2, dim=1)
        source_norm = torch.sum(source_features, dim=1)
        target_norm = torch.sum(target_features, dim=1)


        ST = torch.mm(source_features,target_features.t())
        distances = source_norm.view(-1,1) - 2 * ST + target_norm.view(1,-1)
        kernel_matrix = torch.exp(-distances / (2.0*self.bandwidth**2))
        mmd = torch.mean(kernel_matrix)

        return mmd

class NTXent(nn.Module):
    # adapted from https://github.com/clabrugere/pytorch-scarf/blob/master/scarf/loss.py but rewrite the loss to avoid
    # explicit log(exp(.)) and log(sum(exp(.))) operations to improve numerical stability.
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature


    def forward(self, z1, z2):
        loss = torch.tensor(0.0).cuda()

        batch_size = z1[0].shape[0]

        for i in range(len(z1)):
            if i < 3:
                continue

            z_1 = F.adaptive_avg_pool2d(z1[i],(1, 1)).view(batch_size,-1)
            z_2 = F.adaptive_avg_pool2d(z2[i],(1, 1)).view(batch_size,-1)

            distance_matrix = torch.cdist(z_1, z_2, p=2)

            # compute similarities between all the 2N views

            z = torch.cat([z_1, z_2], dim=0)  # (2 * bs, dim_emb)
            similarity = F.cosine_similarity(z[:, None], z[None, :], dim=2) / self.temperature  # (2 * bs, 2 * bs)
            sim_ij = torch.diag(similarity, batch_size)  # (bs,)
            sim_ji = torch.diag(similarity, -batch_size)  # (bs,)

            # positive contains the 2N similarities between two views of the same sample
            positives = torch.cat([sim_ij, sim_ji], dim=0)  # (2 * bs,)

            # negative contains the (2N, 2N - 1) similarities between the view of a sample and all the other views that are
            # not from that same sample
            mask = ~torch.eye(2 * batch_size, 2 * batch_size, dtype=torch.bool).cuda()  # (2 * bs, 2 * bs)
            negatives = similarity[mask].view(2 * batch_size, 2 * batch_size - 1)  # (2 * bs, 2 * bs - 1)

            # the loss can be rewritten as the sum of the alignement loss making the two representations of the same
            # sample closer, and the distribution loss making the representations of different samples farther
            loss_alignement = -torch.mean(positives)
            loss_distribution = torch.mean(torch.logsumexp(negatives, dim=1))
            loss += loss_alignement + loss_distribution

        return loss



class ContrastiveLossNtXent(nn.Module):

    def __init__(self,temperature=0.5):
        super(ContrastiveLossNtXent,self).__init__()
        self.temperature = temperature


    def forward(self,embeddings1,embeddings2):#,labels):
        batch_size = embeddings1[1].shape[0]

        embeddings = torch.cat((embeddings1[1],embeddings2[1]),dim=0)

        labels = torch.cat((torch.tensor(list(range(batch_size))),torch.tensor(list(range(batch_size))))).cuda()

        embeddings,labels = self._clean_data(embeddings,labels)

        # Normalize embeddings
        embeddings = F.adaptive_avg_pool2d(embeddings,(1, 1)).view(batch_size*2,-1)
        embeddings = F.normalize(embeddings, dim=1)

        # Compute cosine similarity matrix
        similarity_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature

        # Create labels for contrastive loss

        labels_matrix = labels.unsqueeze(0) == labels.unsqueeze(1)  # Positive pairs matrix
        labels_matrix = labels_matrix.float()

        labels_matrix = labels_matrix.squeeze()

        # NT-Xent loss
        positive_mask = labels_matrix.fill_diagonal_(0)

        weight_matrix = 0.3*torch.ones_like(labels_matrix)

        #THIS IS TAKING TOO MUCH TIME

        import time

        # target_labels = (1, 2)
        # target_mask = ((labels == target_labels[0]).unsqueeze(1) & (labels == target_labels[1]).unsqueeze(0)) | ((labels == target_labels[1]).unsqueeze(1) & (labels == target_labels[0]).unsqueeze(0))
        # weight_matrix = weight_matrix + target_mask.float()

        exp_sim = torch.exp(similarity_matrix)

        positive_sim = exp_sim * positive_mask
        negative_sim = exp_sim * (1 - labels_matrix) * weight_matrix

        # Sum over all positive and negative similarities
        pos_loss = -torch.log(positive_sim.sum(dim=1) / (positive_sim.sum(dim=1) + negative_sim.sum(dim=1) + 1e-10))

        return pos_loss.mean()

    def _check_nan(self,var):
        if torch.isnan(var).any():
            print(f'Variable: {var}')

    def _clean_data(self,embeddings,labels):
        unq_values, counts = torch.unique(labels,return_counts=True)

        if counts.any() <= 1:

            rem_val = unq_values[counts<=1]
            for val in rem_val:
                valid_indices = (labels != val).squeeze()

                embeddings = embeddings[valid_indices,:]
                labels = labels[valid_indices]

        return embeddings,labels





class MaximumMeanDiscrepancyLoss(nn.Module):
    def __init__(self, kernel='rbf', bandwidths=[0.1,0.4,0.7,1.0]):
        super(MaximumMeanDiscrepancyLoss, self).__init__()
        self.kernel = kernel
        # self.bandwidth = bandwidth
        self.bandwidths = torch.tensor(bandwidths, dtype=torch.float32)

    def rbf_kernel(self, x1, x2):
        pairwise_distance = torch.cdist(x1, x2, p=2)
        kernels = torch.stack([torch.exp(-pairwise_distance / (2 * b)) for b in self.bandwidths], dim=0)
        return kernels.mean(dim=0)

    def linear_kernel(self, x1, x2):
        return torch.mm(x1, x2.t())

    def forward(self, source_features, target_features):
        batch_size_s = source_features.shape[0]
        batch_size_t = target_features.shape[0]
        source_features = torch.nn.functional.normalize(source_features, p=2, dim=1)
        source_features = torch.mean(source_features,(2,3))
        source_features = torch.reshape(source_features,(batch_size_s,-1))
        target_features = torch.nn.functional.normalize(target_features, p=2, dim=1)
        target_features = torch.mean(target_features,(2,3))
        target_features = torch.reshape(target_features,(batch_size_t,-1))


        if self.kernel == 'rbf':
            K_ss = self.rbf_kernel(source_features, source_features)
            K_tt = self.rbf_kernel(target_features, target_features)
            K_st = self.rbf_kernel(source_features, target_features)
        elif self.kernel == 'linear':
            K_ss = self.linear_kernel(source_features, source_features)
            K_tt = self.linear_kernel(target_features, target_features)
            K_st = self.linear_kernel(source_features, target_features)
        elif self.kernel == "multiscale":
            bandwidth_range = [0.2, 0.5, 0.9, 1.3]
            for a in bandwidth_range:
                XX += a**2 * (a**2 + dxx)**-1
                YY += a**2 * (a**2 + dyy)**-1
                XY += a**2 * (a**2 + dxy)**-1
        else:
            raise ValueError("Unsupported kernel type")

        loss = K_ss.mean() + K_tt.mean() - 2 * K_st.mean()

        # print(f'KSS: {K_ss.mean()}, KTT: {K_tt.mean()}, KST: {K_st.mean()}')

        return loss


class InPainting_loss(nn.Module):

    def __init__(self):
        super(InPainting_loss, self).__init__()

        self.criterion = nn.MSELoss()

    def forward(self,preds,masks):

        return self.criterion(preds, masks)

class PerceptualLoss(nn.Module):

    def __init__(self):
        super(PerceptualLoss, self).__init__()
        import torchvision.models as models

        vgg = models.vgg16(pretrained=True).features[:16].eval()  # Use early layers
        vgg = vgg.cuda()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.criterion = nn.L1Loss()

    def forward(self, pred, target):
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        return self.criterion(pred_features, target_features)



def gradient_penalty(D, real, fake):
    alpha = torch.rand(real.size(0), 1, 1, 1).cuda()
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    out = D(interpolated)
    grad = torch.autograd.grad(outputs=out, inputs=interpolated,
                               grad_outputs=torch.ones_like(out),
                               create_graph=True, retain_graph=True)[0]
    penalty = ((grad.norm(2, dim=1) - 1) ** 2).mean()
    return penalty

class RBF(nn.Module):

    def __init__(self, n_kernels=5, mul_factor=2.0, bandwidth=None):
        super().__init__()
        self.bandwidth_multipliers = (mul_factor ** (torch.arange(n_kernels) - n_kernels // 2)).cuda()
        self.bandwidth = bandwidth

    def get_bandwidth(self, L2_distances):
        if self.bandwidth is None:
            n_samples = L2_distances.shape[0]
            return L2_distances.data.sum() / (n_samples ** 2 - n_samples)

        return self.bandwidth

    def forward(self, X):
        L2_distances = torch.cdist(X, X) ** 2

        return torch.exp(-L2_distances[None, ...] / (self.get_bandwidth(L2_distances) * self.bandwidth_multipliers)[:, None, None]).sum(dim=0)


class MMDLoss(nn.Module):

    def __init__(self, kernel=RBF()):
        super().__init__()
        self.kernel = kernel

    def forward(self, X, Y):
        K = self.kernel(torch.vstack([X, Y]))

        X_size = X.shape[0]
        XX = K[:X_size, :X_size].mean()
        XY = K[:X_size, X_size:].mean()
        YY = K[X_size:, X_size:].mean()
        return XX - 2 * XY + YY





#Gimme some space
