"""
Pytorch Implementation of the focal loss taken from
https://github.com/clcarwin/focal_loss_pytorch/blob/master/focalloss.py
Credits : https://github.com/clcarwin

Only modified (by the U-TAE authors) to add the option to ignore a label

what it is for: a normal loss treats every mistake the same. most pixels are easy,
so thousands of tiny easy mistakes can be louder than a few important hard ones.
focal loss turns the volume down on answers the model is already sure about:

    loss = - (1 - p) ** gamma * log(p)        p = probability given to the right answer

    p = 0.9 (easy)   gamma = 2  ->  weight (1 - 0.9)^2 = 0.01   almost silent
    p = 0.2 (hard)   gamma = 2  ->  weight (1 - 0.2)^2 = 0.64   still loud

with gamma = 0 the weight is always 1 and this is plain cross-entropy. PaPsLoss uses it
twice: for the crop of each field (void fields are skipped with ignore_label) and for the
field's shape, where every pixel of the box is "inside the field" or "outside".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


class FocalLoss(nn.Module):
    def __init__(self, gamma=0, alpha=None, size_average=True, ignore_label=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([alpha, 1 - alpha])
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        self.size_average = size_average
        self.ignore_label = ignore_label

    def forward(self, input, target):
        # flatten to one row per prediction: (N, number of classes)
        if input.dim() > 2:
            input = input.view(input.size(0), input.size(1), -1)  # N,C,H,W => N,C,H*W
            input = input.transpose(1, 2)  # N,C,H*W => N,H*W,C
            input = input.contiguous().view(-1, input.size(2))  # N,H*W,C => N*H*W,C
        target = target.view(-1, 1)
        if input.squeeze(1).dim() == 1:
            logpt = torch.sigmoid(input)
            logpt = logpt.view(-1)
        else:
            logpt = F.log_softmax(input, dim=-1)
            # keep only the log-probability of the right answer in each row
            logpt = logpt.gather(1, target)
            logpt = logpt.view(-1)
        # pt is only used as a weight, so no gradient flows through it
        pt = Variable(logpt.data.exp())

        if self.alpha is not None:
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha.gather(0, target.data.view(-1))
            logpt = logpt * Variable(at)

        loss = -1 * (1 - pt) ** self.gamma * logpt
        if self.ignore_label is not None:
            loss = loss[target[:, 0] != self.ignore_label]
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()
