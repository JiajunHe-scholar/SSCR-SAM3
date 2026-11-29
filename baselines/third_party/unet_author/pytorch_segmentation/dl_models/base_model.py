"""Inference compatibility extraction from GPLv3-or-later fra-wa source.
Only BaseModel.__init__ is retained verbatim. Training/UI/filter-plot helpers
are omitted to remove Django, cv2 and matplotlib imports. Network forward,
parameter keys, normalization and numerical layers are not changed.
"""
import torch


class BaseModel(torch.nn.Module):
    def __init__(self, in_channels, num_classes):
        super(BaseModel, self).__init__()
        # mean and standard deviation of the training dataset. This is stored at the checkpoint and is set during
        # runtime while loading from checkpoint.
        self.dataset_mean = None
        self.dataset_std = None
        self.in_channels = in_channels
        if num_classes == 2:
            # binary!
            out_channels = 1
        else:
            out_channels = num_classes
        self.out_channels = out_channels
