# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import torch
from torchvision.transforms.v2 import Compose, RandomHorizontalFlip, ToDtype, ToImage, Resize
from torchvision.transforms import InterpolationMode


def get_train_transform(image_size=64):
    transform_list = [
        ToImage(),
        Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR, antialias=True),
        RandomHorizontalFlip(),
        ToDtype(torch.float32, scale=True),
    ]
    return Compose(transform_list)
