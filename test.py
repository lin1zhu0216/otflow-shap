# Copyright (c) 2022 Huawei Technologies Co., Ltd.
# Licensed under CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike 4.0 International) (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
#
# The code is released for academic research use only. For commercial use, please contact Huawei Technologies Co., Ltd.
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This repository was forked from https://github.com/openai/guided-diffusion, which is under the MIT license

"""
Like image_sample.py, but use a noisy image classifier to guide the sampling
process towards more realistic images.
"""

import os
import argparse
import torch as th
import torch.nn.functional as F
import time
import numpy as np
import conf_mgt
from utils import yamlread
from guided_diffusion import dist_util
# 从配置文件中获取 timesteps 基础路径
from os.path import expanduser
# Workaround
try:
    import ctypes
    libgcc_s = ctypes.CDLL('libgcc_s.so.1')
except:
    pass

# 新增：用于从文件夹读取图片
from PIL import Image
import torchvision.transforms as T


from guided_diffusion.script_util import (
    NUM_CLASSES,
    model_and_diffusion_defaults,
    classifier_defaults,
    create_model_and_diffusion,
    create_classifier,
    select_args,
)  # noqa: E402

def toU8(sample):
    if sample is None:
        return sample

    sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
    sample = sample.permute(0, 2, 3, 1)
    sample = sample.contiguous()
    sample = sample.detach().cpu().numpy()
    return sample


def main(conf: conf_mgt.Default_Conf):

    print("Start", conf['name'])

    device = dist_util.dev(conf.get('device'))

    # 新增：准备图片读取器（延后实际读取到 batch 时使用）
    pick_folder = conf.get('pick_folder', None)
    pick_images = None
    img_transform = None
    if pick_folder:
        # 如果传入的是非绝对路径且不是存在的目录，尝试作为 data/CUB50_crop/train/<subfolder>
        folder_path = expanduser(pick_folder)
        if not os.path.isdir(folder_path):
            alt = os.path.join('data', 'CUB50_crop', 'train', pick_folder)
            if os.path.isdir(alt):
                folder_path = alt
        if not os.path.isdir(folder_path):
            raise ValueError(f"pick_folder 指定的目录不存在: {pick_folder} -> tried {folder_path}")
        # 列出图片文件
        exts = ('.jpg', '.jpeg', '.png', '.bmp')
        pick_images = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(exts)]
        if len(pick_images) == 0:
            raise ValueError(f"目录中没有找到图片: {folder_path}")
        # 转换：PIL -> Tensor，范围 [-1,1]
        img_transform = T.Compose([
            T.Resize((conf.image_size, conf.image_size)),
            T.ToTensor(),
            T.Lambda(lambda x: x * 2.0 - 1.0),
        ])
        print(f"已启用 pick_folder，从 {folder_path} 选择图片，共 {len(pick_images)} 张")

    model, diffusion = create_model_and_diffusion(
        **select_args(conf, model_and_diffusion_defaults().keys()), conf=conf
    )
    model.load_state_dict(
        dist_util.load_state_dict(os.path.expanduser(
            conf.model_path), map_location="cpu")
    )
    model.to(device)
    if conf.use_fp16:
        model.convert_to_fp16()
    model.eval()

    show_progress = conf.show_progress

    if conf.classifier_scale > 0 and conf.classifier_path:
        print("loading classifier...")
        classifier = create_classifier(
            **select_args(conf, classifier_defaults().keys()))
        classifier.load_state_dict(
            dist_util.load_state_dict(os.path.expanduser(
                conf.classifier_path), map_location="cpu")
        )

        classifier.to(device)
        if conf.classifier_use_fp16:
            classifier.convert_to_fp16()
        classifier.eval()

        def cond_fn(x, t, y=None, gt=None, **kwargs):
            assert y is not None
            with th.enable_grad():
                x_in = x.detach().requires_grad_(True)
                logits = classifier(x_in, t)
                log_probs = F.log_softmax(logits, dim=-1)
                selected = log_probs[range(len(logits)), y.view(-1)]
                return th.autograd.grad(selected.sum(), x_in)[0] * conf.classifier_scale
    else:
        cond_fn = None

    def model_fn(x, t, y=None, gt=None, **kwargs):
        assert y is not None
        return model(x, t, y if conf.class_cond else None, gt=gt)

    print("sampling...")
    all_images = []

    dset = 'eval'

    eval_name = conf.get_default_eval_name()

    dl = conf.get_dataloader(dset=dset, dsName=eval_name)

    for batch in iter(dl):

        for k in batch.keys():
            if isinstance(batch[k], th.Tensor):
                batch[k] = batch[k].to(device)

        model_kwargs = {}

        # 使用 dataloader 的 GT，或当用户指定 pick_folder 时用文件夹图片替换
        model_kwargs["gt"] = batch['GT']
        if pick_images is not None:
            batch_size = batch['GT'].shape[0]
            # 随机从 pick_images 中选取（可重复）
            idxs = np.random.choice(len(pick_images), size=batch_size, replace=True)
            imgs = []
            img_names = []
            for i in idxs:
                p = pick_images[i]
                im = Image.open(p).convert('RGB')
                t = img_transform(im)  # C,H,W in [-1,1]
                imgs.append(t)
                img_names.append(os.path.basename(p))
            gt_tensor = th.stack(imgs, dim=0).to(device)
            model_kwargs["gt"] = gt_tensor
            # 覆盖 batch 中的 GT_name，后面保存时会使用
            batch['GT_name'] = img_names
        else:
            batch_size = model_kwargs["gt"].shape[0]

        # Priority: use class labels from data loader if available
        if 'y' in batch:
            # Data loader has provided class labels
            y_labels = batch['y']
            # Convert numpy array to tensor if needed
            if isinstance(y_labels, np.ndarray):
                y_labels = th.from_numpy(y_labels)
            model_kwargs["y"] = y_labels.to(device)
        elif conf.cond_y is not None:
            # Use fixed class from config
            classes = th.ones(batch_size, dtype=th.long, device=device)
            model_kwargs["y"] = classes * conf.cond_y
        else:
            # Random classes (should not reach here for class-conditional models)
            classes = th.randint(
                low=0, high=NUM_CLASSES, size=(batch_size,), device=device
            )
            model_kwargs["y"] = classes

        # 使用progressive采样获取关键时间步结果
        print("开始progressive采样，保存关键时间步（10%, 20%, 30%...90%）...")
        intermediate_results = []
        timestep_count = 0
        total_steps = 0
        
        # 首先计算总步数
        from guided_diffusion.scheduler import get_schedule_jump
        if conf.schedule_jump_params:
            times = get_schedule_jump(**conf.schedule_jump_params)
            total_steps = len(times) - 1  # 减去1因为zip会少一个
        
        # 定义关键进度点（10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%）
        key_progress_points = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        key_step_indices = [int(total_steps * p) for p in key_progress_points]
        key_step_indices = [idx for idx in key_step_indices if idx > 0]  # 确保索引大于0
        
        print(f"总步数: {total_steps}, 关键步数: {key_step_indices}")
        
        # 使用progressive采样函数
        for step_result in diffusion.p_sample_loop_progressive(
            model_fn,
            (batch_size, 3, conf.image_size, conf.image_size),
            clip_denoised=conf.clip_denoised,
            model_kwargs=model_kwargs,
            cond_fn=cond_fn,
            device=device,
            progress=show_progress,
            conf=conf
        ):
            intermediate_results.append(step_result)
            timestep_count += 1
            
            # 只在关键时间步保存结果
            if timestep_count in key_step_indices:
                progress_percent = int((timestep_count / total_steps) * 100)
                
                # 转换中间结果为可保存格式
                step_sample = toU8(step_result['sample'])
                step_pred = toU8(step_result['pred_xstart'])
                
                # 创建时间步保存目录
                
                timesteps_base_path = expanduser(conf['data'][dset][eval_name]['paths']['timesteps'])
                timestep_dir = f"{timesteps_base_path}/{progress_percent:02d}percent"
                os.makedirs(f"{timestep_dir}/samples", exist_ok=True)
                os.makedirs(f"{timestep_dir}/predictions", exist_ok=True)
                
                # 保存中间结果
                from conf_mgt.conf_base import write_images
                write_images(step_sample, batch['GT_name'], f"{timestep_dir}/samples")
                write_images(step_pred, batch['GT_name'], f"{timestep_dir}/predictions")
                
                print(f"已保存 {progress_percent}% 进度的中间结果")
        
        # 获取最终结果
        result = intermediate_results[-1] if intermediate_results else None
        print(f"总共处理了 {timestep_count} 个时间步，保存了 {len(key_step_indices)} 个关键时间步")
        srs = toU8(result['sample'])
        gts = toU8(result['gt'])
        lrs = toU8(result.get('gt') * model_kwargs.get('gt_keep_mask') + (-1) *
                   th.ones_like(result.get('gt')) * (1 - model_kwargs.get('gt_keep_mask')))

        gt_keep_masks = toU8((model_kwargs.get('gt_keep_mask') * 2 - 1))

        conf.eval_imswrite(
            srs=srs, gts=gts, lrs=lrs, gt_keep_masks=gt_keep_masks,
            img_names=batch['GT_name'], dset=dset, name=eval_name, verify_same=False)

    print("sampling complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--conf_path', type=str, required=False, default="/work3/s232291/Diffushap/confs/test_cub50_64_cls.yml")
    # parser.add_argument('--pick_folder', type=str, required=False, default="/work3/s232291/Diffushap/data/CUB50_crop/train/001.Black_footed_Albatross",
    #                     help="从指定目录或 data/CUB50_crop/train/<subfolder> 中选取图片作为 GT（可为绝对路径或子文件夹名）")
    args = vars(parser.parse_args())

    conf_arg = conf_mgt.conf_base.Default_Conf()
    conf_arg.update(yamlread(args.get('conf_path')))
    # 将 CLI 指定的 pick_folder 放入 conf，以便 main() 使用
    if args.get('pick_folder') is not None:
        conf_arg['pick_folder'] = args.get('pick_folder')
    main(conf_arg)
