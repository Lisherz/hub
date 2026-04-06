import cv2
import torch
import numpy as np
from torch.utils import data
import random
from utils.transforms import generate_random_crop_pos, random_crop_pad_to_shape, normalize

# random_mirror：随机对图像进行水平翻转（镜像）
def random_mirror(A, B, gt):
    if random.random() >= 0.5:
        A = cv2.flip(A, 1)
        B = cv2.flip(B, 1)
        gt = cv2.flip(gt, 1)

    return A, B, gt

# random_scale：随机对图像进行缩放处理，从给定的缩放比例 scales 中随机选择一个比例，缩放 A, B, 和 gt
def random_scale(A, B, gt, scales):
    scale = random.choice(scales)
    sh = int(A.shape[0] * scale)
    sw = int(A.shape[1] * scale)
    A = cv2.resize(A, (sw, sh), interpolation=cv2.INTER_LINEAR)
    B = cv2.resize(B, (sw, sh), interpolation=cv2.INTER_LINEAR)
    gt = cv2.resize(gt, (sw, sh), interpolation=cv2.INTER_NEAREST)

    return A, B, gt, scale

# 训练数据的预处理类
# class TrainPre(object):
#     def __init__(self, norm_mean, norm_std, config):
#         self.norm_mean = norm_mean
#         self.norm_std = norm_std
#         self.config = config
#
#     def __call__(self, A, B, gt):
#         A, B, gt = random_mirror(A, B, gt)
#         if self.config.train_scale_array is not None:
#             A, B, gt, scale = random_scale(A, B, gt, self.config.train_scale_array)
#
#         A = normalize(A, self.norm_mean, self.norm_std)
#         B = normalize(B, self.norm_mean, self.norm_std)
#         gt = (gt>124)+0   # 二值化标签图像
#
#         # crop_size = (self.config.image_height, self.config.image_width)
#         # crop_pos = generate_random_crop_pos(A.shape[:2], crop_size)
#         #
#         # p_A, _ = random_crop_pad_to_shape(A, crop_pos, crop_size, 0)
#         # p_B, _ = random_crop_pad_to_shape(B, crop_pos, crop_size, 0)
#         # p_gt, _ = random_crop_pad_to_shape(gt, crop_pos, crop_size, 255)
#         p_gt = gt
#
#         # p_A = p_A.transpose(2, 0, 1)
#         p_A = A.transpose(2, 0, 1) # 将图像维度从 (H, W, C) 转换为 (C, H, W)，适合 PyTorch 处理。
#
#         # p_B = p_B.transpose(2, 0, 1)
#         p_B = B.transpose(2, 0, 1)
#
#         return p_A, p_B, p_gt


class TrainPre(object):
    def __init__(self, norm_mean, norm_std, config):
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.config = config
        self.crop_size = (config.image_height, config.image_width)  # 固定裁剪尺寸

    def __call__(self, A, B, gt):
        # 随机镜像
        A, B, gt = random_mirror(A, B, gt)

        # 随机缩放
        if self.config.train_scale_array is not None:
            A, B, gt, scale = random_scale(A, B, gt, self.config.train_scale_array)

        # 标准化
        A = normalize(A, self.norm_mean, self.norm_std)
        B = normalize(B, self.norm_mean, self.norm_std)
        gt = (gt > 124).astype(np.float32)

        # 固定尺寸裁剪（关键！）
        h, w = A.shape[:2]
        crop_h, crop_w = self.crop_size

        # 如果图像小于裁剪尺寸，填充
        if h < crop_h or w < crop_w:
            pad_h = max(crop_h - h, 0)
            pad_w = max(crop_w - w, 0)
            A = np.pad(A, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
            B = np.pad(B, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
            gt = np.pad(gt, ((0, pad_h), (0, pad_w)), mode='constant')
            h, w = A.shape[:2]

        # 随机裁剪到固定尺寸
        if h > crop_h:
            top = np.random.randint(0, h - crop_h)
        else:
            top = 0

        if w > crop_w:
            left = np.random.randint(0, w - crop_w)
        else:
            left = 0

        A = A[top:top + crop_h, left:left + crop_w, :]
        B = B[top:top + crop_h, left:left + crop_w, :]
        gt = gt[top:top + crop_h, left:left + crop_w]

        # 转换维度
        p_A = A.transpose(2, 0, 1)
        p_B = B.transpose(2, 0, 1)
        p_gt = gt

        # 确保独立存储
        p_A_tensor = torch.from_numpy(p_A.copy()).float()
        p_B_tensor = torch.from_numpy(p_B.copy()).float()
        p_gt_tensor = torch.from_numpy(p_gt.copy()).long()

        return p_A_tensor, p_B_tensor, p_gt_tensor

# 验证数据的预处理类。只进行简单的标签二值化处理，没有训练时的复杂数据增强操作。
class ValPre(object):
    def __call__(self, A, B, gt):
        gt = (gt > 124)+0
        return A, B, gt

def get_train_loader(engine, dataset, config):
    data_setting = {'root': config.root_folder,
                    'A_format': config.A_format,
                    'B_format': config.B_format,
                    'gt_format': config.gt_format,
                    'class_names': config.class_names}

    # # 修改
    # data_setting = {'root': config.root_folder,
    #                 'A_format': config.A_train_format,
    #                 'B_format': config.B_train_format,
    #                 'gt_format': config.gt_train_format,
    #                 'class_names': config.class_names}

    train_preprocess = TrainPre(config.norm_mean, config.norm_std, config)

    # train_dataset = dataset(data_setting, "train", train_preprocess, config.batch_size * config.niters_per_epoch)
    # 根据 dataset 类和 train_preprocess 创建训练数据集
    train_dataset = dataset(data_setting, "train", train_preprocess)

    train_sampler = None
    is_shuffle = True
    batch_size = config.batch_size

    if engine.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
        batch_size = config.batch_size // engine.world_size
        is_shuffle = False

    # 自定义 collate_fn 处理混合类型字典
    def custom_collate_fn(batch):
        """处理包含 tensor、字符串、整数的字典"""
        elem = batch[0]

        if isinstance(elem, dict):
            collated = {}
            for key in elem:
                values = [d[key] for d in batch]

                # 处理 tensor 类型
                if isinstance(values[0], torch.Tensor):
                    # 确保每个 tensor 都是独立的
                    independent_values = []
                    for v in values:
                        # 检查是否共享存储，如果是则克隆
                        if hasattr(v, '_base') and v._base is not None:
                            independent_values.append(v.clone())
                        else:
                            independent_values.append(v)
                    collated[key] = torch.stack(independent_values, dim=0)

                # 处理字符串列表（保持原样）
                elif isinstance(values[0], str):
                    collated[key] = values

                # 处理整数列表（转换为 tensor）
                elif isinstance(values[0], int):
                    collated[key] = torch.tensor(values)

                # 其他类型使用默认 collate
                else:
                    try:
                        collated[key] = torch.utils.data.default_collate(values)
                    except:
                        # 如果不能 collate，保持为列表
                        collated[key] = values

            return collated
        else:
            return torch.utils.data.default_collate(batch)

    # 创建 PyTorch 的数据加载器 DataLoader，用于批量加载训练数据
    train_loader = data.DataLoader(train_dataset,
                                   batch_size=batch_size,
                                   num_workers=config.num_workers,
                                   drop_last=True,
                                   shuffle=is_shuffle,
                                   pin_memory=True,
                                   sampler=train_sampler,
                                   collate_fn=custom_collate_fn)

    return train_loader, train_sampler