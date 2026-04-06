import torch
import torch.nn as nn
import sys
sys.path.append('../..')
sys.path.append('..')
import torch.nn.functional as F
from functools import partial

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from torchvision import transforms
import math
import time
import numpy as np
from PIL import Image
from engine.logger import get_logger
from models.encoders.vmamba import Backbone_VSSM, CrossMambaFusionBlock, ConcatMambaFusionBlock, ImprovedCrossMambaFusionBlock
from models.loss.proco import ProCoLoss
from models.loss.logitadjust import LogitAdjust

logger = get_logger()

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features_A, features_B):
        # 归一化特征
        features_A = F.normalize(features_A, dim=1)
        features_B = F.normalize(features_B, dim=1)

        # 对比损失 (NT-Xent Loss)
        similarity_matrix = torch.mm(features_A, features_B.T) / self.temperature
        labels = torch.arange(features_A.size(0)).to(features_A.device)
        loss = F.cross_entropy(similarity_matrix, labels)
        return loss

class RGBXTransformer(nn.Module):
    def __init__(self, 
                 num_classes=2,
                 temperature=1.0,  # 温度默认为1.0
                 norm_layer=nn.LayerNorm,
                 depths=[2,2,27,2], # [2,2,27,2] for vmamba small
                 dims=96,
                 pretrained=None,
                 mlp_ratio=4.0,
                 downsample_version='v1',
                 ape=False,
                 img_size=[480, 640],
                 patch_size=4,
                 drop_path_rate=0.2,
                 **kwargs):
        super().__init__()
        
        self.ape = ape
        self.temperature = temperature
        self.num_classes = num_classes

        self.contrastive_loss = ContrastiveLoss()

        # 主干网络
        self.vssm = Backbone_VSSM(
            pretrained=pretrained,
            norm_layer=norm_layer,
            num_classes=num_classes,
            depths=depths,
            dims=dims,
            mlp_ratio=mlp_ratio,
            downsample_version=downsample_version,
            drop_path_rate=drop_path_rate,
        )

        # 跨模态注意力模块，执行跨模态特征的交互。
        # self.cross_mamba = nn.ModuleList(
        #     CrossMambaFusionBlock(
        #         hidden_dim=dims * (2 ** i),
        #         mlp_ratio=0.0,
        #         d_state=4,
        #     ) for i in range(4)
        # )
        self.cross_mamba = nn.ModuleList(
            ImprovedCrossMambaFusionBlock(
                hidden_dim=dims * (2 ** i),
                mlp_ratio=0.0,
                d_state=4,
            ) for i in range(4)
        )

        # 通道注意力模块，用于对融合后的通道信息进行增强。
        self.channel_attn_mamba = nn.ModuleList(
            ConcatMambaFusionBlock(
                hidden_dim=dims * (2 ** i),
                mlp_ratio=0.0,
                d_state=4,
            ) for i in range(4)
        )

        # absolute position embedding
        if self.ape:
            self.patches_resolution = [img_size[0] // patch_size, img_size[1] // patch_size]
            self.absolute_pos_embed = []
            self.absolute_pos_embed_x = []
            for i_layer in range(len(depths)):
                input_resolution=(self.patches_resolution[0] // (2 ** i_layer),
                                      self.patches_resolution[1] // (2 ** i_layer))
                dim=int(dims * (2 ** i_layer))
                absolute_pos_embed = nn.Parameter(torch.zeros(1, dim, input_resolution[0], input_resolution[1]))
                trunc_normal_(absolute_pos_embed, std=.02)
                absolute_pos_embed_x = nn.Parameter(torch.zeros(1, dim, input_resolution[0], input_resolution[1]))
                trunc_normal_(absolute_pos_embed_x, std=.02)
                
                self.absolute_pos_embed.append(absolute_pos_embed)
                self.absolute_pos_embed_x.append(absolute_pos_embed_x)


    # x_A：第一个输入（如RGB图像），形状为[B, C, H, W]。
    # x_B：第二个输入（如另一个模态的图像）。
    def forward_features(self, x_A, x_B):
        """
        x_A: B x C x H x W
        """
        B = x_A.shape[0]
        outs_fused = []

        # 提取 x_A 和 x_B 的特征
        outs_A = self.vssm(x_A) # B x C x H x W
        outs_B = self.vssm(x_B) # B x C x H x W

        contrastive_loss = 0

        # 遍历每个阶段的特征
        for i in range(4):
            if self.ape:
                # this has been discarded
                out_A = self.absolute_pos_embed[i].to(outs_A[i].device) + outs_A[i]
                out_B = self.absolute_pos_embed_x[i].to(outs_B[i].device) + outs_B[i]
            else:
                out_A = outs_A[i]
                out_B = outs_B[i]

            # 对比损失
            contrastive_loss += self.contrastive_loss(out_A.view(out_A.size(0), -1), out_B.view(out_B.size(0), -1))

            # 根据注意力机制进行融合
            # cma = True
            # cam = True
            # # cma = False
            # # cam = False
            # if cma and cam:
            #     cross_A, cross_B = self.cross_mamba[i](out_A.permute(0, 2, 3, 1).contiguous(), out_B.permute(0, 2, 3, 1).contiguous()) # B x H x W x C
            #     x_fuse = self.channel_attn_mamba[i](cross_A, cross_B).permute(0, 3, 1, 2).contiguous()
            # elif cam and not cma:
            #     x_fuse = self.channel_attn_mamba[i](out_A.permute(0, 2, 3, 1).contiguous(), out_B.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
            # elif not cam and not cma:
            #     x_fuse = (out_A + out_B)

            cross_A, cross_B = self.cross_mamba[i](out_A.permute(0, 2, 3, 1).contiguous(), out_B.permute(0, 2, 3, 1).contiguous()) # B x H x W x C
            x_fuse = self.channel_attn_mamba[i](cross_A, cross_B).permute(0, 3, 1, 2).contiguous()
            outs_fused.append(x_fuse)

            # # 简单融合策略 -> 直接相加
            # x_fuse = out_A + out_B
            # outs_fused.append(x_fuse)

        return outs_fused, contrastive_loss
        # return outs_fused

    def forward(self, x_A, x_B):
        out, contrastive_loss = self.forward_features(x_A, x_B)   # 调用 forward_features 提取融合后的特征。
        return out, contrastive_loss
        # out = self.forward_features(x_A, x_B)  # 调用 forward_features 提取融合后的特征。
        # return out


class vssm_tiny(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_tiny, self).__init__(
            depths=[2, 2, 9, 2], 
            dims=96,
            pretrained='pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.2,
        )
        print("Number of parameters: ", sum(p.numel() for p in self.parameters()))

class vssm_small(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_small, self).__init__(
            depths=[2, 2, 27, 2],
            dims=96,
            pretrained='pretrained/vmamba/vssmsmall_dp03_ckpt_epoch_238.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.3,
        )
        print("Number of parameters: ", sum(p.numel() for p in self.parameters()))


class vssm_base(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_base, self).__init__(
            depths=[2, 2, 27, 2],
            dims=128,
            pretrained='pretrained/vmamba/vssmbase_dp06_ckpt_epoch_241.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.6, # VMamba-B with droppath 0.5 + no ema. VMamba-B* represents for VMamba-B with droppath 0.6 + ema
        )
        print("Number of parameters: ", sum(p.numel() for p in self.parameters()))


# device = torch.device('cuda:1')
# if __name__ == "__main__":
#     print("model small")
#     x_A = torch.rand(8, 3, 256, 256).to(device)  # 模拟输入A
#     x_B = torch.rand(8, 3, 256, 256).to(device)  # 模拟输入B
#
#     model = vssm_small().to(device)
#     # out = model(x_A, x_B)
#
#     outs_fused, feature_A, feature_B = model(x_A, x_B)
#
#     for i, o in enumerate(outs_fused):
#         print(f"Stage {i} output shape: {o.shape}")
#     print(f"feature_A shape: {feature_A.shape}")
#     print(f"feature_B shape: {feature_B.shape}")

# 输出
# Number of parameters:  58020960
# Stage 0 output shape: torch.Size([8, 96, 64, 64])
# Stage 1 output shape: torch.Size([8, 192, 32, 32])
# Stage 2 output shape: torch.Size([8, 384, 16, 16])
# Stage 3 output shape: torch.Size([8, 768, 8, 8])

# 去掉融合模块后输出
# Number of parameters:  43649760
# Stage 0 output shape: torch.Size([8, 96, 64, 64])
# Stage 1 output shape: torch.Size([8, 192, 32, 32])
# Stage 2 output shape: torch.Size([8, 384, 16, 16])
# Stage 3 output shape: torch.Size([8, 768, 8, 8])

# 假设图片路径
# image_path_A = '/mnt/newdisk/zyy/data/multi/California/A/california_1.png'
# image_path_B = '/mnt/newdisk/zyy/data/multi/California/B/california_1.png'
image_path_A = '/mnt/newdisk/zyy/data/multi/Gloucester/A/gl_1.png'
image_path_B = '/mnt/newdisk/zyy/data/multi/Gloucester/B/gl_1.png'

device = torch.device('cuda:0')

if __name__ == "__main__":
    print("model tiny")

    # 加载图片
    img_A = Image.open(image_path_A)
    img_B = Image.open(image_path_B)

    # 获取图片的通道数
    channels_A = img_A.mode  # 查看通道类型（'RGB'，'L'等）
    channels_B = img_B.mode

    print(f"Image A channels: {channels_A}")
    print(f"Image B channels: {channels_B}")

    # 选择合适的转换
    if channels_A == 'RGB' and channels_B == 'RGB':
        transform = transforms.Compose([
            transforms.Resize((256, 256)),  # 调整图片大小
            transforms.ToTensor(),  # 转换为Tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化（可选）
        ])
    elif channels_A == 'L' and channels_B == 'L':
        transform = transforms.Compose([
            transforms.Resize((256, 256)),  # 调整图片大小
            transforms.Grayscale(num_output_channels=3),  # 将单通道灰度图转换为3通道（如需要）
            transforms.ToTensor(),  # 转换为Tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化（可选）
        ])
    else:
        raise ValueError("Unsupported image channels")

    # 应用预处理
    x_A = transform(img_A).unsqueeze(0).to(device)  # 扩展batch维度
    x_B = transform(img_B).unsqueeze(0).to(device)  # 扩展batch维度

    # 输出图像的尺寸
    print(f"x_A shape: {x_A.shape}")
    print(f"x_B shape: {x_B.shape}")

    model = vssm_tiny().to(device)

    # outs_fused, feature_A, feature_B = model(x_A, x_B)
    # for i, o in enumerate(outs_fused):
    #     print(f"Stage {i} output shape: {o.shape}")
    # print(f"feature_A shape: {feature_A.shape}")
    # print(f"feature_B shape: {feature_B.shape}")

    outs_fused, contrastive_loss = model(x_A, x_B)
    for i, o in enumerate(outs_fused):
        print(f"Stage {i} output shape: {o.shape}")
    # print(f"contrastive_loss: {contrastive_loss}")

# Number of parameters:  36497000
# Stage 0 output shape: torch.Size([1, 96, 64, 64])
# Stage 1 output shape: torch.Size([1, 192, 32, 32])
# Stage 2 output shape: torch.Size([1, 384, 16, 16])
# Stage 3 output shape: torch.Size([1, 768, 8, 8])
# contrastive_loss: tensor([[-16707.4841, -16706.1471]], device='cuda:0', dtype=torch.float64,
#        grad_fn=<AddBackward0>)

