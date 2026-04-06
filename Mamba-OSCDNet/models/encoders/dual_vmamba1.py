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

class EdgeInjection(nn.Module):
    def __init__(self, in_channels):
        super(EdgeInjection, self).__init__()
        # Sobel filters（固定不训练）
        sobel_0 = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).reshape(1, 1, 3, 3)
        sobel_90 = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).reshape(1, 1, 3, 3)
        sobel_stack = torch.cat([sobel_0, sobel_90], dim=0)
        sobel_kernel = sobel_stack.repeat(in_channels, 1, 1, 1)

        self.edge_conv = nn.Conv2d(in_channels, 2 * in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.edge_conv.weight.data = sobel_kernel
        self.edge_conv.weight.requires_grad = False

        self.reduce = nn.Conv2d(2 * in_channels, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        edge_feat = self.edge_conv(x)
        edge_feat = self.reduce(edge_feat)
        edge_mask = self.sigmoid(edge_feat)
        return x * edge_mask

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
                 early_fusion_method='concat',  # concat,add,attention
                 **kwargs):
        super().__init__()
        
        self.ape = ape
        self.temperature = temperature
        self.num_classes = num_classes

        self.early_fusion_method = early_fusion_method
        print(f"🔧 [RGBXTransformer] Initialized with early_fusion_method = '{self.early_fusion_method}'")

        self.contrastive_loss = ContrastiveLoss()

        # self.edge_inject = EdgeInjection(in_channels=384)  # Stage 0 的维度是 96  Stage1:192  Stage2:384  Stage3:768
        self.edge_inject_A1 = EdgeInjection(in_channels=192)
        self.edge_inject_B2 = EdgeInjection(in_channels=384)
        self.edge_inject_fused2 = EdgeInjection(in_channels=384)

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

        # self.cross_mamba = nn.ModuleList(
        #     ImprovedCrossMambaFusionBlock(
        #         hidden_dim=dims * (2 ** i),
        #         mlp_ratio=0.0,
        #         d_state=4,
        #     ) for i in range(4)
        # )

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

        # 早期融合模块 - 现在在初始化时创建
        self._init_early_fusion()

    def _init_early_fusion(self):
        """初始化早期融合模块"""
        # 假设输入通道数：RGB=3, SAR=3（根据你的实际输入）
        rgb_channels = 3
        sar_channels = 3
        total_channels = rgb_channels + sar_channels

        if self.early_fusion_method == 'concat':
            # 创建1x1卷积将拼接后的6通道转换为3通道
            self.early_fusion = nn.Conv2d(total_channels, rgb_channels, kernel_size=1)
            nn.init.kaiming_normal_(self.early_fusion.weight, mode='fan_out', nonlinearity='relu')
            if self.early_fusion.bias is not None:
                nn.init.constant_(self.early_fusion.bias, 0)
            print(f"  Created early_fusion: {total_channels} -> {rgb_channels} channels")

        elif self.early_fusion_method == 'add':
            # 加权相加融合
            self.early_fusion_weights = nn.Parameter(torch.ones(1, rgb_channels, 1, 1) * 0.5)
            # SAR扩展为3通道
            if sar_channels == 1:
                self.sar_expand = nn.Conv2d(1, rgb_channels, kernel_size=1)
            else:
                self.sar_expand = nn.Conv2d(sar_channels, rgb_channels, kernel_size=1)
            nn.init.xavier_uniform_(self.sar_expand.weight)
            nn.init.constant_(self.sar_expand.bias, 0)
            print(f"  Created add fusion with weights")

        elif self.early_fusion_method == 'attention':
            # 注意力融合
            self.early_fusion_attention = nn.Sequential(
                nn.Conv2d(total_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, rgb_channels, kernel_size=3, padding=1),
                nn.Sigmoid()
            )
            self.rgb_transform = nn.Conv2d(rgb_channels, rgb_channels, kernel_size=1)
            if sar_channels == 1:
                self.sar_transform = nn.Conv2d(1, rgb_channels, kernel_size=1)
            else:
                self.sar_transform = nn.Conv2d(sar_channels, rgb_channels, kernel_size=1)
            print(f"  Created attention fusion")

        elif self.early_fusion_method == 'learned_conv':
            # 可学习的卷积融合
            self.early_fusion_conv = nn.Sequential(
                nn.Conv2d(total_channels, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, rgb_channels, kernel_size=3, padding=1),
            )
            print(f"  Created learned conv fusion")
        else:
            # 默认使用concat
            self.early_fusion = nn.Conv2d(total_channels, rgb_channels, kernel_size=1)
            nn.init.kaiming_normal_(self.early_fusion.weight, mode='fan_out', nonlinearity='relu')
            if self.early_fusion.bias is not None:
                nn.init.constant_(self.early_fusion.bias, 0)
            print(f"  Created default fusion: {total_channels} -> {rgb_channels} channels")

    def early_fuse_inputs(self, x_A, x_B):
        """
        早期输入融合
        x_A: RGB图像 [B, 3, H, W]
        x_B: SAR图像 [B, 3, H, W]
        返回: 融合后的输入 [B, 3, H, W]
        """
        # 只在训练开始时打印一次
        if self.training and not hasattr(self, "_early_fusion_debug_done"):
            print(f"🔧 [Early Fusion Debug] Input shapes - x_A: {x_A.shape}, x_B: {x_B.shape}")
            self._early_fusion_debug_done = True

        if self.early_fusion_method == 'concat':
            # 拼接通道维度
            x_concat = torch.cat([x_A, x_B], dim=1)  # [B, 6, H, W]
            x_fused = self.early_fusion(x_concat)  # [B, 3, H, W]

        elif self.early_fusion_method == 'add':
            # 加权相加
            x_B_expanded = self.sar_expand(x_B)  # [B, 3, H, W]
            alpha = torch.sigmoid(self.early_fusion_weights)
            x_fused = alpha * x_A + (1 - alpha) * x_B_expanded

        elif self.early_fusion_method == 'attention':
            # 注意力融合
            x_concat = torch.cat([x_A, x_B], dim=1)  # [B, 6, H, W]
            attention_map = self.early_fusion_attention(x_concat)  # [B, 3, H, W]

            x_rgb_transformed = self.rgb_transform(x_A)
            x_sar_transformed = self.sar_transform(x_B)
            x_fused = attention_map * x_rgb_transformed + (1 - attention_map) * x_sar_transformed

        elif self.early_fusion_method == 'learned_conv':
            # 可学习的卷积融合
            x_concat = torch.cat([x_A, x_B], dim=1)  # [B, 6, H, W]
            x_fused = self.early_fusion_conv(x_concat)  # [B, 3, H, W]

        else:
            # 默认：直接返回第一个输入
            x_fused = x_A

        return x_fused

    def forward_features(self, x_A, x_B):
        """
        x_A: RGB图像 [B, 3, H, W]
        x_B: SAR图像 [B, 3, H, W]
        """
        B = x_A.shape[0]
        outs_fused = []

        # 只在训练开始时打印一次
        if self.training and not hasattr(self, "_forward_debug_done"):
            print(f"🔧 [Forward Features Debug] Input shapes - x_A: {x_A.shape}, x_B: {x_B.shape}")
            self._forward_debug_done = True

        # 1. 早期输入融合
        x_fused_input = self.early_fuse_inputs(x_A, x_B)

        # 只在训练开始时打印一次
        if self.training and not hasattr(self, "_fused_debug_done"):
            print(f"🔧 [Forward Features Debug] Fused input shape: {x_fused_input.shape}")
            self._fused_debug_done = True

        # 2. 通过主干网络提取特征
        outs = self.vssm(x_fused_input)

        # 只在训练开始时打印一次
        if self.training and not hasattr(self, "_backbone_debug_done"):
            print(f"🔧 [Backbone Debug] Output stages: {len(outs)}")
            for i, out in enumerate(outs):
                print(f"  Stage {i}: {out.shape}")
            self._backbone_debug_done = True

        # 3. 对特定阶段进行边缘增强
        if len(outs) > 2:
            outs[2] = outs[2] + self.edge_inject_B2(outs[2])
        if len(outs) > 1:
            outs[1] = outs[1] + self.edge_inject_A1(outs[1])

        # 验证 edge_inject 输出有效性（仅第一次训练时）
        if self.training and not hasattr(self, "_edge_check_done"):
            if len(outs) > 2:
                edge_out = outs[2]
                print("✅ [EdgeInjection Debug Info]")
                print("  Shape:", edge_out.shape)
                print("  Mean:", edge_out.mean().item())
                print("  Std Dev:", edge_out.std().item())
                print("  Has NaN:", torch.isnan(edge_out).any().item())
                print("  All zeros:", torch.all(edge_out == 0).item())
            self._edge_check_done = True

        contrastive_loss = 0  # 早期融合不需要对比损失

        # 4. 对每个阶段的特征进行后续处理
        for i in range(min(4, len(outs))):
            if self.ape and i < len(self.absolute_pos_embed):
                out = self.absolute_pos_embed[i].to(outs[i].device) + outs[i]
            else:
                out = outs[i]

            # 处理特征
            out_reshaped = out.permute(0, 2, 3, 1).contiguous()
            # 将相同的特征传入两次以保持接口一致性
            x_fuse = self.channel_attn_mamba[i](out_reshaped, out_reshaped).permute(0, 3, 1, 2).contiguous()

            # 融合后边缘增强（仅对 Stage 2）
            if i == 2:
                x_fuse = x_fuse + self.edge_inject_fused2(x_fuse)

            outs_fused.append(x_fuse)

        return outs_fused, contrastive_loss

    # x_A：第一个输入（如RGB图像），形状为[B, C, H, W]。
    # x_B：第二个输入（如另一个模态的图像）。
    # def forward_features(self, x_A, x_B):
    #     """
    #     x_A: B x C x H x W
    #     """
    #     B = x_A.shape[0]
    #     outs_fused = []
    #
    #     # 1. 早期输入融合
    #     x_fused_input = self.early_fuse_inputs(x_A, x_B)
    #
    #     # 2. 通过主干网络提取特征
    #     outs = self.vssm(x_fused_input)  # 得到4个阶段的特征
    #
    #     # # 提取 x_A 和 x_B 的特征
    #     # outs_A = self.vssm(x_A) # B x C x H x W
    #     # outs_B = self.vssm(x_B) # B x C x H x W
    #
    #     # SAR特征进行边缘增强
    #     # outs_B[2] = self.edge_inject(outs_B[2])
    #     # outs_B[2] = outs_B[2] + self.edge_inject_B2(outs_B[2])
    #     # outs_A[1] = outs_A[1] + self.edge_inject_A1(outs_A[1])
    #     outs[2] = outs[2] + self.edge_inject_B2(outs[2])
    #     outs[1] = outs[1] + self.edge_inject_A1(outs[1])
    #
    #     # 验证 edge_inject 输出有效性（仅第一次训练时打印）
    #     if self.training and not hasattr(self, "_edge_check_done"):
    #         # edge_out = outs_B[2]
    #         edge_out = outs[2]
    #         print("✅ [EdgeInjection Debug Info]")
    #         print("  Shape:", edge_out.shape)
    #         print("  Mean:", edge_out.mean().item())
    #         print("  Std Dev:", edge_out.std().item())
    #         print("  Has NaN:", torch.isnan(edge_out).any().item())
    #         print("  All zeros:", torch.all(edge_out == 0).item())
    #         self._edge_check_done = True  # 仅打印一次
    #
    #     contrastive_loss = 0
    #
    #     # 遍历每个阶段的特征
    #     # for i in range(4):
    #     #     if self.ape:
    #     #         # this has been discarded
    #     #         out_A = self.absolute_pos_embed[i].to(outs_A[i].device) + outs_A[i]
    #     #         out_B = self.absolute_pos_embed_x[i].to(outs_B[i].device) + outs_B[i]
    #     #     else:
    #     #         out_A = outs_A[i]
    #     #         out_B = outs_B[i]
    #     #
    #     #     # 对比损失(NT-Xent)
    #     #     contrastive_loss += self.contrastive_loss(out_A.view(out_A.size(0), -1), out_B.view(out_B.size(0), -1))
    #     #
    #     #     cross_A, cross_B = self.cross_mamba[i](out_A.permute(0, 2, 3, 1).contiguous(), out_B.permute(0, 2, 3, 1).contiguous()) # B x H x W x C
    #     #     x_fuse = self.channel_attn_mamba[i](cross_A, cross_B).permute(0, 3, 1, 2).contiguous()
    #     #
    #     #     # 融合后边缘增强（仅对 Stage 2）
    #     #     if i == 2:
    #     #         x_fuse = x_fuse + self.edge_inject_fused2(x_fuse)
    #     #
    #     #     outs_fused.append(x_fuse)
    #     #
    #     # return outs_fused, contrastive_loss
    #     # # return outs_fused
    #
    #     for i in range(4):
    #         if self.ape:
    #             out = self.absolute_pos_embed[i].to(outs[i].device) + outs[i]
    #         else:
    #             out = outs[i]
    #
    #         # 因为早期融合，我们只需要处理单个特征流
    #         # 但为了保持接口一致性，我们可以将相同的特征传入通道注意力模块
    #         out_reshaped = out.permute(0, 2, 3, 1).contiguous()
    #         # 将相同的特征传入两次以保持接口一致性
    #         x_fuse = self.channel_attn_mamba[i](out_reshaped, out_reshaped).permute(0, 3, 1, 2).contiguous()
    #
    #         # 融合后边缘增强（仅对 Stage 2）
    #         if i == 2:
    #             x_fuse = x_fuse + self.edge_inject_fused2(x_fuse)
    #
    #         outs_fused.append(x_fuse)
    #
    #     return outs_fused, contrastive_loss
    #
    def forward(self, x_A, x_B):
        out, contrastive_loss = self.forward_features(x_A, x_B)   # 调用 forward_features 提取融合后的特征。
        return out, contrastive_loss
        # out = self.forward_features(x_A, x_B)  # 调用 forward_features 提取融合后的特征。
        # return out


# class vssm_tiny(RGBXTransformer):
#     def __init__(self, fuse_cfg=None, **kwargs):
#         super(vssm_tiny, self).__init__(
#             depths=[2, 2, 9, 2],
#             dims=96,
#             pretrained='pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth',
#             mlp_ratio=0.0,
#             downsample_version='v1',
#             drop_path_rate=0.2,
#         )
#         print("Number of parameters: ", sum(p.numel() for p in self.parameters()))


class vssm_tiny(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        # 设置默认融合方法
        if 'early_fusion_method' not in kwargs:
            kwargs['early_fusion_method'] = 'concat'

        super(vssm_tiny, self).__init__(
            depths=[2, 2, 9, 2],
            dims=96,
            pretrained='pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.2,
            **kwargs
        )
        print(f"🔧 [vssm_tiny] Initialized with early_fusion_method = '{self.early_fusion_method}'")
        print(f"🔧 Number of parameters: {sum(p.numel() for p in self.parameters()):,}")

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

