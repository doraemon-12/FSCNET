"""
    code based on :
        -[basicsr SwinIR] github: https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/swinir_arch.py
        -[Restormer] github: https://github.com/swz30/Restormer
"""

"""
@inproceedings{Zamir2021Restormer,
    title={Restormer: Efficient Transformer for High-Resolution Image Restoration},
    author={Syed Waqas Zamir and Aditya Arora and Salman Khan and Munawar Hayat
            and Fahad Shahbaz Khan and Ming-Hsuan Yang},
    booktitle={CVPR},
    year={2022}
}


@article{liang2021swinir,
  title={SwinIR: Image Restoration Using Swin Transformer},
  author={Liang, Jingyun and Cao, Jiezhang and Sun, Guolei and Zhang, Kai and Van Gool, Luc and Timofte, Radu},
  journal={arXiv preprint arXiv:2108.10257},
  year={2021}
}
"""


import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY

from .arch_util import to_2tuple, trunc_normal_

from collections import OrderedDict

# for restormer
import numbers
from pdb import set_trace as stx

from einops import rearrange

# for idynamic
from .dlgsanet_idynamicdwconv_util import *
from .dlgsanet_idynamicdwconv_util import IDynamicDWConv, MSIDynamicDWConv

# ---------------------------------------------------------------------------------------------------------------------
class MSSA(nn.Module):
    def __init__(self, num_feat=50, reduction=4):
        super().__init__()
        f = num_feat // reduction
        
        # 保持核心结构
        self.conv1 = nn.Conv2d(num_feat, f, 1)
        self.conv_f = nn.Conv2d(f, f, 1)
        self.maxPooling = nn.MaxPool2d(kernel_size=7, stride=3)
        
        self.conv_max = DepthWiseConv(f, f, 3, padding=1)
        self.conv2 = DepthWiseConv(f, f, 3, stride=2, padding=0)
        self.conv3 = DepthWiseConv(f, f, 3, padding=1)
        self.conv3_ = DepthWiseConv(f, f, 3, padding=1)
        
        self.conv4 = nn.Conv2d(f, num_feat, 1)
        self.sigmoid = nn.Sigmoid()
        self.GELU = nn.GELU()

        # 简化多尺度融合
        self.multi_scale_fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(f, f//4, 1),  # 减少通道数
            nn.ReLU(inplace=True),
            nn.Conv2d(f//4, f, 1),
            nn.Sigmoid()
        )
        
        # 修复残差连接 - 移除额外的残差，保持原始ESA形式
        # 不再添加 self.residual_alpha

    def forward(self, input):
        c1_ = self.conv1(input)
        c1 = self.conv2(c1_)
        
        # 在多尺度融合前先进行池化，避免信息损失
        v_max = self.maxPooling(c1)
        
        # 在池化后的特征上应用多尺度注意力
        scale_att = self.multi_scale_fusion(v_max)
        v_max = v_max * scale_att
        
        v_range = self.GELU(self.conv_max(v_max))
        c3 = self.GELU(self.conv3(v_range))
        c3 = self.conv3_(c3)
        c3 = F.interpolate(c3, input.shape[2:], mode='bilinear', align_corners=False)
        
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        m = self.sigmoid(c4)
        
        # 恢复原始ESA的输出形式
        return input * m

# 深度可分离卷积实现
class DepthWiseConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1,
                 dilation=1, bias=True, padding_mode="zeros"):
        super(DepthWiseConv, self).__init__()

        self.dw = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_ch,
            bias=bias,
            padding_mode=padding_mode,
        )

        self.pw = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=False,
        )

    def forward(self, input):
        out = self.dw(input)
        out = self.pw(out)
        return out
    
# ---------------------------------------------------------------------------------------------------------------------
# 简化的频域融合模块
class FreqSpatialBridge(nn.Module):
    """简化的频域融合模块"""
    def __init__(self, dim, reduction=4):
        super(FreqSpatialBridge, self).__init__()
        self.dim = dim
        self.reduction = reduction
        
        # 频域注意力机制
        self.freq_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
            nn.Sigmoid()
        )
        
        # 空间增强
        self.spatial_enhance = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1)
        )
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
            nn.Sigmoid()
        )
        
        # 融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.GELU()
        )

    def forward(self, x):
        residual = x
        
        # 获取输入尺寸
        b, c, h, w = x.shape
        
        # 频域处理 - 简化的傅里叶变换
        x_freq = torch.fft.rfft2(x, norm='ortho')
        x_freq_real = torch.real(x_freq)
        x_freq_imag = torch.imag(x_freq)
        
        # 频域注意力 - 修复维度问题
        freq_att = self.freq_attention(x)
        
        # 确保维度匹配
        # x_freq_real 的形状是 [b, c, h, w//2+1]
        # freq_att 的形状是 [b, c, 1, 1]
        # 我们需要将 freq_att 扩展到与 x_freq_real 相同的空间维度
        freq_att_expanded = freq_att.unsqueeze(-1)  # [b, c, 1, 1, 1]
        freq_att_expanded = freq_att_expanded.expand(-1, -1, h, w//2+1, -1)  # [b, c, h, w//2+1, 1]
        freq_att_expanded = freq_att_expanded.squeeze(-1)  # [b, c, h, w//2+1]
        
        x_freq_real = x_freq_real * freq_att_expanded
        x_freq_imag = x_freq_imag * freq_att_expanded
        
        # 逆变换
        x_freq = torch.complex(x_freq_real, x_freq_imag)
        x_freq_out = torch.fft.irfft2(x_freq, s=x.shape[-2:], norm='ortho')
        
        # 空间增强
        spatial_out = self.spatial_enhance(x)
        
        # 特征融合
        fused = self.fusion_conv(torch.cat([x_freq_out, spatial_out], dim=1))
        
        # 通道注意力
        ca_weight = self.channel_attention(fused)
        fused = fused * ca_weight
        
        return fused + residual
    

# Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):    # for better performance and less params we set bias=False
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# FFN
class FeedForward(nn.Module):
    """
        GDFN in Restormer: [github] https://github.com/swz30/Restormer
    """
    def __init__(self, dim, ffn_expansion_factor, bias, input_resolution=None):
        super(FeedForward, self).__init__()

        self.input_resolution = input_resolution
        self.dim = dim
        self.ffn_expansion_factor = ffn_expansion_factor

        hidden_features = int(dim*ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

    def flops(self):
        h, w = self.input_resolution
        N = h*w
        flops = 0

        flops += N * self.dim * self.dim * self.ffn_expansion_factor * 2
        flops += self.dim * self.ffn_expansion_factor * 2 * 9
        flops += N * self.dim * self.ffn_expansion_factor * self.dim
        return flops


# FFN
class BaseFeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2, bias=False):
        # base feed forward network in SwinIR
        super(BaseFeedForward, self).__init__()
        hidden_features = int(dim*ffn_expansion_factor)
        self.body = nn.Sequential(
            nn.Conv2d(dim, hidden_features, 1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_features, dim, 1, bias=bias),
        )

    def forward(self, x):
        # shortcut outside
        return self.body(x)
# ---------------------------------------------------------------------------------------------------------------------
# PCFN from SMFANet
class PCFN(nn.Module):
    def __init__(self, dim, growth_rate=2.0, p_rate=0.25):
        super().__init__()
        hidden_dim = int(dim * growth_rate)
        p_dim = int(hidden_dim * p_rate)
        self.conv_0 = nn.Conv2d(dim, hidden_dim, 1, 1, 0)
        self.conv_1 = nn.Conv2d(p_dim, p_dim, 3, 1, 1)

        self.act = nn.GELU()
        self.conv_2 = nn.Conv2d(hidden_dim, dim, 1, 1, 0)

        self.p_dim = p_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        if self.training:
            x = self.act(self.conv_0(x))
            x1, x2 = torch.split(x, [self.p_dim, self.hidden_dim - self.p_dim], dim=1)
            x1 = self.act(self.conv_1(x1))
            x = self.conv_2(torch.cat([x1, x2], dim=1))
        else:
            x = self.act(self.conv_0(x))
            x[:, :self.p_dim, :, :] = self.act(self.conv_1(x[:, :self.p_dim, :, :]))
            x = self.conv_2(x)
        return x
# ---------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------------------
# IDynamicDWConvBlock
class IDynamicDWConvBlock(nn.Module):
    """
        code based on: [github] https://github.com/Atten4Vis/DemystifyLocalViT/blob/master/models/dwnet.py
        but we remove reductive Norm Layers and Activation Layers for better performance in SR-task
    """
    def __init__(self, dim, window_size, dynamic=True,  multi_scale=True, heads=None, bias=True, input_resolution=None):
        super().__init__()

        # for flops counting
        self.input_resolution = input_resolution

        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.dynamic = dynamic
        self.heads = heads

        # pw-linear
        # in pw-linear layer we inherit settings from DWBlock. Set bias=False
        self.conv0 = nn.Conv2d(dim, dim, 1, bias=False)
        self.conv1 = nn.Conv2d(dim, dim, 1, bias=False)
        self.multi_scale = multi_scale
        
        # if dynamic:
        #     # 修改这里：直接使用单尺度IDynamicDWConv，忽略multi_scale参数
        #     self.conv = IDynamicDWConv(dim, kernel_size=window_size, group_channels=heads, bias=bias)

        if dynamic:
            if multi_scale:
                # 使用优化后的多尺度动态卷积
                self.conv = MSIDynamicDWConv(dim, kernel_size=window_size, group_channels=heads, bias=bias)
            else:
                self.conv = IDynamicDWConv(dim, kernel_size=window_size, group_channels=heads, bias=bias)
        else:
            self.conv = nn.Conv2d(dim, dim, kernel_size=window_size, stride=1, padding=window_size // 2, groups=dim, bias=bias)

    def forward(self, x):
        # shortcut outside the block
        x = self.conv0(x)
        x = self.conv(x)
        x = self.conv1(x)
        return x

    def flops(self):
        # calculate flops for windows with token length of N
        h, w = self.input_resolution
        N = h * w

        flops = 0
        # x = self.conv0(x)
        flops += N * self.dim * self.dim

        # x = self.conv(x)
        # if self.dynamic:
        #     # 修改为单尺度动态卷积的FLOPs计算
        #     flops += (N * self.dim * self.dim / 4 + 
        #              N * self.dim * self.window_size * self.window_size + 
        #              N * self.dim / 4 * self.dim / self.heads * self.window_size * self.window_size)
            
        if self.dynamic:
            if self.multi_scale:
                # 多尺度动态卷积的FLOPs计算
                # 这里需要根据MSIDynamicDWConv的实际实现进行调整
                flops += 3 * (N * self.dim * self.dim / 4 + N * self.dim * self.window_size * self.window_size + N * self.dim / 4 * self.dim / self.heads * self.window_size * self.window_size)
            else:
                flops += (N * self.dim * self.dim / 4 + N * self.dim * self.window_size * self.window_size + N * self.dim / 4 * self.dim / self.heads * self.window_size * self.window_size)
        else:
            flops += N * self.dim * self.window_size * self.window_size

        #  x = self.conv2(x)
        flops += N * self.dim * self.dim
        return flops


# ---------------------------------------------------------------------------------------------------------------------
##########################################################################
# ## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    """
        MDTA in Restormer: [github] https://github.com/swz30/Restormer
        TLC: [github] https://github.com/megvii-research/TLC
        We use TLC-Restormer in forward function and only use it in test mode
    """
    def __init__(self, dim, num_heads, bias, tlc_flag=True, tlc_kernel=48, input_resolution=None):
        super(Attention, self).__init__()
        self.tlc_flag = tlc_flag    # TLC flag for validation and test

        self.dim = dim
        self.input_resolution = input_resolution

        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.softmax = nn.Softmax(dim=-1)

        # tlc kernel
        self.kernel_size = [tlc_kernel, tlc_kernel]

    def _forward(self, qkv):
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature

        # attn = attn.softmax(dim=-1)
        attn = self.softmax(attn)

        out = (attn @ v)
        return out

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))

        if self.training or not self.tlc_flag:
            out = self._forward(qkv)
            out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

            out = self.project_out(out)
            return out

        # Then we use the TLC methods in test mode or validation
        qkv = self.grids(qkv)  # convert to local windows
        out = self._forward(qkv)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=qkv.shape[-2], w=qkv.shape[-1])
        out = self.grids_inverse(out)  # reverse

        out = self.project_out(out)
        return out

    # Code from [megvii-research/TLC] https://github.com/megvii-research/TLC
    def grids(self, x):
        b, c, h, w = x.shape
        self.original_size = (b, c // 3, h, w)
        assert b == 1
        k1, k2 = self.kernel_size
        k1 = min(h, k1)
        k2 = min(w, k2)
        num_row = (h - 1) // k1 + 1
        num_col = (w - 1) // k2 + 1
        self.nr = num_row
        self.nc = num_col

        import math
        step_j = k2 if num_col == 1 else math.ceil((w - k2) / (num_col - 1) - 1e-8)
        step_i = k1 if num_row == 1 else math.ceil((h - k1) / (num_row - 1) - 1e-8)

        parts = []
        idxes = []
        i = 0  # 0~h-1
        last_i = False
        while i < h and not last_i:
            j = 0
            if i + k1 >= h:
                i = h - k1
                last_i = True
            last_j = False
            while j < w and not last_j:
                if j + k2 >= w:
                    j = w - k2
                    last_j = True
                parts.append(x[:, :, i:i + k1, j:j + k2])
                idxes.append({'i': i, 'j': j})
                j = j + step_j
            i = i + step_i

        parts = torch.cat(parts, dim=0)
        self.idxes = idxes
        return parts

    def grids_inverse(self, outs):
        preds = torch.zeros(self.original_size).to(outs.device)
        b, c, h, w = self.original_size

        count_mt = torch.zeros((b, 1, h, w)).to(outs.device)
        k1, k2 = self.kernel_size
        k1 = min(h, k1)
        k2 = min(w, k2)

        for cnt, each_idx in enumerate(self.idxes):
            i = each_idx['i']
            j = each_idx['j']
            preds[0, :, i:i + k1, j:j + k2] += outs[cnt, :, :, :]
            count_mt[0, 0, i:i + k1, j:j + k2] += 1.

        del outs
        torch.cuda.empty_cache()
        return preds / count_mt

    def flops(self):
        # calculate flops for 1 window with token length of N
        h, w = self.input_resolution
        N = h * w

        flops = 0
        # x = self.qkv(x)
        flops += N * self.dim * self.dim * 3
        # x = self.qkv_dwconv(x)
        flops += N * self.dim * 3 * 9

        # qkv
        # CxC
        N_k = self.kernel_size[0] * self.kernel_size[1]
        N_num = ((h - 1)//self.kernel_size[0] + 1) * ((w - 1) // self.kernel_size[1] + 1)

        flops += N_num * self.num_heads * self.dim // self.num_heads * N_k * self.dim // self.num_heads
        # CxN CxC
        flops += N_num * self.num_heads * self.dim // self.num_heads * self.dim // self.num_heads * N_k

        # x = self.project_out(x)
        flops += N * self.dim * self.dim
        return flops


class SparseAttention(nn.Module):
    """
        SparseGSA is based on MDTA
        MDTA in Restormer: [github] https://github.com/swz30/Restormer
        TLC: [github] https://github.com/megvii-research/TLC
        We use TLC-Restormer in forward function and only use it in test mode
    """
    def __init__(self, dim, num_heads, bias, tlc_flag=True, tlc_kernel=48, activation='relu', input_resolution=None):
        super(SparseAttention, self).__init__()
        self.tlc_flag = tlc_flag    # TLC flag for validation and test

        self.dim = dim
        self.input_resolution = input_resolution

        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.act = nn.Identity()

        # ['gelu', 'sigmoid'] is for ablation study
        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'gelu':
            self.act = nn.GELU()
        elif activation == 'sigmoid':
            self.act = nn.Sigmoid()

        # [x2, x3, x4] -> [96, 72, 48]
        self.kernel_size = [tlc_kernel, tlc_kernel]

    def _forward(self, qkv):
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature

        # attn = attn.softmax(dim=-1)
        attn = self.act(attn)     # Sparse Attention due to ReLU's property

        out = (attn @ v)

        return out

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))

        if self.training or not self.tlc_flag:
            out = self._forward(qkv)
            out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

            out = self.project_out(out)
            return out

        # Then we use the TLC methods in test mode
        qkv = self.grids(qkv)  # convert to local windows
        out = self._forward(qkv)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=qkv.shape[-2], w=qkv.shape[-1])
        out = self.grids_inverse(out)  # reverse

        out = self.project_out(out)
        return out

    # Code from [megvii-research/TLC] https://github.com/megvii-research/TLC
    def grids(self, x):
        b, c, h, w = x.shape
        self.original_size = (b, c // 3, h, w)
        assert b == 1
        k1, k2 = self.kernel_size
        k1 = min(h, k1)
        k2 = min(w, k2)
        num_row = (h - 1) // k1 + 1
        num_col = (w - 1) // k2 + 1
        self.nr = num_row
        self.nc = num_col

        import math
        step_j = k2 if num_col == 1 else math.ceil((w - k2) / (num_col - 1) - 1e-8)
        step_i = k1 if num_row == 1 else math.ceil((h - k1) / (num_row - 1) - 1e-8)

        parts = []
        idxes = []
        i = 0  # 0~h-1
        last_i = False
        while i < h and not last_i:
            j = 0
            if i + k1 >= h:
                i = h - k1
                last_i = True
            last_j = False
            while j < w and not last_j:
                if j + k2 >= w:
                    j = w - k2
                    last_j = True
                parts.append(x[:, :, i:i + k1, j:j + k2])
                idxes.append({'i': i, 'j': j})
                j = j + step_j
            i = i + step_i

        parts = torch.cat(parts, dim=0)
        self.idxes = idxes
        return parts

    def grids_inverse(self, outs):
        preds = torch.zeros(self.original_size).to(outs.device)
        b, c, h, w = self.original_size

        count_mt = torch.zeros((b, 1, h, w)).to(outs.device)
        k1, k2 = self.kernel_size
        k1 = min(h, k1)
        k2 = min(w, k2)

        for cnt, each_idx in enumerate(self.idxes):
            i = each_idx['i']
            j = each_idx['j']
            preds[0, :, i:i + k1, j:j + k2] += outs[cnt, :, :, :]
            count_mt[0, 0, i:i + k1, j:j + k2] += 1.

        del outs
        torch.cuda.empty_cache()
        return preds / count_mt

    def flops(self):
        # calculate flops for window with token length of N
        h, w = self.input_resolution
        N = h * w

        flops = 0
        # x = self.qkv(x)
        flops += N * self.dim * self.dim * 3
        # x = self.qkv_dwconv(x)
        flops += N * self.dim * 3 * 9

        # qkv
        # CxC
        N_k = self.kernel_size[0] * self.kernel_size[1]
        N_num = ((h - 1)//self.kernel_size[0] + 1) * ((w - 1) // self.kernel_size[1] + 1)

        flops += N_num * self.num_heads * self.dim // self.num_heads * N_k * self.dim // self.num_heads
        # CxN CxC
        flops += N_num * self.num_heads * self.dim // self.num_heads * self.dim // self.num_heads * N_k

        # x = self.project_out(x)
        flops += N * self.dim * self.dim
        return flops
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# IDynamicDWBlock with GDFN
class IDynamicLayerBlock(nn.Module):
    def __init__(self, dim, window_size=7, idynamic_num_heads=6, idynamic_ffn_type='GDFN', idynamic_ffn_expansion_factor=2., idynamic=True, multi_scale=True, input_resolution=None):
        super(IDynamicLayerBlock, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.norm1 = LayerNorm(dim, LayerNorm_type='WithBias')

        # IDynamic Local Feature Calculate
        self.IDynamicDWConv = IDynamicDWConvBlock(
            dim, window_size=window_size, dynamic=idynamic, multi_scale=multi_scale, 
            heads=idynamic_num_heads, input_resolution=input_resolution
        )

        self.norm2 = LayerNorm(dim, LayerNorm_type='WithBias')

        # FeedForward Network
        if idynamic_ffn_type == 'GDFN':
            self.IDynamic_ffn = FeedForward(dim, ffn_expansion_factor=idynamic_ffn_expansion_factor, bias=False, input_resolution=input_resolution)
        elif idynamic_ffn_type == 'BaseFFN':
            self.IDynamic_ffn = BaseFeedForward(dim, ffn_expansion_factor=idynamic_ffn_expansion_factor, bias=True)
        else:
            raise NotImplementedError(f'Not supported FeedForward Net type{idynamic_ffn_type}')

    def forward(self, x):
        x = self.IDynamicDWConv(self.norm1(x)) + x
        x = self.IDynamic_ffn(self.norm2(x)) + x
        return x

    def flops(self):
        flops = 0
        h, w = self.input_resolution
        flops += self.dim * h * w
        flops += self.dim * h * w

        flops += self.IDynamicDWConv.flops()
        flops += self.IDynamic_ffn.flops()
        return flops


class RestormerLayerBlock(nn.Module):
    def __init__(self, dim, restormer_num_heads=6, restormer_ffn_type='GDFN', restormer_ffn_expansion_factor=2., tlc_flag=True, tlc_kernel=48, input_resolution=None):
        super(RestormerLayerBlock, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.norm3 = LayerNorm(dim, LayerNorm_type='WithBias')

        # Restormer Attention
        self.restormer_attn = Attention(dim, num_heads=restormer_num_heads, bias=False, tlc_flag=tlc_flag, tlc_kernel=tlc_kernel, input_resolution=input_resolution)

        self.norm4 = LayerNorm(dim, LayerNorm_type='WithBias')

        # Restormer FeedForward
        if restormer_ffn_type == 'GDFN':
            self.restormer_ffn = FeedForward(dim, ffn_expansion_factor=restormer_ffn_expansion_factor, bias=False, input_resolution=input_resolution)
        elif restormer_ffn_type == 'BaseFFN':
            self.restormer_ffn = BaseFeedForward(dim, ffn_expansion_factor=restormer_ffn_expansion_factor, bias=True)
        else:
            raise NotImplementedError(f'Not supported FeedForward Net type{restormer_ffn_type}')

    def forward(self, x):
        x = self.restormer_attn(self.norm3(x)) + x
        x = self.restormer_ffn(self.norm4(x)) + x
        return x

    def flops(self):
        flops = 0
        h, w = self.input_resolution
        flops += self.dim * h * w
        flops += self.dim * h * w

        flops += self.restormer_attn.flops()
        flops += self.restormer_ffn.flops()
        return flops


class SparseAttentionLayerBlock(nn.Module):
    def __init__(self, dim, restormer_num_heads=6, restormer_ffn_type='GDFN', restormer_ffn_expansion_factor=2., tlc_flag=True, tlc_kernel=48, activation='relu', input_resolution=None):
        super(SparseAttentionLayerBlock, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.norm3 = LayerNorm(dim, LayerNorm_type='WithBias')

        # We use SparseGSA inplace MDTA
        self.restormer_attn = SparseAttention(dim, num_heads=restormer_num_heads, bias=False, tlc_flag=tlc_flag, tlc_kernel=tlc_kernel, activation=activation, input_resolution=input_resolution)

        self.norm4 = LayerNorm(dim, LayerNorm_type='WithBias')

        # Use PCFN instead of traditional FFN for SparseGSA module
        if restormer_ffn_type == 'PCFN':
            self.restormer_ffn = PCFN(dim, growth_rate=restormer_ffn_expansion_factor, p_rate=0.25)
        elif restormer_ffn_type == 'GDFN':
            # FIXME: new experiment, test bias
            self.restormer_ffn = FeedForward(dim, ffn_expansion_factor=restormer_ffn_expansion_factor, bias=False, input_resolution=input_resolution)
        elif restormer_ffn_type == 'BaseFFN':
            self.restormer_ffn = BaseFeedForward(dim, ffn_expansion_factor=restormer_ffn_expansion_factor, bias=True)
        else:
            raise NotImplementedError(f'Not supported FeedForward Net type{restormer_ffn_type}')
            
    def forward(self, x):
        x = self.restormer_attn(self.norm3(x)) + x
        x = self.restormer_ffn(self.norm4(x)) + x
        return x

    def flops(self):
        flops = 0
        h, w = self.input_resolution
        flops += self.dim * h * w
        flops += self.dim * h * w

        flops += self.restormer_attn.flops()
        flops += self.restormer_ffn.flops()
        return flops
# ---------------------------------------------------------------------------------------------------------------------
# MoE模块 (从SSUFSR中提取并适配)
class AEB(nn.Module):
    def __init__(self, nf=32, reduction=2):
        super(AEB, self).__init__()
        self.nf = nf
        
        # 极简门控：单个深度卷积 + 通道注意力
        self.dw_conv = nn.Conv2d(nf, nf, 3, padding=1, groups=nf)
        
        # 共享的1x1卷积用于特征变换
        self.shared_conv = nn.Conv2d(nf, nf, 1)
        
        # 使用标准的softmax进行归一化
        self.softmax = nn.Softmax(dim=0)
        
#         # 实验四修改：为第三分支添加轻量级变换（1×1卷积）
#         self.branch_transform = nn.Conv2d(nf, nf, 1, bias=False)  # 轻量级变换
        
        # 第三部分：拼接后融合（使用可分离卷积减少参数量）
        self.fusion_dwconv = nn.Conv2d(nf * 3, nf * 3, 3, padding=1, groups=nf * 3)
        self.fusion_pwconv = nn.Conv2d(nf * 3, nf, 1)
        
        # 第四部分：自适应权重学习（控制两种策略的贡献）
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 门控加权权重
        self.beta = nn.Parameter(torch.tensor(0.5))   # 拼接融合权重
        
        # 第五部分：残差增强
        self.residual_enhance = nn.Sequential(
            nn.Conv2d(nf, nf // reduction, 1),
            nn.GELU(),
            nn.Conv2d(nf // reduction, nf, 1)
        )
        
        
        
    def forward(self, x):
        if len(x) == 2:
            a, b = x[0], x[1]
            
            # 极简门控权重计算
            def compute_gate(expert):
                # 深度卷积捕获空间关系
                spatial = torch.sigmoid(self.dw_conv(expert))
                # 全局平均捕获通道重要性
                channel = F.adaptive_avg_pool2d(expert, 1)
                channel = torch.sigmoid(self.shared_conv(channel))
                return spatial * channel
            
            gate_a = compute_gate(a)
            gate_b = compute_gate(b)
            
            # # 改为简单复制策略（与原始MoE一致）
            c = b.clone()  # 复制专家b作为第三个专家
            # # 实验四修改：第三分支使用轻量级卷积变换
            # c = self.branch_transform(b)  # 对b进行轻量级变换得到c
            gate_c = compute_gate(c)
            
            # 使用标准的softmax归一化
            gates = torch.stack([gate_a, gate_b, gate_c], dim=0)
            weights = self.softmax(gates)
            
            # 4. 策略一：门控加权融合
            weighted_sum = a * weights[0] + b * weights[1] + c * weights[2]
            
            # 5. 策略二：拼接后融合
            concatenated = torch.cat([a, b, c], dim=1)
            dw_fused = self.fusion_dwconv(concatenated)
            concat_fused = self.fusion_pwconv(dw_fused)
            
            # 6. 自适应融合两种策略
            alpha = torch.sigmoid(self.alpha)
            beta = torch.sigmoid(self.beta)
            
            # 归一化确保和为1
            total = alpha + beta
            alpha = alpha / total
            beta = beta / total
            
            hybrid_fused = alpha * weighted_sum + beta * concat_fused
            
            # 7. 残差增强
            enhanced = hybrid_fused + self.residual_enhance(hybrid_fused)
            
            return enhanced
            
        else:
            # 多分支处理（保持兼容性）
            # 创建所有分支的变换
            transformed_branches = []
            for i, expert in enumerate(x):
                if i == 0:
                    transformed_branches.append(expert)
                else:
                    transformed_branches.append(self.branch_transform(expert))
            
            # 计算门控权重
            gates = []
            for expert in transformed_branches:
                spatial = torch.sigmoid(self.dw_conv(expert))
                channel = F.adaptive_avg_pool2d(expert, 1)
                channel = torch.sigmoid(self.shared_conv(channel))
                gates.append(spatial * channel)
            
            gates_tensor = torch.stack(gates, dim=0)
            weights = gates_tensor / (gates_tensor.sum(dim=0, keepdim=True) + 1e-8)
            
            # 门控加权融合
            weighted_sum = torch.zeros_like(x[0])
            for i, expert in enumerate(transformed_branches):
                weighted_sum += expert * weights[i]
            
            # 拼接融合
            concatenated = torch.cat(transformed_branches, dim=1)
            dw_fused = self.fusion_dwconv(concatenated)
            concat_fused = self.fusion_pwconv(dw_fused)
            
            # 自适应融合
            alpha = torch.sigmoid(self.alpha)
            beta = torch.sigmoid(self.beta)
            total = alpha + beta
            alpha = alpha / total
            beta = beta / total
            
            hybrid_fused = alpha * weighted_sum + beta * concat_fused
            enhanced = hybrid_fused + self.residual_enhance(hybrid_fused)
            
            return enhanced

# 并联块结构
class ParallelBlock(nn.Module):
    def __init__(self, dim, 
                 window_size=7, idynamic_num_heads=6, idynamic_ffn_type='GDFN', 
                 idynamic_ffn_expansion_factor=2., idynamic=True, multi_scale=True,
                 restormer_num_heads=6, restormer_ffn_type='PCFN', 
                 restormer_ffn_expansion_factor=2., tlc_flag=True, 
                 tlc_kernel=48, activation='relu', input_resolution=None,
                 use_mssa=True):
        super(ParallelBlock, self).__init__()
        
        self.input_resolution = input_resolution
        self.dim = dim
        self.use_mssa = use_mssa
        
        # 创建两个并行分支
        self.idynamic_branch = IDynamicLayerBlock(
            dim, window_size, idynamic_num_heads, idynamic_ffn_type, 
            idynamic_ffn_expansion_factor, idynamic, multi_scale, input_resolution
        )
        
        self.sparse_branch = SparseAttentionLayerBlock(
            dim, restormer_num_heads, restormer_ffn_type, 
            restormer_ffn_expansion_factor, tlc_flag, tlc_kernel, 
            activation, input_resolution
        )
        
        # 添加MoE特征融合模块
        self.aeb_fusion = AEB(nf=dim)
        
        # ESA模块 - 核心改进
        if use_mssa:
            self.mssa = MSSA(num_feat=dim)
        
        # 自适应权重参数
        self.mssa_alpha = nn.Parameter(torch.tensor(0.3))  # 可学习的ESA权重
        
        # 最后的卷积层
        self.final_conv = nn.Conv2d(dim, dim, 3, 1, 1)
        
        # 层归一化
        self.norm = nn.LayerNorm(dim) if input_resolution else nn.Identity()

    def forward(self, x):
        # 保存输入用于残差连接
        identity = x
        
        # 并行处理
        idynamic_out = self.idynamic_branch(x)
        sparse_out = self.sparse_branch(x)
        # fused = idynamic_out + sparse_out  # 简单的特征相加替代MoE融合
        
        # 使用门控MoE融合
        fused = self.aeb_fusion([idynamic_out, sparse_out])
        
        # ESA空间增强 - 关键改进
        if self.use_mssa:
            # 应用MSSA并自适应加权
            mssa_enhanced = self.mssa(fused)
            # 自适应融合：fused + alpha * esa_enhanced
            fused = fused + torch.sigmoid(self.mssa_alpha) * mssa_enhanced
        
        # 最后的卷积处理
        out = self.final_conv(fused)
        
        # 残差连接 + 层归一化
        out = out + identity
        if hasattr(self, 'norm') and not isinstance(self.norm, nn.Identity):
            out = rearrange(out, 'b c h w -> b h w c')
            out = self.norm(out)
            out = rearrange(out, 'b h w c -> b c h w')
            
        return out

    def flops(self):
        flops = 0
        h, w = self.input_resolution
        
        # 计算两个分支的FLOPs
        flops += self.idynamic_branch.flops()
        flops += self.sparse_branch.flops()
        
        # 计算MoE的FLOPs
        # MoE包含3个1x1卷积和一个融合卷积
        flops += h * w * self.dim * self.dim * 3  # 三个1x1卷积
        flops += h * w * self.dim * self.dim      # 融合卷积
        
        # 最后的3x3卷积
        flops += h * w * self.dim * self.dim * 9
        
        return flops



# ---------------------------------------------------------------------------------------------------------------------
# BuildBlocks
class BuildBlock(nn.Module):
    # Sorry for the redundant parameter setting
    # it is easier for ablation study while during experiment
    # if necessary it can be changed to **args
    def __init__(self, dim, blocks=4, buildblock_type='edge',
                 window_size=7, idynamic_num_heads=6, idynamic_ffn_type='GDFN', idynamic_ffn_expansion_factor=2., idynamic=True, multi_scale=True,  # 添加multi_scale参数
                 restormer_num_heads=6, restormer_ffn_type='GDFN', restormer_ffn_expansion_factor=2., tlc_flag=True, tlc_kernel=48, activation='relu', input_resolution=None, use_mssa=True, use_fsb=True, fsb_position='pre'
                 ):
        super(BuildBlock, self).__init__()

        self.input_resolution = input_resolution

        # those all for extra_repr
        # --------
        self.dim = dim
        self.use_fsb = use_fsb
        self.fsb_position = fsb_position
        self.blocks = blocks
        self.buildblock_type = buildblock_type
        self.window_size = window_size
        self.num_heads = (idynamic_num_heads, restormer_num_heads)
        self.ffn_type = (idynamic_ffn_type, restormer_ffn_type)
        self.ffn_expansion = (idynamic_ffn_expansion_factor, restormer_ffn_expansion_factor)
        self.idynamic = idynamic
        self.tlc = tlc_flag
        self.use_mssa = use_mssa
        # ---------
        
        # 在BuildBlock前添加FSB
        self.pre_fsb = None
        if use_fsb and fsb_position == 'pre':
            self.pre_fsb = FreqSpatialBridge(dim=dim)  # 使用增强版FSB

        # buildblock body
        # ---------
        body = []
        if buildblock_type == 'edge' or buildblock_type == 'sparseedge':
            # 计算中间位置
            mid_point = blocks // 2
            
            for i in range(blocks):  # 这里定义了循环变量i
                # 对于sparseedge类型，使用PCFN作为FFN类型
                ffn_type = 'PCFN' if buildblock_type == 'sparseedge' else restormer_ffn_type
                
                body.append(ParallelBlock(
                    dim, window_size, idynamic_num_heads, idynamic_ffn_type,
                    idynamic_ffn_expansion_factor, idynamic, multi_scale,
                    restormer_num_heads, ffn_type,
                    restormer_ffn_expansion_factor, tlc_flag, tlc_kernel,
                    activation, input_resolution, use_mssa=use_mssa
                ))
                
                    
        elif buildblock_type == 'idynamic':
            for _ in range(blocks):
                body.append(IDynamicLayerBlock(dim, window_size, idynamic_num_heads, idynamic_ffn_type, idynamic_ffn_expansion_factor, idynamic, multi_scale, input_resolution))

        elif buildblock_type == 'restormer':
            for _ in range(blocks):
                body.append(RestormerLayerBlock(dim, restormer_num_heads, restormer_ffn_type, restormer_ffn_expansion_factor, tlc_flag, input_resolution))
        # --------
        if use_mssa:
            body.append(MSSA(num_feat=dim))
            
        # 在末尾添加SimpleFFCM（如果位置设为tail）
        if use_fsb and fsb_position == 'tail':
            body.append(FreqSpatialBridge(dim=dim))
        
        body.append(nn.Conv2d(dim, dim, 3, 1, 1))
        self.body = nn.Sequential(*body)
        
    def forward(self, x):
        # 先应用FFCM预处理
        if self.pre_fsb is not None:
            x = self.pre_fsb(x)
            
        # 移除GDCF相关代码，只保留残差连接
        return self.body(x) + x

    def extra_repr(self) -> str:
        base_repr = f'dim={self.dim}, blocks={self.blocks}, buildblock_type={self.buildblock_type}, ' \
                   f'window_size={self.window_size}, num_heads={self.num_heads}, ffn_type={self.ffn_type}, ' \
                   f'ffn_expansion={self.ffn_expansion}, idynamic={self.idynamic}, tlc={self.tlc}'
        
        if self.use_fsb:
            base_repr += f', use_fsb={self.use_fsb}, fsb_position={self.fsb_position}'
            
        return base_repr

    def flops(self):
        flops = 0
        h, w = self.input_resolution

        for i in range(len(self.body) - 1):
            flops += self.body[i].flops()

        flops += h*w * self.dim * self.dim * 9

        return flops
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

       but for our model, we give up Traditional Upsample and use UpsampleOneStep for better performance not only in
       lightweight SR model, Small/XSmall SR model, but also for our base model.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """
    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale**2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self):
        h, w = self.input_resolution
        flops = h * w * self.num_feat * 3 * 9
        return flops


# Traditional Upsample from SwinIR EDSR RCAN
class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Network
@ARCH_REGISTRY.register()
class FSCNet(nn.Module):
    r""" FSCNet
        A PyTorch impl of : FSCNet: Lightweight Dynamic Local and Global Self-Attention Network for Image Super-Resolution
        'IDynamic' using the idynamic transformer block
        'Restormer' using the Restormer transformer block
        'Edge' a new way inspired by EdgeViTs and EdgeNeXt
        'SparseEdge' a new way of using ReLU's properties for Sparse Attention

    Args:
        in_chans (int): Number of input image channels. Default: 3
        embed_dim (int): Patch embedding dimension. Default: 90
        depths (tuple(int)): Depth of each BuildBlock
        num_heads (tuple(int)): Number of attention heads in different layers
        window_size (int): Window size. Default: 7
        ffn_expansion_factor (float): Ratio of feedforward network hidden dim to embedding dim. Default: 2
        ffn_type (str): feedforward network type, such as GDFN and BaseFFN
        bias (bool): If True, add a learnable bias to layers. Default: True
        body_norm (bool): Normalization layer. Default: False
        idynamic (bool): using idynamic for local attention. Default: True
        tlc_flag (bool): using TLC during validation and test. Default: True
        tlc_kernel (int): TLC kernel_size [x2, x3, x4] -> [96, 72, 48]
        upscale: Upscale factor. 2/3/4 for image SR
        img_range: Image range. 1. or 255.
        upsampler: The reconstruction module. 'pixelshuffle'/'pixelshuffledirect'
    """

    def __init__(self,
                 in_chans=3,
                 dim=90,
                 groups=1,
                 blocks=4, # 修改为4个块
                 buildblock_type='edge',
                 use_fsb=True,
                 fsb_position='pre',
                 window_size=7, idynamic_num_heads=6, idynamic_ffn_type='GDFN', idynamic_ffn_expansion_factor=2.,
                 idynamic=True,
                 multi_scale=True,  # 添加multi_scale参数
                 restormer_num_heads=6, restormer_ffn_type='GDFN', restormer_ffn_expansion_factor=2., tlc_flag=True, tlc_kernel=48, activation='relu',
                 upscale=4,
                 img_range=1.,
                 upsampler='',
                 body_norm=False,
                 input_resolution=None,     # input_resolution = (height, width)
                 use_mssa=True,
                 **kwargs):
        super(FSCNet, self).__init__()

        # for flops counting
        self.dim = dim
        self.input_resolution = input_resolution

        # MeanShift for Image Input
        # ---------
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        # -----------

        # Upsample setting
        # -----------
        self.upscale = upscale
        self.upsampler = upsampler
        # -----------

        # ------------------------- 1, shallow feature extraction ------------------------- #
        # the overlap_embed: remember to set it into bias=False
        self.overlap_embed = nn.Sequential(OverlapPatchEmbed(in_chans, dim, bias=False))

        # ------------------------- 2, deep feature extraction ------------------------- #
        self.body_head_norm = None
        self.body_tail_norm = None
        if body_norm:
            self.body_head_norm = LayerNorm(dim, LayerNorm_type='WithBias')
            self.body_tail_norm = LayerNorm(dim, LayerNorm_type='WithBias')
        
        # Store BuildBlocks in ModuleList
        self.build_blocks = nn.ModuleList()
        for i in range(groups): 
            self.build_blocks.append(
                BuildBlock(
                    dim=dim, 
                    blocks=blocks, 
                    buildblock_type=buildblock_type,
                    use_mssa=use_mssa,
                    use_fsb=use_fsb,  # 修改为simple_ffcm
                    fsb_position=fsb_position,  # 添加位置参数
                    window_size=window_size, 
                    idynamic_num_heads=idynamic_num_heads, 
                    idynamic_ffn_type=idynamic_ffn_type, 
                    idynamic_ffn_expansion_factor=idynamic_ffn_expansion_factor, 
                    idynamic=idynamic, 
                    multi_scale=multi_scale,
                    restormer_num_heads=restormer_num_heads, 
                    restormer_ffn_type=restormer_ffn_type, 
                    restormer_ffn_expansion_factor=restormer_ffn_expansion_factor, 
                    tlc_flag=tlc_flag, 
                    tlc_kernel=tlc_kernel, 
                    activation=activation, 
                    input_resolution=input_resolution
                   
                )
            )
        
        
        self.body_tail_conv = nn.Conv2d(dim, dim, kernel_size=(3, 3), padding=(1, 1))

        # ------------------------- 3, high quality image reconstruction ------------------------- #

        # setting for pixelshuffle for big model, but we only use pixelshuffledirect for all our model
        # -------
        num_feat = 64
        embed_dim = dim
        num_out_ch = in_chans
        # -------

        if self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch, input_resolution=self.input_resolution)

        elif self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                nn.LeakyReLU(inplace=True)
            )
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        else:
            # for image denoising and JPEG compression artifact reduction
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    # def forward_features(self, x):
    #     pass    # all are in forward function including deep feature extraction

    def forward(self, x):
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range
        
        if self.upsampler == 'pixelshuffledirect':
            # Shallow feature extraction
            x0 = self.overlap_embed(x)
            
            # Deep feature extraction
            x = x0
            if self.body_head_norm is not None:
                x = self.body_head_norm(x)
            
            # 移除GDCF相关代码，只保留简单的串联
            for blk in self.build_blocks:
                x = blk(x)
            
            # 尾部处理
            if self.body_tail_norm is not None:
                x = self.body_tail_norm(x)
            x = self.body_tail_conv(x)
            x = x + x0  # 全局残差连接
            
            # Reconstruction
            x = self.upsample(x)
            
        elif self.upsampler == 'pixelshuffle':
            x0 = self.overlap_embed(x)
            x = x0
            if self.body_head_norm is not None:
                x = self.body_head_norm(x)
            
            for blk in self.build_blocks:
                x = blk(x)
            
            if self.body_tail_norm is not None:
                x = self.body_tail_norm(x)
            
            x = self.body_tail_conv(x)
            x = x + x0
            
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))
            
        else:
            x0 = self.overlap_embed(x)
            x = x0
            if self.body_head_norm is not None:
                x = self.body_head_norm(x)
            
            for blk in self.build_blocks:
                x = blk(x)
            
            if self.body_tail_norm is not None:
                x = self.body_tail_norm(x)
            
            x = self.body_tail_conv(x)
            x = x + x0
            x = self.conv_last(x)

        x = x / self.img_range + self.mean
        return x

    def flops(self):
        flops = 0
        h, w = self.input_resolution
        
        # Overlap_embed layer
        flops += h * w * 3 * self.dim * 9
        
        # BuildBlocks
        for blk in self.build_blocks:
            flops += blk.flops()
        
        # Conv after body
        flops += h * w * self.dim * self.dim * 9
        
        # Upsample
        if self.upsampler == 'pixelshuffledirect':
            flops += self.upsample.flops()
        
        return flops

if __name__ == '__main__':
    # use fvcore for flops accounting
    # from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count_table

    upscale = 4
    # window_size = 8
    height = (1280 // upscale)
    width = (720 // upscale)
    window_size = 7
    idynamic_num_heads = 15
    restormer_num_heads = 15
    print(f'information of input: [upscale: {upscale}] [height: {height}] [weight: {width} \n')

    dim = 90
    groups = 1
    blocks = 4
    print(f'loading model TIPEIRNet with [dim: {dim}] [groups: {groups}] [blocks: {blocks} \n')
    model = FSCNet(dim=dim, upscale=upscale, groups=groups, blocks=blocks, window_size=window_size, idynamic_num_heads=idynamic_num_heads, restormer_num_heads=restormer_num_heads, upsampler='pixelshuffledirect', input_resolution=(height, width))

    print('======'*50)
    print(model)

    print('======'*50)
    print('fvcore for model flops counting...' + '-'*50)
    x = torch.randn((1, 3, height, width))
    # x = model(x)

    net_params = sum(map(lambda x: x.numel(), model.parameters()))
    print(f"network params: {net_params}")
    print(height, width, model.flops() / 1e9)

    import numpy as np
    from torchvision.models import resnet50
    import torch
    from torch.backends import cudnn
    import tqdm

    cudnn.benchmark = True

    device = 'cuda:0'

    repetitions = 10

    # upscale = 4
    # window_size = 8
    # height = (1280 // upscale // window_size + 1) * window_size
    # width = (720 // upscale // window_size + 1) * window_size
    # model = SwinIR(
    #     upscale=4,
    #     img_size=(height, width),
    #     window_size=window_size,
    #     img_range=1.,
    #     depths=[6, 6, 6, 6, 6, 6],
    #     embed_dim=180,
    #     num_heads=[6, 6, 6, 6, 6, 6],
    #     mlp_ratio=2,
    #     upsampler='pixelshuffle').to(device)
    model = model.to(device)
    dummy_input = torch.rand(1, 3, height, width).to(device)

    # warm up
    print('warm up ...\n')
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)

    # synchronize / wait for all the GPU process then back to cpu
    torch.cuda.synchronize()

    # testing CUDA Event
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # initialize
    timings = np.zeros((repetitions, 1))

    print('testing ...\n')
    with torch.no_grad():
        for rep in tqdm.tqdm(range(repetitions)):
            starter.record()
            _ = model(dummy_input)
            ender.record()
            torch.cuda.synchronize()  # wait for ending
            curr_time = starter.elapsed_time(ender)  # from starter to ender (/ms)
            timings[rep] = curr_time

    avg = timings.sum() / repetitions
    print('\navg={}\n'.format(avg))

    # with torch.no_grad():
    #     flop = FlopCountAnalysis(model, x)
    #     print(flop_count_table(flop, max_depth=4, show_param_shapes=False))
    #     # print(flop_count_str(flop))
    #     print("Total", flop.total() / 1e9)
    #
    # print('======'*50)
    # print('check output shape: ')
    # print(x.shape)