# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------

'''
Simple Baselines for Image Restoration

@article{chen2022simple,
  title={Simple Baselines for Image Restoration},
  author={Chen, Liangyu and Chu, Xiaojie and Zhang, Xiangyu and Sun, Jian},
  journal={arXiv preprint arXiv:2204.04676},
  year={2022}
}
'''
import sys
sys.path.append('/media/data2/yangyh/Sync_File/IMU_deblur_sat/imu-deblur-main')
import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.models.archs.arch_util import LayerNorm2d
from basicsr.models.archs.NAF_archs.local_arch import Local_Base
# 方案二新增===============================================================

# [新增 1] SFT 调制层
class SFTLayer(nn.Module):
    def __init__(self, cond_dim, feature_dim):
        super().__init__()
        # 生成 scale (缩放) 和 shift (平移)
        # cond_dim: IMU 特征的维度
        # feature_dim: 图像特征的维度
        self.scale_conv = nn.Linear(cond_dim, feature_dim)
        self.shift_conv = nn.Linear(cond_dim, feature_dim)

    def forward(self, x, cond):
        # x: [B, C, H, W]
        # cond: [B, cond_dim] (全局 IMU 向量)
        
        # 将 cond 映射为 [B, C, 1, 1]
        scale = self.scale_conv(cond).unsqueeze(2).unsqueeze(3)
        shift = self.shift_conv(cond).unsqueeze(2).unsqueeze(3)
        
        # 核心公式: Feature * (1 + Scale) + Shift
        return x * (1 + scale) + shift

# [新增 2] 支持双参数输入的 Sequential 容器
class SFTSequential(nn.Sequential):
    def forward(self, x, cond):
        for module in self:
            # 如果模块是 NAFBlock，我们需要传入 cond
            if isinstance(module, NAFBlock):
                x = module(x, cond)
            else:
                # 如果是普通的层 (如 Upsample/Downsample)，只传 x
                x = module(x)
        return x


# 方案二新增===============================================================

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    # 方案二修改===============================================================
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0., cond_dim=32):
    # def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        # 方案二新增===============================================================
        self.sft = SFTLayer(cond_dim=cond_dim, feature_dim=c)
        # 方案二新增===============================================================

    # 方案二修改===============================================================
    def forward(self, inp, cond):
    # def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)
        # 方案二新增===============================================================
        x = self.sft(x, cond)
        # 方案二新增===============================================================

        return y + x * self.gamma


class NAFNet(nn.Module):

    # def __init__(self, img_channel=3, imu_channel=6, width=32, ...): # 建议：将 img_channel 改回默认 3，新增 imu_channel
    # def __init__(self, img_channel=9, width=32, out_chhannel=3, middle_blk_num=1, enc_blk_nums=[], dec_blk_nums=[]):
    def __init__(self, img_channel=3, imu_channel=3, width=32, out_chhannel=3, middle_blk_num=1, enc_blk_nums=[], dec_blk_nums=[]):
        super().__init__()
        # ==========================================================
        # [修改 1] 图像分支入口：强制为 3 通道 (RGB)
        # 注意：无论 yaml 里写多少，这里处理图像只用 3
        self.intro = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=3, padding=1, stride=1, groups=1,
                              bias=True)
        # 方案二新增=========================================================
        # [修改] 2. IMU 全局特征编码器 (CondNet)
        # 将 [B, imu_c, H, W] 压缩成 [B, cond_dim]
        self.cond_dim = 64  # 定义条件向量维度

        self.imu_encoder = nn.Sequential(
            # 假设输入是 imu_channel (如3或6)
            nn.Conv2d(imu_channel, 32, kernel_size=3, stride=2, padding=1), # 下采样
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # 下采样
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), # 全局池化 -> [B, 64, 1, 1]
            nn.Flatten()             # 展平 -> [B, 64]
        )
        self.ending = nn.Conv2d(in_channels=width, out_channels=img_channel, kernel_size=3, padding=1, stride=1, groups=1,
                              bias=True)
        # 方案二新增=========================================================                      
        # [修改 2] 新增 IMU 分支入口
        # 这是一个简单的 2层卷积网络，把 IMU 特征映射到和图像一样的 width 维度
        # self.imu_intro = nn.Sequential(
        #     nn.Conv2d(in_channels=imu_channel, out_channels=width, kernel_size=3, padding=1, bias=True),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(in_channels=width, out_channels=width, kernel_size=3, padding=1, bias=True)
        # )
        
        # self.ending = nn.Conv2d(in_channels=width, out_channels=3, kernel_size=3, padding=1, stride=1, groups=1,
        #                       bias=True)

        # 原==========================================================
        # self.inp_channel = img_channel
        # self.intro = nn.Conv2d(in_channels=img_channel, out_channels=width, kernel_size=3, padding=1, stride=1, groups=1,
        #                       bias=True)
        # self.ending = nn.Conv2d(in_channels=width, out_channels=3, kernel_size=3, padding=1, stride=1, groups=1,
        #                       bias=True)
        # 原==========================================================
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            # 方案二修改==========================================================
            # [修改] 使用 SFTSequential 替代 nn.Sequential
            # 并传入 cond_dim 参数
            self.encoders.append(
                SFTSequential(
                    *[NAFBlock(chan, cond_dim=self.cond_dim) for _ in range(num)]
                )
            )
            self.downs.append(
                nn.Conv2d(chan, 2*chan, 2, 2)
            )
            chan = chan * 2

        # [修改] Middle blocks 也要 SFT
        self.middle_blks = \
            SFTSequential(
                *[NAFBlock(chan, cond_dim=self.cond_dim) for _ in range(middle_blk_num)]
            )

        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan = chan // 2
            # [修改] Decoders 也要 SFT
            self.decoders.append(
                SFTSequential(
                    *[NAFBlock(chan, cond_dim=self.cond_dim) for _ in range(num)]
                )
            )

        self.padder_size = 2 ** len(self.encoders)
            # 方案二修改==========================================================
# 原==========================================================
            # self.encoders.append(
            #     nn.Sequential(
            #         *[NAFBlock(chan) for _ in range(num)]
            #     )
            # )
           
        #     self.downs.append(
        #         nn.Conv2d(chan, 2*chan, 2, 2)
        #     )
        #     chan = chan * 2

        # self.middle_blks = \
        #     nn.Sequential(
        #         *[NAFBlock(chan) for _ in range(middle_blk_num)]
        #     )

        # for num in dec_blk_nums:
        #     self.ups.append(
        #         nn.Sequential(
        #             nn.Conv2d(chan, chan * 2, 1, bias=False),
        #             nn.PixelShuffle(2)
        #         )
        #     )
        #     chan = chan // 2
        #     self.decoders.append(
        #         nn.Sequential(
        #             *[NAFBlock(chan) for _ in range(num)]
        #         )
        #     )

        # self.padder_size = 2 ** len(self.encoders)
# 原==========================================================

# 方案二修改==========================================================
    def forward(self, inp, imu_inp):
        # inp: [B, 3, H, W]
        # imu_inp: [B, 3, H, W]
        
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)
        
        # 1. 计算全局 IMU 条件向量
        # cond shape: [B, 64]
        cond = self.imu_encoder(imu_inp)
        
        # 2. 图像特征提取
        x = self.intro(inp)
        
        # 3. 编码 - 中间 - 解码 (透传 cond)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x, cond) # <--- 传入 cond
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x, cond) # <--- 传入 cond

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x, cond) # <--- 传入 cond

        x = self.ending(x)
        x = x + inp

        return x[:, :, :H, :W]

# 方案二修改==========================================================
# =========================================================================
    # 修改 forward 方法
    # def forward(self, inp, imu_inp):
    #     # inp: [B, 3, H, W]  (纯图像)
    #     # imu_inp: [B, 3, H, W] (纯IMU)
        
    #     B, C, H, W = inp.shape
    #     inp = self.check_image_size(inp) # 确保图像尺寸符合 padding 要求
        
    #     # 1. 图像特征提取
    #     x_img = self.intro(inp)
        
    #     # 2. IMU 特征提取
    #     # 注意：IMU 数据通常比较稀疏或重复，不需要 check_image_size，或者假设它已经对齐
    #     x_imu = self.imu_intro(imu_inp)
        
    #     # 3. [核心修改] 特征融合 (Feature Fusion)
    #     # 这里使用最简单的 Element-wise Add (方案一)
    #     # 物理含义：利用 IMU 特征作为 bias 去修正图像特征
    #     x = x_img + x_imu 
        
    #     # --- 下面是原本的 NAFNet 流程，几乎不用动 ---
        
    #     encs = []
    #     for encoder, down in zip(self.encoders, self.downs):
    #         x = encoder(x)
    #         encs.append(x)
    #         x = down(x)

    #     x = self.middle_blks(x)

    #     for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
    #         x = up(x)
    #         x = x + enc_skip
    #         x = decoder(x)

    #     x = self.ending(x)
        
    #     # 全局残差：加上原始模糊图片
    #     x = x + inp

    #     return x[:, :, :H, :W]

# =========================================================================
    # def forward(self, inp):
    #     img = inp[:,:3,:,:]
    #     B, C, H, W = inp.shape
    #     inp = self.check_image_size(inp)

    #     x = self.intro(inp)

    #     encs = []

    #     for encoder, down in zip(self.encoders, self.downs):
    #         x = encoder(x)
    #         encs.append(x)
    #         x = down(x)

    #     x = self.middle_blks(x)

    #     for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
    #         x = up(x)
    #         x = x + enc_skip
    #         x = decoder(x)

    #     x = self.ending(x)
    #     x = x + img

    #     return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x

class NAFNetLocal(Local_Base, NAFNet):
    def __init__(self, *args, train_size=(1, 9, 256, 256), fast_imp=False, **kwargs):

        Local_Base.__init__(self)
        NAFNet.__init__(self, *args, **kwargs)

        N, C, H, W = train_size
        base_size = (int(H * 1.5), int(W * 1.5))

        self.eval()
        with torch.no_grad():
            self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)


if __name__ == '__main__':
    img_channel = 6
    width = 32

    # enc_blks = [2, 2, 4, 8]
    # middle_blk_num = 12
    # dec_blks = [2, 2, 2, 2]

    enc_blks = [1, 1, 1, 2]
    middle_blk_num = 2
    dec_blks = [1, 1, 1, 1]
    
    # net = NAFNet(img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,
    #                   enc_blk_nums=enc_blks, dec_blk_nums=dec_blks)
    #
    #
    # inp_shape = (3, 256, 256)
    #
    # from ptflops import get_model_complexity_info
    #
    # macs, params = get_model_complexity_info(net, inp_shape, verbose=False, print_per_layer_stat=False)
    #
    # params = float(params[:-3])
    # macs = float(macs[:-4])
    #
    # print(macs, params)

    from thop import profile

    model = NAFNet(img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,
                      enc_blk_nums=enc_blks, dec_blk_nums=dec_blks)
    model.eval()
    model = model.cuda()
    # model.init_weights()
    input = torch.randn(1, 6, 1280, 960).cuda()
    # hilbert_curve_large_scale = torch.load('/media/data1/yangyh/video_mamba/RainMamba-main/code/VRDS/Hilbert/hilbert_curve_large_scale.pt')
    # hilbert_curve_small_scale = torch.load('/media/data1/yangyh/video_mamba/RainMamba-main/code/VRDS/Hilbert/hilbert_curve_small_scale.pt')
    flops, params = profile(model, inputs=(input,))
    print(f"FLOPs: {flops / 1e9:.2f} G")  # 转换为GigaFLOPs
    print(f"Params: {params / 1e6:.2f} M")  # 转换为Million参数