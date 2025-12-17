import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .GAMD_archs.layers import *
from .GAMD_archs.base_modules import *

class EBlock(nn.Module):
    def __init__(self, out_channel, num_res=8):
        super(EBlock, self).__init__()

        layers = [ResBlock(out_channel, out_channel) for _ in range(num_res)]

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DBlock(nn.Module):
    def __init__(self, channel, num_res=8):
        super(DBlock, self).__init__()

        layers = [ResBlock(channel, channel) for _ in range(num_res)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class AFF(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(AFF, self).__init__()
        self.conv = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=1, stride=1, relu=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x1, x2, x4):
        x = torch.cat([x1, x2, x4], dim=1)
        return self.conv(x)


class SCM(nn.Module):
    def __init__(self, out_plane):
        super(SCM, self).__init__()
        print(out_plane)
        self.main = nn.Sequential(
            BasicConv(9, out_plane// 4, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 4, out_plane // 2, kernel_size=1, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane // 2, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane-9, kernel_size=1, stride=1, relu=True)
        )

        self.conv = BasicConv(out_plane, out_plane, kernel_size=1, stride=1, relu=False)

    def forward(self, x):
        x = torch.cat([x, self.main(x)], dim=1)
        return self.conv(x)


class FAM(nn.Module):
    def __init__(self, channel):
        super(FAM, self).__init__()
        self.merge = BasicConv(channel, channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2):
        x = x1 * x2
        out = x1 + self.merge(x)
        return out


class GAMDpreUNet(nn.Module):
    def __init__(self, num_res=[8,8,8]):
        super(GAMDpreUNet, self).__init__()
        width1 = 16
        width2 = 32
        width3 = 64
        print(f'block nums are: {num_res}')
        print(f'feat nums are {width1, width2, width3}')

        self.Encoder = nn.ModuleList([
            EBlock(width1, num_res[0]),
            EBlock(width2, num_res[1]),
            EBlock(width3, num_res[2]),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(9, width1, kernel_size=3, relu=True, stride=1),
            BasicConv(width1, width2, kernel_size=3, relu=True, stride=2),
            BasicConv(width2, width3, kernel_size=3, relu=True, stride=2),
            BasicConv(width3, width2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(width2, width1, kernel_size=4, relu=True, stride=2, transpose=True)
        ])

        self.Decoder = nn.ModuleList([
            DBlock(width3, num_res[2]),
            DBlock(width2, num_res[1]),
            DBlock(width1, num_res[0])
        ])

        self.Convs = nn.ModuleList([
            BasicConv(width2 * 2, width2, kernel_size=1, relu=True, stride=1),
            BasicConv(width1 * 2, width1, kernel_size=1, relu=True, stride=1),

        ])

        self.ConvsOut = nn.ModuleList(
            [
                BasicConv(width3, 3, kernel_size=3, relu=False, stride=1),
                BasicConv(width2, 3, kernel_size=3, relu=False, stride=1),
                BasicConv(width1, 3, kernel_size=3, relu=False, stride=1)
            ]
        )

        self.AFFs = nn.ModuleList([
            ##AFF是3个卷积
            AFF(width1 + width2 + width3, width1),
            AFF(width1 + width2 + width3, width2)


        ])
        ##FAM是1个卷积+1个乘法
        self.FAM3 = FAM(width3)
        ##SCM是5个卷积
        self.SCM3 = SCM(width3)
        self.FAM2 = FAM(width2)
        self.SCM2 = SCM(width2)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)  ##对输入作两次下采样，得到三个scale的输入
        ##SCM将输入图像转换到特征空间，使用了多个卷积块
        z2 = self.SCM2(x_2)  # 由basic_conv组成的特征提取块
        z4 = self.SCM3(x_4)  # 图像scale与通道数是相反的

        outputs = list()

        # scale
        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)  # resblock

        # scale /2
        z = self.feat_extract[1](res1)
        ##FAM是融合两个特征的信息
        z = self.FAM2(z, z2)  ##融合上一尺度的输出和上当前尺度的输入
        res2 = self.Encoder[1](z)

        # scale /4
        z = self.feat_extract[2](res2)
        z = self.FAM3(z, z4)  ##融合上一尺度的输出和上当前尺度的输入
        z = self.Encoder[2](z)

        # scale/2的输入
        z12 = F.interpolate(res1, scale_factor=0.5)
        z42 = F.interpolate(z, scale_factor=2)

        # scale的输入
        z21 = F.interpolate(res2, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)

        # scale/2和scale要接收3个尺度的输入
        ##decoder用来融合不同scale的输入
        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)

        z = self.Decoder[0](z)
        z_ = self.ConvsOut[0](z)  # 特征通道转输出通道3
        z = self.feat_extract[3](z)
        outputs.append(z_ + x_4[:, :3, :, :])

        z = torch.cat([z, res2], dim=1)
        z = self.Convs[0](z)
        z = self.Decoder[1](z)
        z_ = self.ConvsOut[1](z)  # 特征通道转输出通道3
        z = self.feat_extract[4](z)
        outputs.append(z_ + x_2[:, :3, :, :])

        z = torch.cat([z, res1], dim=1)
        z = self.Convs[1](z)
        z = self.Decoder[2](z)
        z = self.ConvsOut[2](z)
        outputs.append(z + x[:, :3, :, :])
        return outputs








class GAMDUNetPlus(nn.Module):
    def __init__(self, num_res = 20):
        super(GAMDUNetPlus, self).__init__()
        base_channel = 32
        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel*2, num_res),
            EBlock(base_channel*4, num_res),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(9, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel*2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*2, base_channel*4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel*4, base_channel*2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel*2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, 3, kernel_size=3, relu=False, stride=1)
        ])

        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])

        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])

        self.ConvsOut = nn.ModuleList(
            [
                BasicConv(base_channel * 4, 3, kernel_size=3, relu=False, stride=1),
                BasicConv(base_channel * 2, 3, kernel_size=3, relu=False, stride=1),
            ]
        )

        self.AFFs = nn.ModuleList([
            AFF(base_channel * 7, base_channel*1),
            AFF(base_channel * 7, base_channel*2)
        ])

        self.FAM1 = FAM(base_channel * 4)
        self.SCM1 = SCM(base_channel * 4)
        self.FAM2 = FAM(base_channel * 2)
        self.SCM2 = SCM(base_channel * 2)

        self.drop1 = nn.Dropout2d(0.1)
        self.drop2 = nn.Dropout2d(0.1)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)

        outputs = list()

        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)

        z = self.feat_extract[1](res1)
        z = self.FAM2(z, z2)
        res2 = self.Encoder[1](z)

        z = self.feat_extract[2](res2)
        z = self.FAM1(z, z4)
        z = self.Encoder[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)

        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)

        res2 = self.drop2(res2)
        res1 = self.drop1(res1)

        z = self.Decoder[0](z)
        z_ = self.ConvsOut[0](z)
        z = self.feat_extract[3](z)
        x_4 = x_4[:,0:3,:,:]
        outputs.append(z_+x_4)

        z = torch.cat([z, res2], dim=1)
        z = self.Convs[0](z)
        z = self.Decoder[1](z)
        z_ = self.ConvsOut[1](z)
        z = self.feat_extract[4](z)
        x_2 = x_2[:,0:3,:,:]
        outputs.append(z_+x_2)

        z = torch.cat([z, res1], dim=1)
        z = self.Convs[1](z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)
        x = x[:,0:3,:,:]
        outputs.append(z+x)

        return outputs
