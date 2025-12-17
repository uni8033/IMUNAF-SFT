import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .GAMD_archs.layers import *
from .GAMD_archs.base_modules import *

class noimuGAMDUNet(nn.Module):
    def __init__(self, num_res=[8,8,8], width = [16,32,64]):
        super(noimuGAMDUNet, self).__init__()

    # def __init__(self, img_channel=3, width=16, out_channel=3, middle_blk_num=2, enc_blk_nums=[1, 1, 1],
    #              dec_blk_nums=[1, 1, 1]):
    #     super().__init__()
        # num_res = [4, 4, 4]
        # width = [16,32,64,128,256,512,1024]
        # width = [16,32,64]

        print(f'sum width is {sum(width)}')

        print(f'block nums are: {num_res}')
        print(f'feat nums are {width}')
        num_layers = len(num_res)
        self.num_layers = num_layers
        self.Encoder = nn.ModuleList([])
        self.Decoder = nn.ModuleList([])
        for layer_idx in range(num_layers):
            self.Encoder.append(
                EBlock(width[layer_idx], num_res[layer_idx])
            )
            self.Decoder.append(
                EBlock(width[num_layers-1-layer_idx], num_res[num_layers-1-layer_idx])
            )

        self.feat_extract_encoder = nn.ModuleList([])
        for layer_idx in range(num_layers):
            if layer_idx==0:
                self.feat_extract_encoder.append(BasicConv(3, width[layer_idx], kernel_size=3, relu=True, stride=1))
            else:
                self.feat_extract_encoder.append(BasicConv(width[layer_idx-1], width[layer_idx], kernel_size=3, relu=True, stride=2))

        self.feat_extract_decoder = nn.ModuleList([])
        for layer_idx in range(num_layers):
            reverse_layer_idx = num_layers-1-layer_idx
            if reverse_layer_idx!=0:
                self.feat_extract_decoder.append(BasicConv(width[reverse_layer_idx], width[reverse_layer_idx-1], kernel_size=4, relu=True, stride=2, transpose=True))


        self.Convs = nn.ModuleList([])
        for layer_idx in range(num_layers):
            reverse_layer_idx = num_layers-1-layer_idx
            # if layer_idx!=0:
            self.Convs.append(
                BasicConv(width[reverse_layer_idx] * 2, width[reverse_layer_idx], kernel_size=1, relu=True, stride=1)
            )

        self.ConvsOut = nn.ModuleList([])
        for layer_idx in range(num_layers):
            reverse_layer_idx = num_layers - 1 - layer_idx
            self.ConvsOut.append(
                BasicConv(width[reverse_layer_idx], 3, kernel_size=3, relu=False, stride=1)
            )
        ##cat+2个卷积
        self.AFFs = nn.ModuleList([])
        for layer_idx in range(num_layers):
            self.AFFs.append(AFF(sum(width), width[layer_idx]))

        ##FAM是1个卷积+1个乘法
        self.FAMs = nn.ModuleList([])
        for layer_idx in range(num_layers):
            # if layer_idx!=0:
            self.FAMs.append(FAM(width[layer_idx]))

        ##SCM是5个卷积
        self.SCMs = nn.ModuleList([])
        for layer_idx in range(num_layers):
            # if layer_idx!=0:
            self.SCMs.append(SCM3(width[layer_idx]))

    def forward(self, x):
        ##获得multi scale的input
        x_ds = []
        x_ds.append(x)
        for layer_idx in range(self.num_layers-1):
            x_ds_current = F.interpolate(x_ds[layer_idx], scale_factor=0.5)
            # x_ds_current[:, [3, 4, 6, 7], :, :] = (x_ds_current[:, [3, 4, 6, 7], :, :] - 127 / 255) / 2 + 127 / 255
            x_ds.append(x_ds_current)
            # print(x_ds_current[0,:,10,10]*255)
        ##SCM将输入图像转换到特征空间
        z_ds = []
        for layer_idx in range(1, self.num_layers):
            z_ds.append(
                self.SCMs[layer_idx](x_ds[layer_idx])
            )

        #Encoder
        res = []
        for scale_idx in range(self.num_layers):
            ##第一层
            if scale_idx == 0:
                x_ = self.feat_extract_encoder[scale_idx](x)
                res.append(self.Encoder[scale_idx](x_))
            else:
                z = self.feat_extract_encoder[scale_idx](res[scale_idx-1])
                ##FAM是融合两个特征的信息
                z = self.FAMs[scale_idx](z, z_ds[scale_idx-1])  ##融合上一尺度的输出和上当前尺度的输入
                res.append(self.Encoder[scale_idx](z))

        ##使用AFF模块融合不同scale的信息
        output_of_AFF = []
        for scale_idx in range(self.num_layers-1):
            res4AFF=[]
            for i in range(self.num_layers):
                if i != scale_idx:
                    res4AFF_current = F.interpolate(res[i], scale_factor=2**(i-scale_idx))

                elif i == scale_idx:
                    res4AFF_current = res[i]
                res4AFF.append(res4AFF_current)

            output_of_AFF_current = self.AFFs[scale_idx](res4AFF)
            output_of_AFF.append(output_of_AFF_current)

        outputs = list()
        #Decoder
        for scale_idx in range(self.num_layers):
            reverse_scale_idx = self.num_layers-1-scale_idx
            if scale_idx == 0:
                z = self.Decoder[scale_idx](res[-1])
                z_ = self.ConvsOut[scale_idx](z)  # 特征通道转输出通道3
                z = self.feat_extract_decoder[scale_idx](z)
                outputs.append(z_ + x_ds[-1][:, :3, :, :])
            elif scale_idx == self.num_layers-1:
                z = torch.cat([z, output_of_AFF[reverse_scale_idx]], dim=1)
                z = self.Convs[scale_idx](z)
                z = self.Decoder[scale_idx](z)
                z_ = self.ConvsOut[scale_idx](z)  # 特征通道转输出通道3
                outputs.append(z_ + x_ds[reverse_scale_idx][:, :3, :, :])
            else:
                z = torch.cat([z, output_of_AFF[reverse_scale_idx]], dim=1)
                z = self.Convs[scale_idx](z)
                z = self.Decoder[scale_idx](z)
                z_ = self.ConvsOut[scale_idx](z)  # 特征通道转输出通道3
                z = self.feat_extract_decoder[scale_idx](z)
                outputs.append(z_ + x_ds[reverse_scale_idx][:, :3, :, :])
        # z = torch.cat([z, res2], dim=1)
        # z = self.Convs[0](z)
        # z = self.Decoder[1](z)
        # z_ = self.ConvsOut[1](z)  # 特征通道转输出通道3
        # z = self.feat_extract[4](z)
        # outputs.append(z_ + x_2[:, :3, :, :])
        #
        # z = torch.cat([z, res1], dim=1)
        # z = self.Convs[1](z)
        # z = self.Decoder[2](z)
        # z = self.ConvsOut[2](z)
        # outputs.append(z + x[:, :3, :, :])
        return outputs
