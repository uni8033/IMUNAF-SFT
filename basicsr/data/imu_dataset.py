# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from BasicSR (https://github.com/xinntao/BasicSR)
# Copyright 2018-2020 BasicSR Authors
# ------------------------------------------------------------------------
import numpy as np
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.data_util import (imu_paired_paths_from_folder)
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor, padding


class imu_dataset(data.Dataset):
    """Paired image dataset for image restoration.

    Read LQ (Low Quality, e.g. LR (Low Resolution), blurry, noisy, etc) and
    GT image pairs.

    There are three modes:
    1. 'lmdb': Use lmdb files.
        If opt['io_backend'] == lmdb.
    2. 'meta_info_file': Use meta information file to generate paths.
        If opt['io_backend'] != lmdb and opt['meta_info_file'] is not None.
    3. 'folder': Scan folders to generate paths.
        The rest.

    Args:
        opt (dict): Config for train datasets. It contains the following keys:
            dataroot_gt (str): Data root path for gt.
            dataroot_lq (str): Data root path for lq.
            meta_info_file (str): Path for meta information file.
            io_backend (dict): IO backend type and other kwarg.
            filename_tmpl (str): Template for each filename. Note that the
                template excludes the file extension. Default: '{}'.
            gt_size (int): Cropped patched size for gt patches.
            use_flip (bool): Use horizontal flips.
            use_rot (bool): Use rotation (use vertical flip and transposing h
                and w for implementation).

            scale (bool): Scale, which will be added automatically.
            phase (str): 'train' or 'val'.
    """

    def __init__(self, opt):
        super(imu_dataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.gt_folder, self.lq_folder, self.imu_folder = opt['dataroot_gt'], opt['dataroot_lq'], opt['dataroot_imu']
        if 'filename_tmpl' in opt:
            self.filename_tmpl = opt['filename_tmpl']
        else:
            self.filename_tmpl = '{}'

        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif 'meta_info_file' in self.opt and self.opt[
                'meta_info_file'] is not None:
            self.paths = paired_paths_from_meta_info_file(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'],
                self.opt['meta_info_file'], self.filename_tmpl)
        else:
            self.paths = imu_paired_paths_from_folder(
                [self.lq_folder, self.imu_folder, self.gt_folder], ['lq', 'imu','gt'],
                self.filename_tmpl)

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']

        # Load gt and lq images. Dimension order: HWC; channel order: BGR;
        # image range: [0, 1], float32.
        gt_path = self.paths[index]['gt_path']
        # print('gt path,', gt_path)
        img_bytes = self.file_client.get(gt_path, 'gt')
        try:
            img_gt = imfrombytes(img_bytes, float32=True)
        except:
            raise Exception("gt path {} not working".format(gt_path))

        lq_path = self.paths[index]['lq_path']
        # print(lq_path, cp_path, ep_path, gt_path)
        # print(', lq path', lq_path)
        img_bytes = self.file_client.get(lq_path, 'lq')
        try:
            img_lq = imfrombytes(img_bytes, float32=True)
        except:
            raise Exception("lq path {} not working".format(lq_path))

        imu_path = self.paths[index]['imu_path']
        img_bytes = self.file_client.get(imu_path, 'imu')

        try:
            img_imu = imfrombytes(img_bytes, float32=True)
        except:
            raise Exception("lq path {} not working".format(lq_path))
        
        # =======================================================================

        # [修改点 1]：为了保证 RandomCrop 和 Augment (翻转/旋转) 的一致性，
        # 我们暂时保留 concatenate，等做完增强后再拆分。
        # 假设 img_lq 是 BGR 3通道，img_imu 是 N通道
        c_lq = img_lq.shape[2] # 记录一下图片的通道数，通常是3
        img_lq_concat = np.concatenate([img_lq, img_imu], axis=2)

        # augmentation for training
        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            # padding
            img_gt, img_lq_concat = padding(img_gt, img_lq_concat, gt_size)

            # random crop
            img_gt, img_lq_concat = paired_random_crop(img_gt, img_lq_concat, gt_size, scale,
                                                gt_path)
            # flip, rotation
            img_gt, img_lq_concat = augment([img_gt, img_lq_concat], self.opt['use_flip'],
                                     self.opt['use_rot'])

        # [修改点 2]：增强做完了，现在把它们拆开
        # img_lq 取前 3 个通道，img_imu 取剩下的通道
        img_lq = img_lq_concat[:, :, :c_lq]
        img_imu = img_lq_concat[:, :, c_lq:]

        # [修改点 3]：分别转 Tensor
        # 图片：BGR 转 RGB (bgr2rgb=True)
        # IMU：不需要转颜色空间，只转通道 HWC -> CHW (bgr2rgb=False)
        img_gt, img_lq = img2tensor([img_gt, img_lq],
                                    bgr2rgb=True,
                                    float32=True)
        
        img_imu = img2tensor(img_imu, bgr2rgb=False, float32=True)

        # normalize (只对图像做归一化，IMU通常保持原值或单独处理)
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        # [修改点 4]：返回字典中增加 'imu' 字段
        return {
            'lq': img_lq,
            'gt': img_gt,
            'imu': img_imu,  # <--- 这里独立返回
            'lq_path': lq_path,
            'gt_path': gt_path
        }

        # =======================================================================

        # img_lq = np.concatenate([img_lq, img_imu], axis=2)
        # # augmentation for training
        # if self.opt['phase'] == 'train':
        #     gt_size = self.opt['gt_size']
        #     # padding
        #     img_gt, img_lq = padding(img_gt, img_lq, gt_size)

        #     # random crop
        #     img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, scale,
        #                                         gt_path)
        #     # flip, rotation
        #     img_gt, img_lq = augment([img_gt, img_lq], self.opt['use_flip'],
        #                              self.opt['use_rot'])

        # # TODO: color space transform
        # # BGR to RGB, HWC to CHW, numpy to tensor
        # img_gt, img_lq = img2tensor([img_gt, img_lq],
        #                             bgr2rgb=True,
        #                             float32=True)
        # # normalize
        # if self.mean is not None or self.std is not None:
        #     normalize(img_lq, self.mean, self.std, inplace=True)
        #     normalize(img_gt, self.mean, self.std, inplace=True)

        # return {
        #     'lq': img_lq,
        #     'gt': img_gt,
        #     'lq_path': lq_path,
        #     'gt_path': gt_path
        # }
        # ==========================================================

    def __len__(self):
        return len(self.paths)
