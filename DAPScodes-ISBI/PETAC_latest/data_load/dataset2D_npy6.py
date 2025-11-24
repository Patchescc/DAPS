import numpy as np
import torch
from torch.utils.data import Dataset
import os
from natsort import natsorted
# import nibabel as nib
# from scipy.ndimage import zoom
import random
# import SimpleITK as sitk
from data_load.index import max_min_norm, resize_image_itk, center_crop, center_crop_padding, z_score_norm
# from PIL import Image


class PTCT_dataset(Dataset):
    def __init__(self, base_file, dataset_type='train'):
        self.base_file = base_file

        self.file_path = os.path.join(base_file, dataset_type)
        self.dataset_type = dataset_type

        self.file_paths = {
            'NACPET': 'NACPET_SUV',
            'ACPET': 'ACPET_SUV',
            'CT_reg_gaussian': 'CT_reg_gaussian',
            'Template_CT_reg_gaussian': 'Template_CT_reg_gaussian',
            'MRI_MNI': 'MRI_MNI',
            'MRI_FAST': 'MRI_FAST',
            'MRI_Harvard': 'MRI_Harvard',
            'Template_PET_reg': 'Template_PET_reg',
            # 'Template_PET_reg': 'Template_PET_reg',
            # 'sCT_DAPS': 'sCT_DAPS',
            # 'sCT_UNet': 'sCT_UNet',
            # 'sCT_cGAN': 'sCT_cGAN',
            # 'sCT_TCGAN': 'sCT_TCGAN',
            # 'sCT_ASEG': 'sCT_ASEG',
        }

        self.files = {key: natsorted([f for f in os.listdir(os.path.join(self.file_path, val)) if f.endswith('.npy')])
                      for key, val in self.file_paths.items()}

        # files = {key: natsorted([f for f in os.listdir(os.path.join(file_path, val)) if f.endswith('.npy')])
        #               for key, val in file_paths.items()}

        self.max_min_norm = max_min_norm
        self.z_score_norm = z_score_norm
        self.resize_image_itk = resize_image_itk
        self.center_crop = center_crop
        self.center_padding = center_crop_padding

    def __len__(self):
        return len(self.files['NACPET'])

    def __getitem__(self, idx):

        nac_file = self.files['NACPET'][idx]
        nac_name = os.path.splitext(nac_file)[0]
        parts = nac_name.split('_')
        slice_str = parts[-1]
        slice_num = int(slice_str)

        prev_slice = str(slice_num - 1)
        next_slice = str(slice_num + 1)

        paths_dict = {}
        for key in self.file_paths:

            current_path = os.path.join(self.file_path, self.file_paths[key], self.files[key][idx])
            # current_path = os.path.join(file_path, file_paths['NACPET'], files['NACPET'][200])
            base_name = os.path.splitext(self.files[key][idx])[0]
            base_parts = base_name.split('_')

            prev_parts = base_parts.copy()
            prev_parts[-1] = prev_slice
            prev_path = os.path.join(self.file_path, self.file_paths[key], '_'.join(prev_parts) + '.npy')

            next_parts = base_parts.copy()
            next_parts[-1] = next_slice
            next_path = os.path.join(self.file_path, self.file_paths[key], '_'.join(next_parts) + '.npy')

            paths_dict[key] = [
                prev_path if os.path.exists(prev_path) else current_path,
                current_path,
                next_path if os.path.exists(next_path) else current_path
            ]

        images = {}
        for key in paths_dict:
            channels = []
            for path in paths_dict[key]:
                img = np.load(path)
                channels.append(img)

            images[key] = np.stack(channels, axis=-1)

        padding_size = (320, 320, 3)
        for key in images:
            images[key] = self.center_padding(images[key], padding_size)

        # padding_size = (320, 320, 3)
        # for key in images:
        #     images[key] = center_crop_padding(images[key], padding_size)

        # images['NACPET'] = center_crop_padding(images['NACPET'], padding_size)

        # random crop
        if self.dataset_type in ['train',]:
            x = random.randint(0, images['NACPET'].shape[0] - 256)
            y = random.randint(0, images['NACPET'].shape[1] - 256)
            cropped_images = {key: img[x: x + 256, y: y + 256] for key, img in images.items()}

        else:
            new_shape = (256, 256, 3)
            cropped_images = {key: center_crop(img, new_shape) for key, img in images.items()}

        cropped_images = {key: np.transpose(img, (2, 0, 1)) for key, img in cropped_images.items()}

        tensors = {key: torch.from_numpy(img).float() for key, img in cropped_images.items()}

        for key in tensors:
            tensors[key] = 2 * tensors[key] - 1

        sample = {
            'NACPET': tensors['NACPET'],
            'NACPET_slides': tensors['NACPET'][[0, 2], :, :],
            'ACPET': tensors['ACPET'][1, :, :].unsqueeze(0),
            'CT_reg_gaussian': tensors['CT_reg_gaussian'][1, :, :].unsqueeze(0),
            'Template_CT_reg_gaussian': tensors['Template_CT_reg_gaussian'][1, :, :].unsqueeze(0),
            'MRI_MNI': tensors['MRI_MNI'][1, :, :].unsqueeze(0),
            'MRI_FAST': tensors['MRI_FAST'][1, :, :].unsqueeze(0),
            'MRI_Harvard': tensors['MRI_Harvard'][1, :, :].unsqueeze(0),
            'Template_PET_reg': tensors['Template_PET_reg'][1, :, :].unsqueeze(0),
            # 'Template_PET_reg': tensors['Template_PET_reg'][1, :, :].unsqueeze(0),
            # 'sCT_DAPS': tensors['sCT_DAPS'][1, :, :].unsqueeze(0),
            # 'sCT_UNet': tensors['sCT_UNet'][1, :, :].unsqueeze(0),
            # 'sCT_cGAN': tensors['sCT_cGAN'][1, :, :].unsqueeze(0),
            # 'sCT_TCGAN': tensors['sCT_TCGAN'][1, :, :].unsqueeze(0),
            # 'sCT_ASEG': tensors['sCT_ASEG'][1, :, :].unsqueeze(0),
            'NACpath': self.files['NACPET'][idx],
            'ACpath': self.files['ACPET'][idx],
            'CTpath': self.files['CT_reg_gaussian'][idx],
            'paths_dict': paths_dict['NACPET']
        }

        return sample
