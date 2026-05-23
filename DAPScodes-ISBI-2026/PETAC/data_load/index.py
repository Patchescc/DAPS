import numpy as np
from pytorch_msssim import ssim as ssim_function
import SimpleITK as sitk
import random
# from PIL import Image
import cv2


def calculate_ncc(a, b):
    a_mean = np.mean(a)
    b_mean = np.mean(b)
    numerator = np.sum((a - a_mean) * (b - b_mean))
    denominator = np.sqrt(np.sum((a - a_mean) ** 2) * np.sum((b - b_mean) ** 2))
    ncc = numerator / denominator
    return ncc.item()


def calculate_mae(a, b):
    mae = np.mean(np.abs(a - b))
    return mae.item()


def calculate_mse(a, b):
    mse = np.mean((a - b)**2)
    return mse.item()


def calculate_psnr(mse, max_value=1):
    psnr = 10 * np.log10((max_value**2) / mse)
    return psnr


def ssim_loss(output_img, target_img):
    ssim_val = ssim_function(output_img, target_img, data_range=1, size_average=True)
    return 1 - ssim_val


def max_min_norm(image, max, min):
    if max - min != 0:
        image = (image - min) / (max - min)
    elif max != 0:
        image = image / max
    else:
        image = image
    return image


def z_score_norm(image):
    mean = np.mean(image)
    std = np.std(image)
    z_scores = (image - mean) / std
    return z_scores


def resize_image_itk(itkimage, newSpacing=None, newSize=None, newfactor=None, resamplemethod=sitk.sitkNearestNeighbor):
    resampler = sitk.ResampleImageFilter()
    originSize = itkimage.GetSize()
    originSpacing = itkimage.GetSpacing()
    if newSpacing is not None:
        newSpacing = [originSpacing[idx] if newSpacing[idx] is None else newSpacing[idx] for idx in range(len(originSpacing))]
        factor = originSpacing / np.array(newSpacing)
    elif newSize is not None:
        factor = [np.nan if newSize[idx] is None else newSize[idx] / originSize[idx] for idx in range(len(originSize))]
        meanfactor = np.nanmean(factor)
        meanspacing = np.nanmean(
            [np.nan if newSize[idx] is None else originSpacing[idx] for idx in range(len(originSize))])
        factor = [factor[idx] if factor[idx] is not np.nan else originSpacing[idx] / meanspacing * meanfactor for
                  idx in range(len(originSize))]
    else:
        factor = np.array(originSpacing) / originSpacing[2] * newfactor
    factor = np.nan_to_num(factor, nan=1.0)
    tempSize = np.asarray(originSize * factor, np.int32).tolist()

    if newSize is None:
        newSize = tempSize
    newSize = [tempSize[idx] if newSize[idx] is None else newSize[idx] for idx in range(3)]
    tempSpacing = np.asarray(originSpacing / factor, np.int32).tolist()

    if newSpacing is None:
        newSpacing = tempSpacing
    tempSize = np.maximum(tempSize, newSize).tolist()

    for idx in range(3):
        newSpacing[idx] = tempSpacing[idx] if newSpacing[idx] is None else newSpacing[idx]
    resampler.SetReferenceImage(itkimage)
    resampler.SetSize(tempSize)
    resampler.SetOutputSpacing(newSpacing)
    resampler.SetInterpolator(resamplemethod)
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(itkimage.GetPixelID())
    itkimgResampled = resampler.Execute(itkimage)
    lowerBoundSz = [(tempSize[idx] - newSize[idx]) // 2 for idx in range(len(tempSize))]
    upperBoundSz = [(tempSize[idx] - newSize[idx] - lowerBoundSz[idx]) for idx in range(len(tempSize))]
    itkimgResampled = sitk.Crop(itkimgResampled, lowerBoundaryCropSize=lowerBoundSz, upperBoundaryCropSize=upperBoundSz)
    return itkimgResampled


def center_crop_3d(image_array, new_size):
    original_shape = image_array.shape
    min_value = np.min(image_array)
    background = np.full(new_size, min_value, dtype=image_array.dtype)
    start_idx = [max((ns - os) // 2, 0) for ns, os in zip(new_size, original_shape)]
    end_idx_background = [si + os for si, os in zip(start_idx, original_shape)]
    start_idx_image = [max((os - ns) // 2, 0) for os, ns in zip(original_shape, new_size)]
    end_idx_image = [si + ns for si, ns in zip(start_idx_image, new_size)]
    region_slices_background = tuple(slice(si, ei) for si, ei in zip(start_idx, end_idx_background))
    region_slices_image = tuple(slice(si, ei) for si, ei in zip(start_idx_image, end_idx_image))
    background[region_slices_background] = image_array[region_slices_image]
    return background


def normalization(image, max, min):
    image = (image - min) / (max - min)
    return image


def center_crop(img, new_shape):
    center = [i // 2 for i in img.shape]
    start = [center[i] - new_shape[i] // 2 for i in range(len(new_shape))]
    end = [start[i] + new_shape[i] for i in range(len(new_shape))]
    cropped_img = img[start[0]:end[0], start[1]:end[1]]
    return cropped_img


def center_crop_padding(image_array, new_size):
    original_shape = image_array.shape
    min_value = np.min(image_array)
    background = np.full(new_size, min_value, dtype=image_array.dtype)
    start_idx = [max((ns - os) // 2, 0) for ns, os in zip(new_size, original_shape)]
    end_idx_background = [si + os for si, os in zip(start_idx, original_shape)]
    start_idx_image = [max((os - ns) // 2, 0) for os, ns in zip(original_shape, new_size)]
    end_idx_image = [si + ns for si, ns in zip(start_idx_image, new_size)]
    region_slices_background = tuple(slice(si, ei) for si, ei in zip(start_idx, end_idx_background))
    region_slices_image = tuple(slice(si, ei) for si, ei in zip(start_idx_image, end_idx_image))
    background[region_slices_background] = image_array[region_slices_image]
    return background


def standard_normalization(IMG, remove_tail=True, divide='mean'):
    data = sitk.GetArrayFromImage(IMG)
    data = data - np.min(data)
    IMG = IMG - np.min(data)
    _, meanvalue, stdvalue = np.max(data), np.mean(data), np.std(data)
    # print(maxvalue, meanvalue, stdvalue)
    data_mask = np.logical_and(data > 0.1 * meanvalue, data < meanvalue + stdvalue * 3.0)
    mean, std = np.mean(data[data_mask]), np.std(data[data_mask])
    if divide == 'mean':
        nIMG = (IMG - mean) / mean
        min = -1
    else:
        nIMG = (IMG - mean) / std
        min = -mean / std
    if remove_tail:
        nIMG = (nIMG - min) / 2.0
        nIMG = sitk.Cast(sitk.Minimum(nIMG - 2.0, sitk.Sqrt(sitk.Maximum(nIMG - 2.0, 0))), sitk.sitkFloat32) + 2.0
        # nIMG = (nIMG - min) / 2.0
        # nIMG = sitk.Cast(
        #     sitk.Minimum(nIMG - 1.5, sitk.Sigmoid(nIMG - 1.5, outputMaximum=0.5, outputMinimum=0)) + 1.5, sitk.sitkFloat32)
    else:
        nIMG = sitk.Cast(nIMG - min, sitk.sitkFloat32) / 2.0
    return nIMG


def get_aug_crops(center, shift, aug_step, aug_count=1, aug_index=(1,), aug_model='sequency'):
    if aug_model == 'random':
        aug_crops = [
            [center[dim] + min(random.randrange(-shift[dim], shift[dim] + aug_step[dim], aug_step[dim]), shift[dim])
             for dim in range(3)] for idx in range(aug_count)]
        count_of_augs = aug_count
    elif aug_model == 'sequency':
        aug_all_crops = [[center[0] + min(idx, shift[0]),
                          center[1] + min(idy, shift[1]),
                          center[2] + min(idz, shift[2]),
                          ] for idx in np.arange(-shift[0], shift[0] + aug_step[0], aug_step[0])
                         for idy in np.arange(-shift[1], shift[1] + aug_step[1], aug_step[1])
                         for idz in np.arange(-shift[2], shift[2] + aug_step[2], aug_step[2])]
        aug_crops = [aug_all_crops[idx % len(aug_all_crops)] for idx in aug_index]
        count_of_augs = len(aug_all_crops)
    else:
        aug_crops = [center]
        count_of_augs = 1
    return aug_crops, count_of_augs


def high_pass_filter(shape, cutoff_radius, filter_type='ideal'):
    rows, cols = shape
    center_row, center_col = rows // 2, cols // 2
    Y, X = np.ogrid[:rows, :cols]
    distance = np.sqrt((X - center_col)**2 + (Y - center_row)**2)

    if filter_type == 'ideal':
        mask = distance > cutoff_radius
    elif filter_type == 'gaussian':
        sigma = cutoff_radius
        mask = 1 - np.exp(-(distance**2 / (2 * sigma**2)))
    elif filter_type == 'butterworth':
        n = 2  # Order of the filter
        mask = 1 / (1 + (cutoff_radius / distance)**(2 * n))

    return mask


def get_image_edges(img):
    gray_img = (img * 255).astype(np.uint8)

    sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)

    edges = cv2.magnitude(sobel_x, sobel_y)

    edges = np.clip(edges / np.max(edges), 0, 1)

    return edges
