import os
import ants
import time
# import gc
import numpy as np
# from skimage.metrics import normalized_mutual_information
from natsort import natsorted
# from skimage.filters import threshold_otsu


def normalize_ants_image(img, method='0-1'):
    img_np = img.numpy()
    img_np[img_np < 0] = 0
    # img_np[img_np > np.percentile(img_np, 99.9)] = np.percentile(img_np, 99.9)
    if method == '0-1':
        min_val = np.min(img_np)
        max_val = np.max(img_np)
        img_norm = (img_np - min_val) / (max_val - min_val)

    return ants.from_numpy(
        img_norm,
        origin=img.origin,
        spacing=img.spacing,
        direction=img.direction
    )


base_file = './Register-HN'
nacpet_path = base_file + '/NACPET_SUV'
ct_path = base_file + '/CT'
nacpet_imgs = natsorted(os.listdir(nacpet_path))
ct_imgs = natsorted(os.listdir(ct_path))
save = base_file + '/CT_reg'

os.makedirs(save, exist_ok=True)

step = 0

for i in range(len(nacpet_imgs)):
    nacpet_img = nacpet_imgs[i]
    ct_img = ct_imgs[i]

    print(nacpet_img)
    print(ct_img)
    patient_id = '_'.join(os.path.splitext(os.path.splitext(ct_img)[0])[0].split('_')[:2])
    print(patient_id)

    print(f"Start reg: no.{step}")
    print(ct_img)
    start_time = time.time()
    fix_img = ants.image_read(os.path.join(nacpet_path, nacpet_img))

    move_img = ants.image_read(os.path.join(ct_path, ct_img))
    outs = ants.registration(fixed=fix_img, moving=move_img, type_of_transform='Rigid')
    reg_img = outs['warpedmovout']
    save_path = os.path.join(save, patient_id + '_CT_reg.nii.gz')

    print("Origin:", reg_img.origin)
    print("Spacing:", reg_img.spacing)
    print("Direction:", reg_img.direction)

    ants.image_write(reg_img, save_path)

    end_time = time.time() - start_time
    print(f"End reg: no.{step}, reg_time: {end_time}")
    step = step + 1
