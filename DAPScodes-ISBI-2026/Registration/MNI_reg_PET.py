import csv
import os
import ants
import time
import gc
import numpy as np
# from skimage.metrics import normalized_mutual_information
from natsort import natsorted
# from skimage.filters import threshold_otsu
from scipy.stats import pearsonr
# from skimage.metrics import normalized_mutual_information
from skimage.metrics import structural_similarity
from sklearn.metrics import normalized_mutual_info_score

# export TMPDIR=/raid5/huangc/tmp_ants
tmp_path = '/raid5/huangc/tmp_ants'
if not os.path.exists(tmp_path):
    os.makedirs(tmp_path, exist_ok=True)

os.environ['TMPDIR'] = tmp_path
os.environ['TEMP'] = tmp_path
os.environ['TMP'] = tmp_path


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
nacpet_imgs = natsorted(os.listdir(nacpet_path))

save_pet = base_file + '/Template_PET_reg'
os.makedirs(save_pet, exist_ok=True)
save_ct = base_file + '/Template_CT_reg'
os.makedirs(save_ct, exist_ok=True)

pet_img = 'MNI_PET_resampled.nii.gz'
ct_img = 'MNI_CT_resampled_normalized.nii.gz'

step = 0


def copy_geometry(target_img, ref_img):
    target_img.set_origin(ref_img.origin)
    target_img.set_spacing(ref_img.spacing)
    target_img.set_direction(ref_img.direction)
    return target_img


csv_file_path = os.path.join(base_file, 'registration_metrics.csv')
with open(csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Patient_ID', 'NMI', 'Correlation', 'MSE', 'SSIM'])

nmi_list = []
corr_list = []
mse_list = []
ssim_list = []

for i in range(len(nacpet_imgs)):
    # i = 1
    print(f"Start reg: no.{step}")
    start_time = time.time()
    nacpet_img = nacpet_imgs[i]
    print(nacpet_img)
    patient_id = '_'.join(os.path.splitext(os.path.splitext(nacpet_img)[0])[0].split('_')[:2])
    print(patient_id)
    fix_img = ants.image_read(os.path.join(nacpet_path, nacpet_img))
    move_img = ants.image_read(pet_img)
    fix_img = normalize_ants_image(fix_img, method='0-1')

    mask = (fix_img > 0.03)
    fix_img_mask = fix_img * mask

    move_img = copy_geometry(move_img, fix_img_mask)
    move_img = normalize_ants_image(move_img, method='0-1')

    move_ct_img = ants.image_read(ct_img)
    move_ct_img = copy_geometry(move_ct_img, fix_img_mask)

    outs = ants.registration(
        fixed=fix_img_mask,
        moving=move_img,
        type_of_transform='SyN',
        grad_step=0.2,
        reg_iterations=(40, 20, 0),
        metric='CC',
        flow_sigma=2.0,
        random_seed=1,
        verbose=False
    )

    reg_img = outs['warpedmovout']

    save_pet_path = os.path.join(save_pet, patient_id + '_Temp_PET_reg.nii.gz')
    ants.image_write(reg_img, save_pet_path)

    reg_ct_img = ants.apply_transforms(fix_img_mask, move_ct_img, transformlist=outs['fwdtransforms'], interpolator='linear')
    save_ct_path = os.path.join(save_ct, patient_id + '_Temp_CT_reg.nii.gz')
    ants.image_write(reg_ct_img, save_ct_path)

    fix_np = fix_img.numpy().flatten()
    reg_np = reg_img.numpy().flatten()

    fix_masked = fix_np
    reg_masked = reg_np

    if len(fix_masked) > 0:
        nmi = normalized_mutual_info_score(fix_masked, reg_masked)
        corr_coef, _ = pearsonr(fix_masked, reg_masked)
        mse = np.mean((fix_masked - reg_masked) ** 2)
        fix_3d = fix_img.numpy()
        reg_3d = reg_img.numpy()
        mse = np.mean((fix_3d - reg_3d) ** 2)
        ssim = structural_similarity(fix_3d, reg_3d, data_range=1.0)
        nmi_list.append(nmi)
        corr_list.append(corr_coef)
        mse_list.append(mse)
        ssim_list.append(ssim)
        print(f"Patient {patient_id} Registration Metrics:")
        print(f"  NMI: {nmi:.4f}")
        print(f"  Correlation: {corr_coef:.4f}")
        print(f"  MSE: {mse:.6f}")
        print(f"  SSIM: {ssim:.4f}")
        print("-" * 40)

        with open(csv_file_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([patient_id, nmi, corr_coef, mse, ssim])

    print('Successfully saved')

    gc.collect()

    end_time = time.time() - start_time
    print(f"End reg: no.{step}, reg_time: {end_time}")
    step = step + 1


if len(nmi_list) > 0:
    print("\n" + "=" * 40)
    print("Final Average Registration Metrics:")
    print(f"  Average NMI: {np.mean(nmi_list):.4f}")
    print(f"  Average Correlation: {np.mean(corr_list):.4f}")
    print(f"  Average MSE: {np.mean(mse_list):.6f}")
    print(f"  Average SSIM: {np.mean(ssim_list):.4f}")
    print("=" * 40)
