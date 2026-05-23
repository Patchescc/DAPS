from tqdm import tqdm
import torch
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio
from matplotlib import pyplot as plt
import os
from data_load.index import calculate_mae, calculate_ncc
import numpy as np
# from diffusers.utils import randn_tensor
from natsort import natsorted
import piq


def val_2D_diffusion_flow_acc_CT(model, val_dataloader, device, epoch, folder_name, ema_helper, accelerator, test=False, ode=None, dataset=None):
    model.eval()
    model_val = accelerator.unwrap_model(model)
    model_val.eval()
    total_loss = 0.0
    step = 0

    process = tqdm(val_dataloader, disable=not accelerator.is_local_main_process)

    with torch.no_grad():
        for sample in process:
            step += 1
            inputs, gts = sample['NACPET'], sample['CT_reg_gaussian']
            noise = torch.randn(gts.shape).to(device)
            inputs, gts = inputs.to(device), gts.to(device)
            outputs = noise
            if ode == 'Euler':
                steps = 50
                t0, t1 = 0.0, 1.0
                dt = (t1 - t0) / steps
                timesteps = torch.ones(inputs.size(0)).to(device)
                for _ in range(steps):
                    with torch.no_grad():
                        model_inputs = outputs
                        cond1 = sample['NACPET'].to(device)
                        # cond2 = torch.zeros_like(sample['CT_reg_gaussian']).to(device)
                        cond2 = sample['Template_CT_reg_gaussian'].to(device)
                        velocity_pred = model_val(x=model_inputs, x_cond1=cond1, x_cond2=cond2, timestep=timesteps.squeeze())
                        outputs = outputs - dt * velocity_pred
                        timesteps = timesteps - dt

            outputs = torch.clamp(outputs, -1., 1.)
            loss = torch.nn.L1Loss()(outputs, gts)

            outputs_np = 0.5 * outputs.cpu().detach().numpy() + 0.5
            gts_np = 0.5 * gts.cpu().detach().numpy() + 0.5
            total_loss += loss.item()

            if test is True:
                save_path = f'./model/{folder_name}/{dataset}_pred_latest'
                save_path_png = f'./model/{folder_name}/{dataset}_predpng_latest'
            else:
                save_path = f'./model/{folder_name}/pred'
                save_path_png = f'./model/{folder_name}/predpng'

            outputs_dir = os.path.join(save_path, 'outputs')
            gts_dir = os.path.join(save_path, 'gts')
            os.makedirs(outputs_dir, exist_ok=True)
            os.makedirs(gts_dir, exist_ok=True)

            outputs_png_dir = os.path.join(save_path_png, 'outputs')
            gts_png_dir = os.path.join(save_path_png, 'gts')
            os.makedirs(outputs_png_dir, exist_ok=True)
            os.makedirs(gts_png_dir, exist_ok=True)

            for i in range(outputs_np.shape[0]):
                ac_filename = os.path.basename(sample['CTpath'][i])
                pred_filename = ac_filename.replace('CT', 'predCT')

                output_save_path = os.path.join(outputs_dir, pred_filename)
                np.save(output_save_path, outputs_np[i, 0])
                gt_save_path = os.path.join(gts_dir, ac_filename)
                np.save(gt_save_path, gts_np[i, 0])

                output_png_path = os.path.join(outputs_png_dir, pred_filename.replace('.npy', '.png'))
                save_as_png(outputs_np[i, 0], output_png_path)
                gt_png_path = os.path.join(gts_png_dir, ac_filename.replace('.npy', '.png'))
                save_as_png(gts_np[i, 0], gt_png_path)
                # if accelerator.is_main_process:
                #     print(f"NAC_path: {sample['NACpath']}, AC_path: {sample['ACpath']}, CT_path: {sample['CTpath']}")
            process.set_description(f"Epoch: {epoch}, val Loss: {total_loss / step:.8f}, Current step MAE: {loss.item():.8f}")

        val_loss = total_loss / len(val_dataloader)
        para = {'val loss': val_loss}

        torch.cuda.empty_cache()
    return para


def save_as_png(data, path):
    data_normalized = data
    plt.imsave(path, data_normalized, cmap='gray', format='png')


def metrics_acc(epoch, folder_name, para, lpips, accelerator, test=False, dataset=None):
    if test is True:
        outputs_dir = f'./model/{folder_name}/{dataset}_pred_latest/outputs'
        gts_dir = f'./model/{folder_name}/{dataset}_pred_latest/gts'
    else:
        outputs_dir = f'./model/{folder_name}/pred/outputs'
        gts_dir = f'./model/{folder_name}/pred/gts'
    outputs_path = natsorted([f for f in os.listdir(outputs_dir) if f.endswith('.npy')])
    gts_path = natsorted([f for f in os.listdir(gts_dir) if f.endswith('.npy')])
    assert (len(outputs_path) == len(gts_path))
    outputs_stack = []
    gts_stack = []
    stack_size = 128
    patient_num = 0
    total_mae = 0.0
    total_psnr = 0.0
    total_ncc = 0.0
    total_ssim = 0.0
    total_vif = 0.0
    total_lpips = 0.0

    mae_list = []
    psnr_list = []
    ncc_list = []
    ssim_list = []
    vif_list = []
    lpips_list = []

    count = 0
    for i in range(len(outputs_path)):
        outputs = np.load(os.path.join(outputs_dir, outputs_path[i]))
        gts = np.load(os.path.join(gts_dir, gts_path[i]))

        outputs_torch = torch.from_numpy(outputs).unsqueeze(0).unsqueeze(0)
        gts_torch = torch.from_numpy(gts).unsqueeze(0).unsqueeze(0)
        outputs_torch = outputs_torch.to(accelerator.device)
        gts_torch = gts_torch.to(accelerator.device)
        lpips_item = lpips(outputs_torch, gts_torch).detach().cpu().item()
        total_lpips += lpips_item

        vif = piq.vif_p(outputs_torch, gts_torch, data_range=1).detach().cpu().item()
        total_vif += vif

        lpips_list.append(lpips_item)
        vif_list.append(vif)

        outputs_stack.append(outputs)
        gts_stack.append(gts)
        # print(f'outputs: {outputs_path[i]}, gts: {gts_path[i]}')
        count += 1
        # pass
        if count == stack_size:
            patient_num += 1
            # print(patient_num)
            print(f'outputs: {outputs_path[i]}, gts: {gts_path[i]}')
            outputs_stack_3d = np.stack(outputs_stack, axis=0)
            gts_stack_3d = np.stack(gts_stack, axis=0)

            mae = calculate_mae(outputs_stack_3d, gts_stack_3d) * 2000
            psnr = peak_signal_noise_ratio(outputs_stack_3d, gts_stack_3d, data_range=1)
            ncc = calculate_ncc(outputs_stack_3d, gts_stack_3d) * 100
            ssim = structural_similarity(outputs_stack_3d, gts_stack_3d, data_range=1)

            total_mae += mae
            total_psnr += psnr
            total_ncc += ncc
            total_ssim += ssim

            count = 0
            outputs_stack = []
            gts_stack = []

            mae_list.append(mae)
            psnr_list.append(psnr)
            ncc_list.append(ncc)
            ssim_list.append(ssim)

            print(f'patientID: {patient_num}')
            print(
                f"Epoch: {epoch}, "
                f"val MAE: {total_mae / patient_num:.8f}, val PSNR: {total_psnr / patient_num:.8f},"
                f"val NCC: {total_ncc / patient_num:.8f}, val SSIM: {total_ssim / patient_num:.8f},"
                f"val LPIPS: {total_lpips / patient_num / stack_size:.8f}"
            )

    avg_psnr = total_psnr / patient_num
    avg_ssim = total_ssim / patient_num
    avg_mae = total_mae / patient_num
    avg_ncc = total_ncc / patient_num
    avg_lpips = total_lpips / patient_num / stack_size
    avg_vif = total_vif / patient_num / stack_size

    std_mae = np.std(mae_list)
    std_psnr = np.std(psnr_list)
    std_ncc = np.std(ncc_list)
    std_ssim = np.std(ssim_list)
    std_lpips = np.std(lpips_list)
    std_vif = np.std(vif_list)

    print(f"val MAE: {avg_mae:.2f} ± {std_mae:.2f}")
    print(f"val PSNR: {avg_psnr:.2f} ± {std_psnr:.2f}")
    print(f"val NCC: {avg_ncc:.3f} ± {std_ncc:.3f}")
    print(f"val SSIM: {avg_ssim:.3f} ± {std_ssim:.3f}")
    print(f"val VIF: {avg_vif:.3f} ± {std_vif:.3f}")
    print(f"val LPIPS: {avg_lpips:.4f} ± {std_lpips:.4f}")

    para.update({
        'mae': avg_mae,
        'psnr': avg_psnr,
        'ncc': avg_ncc,
        'ssim': avg_ssim,
        'lpips': avg_lpips,
    })
    print(f'val: {para}')

    return para
