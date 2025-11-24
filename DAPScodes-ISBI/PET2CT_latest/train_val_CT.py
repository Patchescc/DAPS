from tqdm import tqdm
import torch
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio
from matplotlib import pyplot as plt
import os
# import numpy as np
# from monai.inferers import sliding_window_inference
from data_load.index import calculate_mae, calculate_ncc
# import torchvision.utils as tvu
# from torchvision.models import vgg19, VGG19_Weights
# import torch.nn as nn
import numpy as np
# from diffusers.utils import randn_tensor
from natsort import natsorted
import piq


def train_2D_diffusion_flow_acc_CT(model, train_dataloader, device, epoch, optimizer, folder_name, ema_helper, accelerator):
    # accelerator = Accelerator()
    model.train()
    total_loss = 0.0
    total_maeloss = 0.0
    total_mseloss = 0.0
    step = 0
    print('latest version2_use_v3')
    process = tqdm(train_dataloader, disable=not accelerator.is_local_main_process)
    for sample in process:
        step += 1
        optimizer.zero_grad()

        inputs, gts = sample['NACPET'], sample['CT_reg_gaussian']
        noise = torch.randn(gts.shape).to(device)
        bs = gts.shape[0]

        timesteps = torch.rand(bs, 1, 1, 1).to(device)

        inputs, gts = inputs.to(device), gts.to(device)
        noisy_images = timesteps * noise + (1.0 - timesteps) * gts

        velocity_true = noise - gts

        cond1 = sample['NACPET'].to(device)
        cond2 = sample['Template_CT_reg_gaussian'].to(device)
        # cond2 = sample['Template_CT_reg_gaussian'].to(device)
        velocity_pred = model(x=noisy_images, x_cond1=cond1, x_cond2=cond2, timestep=timesteps.squeeze())

        mse_loss = torch.nn.MSELoss()(velocity_pred, velocity_true)

        # # # loss
        loss = mse_loss
        # loss.backward()
        accelerator.backward(loss)
        optimizer.step()
        ema_helper.update()

        total_loss += loss.item()
        # total_maeloss += mae_loss.item()
        total_mseloss += mse_loss.item()
        process.set_description(f"Epoch: {epoch}, Train Loss MSE: {total_loss / step:.8f}, Current step MAE: {total_maeloss / step:.8f}, Current step MSE: {total_mseloss / step:.8f}")

    if accelerator.is_main_process:
        # with torch.no_grad():
        #     # for i, scale in enumerate(model.module.guidance_scales):
        #     #     print(f"  Layer {i}: {scale.item():.4f}")
        #     # for i, scale in enumerate(model.module.guidance_scales1):
        #     #     print(f"  Layer {i}: {scale.item():.4f}")
        #     # for i, scale in enumerate(model.module.guidance_scales2):
        #     #     print(f"  Layer {i}: {scale.item():.4f}")
        #     # for i, scale in enumerate(model.module.guidance_scales3):
        #     #     print(f"  Layer {i}: {scale.item():.4f}")
        # print("---------------------------------")

        folder_path = f'./model/{folder_name}/ckpt'
        os.makedirs(folder_path, exist_ok=True)

        model_unwrapped = accelerator.unwrap_model(model)
        states = [model_unwrapped.state_dict(), optimizer.state_dict(), epoch, step]
        torch.save(states, os.path.join(folder_path, "ckpt.pth"))

        with ema_helper.average_parameters():
            states_ema = [ema_helper.state_dict(), epoch, step]
            torch.save(states_ema, os.path.join(folder_path, "ema_ckpt.pth"))

    train_loss = total_loss / len(train_dataloader)
    torch.cuda.empty_cache()

    return train_loss


def val_2D_diffusion_flow_acc_CT(model, val_dataloader, device, epoch, folder_name, ema_helper, accelerator, test=False, ode=None):
    model.eval()
    model_val = accelerator.unwrap_model(model)
    model_val.eval()
    # accelerator.free_memory()
    total_loss = 0.0
    step = 0

    process = tqdm(val_dataloader, disable=not accelerator.is_local_main_process)

    with torch.no_grad():
        for sample in process:
            step += 1
            inputs, gts = sample['NACPET'], sample['CT_reg_gaussian']
            noise = torch.randn(gts.shape).to(device)
            inputs, gts = inputs.to(device), gts.to(device)

            # skull = sample['CT_reg_gaussian'].to(device)
            # skull = sample['Template_PET_reg'].to(device)
            # skull = torch.cat([sample['CT_reg_gaussian'].to(device), sample['Template_PET_reg'].to(device)], dim=1)
            outputs = noise
            if ode == 'Euler':
                steps = 50
                t0, t1 = 0.0, 1.0
                dt = (t1 - t0) / steps
                timesteps = torch.ones(inputs.size(0)).to(device)
                if ema_helper is not None:
                    with ema_helper.average_parameters():
                        for _ in range(steps):
                            with torch.no_grad():
                                model_inputs = outputs
                                cond1 = sample['NACPET'].to(device)
                                cond2 = sample['Template_CT_reg_gaussian'].to(device)
                                # cond2 = sample['Template_CT_reg_gaussian'].to(device)
                                velocity_pred = model(x=model_inputs, x_cond1=cond1, x_cond2=cond2, timestep=timesteps.squeeze())
                                outputs = outputs - dt * velocity_pred
                                timesteps = timesteps - dt
                else:
                    for _ in range(steps):
                        with torch.no_grad():
                            model_inputs = outputs
                            cond1 = sample['NACPET'].to(device)
                            cond2 = sample['Template_CT_reg_gaussian'].to(device)
                            # cond2 = sample['Template_CT_reg_gaussian'].to(device)
                            velocity_pred = model(x=model_inputs, x_cond1=cond1, x_cond2=cond2, timestep=timesteps.squeeze())
                            outputs = outputs - dt * velocity_pred
                            timesteps = timesteps - dt

            outputs = torch.clamp(outputs, -1., 1.)
            loss = torch.nn.L1Loss()(outputs, gts)

            outputs_np = 0.5 * outputs.cpu().detach().numpy() + 0.5
            gts_np = 0.5 * gts.cpu().detach().numpy() + 0.5
            total_loss += loss.item()

            if test is True:
                save_path = f'./model/{folder_name}/test-ACRIN_pred'
                save_path_png = f'./model/{folder_name}/test-ACRIN_predpng'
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
    # data_normalized = (data - data.min()) / (data.max() - data.min())
    data_normalized = data
    plt.imsave(path, data_normalized, cmap='gray', format='png')


def metrics_acc(epoch, folder_name, para, lpips, accelerator, test=False):
    if test is True:
        outputs_dir = f'./model/{folder_name}/test-ACRIN_pred/outputs'
        gts_dir = f'./model/{folder_name}/test-ACRIN_pred/gts'
    else:
        outputs_dir = f'./model/{folder_name}/pred/outputs'
        gts_dir = f'./model/{folder_name}/pred/gts'
    outputs_path = natsorted([f for f in os.listdir(outputs_dir) if f.endswith('.npy')])
    gts_path = natsorted([f for f in os.listdir(gts_dir) if f.endswith('.npy')])
    assert (len(outputs_path) == len(gts_path))
    outputs_stack = []
    gts_stack = []
    stack_size = 96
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

        count += 1
        # pass
        if count == stack_size:
            patient_num += 1
            # print(patient_num)
            print(f'outputs: {outputs_path[i]}, gts: {gts_path[i]}')
            outputs_stack_3d = np.stack(outputs_stack, axis=0)
            gts_stack_3d = np.stack(gts_stack, axis=0)

            mae = calculate_mae(outputs_stack_3d, gts_stack_3d) * 100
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

    # para = {'val loss': val_loss}
    para.update({
        'mae': avg_mae,
        'psnr': avg_psnr,
        'ncc': avg_ncc,
        'ssim': avg_ssim,
        'lpips': avg_lpips,
    })
    print(f'val: {para}')

    return para
