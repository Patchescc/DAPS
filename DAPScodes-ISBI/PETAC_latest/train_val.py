from tqdm import tqdm
import torch
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio
from matplotlib import pyplot as plt
import os
from data_load.index import calculate_mae, calculate_ncc
import numpy as np
import piq
from natsort import natsorted


def metrics_acc(epoch, folder_name, para, lpips, device, type=None, test=False):
    if test is True:
        outputs_dir = f'./model/{folder_name}/test_{type}_pred_latest/outputs'
        gts_dir = f'./model/{folder_name}/test_{type}_pred_latest/gts'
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

    # lpips = piq.LPIPS().to(device)
    count = 0
    for i in range(len(outputs_path)):
        outputs = np.load(os.path.join(outputs_dir, outputs_path[i]))
        gts = np.load(os.path.join(gts_dir, gts_path[i]))

        outputs_torch = torch.from_numpy(outputs).unsqueeze(0).unsqueeze(0)
        gts_torch = torch.from_numpy(gts).unsqueeze(0).unsqueeze(0)
        outputs_torch = outputs_torch.to(device)
        gts_torch = gts_torch.to(device)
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

    print(f"val MAE: {avg_mae:.3f} ± {std_mae:.3f}")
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
        'vif': avg_vif,
    })
    print(f'val: {para}')

    return para


def train_2D(model, train_dataloader, device, epoch, optimizer, folder_name, ema_helper=None, condition=None, ca=None, CT=False, type=None):
    model.train()
    total_loss = 0.0
    step = 0
    print(f'condition: {condition}')
    process = tqdm(train_dataloader)
    print('type:', type)
    for sample in process:
        step += 1

        inputs, gts = sample['NACPET'], sample['ACPET']
        inputs, gts = inputs.to(device), gts.to(device)
        if CT is True:
            if type == 'prior':
                conditions = torch.cat([inputs, sample['Template_CT_reg_gaussian'].to(device)], dim=1)
            elif type == 'Real':
                conditions = torch.cat([inputs, sample['CT_reg_gaussian'].to(device)], dim=1)
            elif type == 'Test-template':
                conditions = torch.cat([inputs, sample['CT_reg_gaussian'].to(device)], dim=1)
                conditions = torch.cat([conditions, sample['Template_PET_reg'].to(device)], dim=1)
            # conditions = torch.cat([inputs, sample['CT_reg_gaussian'].to(device)], dim=1)
        else:
            conditions = inputs

        # print(f'min: {torch.min(conditions)}, max: {torch.max(conditions)}s')

        outputs = model(conditions)
        outputs = torch.clamp(outputs, -1., 1.)

        loss = torch.nn.L1Loss()(outputs, gts)
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        folder_path = f'./model/{folder_name}/ckpt'
        os.makedirs(folder_path, exist_ok=True)

        if step == 1:
            save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type='train')

        total_loss += loss.item()

        process.set_description("Epoch: %d, Train Loss: %0.8f" % (epoch, total_loss / step))

    states = [
        model.state_dict(),
        optimizer.state_dict(),
        epoch,
        step,]
    torch.save(states, os.path.join(folder_path, "ckpt.pth"))

    train_loss = total_loss / len(train_dataloader)

    return train_loss


def val_2D(model, val_dataloader, device, epoch, optimizer, folder_name, type=None, ema_helper=None, condition=None, ca=None, CT=True, test=False):

    model.eval()
    total_loss = 0.0
    step = 0
    print('type:', type)
    process = tqdm(val_dataloader)

    with torch.no_grad():
        for sample in process:
            step += 1

            inputs, gts = sample['NACPET'], sample['ACPET']

            inputs, gts = inputs.to(device), gts.to(device)
            if CT is True:
                if type == 'DAPS':
                    conditions = torch.cat([inputs, sample['sCT_DAPS'].to(device)], dim=1)
                elif type == 'UNet':
                    conditions = torch.cat([inputs, sample['sCT_UNet'].to(device)], dim=1)
                elif type == 'cGAN':
                    conditions = torch.cat([inputs, sample['sCT_cGAN'].to(device)], dim=1)
                elif type == 'TCGAN':
                    conditions = torch.cat([inputs, sample['sCT_TCGAN'].to(device)], dim=1)
                elif type == 'ASEG':
                    conditions = torch.cat([inputs, sample['sCT_ASEG'].to(device)], dim=1)
                elif type == 'IVNAC':
                    conditions = torch.cat([inputs, sample['sCT_IVNAC'].to(device)], dim=1)
                elif type == 'prior':
                    conditions = torch.cat([inputs, sample['Template_CT_reg_gaussian'].to(device)], dim=1)
                elif type == 'Real':
                    conditions = torch.cat([inputs, sample['CT_reg_gaussian'].to(device)], dim=1)
                elif type == 'Test-template':
                    conditions = torch.cat([inputs, sample['CT_reg_gaussian'].to(device)], dim=1)
                    conditions = torch.cat([conditions, sample['Template_PET_reg'].to(device)], dim=1)
            else:
                conditions = inputs

            # print(f'min: {torch.min(conditions)}, max: {torch.max(conditions)}')

            outputs = model(conditions)

            outputs = torch.clamp(outputs, -1., 1.)

            loss = torch.nn.L1Loss()(outputs, gts)

            # print(f'outputs: min: {torch.min(conditions)}, max: {torch.max(conditions)}')

            if step == 1:
                save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type='val')

            outputs_np = 0.5 * outputs.cpu().detach().numpy() + 0.5
            gts_np = 0.5 * gts.cpu().detach().numpy() + 0.5
            total_loss += loss.item()

            if test is True:
                save_path = f'./model/{folder_name}/test_{type}_pred_latest'
                save_path_png = f'./model/{folder_name}/test_{type}_predpng_latest'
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
                ac_filename = os.path.basename(sample['ACpath'][i])
                pred_filename = ac_filename.replace('ACPET', 'predACPET')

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
            process.set_description(f"Epoch: {epoch}, val Loss: {total_loss / step:.8f}, Current step MSE: {loss.item():.8f}")

        val_loss = total_loss / len(val_dataloader)
        para = {'val loss': val_loss}

    return para


def train_2D_guided(model, train_dataloader, device, epoch, optimizer, folder_name, ema_helper=None, type=None):
    model.train()
    total_loss = 0.0
    step = 0
    process = tqdm(train_dataloader)
    print('type:', type)
    for sample in process:
        step += 1

        inputs, gts = sample['NACPET'], sample['ACPET']
        inputs, gts = inputs.to(device), gts.to(device)

        # cond2 = sample['CT_reg_gaussian'].to(device)
        outputs = model(x=inputs)
        outputs = torch.clamp(outputs, -1., 1.)

        loss = torch.nn.L1Loss()(outputs, gts)
        loss.backward()

        optimizer.step()
        ema_helper.update()
        optimizer.zero_grad()

        folder_path = f'./model/{folder_name}/ckpt'
        os.makedirs(folder_path, exist_ok=True)

        # if step == 1:
        #     save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type='train')

        total_loss += loss.item()

        process.set_description("Epoch: %d, Train Loss: %0.8f" % (epoch, total_loss / step))

    # with torch.no_grad():
    #     for i, scale in enumerate(model.guidance_scales1):
    #         print(f"  Layer {i}: {scale.item():.4f}")
    #     # print("---------------------------------")
    #     # for i, scale in enumerate(model.guidance_scales2):
    #     #     print(f"  Layer {i}: {scale.item():.4f}")
    #     # print("---------------------------------")
    #     # for i, scale in enumerate(model.guidance_scales3):
    #     #     print(f"  Layer {i}: {scale.item():.4f}")
    #     # print("---------------------------------")
    #     for i, scale in enumerate(model.guidance_scales):
    #         print(f"  Layer {i}: {scale.item():.4f}")
    #     print("---------------------------------")
    states = [
        model.state_dict(),
        optimizer.state_dict(),
        epoch,
        step,]
    torch.save(states, os.path.join(folder_path, "ckpt.pth"))

    with ema_helper.average_parameters():
        states_ema = [ema_helper.state_dict(), epoch, step]
        torch.save(states_ema, os.path.join(folder_path, "ema_ckpt.pth"))

    train_loss = total_loss / len(train_dataloader)

    return train_loss


def val_2D_guided(model, val_dataloader, device, epoch, optimizer, folder_name, type=None, ema_helper=None, test=False):

    model.eval()
    total_loss = 0.0
    step = 0
    print('type:', type)
    process = tqdm(val_dataloader)

    with torch.no_grad():
        for sample in process:
            step += 1

            inputs, gts = sample['NACPET'], sample['ACPET']
            inputs, gts = inputs.to(device), gts.to(device)
            with ema_helper.average_parameters():
                # cond2 = sample['CT_reg_gaussian'].to(device)
                outputs = model(x=inputs)

            outputs = torch.clamp(outputs, -1., 1.)

            loss = torch.nn.L1Loss()(outputs, gts)

            # print(f'outputs: min: {torch.min(conditions)}, max: {torch.max(conditions)}')

            # if step == 1:
            #     save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type='val')

            outputs_np = 0.5 * outputs.cpu().detach().numpy() + 0.5
            gts_np = 0.5 * gts.cpu().detach().numpy() + 0.5
            total_loss += loss.item()

            if test is True:
                save_path = f'./model/{folder_name}/test_{type}_pred_latest'
                save_path_png = f'./model/{folder_name}/test_{type}_predpng_latest'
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
                ac_filename = os.path.basename(sample['ACpath'][i])
                pred_filename = ac_filename.replace('ACPET', 'predACPET')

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
            process.set_description(f"Epoch: {epoch}, val Loss: {total_loss / step:.8f}, Current step MSE: {loss.item():.8f}")

        val_loss = total_loss / len(val_dataloader)
        para = {'val loss': val_loss}

    return para


def train_2D_guided_fm(model, train_dataloader, device, epoch, optimizer, folder_name, ema_helper=None, condition=None, ca=None, CT=False, type=None):
    model.train()
    total_loss = 0.0
    step = 0
    print(f'condition: {condition}')
    process = tqdm(train_dataloader)
    print('type:', type)
    for sample in process:
        step += 1

        inputs, gts = sample['NACPET'], sample['ACPET']
        inputs, gts = inputs.to(device), gts.to(device)

        noise = torch.randn(gts.shape).to(device)
        bs = gts.shape[0]
        timesteps = torch.rand(bs, 1, 1, 1).to(device)

        noisy_images = timesteps * noise + (1.0 - timesteps) * gts
        velocity_true = noise - gts
        model_inputs = torch.cat([noisy_images, inputs], dim=1).to(device)

        velocity_pred = model(model_inputs, sample['NACPET_slides'].to(device), sample['CT_reg_gaussian'].to(device), timestep=timesteps.squeeze())
        # outputs = torch.clamp(outputs, -1., 1.)

        loss = torch.nn.MSELoss()(velocity_pred, velocity_true)
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        folder_path = f'./model/{folder_name}/ckpt'
        os.makedirs(folder_path, exist_ok=True)

        # if step == 1:
        #     save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type='train')

        total_loss += loss.item()

        process.set_description("Epoch: %d, Train Loss: %0.8f" % (epoch, total_loss / step))

    with torch.no_grad():
        for i, scale in enumerate(model.guidance_scales1):
            print(f"  Layer {i}: {scale.item():.4f}")
        print("---------------------------------")
        for i, scale in enumerate(model.guidance_scales2):
            print(f"  Layer {i}: {scale.item():.4f}")
        print("---------------------------------")
        # for i, scale in enumerate(model.guidance_scales):
        #     print(f"  Layer {i}: {scale.item():.4f}")
        # print("---------------------------------")
    states = [
        model.state_dict(),
        optimizer.state_dict(),
        epoch,
        step,]
    torch.save(states, os.path.join(folder_path, "ckpt.pth"))

    train_loss = total_loss / len(train_dataloader)

    return train_loss


def val_2D_guided_fm(model, val_dataloader, device, epoch, optimizer, folder_name, type=None, ema_helper=None, condition=None, ca=None, CT=True, test=False):

    model.eval()
    total_loss = 0.0
    step = 0
    print('type:', type)
    process = tqdm(val_dataloader)

    with torch.no_grad():
        for sample in process:
            step += 1

            inputs, gts = sample['NACPET'], sample['ACPET']
            inputs, gts = inputs.to(device), gts.to(device)
            noise = torch.randn(gts.shape).to(device)
            steps = 50
            t0, t1 = 0.0, 1.0
            dt = (t1 - t0) / steps
            timesteps = torch.ones(inputs.size(0)).to(device)
            outputs = noise
            for _ in range(steps):
                with torch.no_grad():
                    model_inputs = torch.cat([outputs, inputs], dim=1).to(device)
                    velocity_pred = model(model_inputs, sample['NACPET_slides'].to(device), sample['CT_reg_gaussian'].to(device), timestep=timesteps.squeeze())
                    outputs = outputs - dt * velocity_pred
                    timesteps = timesteps - dt

            outputs = torch.clamp(outputs, -1., 1.)
            loss = torch.nn.L1Loss()(outputs, gts)

            outputs_np = 0.5 * outputs.cpu().detach().numpy() + 0.5
            gts_np = 0.5 * gts.cpu().detach().numpy() + 0.5
            total_loss += loss.item()

            if test is True:
                save_path = f'./model/{folder_name}/test_{type}_pred_latest'
                save_path_png = f'./model/{folder_name}/test_{type}_predpng_latest'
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
                ac_filename = os.path.basename(sample['ACpath'][i])
                pred_filename = ac_filename.replace('ACPET', 'predACPET')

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
            process.set_description(f"Epoch: {epoch}, val Loss: {total_loss / step:.8f}, Current step MSE: {loss.item():.8f}")

        val_loss = total_loss / len(val_dataloader)
        para = {'val loss': val_loss}

    return para


def save_as_png(data, path):
    """将单通道数据保存为PNG"""
    # data_normalized = (data - data.min()) / (data.max() - data.min())
    data_normalized = data
    plt.imsave(path, data_normalized, cmap='gray', format='png')


def train_2D_PET2CT(model, train_dataloader, device, epoch, optimizer, folder_name, ema_helper=None, condition=None, ca=None, CT=True):
    model.train()
    if ca is not None:
        ca.train()
    total_loss = 0.0
    step = 0
    print(f'condition: {condition}')
    process = tqdm(train_dataloader)
    for sample in process:
        step += 1

        inputs, gts = sample['NACPET'], sample['CT_reg']

        inputs, gts = inputs.to(device), gts.to(device)

        conditions = inputs
        # print(f'conditions.shape:{conditions.shape}')
        # print(f'min: {torch.min(conditions)}, max: {torch.max(conditions)}')

        outputs = model(conditions)
        outputs = torch.clamp(outputs, -1., 1.)

        loss = torch.nn.L1Loss()(outputs, gts)
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        if ema_helper is not None:
            ema_helper.update()

        folder_path = f'./model/{folder_name}/ckpt'
        os.makedirs(folder_path, exist_ok=True)

        if step == 1:
            save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type='train')

        total_loss += loss.item()

        process.set_description("Epoch: %d, Train Loss: %0.8f" % (epoch, total_loss / step))

    states = [
        model.state_dict(),
        optimizer.state_dict(),
        epoch,
        step,]
    torch.save(states, os.path.join(folder_path, "ckpt.pth"))

    if ema_helper is not None:
        with ema_helper.average_parameters():
            states_ema = [
                ema_helper.state_dict(),
                optimizer.state_dict(),
                epoch,]
            torch.save(states_ema, os.path.join(folder_path, "ema_ckpt.pth"))

    if ca is not None:
        states_ca = [
            ca.state_dict(),
            optimizer.state_dict(),
            epoch,
            step,]
        torch.save(states_ca, os.path.join(folder_path, "ca.pth"))

    train_loss = total_loss / len(train_dataloader)

    return train_loss


def val_2D_PET2CT(model, val_dataloader, device, epoch, optimizer, folder_name, ema_helper=None, condition=None, ca=None, CT=True):
    if ca is not None:
        ca.eval()
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_psnr = 0.0
    total_ncc = 0.0
    total_ssim = 0.0
    step = 0
    count = 0
    outputs_stack = []
    gts_stack = []
    stack_size = 96
    patient_num = 0
    process = tqdm(val_dataloader)

    with torch.no_grad():
        for sample in process:
            step += 1

            inputs, gts = sample['NACPET'], sample['CT_reg']

            inputs, gts = inputs.to(device), gts.to(device)

            conditions = inputs
            # print(f'min: {torch.min(conditions)}, max: {torch.max(conditions)}')

            if ema_helper is not None:
                with ema_helper.average_parameters():
                    outputs = model(conditions)
            else:
                outputs = model(conditions)

            outputs = torch.clamp(outputs, -1., 1.)

            loss = torch.nn.L1Loss()(outputs, gts)

            # print(f'outputs: min: {torch.min(conditions)}, max: {torch.max(conditions)}')

            if step == 1:
                save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type='val')

            outputs_np = 0.5 * outputs.cpu().detach().numpy().squeeze() + 0.5
            gts_np = 0.5 * gts.cpu().detach().numpy().squeeze() + 0.5

            outputs_stack.append(outputs_np)
            gts_stack.append(gts_np)
            count += 1
            total_loss += loss.item()

            if count == stack_size:
                patient_num += 1
                outputs_stack_3d = np.stack(outputs_stack, axis=0)
                gts_stack_3d = np.stack(gts_stack, axis=0)

                total_mae += calculate_mae(outputs_stack_3d, gts_stack_3d)
                total_psnr += peak_signal_noise_ratio(outputs_stack_3d, gts_stack_3d, data_range=1)
                total_ncc += calculate_ncc(outputs_stack_3d, gts_stack_3d)
                total_ssim += structural_similarity(outputs_stack_3d, gts_stack_3d, data_range=1)

                # print(f"count: {count}, step: {step}, val Loss: {total_loss / step:.8f}, "
                #       f"val MAE: {total_mae / patient_num:.8f}, val PSNR: {total_psnr / patient_num:.8f}, "
                #       f"val NCC: {total_ncc / patient_num:.8f}, val SSIM: {total_ssim / patient_num:.8f}")
                print(f"NAC_path: {sample['NACpath']}, AC_path: {sample['ACpath']}, NAC_path: {sample['CTpath']}")
                count = 0
                outputs_stack = []
                gts_stack = []
                print(f'patientID: {patient_num}')
            # total_loss += loss.item()
            # total_mae += calculate_mae(outputs_np, gts_np)
            # total_psnr += peak_signal_noise_ratio(255 * abs(gts_np), 255 * abs(outputs_np), data_range=255)
            # total_ncc += calculate_ncc(outputs_np, gts_np)
            # total_ssim += structural_similarity(abs(gts_np), abs(outputs_np), data_range=1)

                process.set_description(f"Epoch: {epoch}, val Loss: {total_loss / step:.8f}, "
                                        f"val MAE: {total_mae / patient_num:.8f}, val PSNR: {total_psnr / patient_num:.8f}, "
                                        f"val NCC: {total_ncc / patient_num:.8f}, val SSIM: {total_ssim / patient_num:.8f}")

        val_loss = total_loss / len(val_dataloader)
        avg_psnr = total_psnr / (len(val_dataloader) / stack_size)
        avg_ssim = total_ssim / (len(val_dataloader) / stack_size)
        avg_mae = total_mae / (len(val_dataloader) / stack_size)
        avg_ncc = total_ncc / (len(val_dataloader) / stack_size)

        para = {'val loss': val_loss,
                'mae': avg_mae,
                'psnr': avg_psnr,
                'ncc': avg_ncc,
                'ssim': avg_ssim,
                }

        print(f'val: {para}')
        print(f"Epoch: {epoch}, val Loss: {total_loss / step:.8f}, "
              f"val MAE: {total_mae / patient_num:.8f}, val PSNR: {total_psnr / patient_num:.8f}, "
              f"val NCC: {total_ncc / patient_num:.8f}, val SSIM: {total_ssim / patient_num:.8f}")

    return para


def save_fig(conditions, inputs, outputs, gts, folder_name, epoch, type):
    if inputs.shape[0] > 1:
        inputs_np = inputs[0, :, :, :]
        outputs_np = outputs[0, :, :, :]
        gts_np = gts[0, :, :, :]
        condition = conditions[0, :, :, :]
    else:
        inputs_np = inputs.squeeze()
        outputs_np = outputs.squeeze()
        gts_np = gts.squeeze()
        condition = conditions.squeeze()

    # if condition.shape[0] % 3 == 0:
    print(condition.shape[0])
    # for i in range(condition.shape[0]):
    #     # if i % 3 == 1:
    #     condition_channels.append(condition[i, :, :])
    # condition_np = inputs_np

    inputs_np = 0.5 * inputs_np.cpu().detach().numpy().squeeze() + 0.5
    outputs_np = 0.5 * outputs_np.cpu().detach().numpy().squeeze() + 0.5
    gts_np = 0.5 * gts_np.cpu().detach().numpy().squeeze() + 0.5
    condition_np = 0.5 * condition.cpu().detach().numpy().squeeze() + 0.5

    channels = condition.shape[0]
    # print(channels)
    # print(condition_np.shape)
    plt.figure()
    pic_len = channels + 2
    # plt.subplot(1, pic_len, 1)
    # plt.imshow(inputs_np, cmap='gray')
    # plt.title('input')
    # plt.axis('off')
    if channels > 1:
        for i in range(channels):
            plt.subplot(1, pic_len, i + 1)
            plt.imshow(condition_np[i, :, :], cmap='gray')
            plt.title(f'Inputs_{i}')
            plt.axis('off')
    else:
        plt.subplot(1, pic_len, 1)
        plt.imshow(condition_np, cmap='gray')
        plt.title('Inputs')
        plt.axis('off')
    plt.subplot(1, pic_len, channels + 1)
    plt.imshow(outputs_np, cmap='gray')
    plt.title('Pred')
    plt.axis('off')
    plt.subplot(1, pic_len, channels + 2)
    plt.imshow(gts_np, cmap='gray')
    plt.title('GT')
    plt.axis('off')

    pic_name = f'epoch_{epoch}.png'
    if type in ['train',]:
        folder_path = f'./model/{folder_name}/pics_train'
    else:
        folder_path = f'./model/{folder_name}/pics_val'
    os.makedirs(folder_path, exist_ok=True)
    plt.savefig(os.path.join(folder_path, pic_name))
    plt.close()
