from accelerate import Accelerator
import torch
from torch.utils.data import DataLoader
from data_load.dataset2D_npy4 import PTCT_dataset
import os
import pandas as pd
from train_val_CT_test import val_2D_diffusion_flow_acc_CT, metrics_acc
import argparse
import numpy as np
import random
from unet_t_v3 import TimeAwareUNet_DualControl as UNet2DModel
import piq


def set_seed(seed_value=1):
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(16)
    torch.use_deterministic_algorithms(True)


def str2bool(value):
    if value.lower() in ('true', 't', '1'):
        return True
    elif value.lower() in ('false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def main(args):
    set_seed(seed_value=1)
    accelerator = Accelerator()
    device = accelerator.device

    if accelerator.is_main_process:
        print("Starting testing...")

    dataset = args.dataset
    val_pet2ct_dataset = PTCT_dataset(args.root_dir, dataset_type=dataset)
    val_dataloader = DataLoader(
        val_pet2ct_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=6,
        pin_memory=True)

    model = UNet2DModel(in_channels=1, in_cond1=3, in_cond2=1, tembed=True)

    model, val_dataloader = accelerator.prepare(
        model, val_dataloader
    )

    folder_path = f'./model/{args.folder_name}/'
    os.makedirs(folder_path, exist_ok=True)
    model_path = f'./model/{args.folder_name}/'
    os.makedirs(model_path, exist_ok=True)

    columns = ['Epoch', 'val Loss', 'MAE', 'PSNR', 'NCC', 'SSIM', 'LPIPS']
    results_df = pd.DataFrame(columns=columns)

    start_epoch = 1

    lpips = piq.LPIPS()
    lpips = accelerator.prepare(lpips)

    states = torch.load(os.path.join(model_path, f"best_ema_model_{args.folder_name}.pth"), map_location="cpu", weights_only=True)
    accelerator.unwrap_model(model).load_state_dict(states[0])
    start_epoch = states[2]

    if accelerator.is_main_process:
        print(f"Starting epoch: {start_epoch}")
        print('Epoch {}/{}'.format(1, args.num_epochs))

    para = val_2D_diffusion_flow_acc_CT(
        model=model,
        val_dataloader=val_dataloader,
        device=device,
        epoch=start_epoch,
        folder_name=args.folder_name,
        ema_helper=None,
        accelerator=accelerator,
        ode='Euler',
        test=True,
        dataset=dataset
    )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        para = metrics_acc(epoch=1, folder_name=args.folder_name, para=para, lpips=lpips, accelerator=accelerator, test=True, dataset=dataset)
        results_df.loc[1] = [1, para['val loss'], para['mae'], para['psnr'], para['ncc'], para['ssim'], para['lpips']]
        save_csv_path = os.path.join(folder_path, f'result_{args.folder_name}.csv')
        if os.path.exists(save_csv_path):
            results_df.tail(1).to_csv(save_csv_path, mode='a', header=False, index=False)
        else:
            results_df.tail(1).to_csv(save_csv_path, mode='w', header=True, index=False)

    accelerator.wait_for_everyone()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test a diffusion model for PET to CT synthesis")
    # parser.add_argument('--gpu', type=str, default='0', help='GPU ID to use (default: 0)')
    parser.add_argument('--batch_size', type=int, default=2, help='Input batch size for training')
    parser.add_argument('--num_epochs', type=int, default=200, help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--root_dir', type=str, default='../PTCTdataset/dataset2D_latest_20250212', help='Dataset path')
    parser.add_argument('--folder_name', type=str, help='Folder name to save the models and results')
    parser.add_argument('--resume_training', type=str2bool, default=False, help='Resume training')
    parser.add_argument('--dataset', type=str, help='Test dataset')

    args = parser.parse_args()
    main(args)
