
accelerate launch --main_process_port 29510 main_2D_flow_acc_CT.py --batch_size 4 --num_epochs 200 --lr 1e-4 --root_dir /raid5/huangc/codes/PTCTdataset/HN-dataset-20260418 --folder_name 20260126-DAPS --resume_training False --train True

accelerate launch --main_process_port 29511 main_2D_flow_acc_CT_test.py --batch_size 4 --num_epochs 1 --lr 1e-4 --root_dir /raid5/huangc/codes/PTCTdataset/HN-dataset-20260418 --folder_name 20260126-DAPS --dataset test-ACRIN
