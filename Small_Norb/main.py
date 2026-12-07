import os
from torchinfo import summary
import torch
from torch.utils.data import DataLoader, RandomSampler
import matplotlib.pyplot as plt
from aux_functions import Get_Args_SmallNorb, Loss_Txt_Small_Norb, set_seed, save_summary_to_file, Save_In_Out_Target_Images, evaluate, Plot_Loss
from CapLayer import CapLayer
import torch.optim as optim
import torch.nn as nn
import time
import numpy as np
import torchvision
from Class_Small_Norb_Custom import SmallNORBPairDataset_Custom
import torch.nn.functional as F


# adicionar Plot_loss que guarda a loss a cada epoca

if __name__ == '__main__':
    args = Get_Args_SmallNorb()

    # If you want to see your GPU or CPU in action, you can use the following code to check if PyTorch recognizes it and to set the device accordingly:
    # device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

    DEVICE = args.device
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.epochs
    NUM_CAPS = args.num_caps
    CAP_REC = args.cap_rec # encode the image
    CAP_GEN = args.cap_gen # decode the image
    LEN_POSE = args.len_pose
    SEED = args.seed
    DATASET = args.dataset 
    PATH_DATASET_NORB = args.dataset_path
    IMAGE_SIZE = args.img_size
    # ITERS_PER_EPOCH = args.iter_per_epoch     # nº de batches por "epoch"
    # EVAL_BATCHES = args.eval_batches         # nº de batches no teste a cada epoch
    CROP = 80
    # P_LOSS_FG = args.p_loss_fuct_fg
    # THR_IMAGE_OBJECT = args.thr
    # K_KERNEL = args.k_kernel

    # PATIENCE = 20
    
    print(DEVICE)
    lr = args.lr
    set_seed(SEED)

    # Define the directory to save results
    # RESULTS_DIR_POSES = f'{RESULTS_DIR_TRAIN}/Poses'
    # RESULTS_DIR_GRADIENTS = f'{RESULTS_DIR_TRAIN}/Gradients_log.txt'
    ELEV_IDX = [2, 3, 4, 6] # (0 to 8)
    AZIM_IDX = [4, 6, 8, 10, 12, 14, 18, 20, 22, 28] # (0, 2, 4, ..., 34)
    LIGHT_IDX = [1, 2, 4, 5] # (0 to 5)
    
    def idx_str(lst):
        return '_'.join(map(str, lst))

    # RESULTS_DIR = f'Results/{DATASET}/{BATCH_SIZE}_{EVAL_BATCHES}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{IMAGE_SIZE}_{CROP}_{lr}_{SEED}'
    # RESULTS_DIR = f'Results/{DATASET}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{IMAGE_SIZE}_{CROP}_{lr}_{SEED}_relu_Transformations_{ELEV_IDX}_{AZIM_IDX}_{LIGHT_IDX}'
    RESULTS_DIR = (
    f'Results/{DATASET}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_'
    f'{IMAGE_SIZE}_{CROP}_{lr}_{SEED}_relu_transformations_'
    f'ele_{idx_str(ELEV_IDX)}_azim_{idx_str(AZIM_IDX)}_light_{idx_str(LIGHT_IDX)}'
)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    #RESULTS_DIR = f'{RESULTS}/MASK/{P_LOSS_FG}_{THR_IMAGE_OBJECT}_{K_KERNEL}'
    RESULTS_DIR_TRAIN = f'{RESULTS_DIR}/Train'
    RESULTS_DIR_VALIDATION = f'{RESULTS_DIR}/Validation'
    RESULTS_DIR_LOSS = f'{RESULTS_DIR_TRAIN}/Loss_Image_TXT'
    RESULTS_DIR_IN_OUT_TARGET_IMAGES = f'{RESULTS_DIR_TRAIN}/In_Out_Target_Images'
    RESULTS_DIR_IN_OUT_TARGET_IMAGES_VALIDATION = f'{RESULTS_DIR_VALIDATION}/In_Out_Target_Images'
    #RESULTS_DIR_GRADIENTS_MEAN_CAPSULES = f'{RESULTS_DIR_TRAIN}/Mean_Gradients_by_Capsule'
    #RESULTS_DIR_GRADIENTS_MEAN_LAYERS = f'{RESULTS_DIR_TRAIN}/Mean_Gradients_by_Layer'
    #RESULTS_DIR_GENERATIVE = f'{RESULTS_DIR_TRAIN}/Generative_Plot'

    # trainset = SmallNORBPairDataset_Custom(
    #     PATH_DATASET_NORB,
    #     split='train',
    #     image_size=IMAGE_SIZE,
    #     crop_size=CROP,
    #     elev_idx=[1, 2, 4, 6, 7],
    #     azim_idx=[2, 4],
    #     light_idx=[1, 2, 4, 5]
    # )

    trainset = SmallNORBPairDataset_Custom(
        PATH_DATASET_NORB,
        split='train',
        image_size=IMAGE_SIZE,
        crop_size=CROP,
        elev_idx=ELEV_IDX,
        azim_idx=AZIM_IDX,
        light_idx=LIGHT_IDX
    )

    # trainset = SmallNORBPairDataset_Custom(
    #     PATH_DATASET_NORB,
    #     split='train',
    #     image_size=IMAGE_SIZE,
    #     crop_size=CROP,
    #     elev_idx=[1, 2, 4, 6],
    #     azim_idx=[2, 4, 6, 10, 14, 16, 18],
    #     light_idx=[2, 4, 5]
    # )



    # Na dissertaçao tens estes valores 
    # trainset = SmallNORBPairDataset_Custom( 
    #     PATH_DATASET_NORB,
    #     split='train',
    #     image_size=IMAGE_SIZE,
    #     crop_size=CROP,
    #     elev_idx=[1, 2, 4, 6, 7],
    #     azim_idx=[2, 4, 6, 10, 14, 16, 18, 20, 26, 28, 30],
    #     light_idx=[2, 4, 5]
    # )
    




    # testset  = SmallNORBPairDataset_Custom(
    #     PATH_DATASET_NORB, 
    #     split='test',  
    #     image_size=IMAGE_SIZE,
    #     crop_size=CROP,
    #     elev_idx=[0, 1, 2],
    #     azim_idx=[0, 2, 4],
    #     light_idx=[2, 4, 5]
    # )

    print(len(trainset)) # train_dataset: 47 239 200 || 18225 || 810 000

    # train_sampler = RandomSampler(trainset, replacement=True, num_samples=ITERS_PER_EPOCH * BATCH_SIZE)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    # print(f'Training batches: {len(trainloader)}') # trainloader: 10000 || 225 || 3165

    # trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    # def make_test_loader():

    #     g = torch.Generator().manual_seed(SEED)

    #     sampler = RandomSampler(testset, replacement=False,
    #                             num_samples=EVAL_BATCHES * BATCH_SIZE, generator=g)

    #     return DataLoader(testset, batch_size=BATCH_SIZE, sampler=sampler,
    #                       num_workers=2, pin_memory=True)

    # sample, _, _, _, _, _ = trainloader.dataset[0]  # (C, H, W)
    sample, _, _= trainloader.dataset[0]  # (C, H, W)
    # print(sample.shape)  # (1, 32, 32)
    IN_DIM = sample.numel()  # total number of pixels (C*H*W)
    IMG_C, IMG_H, IMG_W = sample.shape

    
    capL = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE)
    capL = capL.to(DEVICE)
    # capL = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE).to(DEVICE)
    # capL.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
    crit = nn.MSELoss() # nn.BCEWithLogitsLoss() # 
    optimizer = optim.Adam(capL.parameters(), lr)  

    # To check the model architecture 
    fake_transformation = torch.zeros((BATCH_SIZE, LEN_POSE)).to(DEVICE) 
    fake_img = torch.zeros((BATCH_SIZE, IMG_C, IMG_H, IMG_W)).to(DEVICE)
    model_stats = summary(capL, input_data=[fake_img, fake_transformation], verbose=0)
    save_summary_to_file(model_stats, RESULTS_DIR)

    #best_test_validation_loss = float('inf') 
    best_train_loss = float('inf') 
    stop = 0 
    n_batches = len(trainloader) # To save last Input, Output, Target images of each epoch
    # os.makedirs(RESULTS_DIR, exist_ok=True)
    loss_history = []
    # val_history = []
    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        running_loss = torch.zeros((), device=DEVICE)
        capL.train()
        n_samples = 0
        for i, (x, target, tansf) in enumerate(trainloader):
            x = x.to(DEVICE, non_blocking=True)
            target = target.to(DEVICE, non_blocking=True)
            tansf = tansf.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            out = capL(x, tansf).view(-1, IMG_C, IMG_H, IMG_W)
            loss = crit(out, target)
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            running_loss += loss.detach() * bs  # multiply by batch size to get total loss for the batch
            n_samples += bs
            if i == n_batches - 2:
                Save_In_Out_Target_Images(x, target, out, epoch, RESULTS_DIR_IN_OUT_TARGET_IMAGES)
            if i % 100 == 0:
                elapsed = time.time() - start_time
                batches_per_sec = (i + 1) / elapsed
                eta = (n_batches - i - 1) / batches_per_sec
                print(f"\rEpoch {epoch+1}/{NUM_EPOCHS} | Batch {i}/{n_batches} "
                    f"| {batches_per_sec:.2f} batch/s | ETA época: {eta:.1f}s",
                    end="", flush=True)
        train_loss = (running_loss / n_samples).item()
        loss_history.append(train_loss)
        # validation_loss = evaluate(capL, make_test_loader(), DEVICE, (IMG_C, IMG_H, IMG_W), crit, epoch, RESULTS_DIR_IN_OUT_TARGET_IMAGES_VALIDATION)
        # val_history.append(validation_loss)

        # ---------- checkpoint + early stopping (sobre a loss de teste) ----------
        if train_loss < best_train_loss:
            best_train_loss = train_loss
            torch.save(capL.state_dict(), f'{RESULTS_DIR}/best_model.pth')
            stop = 0
        else:
            stop += 1

        diff_time = time.time() - start_time
        # text = f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]; Time: {diff_time:.2f}s; Train loss: {train_loss:.5f}; Validation loss: {validation_loss:.5f}; Best: {best_test_validation_loss:.5f}; Patience: {stop}/{PATIENCE}\n"
        text = f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]; Time: {diff_time:.2f}s; Train loss: {train_loss:.5f};\n"
        
        print(text)
        Loss_Txt_Small_Norb(text, RESULTS_DIR_LOSS)
    
        # if stop >= PATIENCE:
            # print(f"Early stopping na epoch {epoch+1}: sem melhoria na loss de teste "
                  # f"durante {PATIENCE} epochs consecutivas.")
            # Plot_Loss(loss_history, RESULTS_DIR_LOSS, val_history)
            # break
    # Plot_Loss(loss_history, RESULTS_DIR_LOSS, val_history)
    
        

        # Plot_Gradient_Flow_by_capsule(grad_flow_caps, epoch, RESULTS_DIR_GRADIENTS_MEAN_CAPSULES)
        # Plot_Gradient_Flow_by_layer(grad_flow_layers, epoch, RESULTS_DIR_GRADIENTS_MEAN_LAYERS)
        # # grad_flow_caps = {}  # if you want a graph for each epoch, reset the gradients after plotting
        # # grad_flow_layers = {'inp_rec': [], 'rec_xy': [], 'rec_prob': [], 'xy_gen': [], 'gen_out': []}

        # Plot_Poses(poses, RESULTS_DIR_POSES, epoch)