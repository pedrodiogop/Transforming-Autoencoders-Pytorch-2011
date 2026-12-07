from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from aux_functions import Get_Args_SmallNorb, set_seed
import torch
from CapLayer import CapLayer
import matplotlib.pyplot as plt
import torch.nn as nn
import os
import torchvision
import numpy as np
from Class_Small_Norb_Custom import SmallNORBPairDataset_Custom
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image import PeakSignalNoiseRatio

def Save_In_Out_Target_Images(inp, target, out, i, RESULTS_DIR_IN_OUT_TARGET_IMAGES, DATASET):
    os.makedirs(RESULTS_DIR_IN_OUT_TARGET_IMAGES, exist_ok=True) # save input, output and target images for each epoch
    
    inp = inp.detach().cpu()
    out = out.clamp(0, 1).detach().cpu() # out = torch.sigmoid(out).detach().cpu()  # 
    target = target.detach().cpu()
    batch = torch.cat([inp, target, out], dim=3)
    
         
    im_tensor = torchvision.utils.make_grid(batch, nrow=8, normalize=False, padding=2, pad_value=0.5)
    # To have the real values we need to set normalize=False. 
    # This way the reconstrution image is not manipulated from the original
    # im_tensor = torchvision.utils.make_grid(batch, nrow=8, normalize=True, padding=2, pad_value=0.5) 
    img = np.transpose(im_tensor.numpy(), (1, 2, 0))
    # img = np.clip(img, 0, 1) 
    
    diretorio = f'{RESULTS_DIR_IN_OUT_TARGET_IMAGES}'
    os.makedirs(diretorio, exist_ok=True)
    caminho = os.path.join(diretorio, f'batch_{i:01d}.png')
    plt.imsave(caminho, img)

if __name__ == '__main__':
    args = Get_Args_SmallNorb()

    # The architecture and hyperparameters must be the same as those used in training; 
    # The folder name where the model is stored contains all the necessary data.
    DEVICE = args.device
    BATCH_SIZE = args.batch_size
    NUM_CAPS = args.num_caps
    CAP_REC = args.cap_rec
    CAP_GEN = args.cap_gen
    DATASET = args.dataset
    LEN_POSE = args.len_pose  
    lr = args.lr
    SEED = args.seed
    DATASET = args.dataset 
    PATH_DATASET_NORB = args.dataset_path
    IMAGE_SIZE = args.img_size
    # ITERS_PER_EPOCH = args.iter_per_epoch     # nº de batches por "epoch"
    # EVAL_BATCHES = args.eval_batches         # nº de batches no teste a cada epoch
    CROP = 80

    # ELEV_IDX = [1, 2, 4, 6, 7]
    # AZIM_IDX = [2, 4]
    # LIGHT_IDX = [1, 2, 4, 5]
    ELEV_IDX = [2, 3, 4, 6] # (0 to 8)
    AZIM_IDX = [4, 6, 8, 10, 12, 14, 18, 20, 22, 28] # (0, 2, 4, ..., 34)
    LIGHT_IDX = [1, 2, 4, 5] # (0 to 5)
    
    def idx_str(lst):
        return '_'.join(map(str, lst))
    
    #RESULTS_DIR = f'Results/{DATASET}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{IMAGE_SIZE}_{CROP}_{lr}_{SEED}_relu'
    #RESULTS_DIR = f'Results/{DATASET}/{BATCH_SIZE}_{ITERS_PER_EPOCH}_{EVAL_BATCHES}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{IMAGE_SIZE}_{CROP}_{lr}_{SEED}'
    RESULTS_DIR = (
    f'Results/{DATASET}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_'
    f'{IMAGE_SIZE}_{CROP}_{lr}_{SEED}_relu_transformations_'
    f'ele_{idx_str(ELEV_IDX)}_azim_{idx_str(AZIM_IDX)}_light_{idx_str(LIGHT_IDX)}'
)
    RESULTS_DIR_TEST = f'{RESULTS_DIR}/Test'
    RESULTS_DIR_IN_OUT_TARGET_IMAGES = f'{RESULTS_DIR_TEST}/In_Out_Target_Images'

    set_seed(42)


    os.makedirs(RESULTS_DIR_TEST, exist_ok=True)

    testset  = SmallNORBPairDataset_Custom(
        PATH_DATASET_NORB,
        split='test',
        image_size=IMAGE_SIZE,
        crop_size=CROP,
        elev_idx=ELEV_IDX,
        azim_idx=AZIM_IDX,
        light_idx=LIGHT_IDX
    )
        
    testeloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    print(len(testeloader)) # trainloader: 10000

    sample, _, _= testeloader.dataset[0]  # (C, H, W)
    IN_DIM = sample.numel()  # total number of pixels (C*H*W)
    IMG_C, IMG_H, IMG_W = sample.shape

    capL_test = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE)
    capL_test = capL_test.to(DEVICE)

    crit = nn.MSELoss() # nn.BCEWithLogitsLoss() # 

    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
    psnr = PeakSignalNoiseRatio(data_range=1.0, dim=(1, 2, 3)).to(DEVICE)

    capL_test.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
    capL_test.eval()
    test_loss = 0.0
    test_ssim = 0.0
    test_psnr = 0.0
    n_samples = 0
    #num_batch_size = len(testeloader) - 1
    N_SAVE_IMAGES = 20  # nº de imagens (batches) a guardar

    with torch.no_grad():
         for i, (x, target, transf) in enumerate(testeloader):
            img = x.to(DEVICE)
            target = target.to(DEVICE)
            transf = transf.to(DEVICE, non_blocking=True)

            out = capL_test(img, transf).view(-1, IMG_C, IMG_H, IMG_W)
            out_c = out.clamp(0, 1)
            bs = target.size(0)
            test_loss += crit(out_c, target).item() * bs   # pesar pelo tamanho do batch
            n_samples += bs
            ssim.update(out_c, target)   # acumula, sem calcular já a média
            psnr.update(out_c, target)
            
            if i < N_SAVE_IMAGES:
                Save_In_Out_Target_Images(img, target, out, i, RESULTS_DIR_IN_OUT_TARGET_IMAGES, DATASET)


    mean_loss = test_loss / n_samples
    mean_ssim = ssim.compute().item()   # média sobre todas as imagens
    mean_psnr = psnr.compute().item()   # média do PSNR por imagem

    linhas = [
        f"Loss Média  : {mean_loss:.4f}",
        f"SSIM Médio  : {mean_ssim:.4f}",
        f"PSNR Médio  : {mean_psnr:.4f} dB",
    ]

    for linha in linhas:
        print(linha)

    metrics_path = os.path.join(RESULTS_DIR_TEST, 'test_metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f"Métricas guardadas em {metrics_path}")