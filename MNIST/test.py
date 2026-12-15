from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from aux_functions import Get_Args, set_seed, BatchShift_torch_Rotation
# from Class_HeadPose import CustomImageDataset
import torch
from CapLayer import CapLayer
import matplotlib.pyplot as plt
import torch.nn as nn
import os
import torchvision
import numpy as np
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image import PeakSignalNoiseRatio
import torch.nn.functional as F

def Save_In_Out_Target_Images(inp, target, out, i, RESULTS_DIR_IN_OUT_TARGET_IMAGES, DATASET):
    inp = inp.detach().cpu()
    out = torch.sigmoid(out).detach().cpu() 

    if target is not False and target is not None:
        target = target.detach().cpu()
        batch = torch.cat([inp, target, out], dim=3)
    else: 
        batch = torch.cat([inp, out], dim=3)
         
    im_tensor = torchvision.utils.make_grid(batch, nrow=8, normalize=False, padding=2, pad_value=0.5)
    # To have the real values we need to set normalize=False. 
    # This way the reconstrution image is not manipulated from the original
    # im_tensor = torchvision.utils.make_grid(batch, nrow=8, normalize=True, padding=2, pad_value=0.5) 
    img = np.transpose(im_tensor.numpy(), (1, 2, 0))
    # img = np.clip(img, 0, 1) 
    
    diretorio = f'{RESULTS_DIR_IN_OUT_TARGET_IMAGES}'
    os.makedirs(diretorio, exist_ok=True)
    caminho = os.path.join(diretorio, f'interacao_{i:2d}.png')
    plt.imsave(caminho, img)

if __name__ == '__main__':
    args = Get_Args()

    # The architecture and hyperparameters must be the same as those used in training; 
    # The folder name where the model is stored contains all the necessary data.
    DEVICE = args.device
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.epochs
    NUM_CAPS = args.num_caps
    CAP_REC = args.cap_rec # encode the image
    CAP_GEN = args.cap_gen # decode the image
    DATASET = args.dataset
    LEN_POSE = args.len_pose
    RANDOM_TRANSLATION = args.random_translation
    ROTATION_ANGLE = args.rotation_angle
    SEED = args.seed
    CUSTOM_DATASET = args.custom_dataset
    SCALE_MIN = args.scale_min
    SCALE_MAX = args.scale_max
    SHEAR = args.shear


    lr = args.lr
    set_seed(SEED)


    RESULTS_DIR = f'Results/{args.dataset}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{RANDOM_TRANSLATION}_{ROTATION_ANGLE}_{SCALE_MIN}_{SCALE_MAX}_{SHEAR}_{lr}_{SEED}_20'
    RESULTS_DIR_TEST = f'{RESULTS_DIR}/Test'
    RESULTS_DIR_IN_OUT_TARGET_IMAGES_WITH_TRANSFORMATION = f'{RESULTS_DIR_TEST}/In_Out_Target_Images_With_Transformation'

    os.makedirs(RESULTS_DIR_TEST, exist_ok=True)

    padding_mode_sift = 'zeros'    
    dataset_class = getattr(datasets, DATASET)
    test_set = dataset_class(root="tmp", train=False, download=True, transform=ToTensor())
        
    testeloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    sample = testeloader.dataset[0][0]  # (C, H, W)
    IN_DIM = sample.numel()  # total number of pixels (C*H*W)
    IMG_C, IMG_H, IMG_W = sample.shape

    capL_test = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE)
    capL_test = capL_test.to(DEVICE)
    crit = nn.BCEWithLogitsLoss() 
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
    psnr = PeakSignalNoiseRatio(data_range=1.0, dim=(1, 2, 3)).to(DEVICE)

    capL_test.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
    capL_test.eval()
    test_loss = 0.0
    n_samples = 0
    num_batch_size = len(testeloader) - 1
    with torch.no_grad():
        for i, (img, _) in enumerate(testeloader):
            img = img.to(DEVICE)
            
            target, dxy, inp_img = BatchShift_torch_Rotation(img, [-RANDOM_TRANSLATION, RANDOM_TRANSLATION], [-ROTATION_ANGLE, ROTATION_ANGLE], [SCALE_MIN, SCALE_MAX], [-SHEAR, SHEAR], padding_mode_sift, DEVICE, LEN_POSE)
            out = capL_test(inp_img, dxy)
            out = out.view(-1, IMG_C, IMG_H, IMG_W)
            
            loss = crit(out, target)
            bs = target.size(0)
            test_loss += loss.item() * bs
            n_samples += bs

            out_for_metrics = torch.sigmoid(out)
            ssim.update(out_for_metrics, target)   # acumula, sem calcular já a média
            psnr.update(out_for_metrics, target)
            # ssim_score = ssim(out_for_metrics, target)
            # psnr_score = psnr(out_for_metrics, target)
            # test_ssim += ssim_score.item()
            # test_psnr += psnr_score.item()
                
            Save_In_Out_Target_Images(inp_img, target, out, i, f'{RESULTS_DIR_IN_OUT_TARGET_IMAGES_WITH_TRANSFORMATION}', DATASET)
            #print(f'Img|Out Save in {RESULTS_DIR_IN_OUT_TARGET_IMAGES_WITH_TRANSFORMATION}, interaction = {i}/{num_batch_size}')
        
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
    
    
    # print(f"Loss Média no Teste: {test_loss/len(testeloader):.4f}")
    # print(f"SSIM Média no Teste: {test_ssim/len(testeloader):.4f}")
    # print(f"PSNR Média no Teste: {test_psnr/len(testeloader):.4f}")



            # else: # Analyze only images reconstruction without displacement.
            #     dxy = torch.zeros(size=(img.shape[0], LEN_POSE), device=DEVICE, dtype=torch.float32) 
            #     out = capL_test(img, dxy)
            #     out = out.view(-1, IMG_C, IMG_H, IMG_W) 
            #     loss = crit(out, img)
            #     ssim_score = ssim(out, img)
            #     psnr_score = psnr(out, img)
            #     test_ssim += ssim_score.item()
            #     test_psnr += psnr_score.item()
            #     if not CUSTOM_DATASET: # Standard Dataset
            #         Save_In_Out_Target_Images(img, False, out, i, RESULTS_DIR_IN_OUT_TARGET_IMAGES_WITHOUT_DISPLACEMENT, DATASET)
            #         print(f'Img|Out Save in {RESULTS_DIR_IN_OUT_TARGET_IMAGES_WITHOUT_DISPLACEMENT}, interaction = {i}/{num_batch_size}')
            #     else:
            #         Save_In_Out_Target_Images(img, False, out, i, RESULTS_DIR_MINE_TEST_IN_OUT_TARGET_WITHOUT_DISPLACEMENT, DATASET)
            #         print(f'Img|Out Save in {RESULTS_DIR_MINE_TEST_IN_OUT_TARGET_WITHOUT_DISPLACEMENT}, interaction = {i}/{num_batch_size}')