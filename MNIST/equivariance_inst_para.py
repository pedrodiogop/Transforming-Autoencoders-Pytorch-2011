#   Transformação T1 (aplicada a original image) Original Image -> T1 -> Input Image 
#   Horizontal and vertical translation (pixels) [−2, 2]; 
#   Rotation (degrees) [−15, 15], 
#   Scale [0.95, 1.2]; 
#   Horizontal and vertical shear (degrees) [−10, 10]
import numpy as np
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from aux_functions import Get_Args, set_seed
import torch
from CapLayer import CapLayer
import torch.nn as nn
import os
import torchvision
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def _sample_T_R(B, H, W, dxdy, angle, scale, shear, device, pose_dim):

    tx = dxdy[0]
    ty = dxdy[1]
    dx_norm = tx / (W / 2.0)
    dy_norm = ty / (H / 2.0)

    angle_normalized = angle / 180.0
    r_theta = torch.tensor(angle * torch.pi / 180, device=device)
    #theta = angle * torch.pi / 180
    cos_theta = torch.cos(r_theta)
    sin_theta = torch.sin(r_theta)

    sx_theta = torch.tensor(shear[0] * torch.pi / 180, device=device)
    sy_theta = torch.tensor(shear[1] * torch.pi / 180, device=device)
    shear_x = torch.tan(sx_theta)
    shear_y = torch.tan(sy_theta)

    # R = torch.zeros(B, pose_dim, device=device)
    R = torch.zeros(pose_dim, device=device)
    R[0] = - dx_norm
    R[1] = dy_norm
    R[2] = angle_normalized
    R[3] = 1.0 - scale
    R[4] = shear_x
    R[5] = shear_y

    T = torch.zeros(B, 2, 3, device=device)
    T[:, 0, 0] = cos_theta * scale
    T[:, 0, 1] = -sin_theta * scale + shear_x
    T[:, 1, 0] = sin_theta * scale + shear_y
    T[:, 1, 1] = cos_theta * scale
    T[:, 0, 2] = dx_norm
    T[:, 1, 2] = dy_norm

    return T, R


def _warp(img, T, padding_mode):
    grid = F.affine_grid(T, img.size(), align_corners=False)
    return F.grid_sample(img, grid, mode='bilinear',
                         padding_mode=padding_mode, align_corners=False)

# def BatchShift(imbatch: torch.Tensor,
#                               dxdy, angle_range, scale_range, shear_range,           # imbatch    -> inp_image
#                               padding_mode_sift, device, pose_dim,
#                               dxdy_i = [-2, 2], angle_range_i = [-15, 15], scale_range_i = [0.95, 1.2], shear_range_i = [-10, 10],   # inp_image  -> target
#                             ):

def BatchShift(imbatch: torch.Tensor, padding_mode_sift, device, pose_dim, t_input):

    B, _, H, W = imbatch.shape

    # imbatch -> inp_image
    T_in, R_in = _sample_T_R(B, H, W, [t_input[0],t_input[1]], t_input[2], t_input[3], [t_input[4],t_input[5]],
                       device, pose_dim)
    inp_image = _warp(imbatch, T_in, padding_mode_sift)

    # inp_image -> target 
    # _, R = _sample_T_R(B, H, W, dxdy, angle_range, scale_range, shear_range,
    #                          device, pose_dim)
    # target = _warp(inp_image, T, padding_mode_sift)

    return inp_image, R_in

def inst_para_with_transf_on_image(model, loader, transf_input):
    """p de cada cápsula para imagens transformadas (distribuição de treino)."""
    ins_para_list = []
    identidade = torch.tensor([0., 0., 0., 1., 0., 0.], device=DEVICE)  # [tx, ty, angle, scale, shear_x, shear_y]
    with torch.no_grad():
        for img, _ in loader:
            img = img.to(DEVICE)
            dxy_id = identidade.repeat(img.size(0), 1)     # [B, 6], uma por imagem
            inp_img, R_i = BatchShift(img, padding_mode_sift, DEVICE, LEN_POSE, transf_input)
            _, _, inst_parameters = model(inp_img, dxy_id, sep=True)
            #print(inst_parameters.shape)
            ins_para_list.append(inst_parameters)
    all_inst_parameters_caps = torch.cat(ins_para_list, dim=1)                       # [40, N_teste]
    # classes = torch.cat(labels_list, dim=0)                      # [N_teste]
    return all_inst_parameters_caps, R_i

def inst_para_add_transf(model, loader):
    """p de cada cápsula para as imagens originais (transformação identidade)."""
    identidade = torch.tensor([0., 0., 0., 1., 0., 0.], device=DEVICE)  # [tx, ty, angle, scale, shear_x, shear_y]
    ins_para_list, prob_list = [], []
    with torch.no_grad():
        for img, _ in loader:
            img = img.to(DEVICE)
            dxy_id = identidade.repeat(img.size(0), 1)     # [B, 6], uma por imagem
            _, prob, inst_parameters = model(img, dxy_id, sep=True)
            #print(inst_parameters.shape)
            ins_para_list.append(inst_parameters) # torch.Size([40, 256, 6])
            prob_list.append(prob.squeeze(-1)) 
    all_inst_parameters_caps_without = torch.cat(ins_para_list, dim=1)
    # all_inst_parameters_caps_without = all_inst_parameters_caps_without.to(DEVICE)   
    p_mean = torch.cat(prob_list, dim=1).mean(dim=1)
    return all_inst_parameters_caps_without, p_mean # [caps, todas as imagens, dimensões da pose]

if __name__ == '__main__':
    
    args = Get_Args()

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
    #SEED = 42
    SCALE_MIN = args.scale_min
    SCALE_MAX = args.scale_max
    SHEAR = args.shear
    lr = args.lr
    EQUIVARIANCE_TRANSF = args.invariance_transf # neste caso é equivariance o nome nao foi alterado para nao quebrar o codigo

    set_seed(SEED)

    RESULTS_DIR = f'Results/{args.dataset}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{RANDOM_TRANSLATION}_{ROTATION_ANGLE}_{SCALE_MIN}_{SCALE_MAX}_{SHEAR}_{lr}_{42}_20'
    RESULTS_DIR_EQUIVARIANCE_INSTATIATION_PARAMETERS = f'{RESULTS_DIR}/Equivariance_Inst_Parameters'
    os.makedirs(RESULTS_DIR_EQUIVARIANCE_INSTATIATION_PARAMETERS, exist_ok=True)
    
    CONFIG = {
    #           índice, gama de treino,  rótulo do eixo x
    'TX':      (0, (-2, 2),      "Translation $d_x$ (pixels)", [[-13, 0, 0, 1, 0, 0] ,[-12, 0, 0, 1, 0, 0] ,[-11, 0, 0, 1, 0, 0] ,[-10, 0, 0, 1, 0, 0] ,[-9, 0, 0, 1, 0, 0] ,[-8, 0, 0, 1, 0, 0] , [-7, 0, 0, 1, 0, 0], [-6, 0, 0, 1, 0, 0], [-5, 0, 0, 1, 0, 0], [-4, 0, 0, 1, 0, 0], [-3, 0, 0, 1, 0, 0], [-2, 0, 0, 1, 0, 0], [-1, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0], [1, 0, 0, 1, 0, 0], [2, 0, 0, 1, 0, 0], [3, 0, 0, 1, 0, 0], [4, 0, 0, 1, 0, 0], [5, 0, 0, 1, 0, 0], [6, 0, 0, 1, 0, 0], [7, 0, 0, 1, 0, 0], [8, 0, 0, 1, 0, 0], [9, 0, 0, 1, 0, 0], [10, 0, 0, 1, 0, 0], [11, 0, 0, 1, 0, 0], [12, 0, 0, 1, 0, 0], [13, 0, 0, 1, 0, 0]]),
    'TY':      (1, (-2, 2),      "Translation $d_y$ (pixels)", [[0 , -3, 0, 1, 0, 0], [0, -2, 0, 1, 0, 0], [0, -1, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 0, 0], [0, 2, 0, 1, 0, 0], [0, 3, 0, 1, 0, 0]]),
    'ROTACAO': (2, (-15, 15),    "Rotation (degrees)", [[0 , 0, -40, 1, 0, 0], [0 , 0, -35, 1, 0, 0], [0 , 0, -30, 1, 0, 0], [0 , 0, -25, 1, 0, 0], [0 , 0, -20, 1, 0, 0], [0, 0, -15, 1, 0, 0], [0, 0, -10, 1, 0, 0], [0, 0, -5, 1, 0, 0], [0, 0, 0, 1, 0, 0], [0 , 0, 5, 1, 0, 0], [0, 0, 10, 1, 0, 0], [0, 0, 15, 1, 0, 0], [0, 0, 20, 1, 0, 0], [0, 0, 25, 1, 0, 0], [0, 0, 30, 1, 0, 0], [0, 0, 35, 1, 0, 0], [0, 0, 40, 1, 0, 0]]),
    'SCALE':   (3, (0.95, 1.2),  "Scale factor", [[0 , 0, 0, 1.3, 0, 0], [0, 0, 0, 1.2, 0, 0], [0, 0, 0, 1.1, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0.97, 0, 0], [0 , 0, 0, 0.95, 0, 0], [0, 0, 0, 0.9, 0, 0]]),
    'SX':      (4, (-10, 10),    "Horizontal shear (degrees)", [[0 , 0, 0, 1, -15, 0], [0, 0, 0, 1, -10, 0], [0, 0, 0, 1, -5, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 5, 0], [0, 0, 0, 1, 10, 0], [0 , 0, 0, 1, 15, 0]]),
    'SY':      (5, (-10, 10),    "Vertical shear (degrees)", [[0 , 0, 0, 1, 0, -15], [0, 0, 0, 1, 0, -10], [0, 0, 0, 1, 0, -5], [0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 5], [0, 0, 0, 1, 0, 10], [0 , 0, 0, 1, 0, 15]]),
}
   
    idx, train_range, xlabel, grafico_transf = CONFIG[EQUIVARIANCE_TRANSF]
    padding_mode_sift = 'zeros'    
    dataset_class = getattr(datasets, DATASET)
    test_set = dataset_class(root="tmp", train=False, download=True, transform=ToTensor())
        
    testeloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    sample = testeloader.dataset[0][0]  # (C, H, W)
    IN_DIM = sample.numel()  # total number of pixels (C*H*W)
    IMG_C, IMG_H, IMG_W = sample.shape

    capL_test = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE)
    capL_test = capL_test.to(DEVICE)
    # crit = nn.BCEWithLogitsLoss() 

    capL_test.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
    capL_test.eval()

    all_inst_parameters_img_with_transf = []
    all_inst_parameters_caps_add_r = []
    insta_para_without, p_mean = inst_para_add_transf(capL_test, testeloader)
    alta = (p_mean > 0.5).cpu().numpy()     # [40] bool
    n_high = int(alta.sum())
    for transf in grafico_transf:
        all_inst_parameters_caps, r_in = inst_para_with_transf_on_image(capL_test, testeloader, transf)
        # all_inst_parameters_caps -> [num_caps, N_teste_images, dimensões da pose]
        all_inst_parameters_img_with_transf.append(all_inst_parameters_caps)
        all_inst_parameters_caps_add_r.append(insta_para_without + r_in)
    
    # print(all_inst_parameters_img_with_transf[0].shape) # torch.Size([40, 10000, 6])
    # print(all_inst_parameters_caps_add_r[0].shape) # torch.Size([40, 10000, 6])
    # print(len(all_inst_parameters_img_with_transf)) # len_CONFIG 
    # exit()
    # p0 = all_inst_parameters_caps_add_r                                  # (40, 10000)

    all_inst_parameters_img_with_transf = torch.stack(all_inst_parameters_img_with_transf)  # [7, 40, 10000, 6]
    all_inst_parameters_caps_add_r = torch.stack(all_inst_parameters_caps_add_r)       # [7, 40, 10000, 6]
    erro_equiv = (all_inst_parameters_caps_add_r - all_inst_parameters_img_with_transf).abs().mean(dim=2)               # média sobre as imagens → [7, 40, 6]

    # erro_equiv: [n_transf, 40, 6] → só a dimensão estudada (índice do CONFIG)
    d = erro_equiv[:, :, idx].detach().cpu().numpy()   # (n_transf, 40)
    x = np.array([t[idx] for t in grafico_transf], dtype=float)

    ordem = np.argsort(x)                              # SCALE não está ordenado
    x, d = x[ordem], d[ordem]

    POSE_NAMES = [r"t_x", r"t_y", r"\theta", r"s", r"sh_x", r"sh_y"]
    nome = POSE_NAMES[idx]
    passo = 2 if len(x) > 9 else 1        # TX e ROTACAO têm 17 valores ### nao sei o que faz esta linha 
    legenda = [Line2D([], [], color="red",  label=f"mean p > 0.50 ({n_high})"), ### nao sei o que faz esta linha 
               Line2D([], [], color="gray", label=f"mean p ≤ 0.50 ({len(alta) - n_high})")] ### nao sei o que faz esta linha 

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in np.argsort(alta):              # cinzentas primeiro, vermelhas por cima
        if alta[c]:
            ax.plot(x, d[:, c], color="red", alpha=0.7, linewidth=1.2)
        else:
            ax.plot(x, d[:, c], color="gray", alpha=0.4, linewidth=1)
    ax.legend(handles=legenda)
    ax.axvspan(train_range[0], train_range[1], color="green", alpha=0.08)  # gama de treino
    ax.set_xticks(x[::passo])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(rf"$\frac{{1}}{{N}}\sum_i |{nome}(T(x_i)) - ({nome}(x_i) + R_{{{nome}}})|$")
    ax.set_title(f"Equivariance error — {d.shape[1]} capsules")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR_EQUIVARIANCE_INSTATIATION_PARAMETERS}/{EQUIVARIANCE_TRANSF}_Seed_{SEED}.pdf",
                bbox_inches="tight")
    plt.show()

    # ---------- invariância: dimensões não perturbadas ----------
    erro_np = erro_equiv.detach().cpu().numpy()[ordem]          # [n_transf, 40, 6], ordenado por x
    # escala de referência por cápsula e dimensão: desvio padrão de p_k(x) sobre as imagens
    # std_px = insta_para_without.std(dim=1).detach().cpu().numpy()  # [40, 6]
    # = erro_np / (std_px[None] + 1e-8)                    # erro relativo à variabilidade natural

    outras = [k for k in range(erro_np.shape[2]) if k != idx]
    fig, axes = plt.subplots(1, len(outras), figsize=(4 * len(outras), 4), sharey=False)
    for ax, k in zip(axes, outras):
        nk = POSE_NAMES[k]
        for c in np.argsort(alta):
            if alta[c]:
                ax.plot(x, erro_np[:, c, k], color="red", alpha=0.7, linewidth=1.2)
            else:
                ax.plot(x, erro_np[:, c, k], color="gray", alpha=0.4, linewidth=1)
        ax.axvspan(train_range[0], train_range[1], color="green", alpha=0.08)
        ax.set_xticks(x[::passo])
        ax.set_xlabel(xlabel)
        ax.set_title(rf"${nk}$")
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=0.3)
        #ax.set_yscale("symlog", linthresh=0.01)   # linear abaixo de 0.01, logarítmica acima
        ax.set_ylim(0, 0.4)        # zoom na zona perto de 0; ajuste o 0.2 ao que quiser ver
        # ax.set_ylabel(rf"$\frac{{1}}{{N}}\sum_i |{nk}(T(x_i)) - {nk}(x_i)|$")
    axes[0].legend(handles=legenda, fontsize=8)
    axes[0].set_ylabel(r"$\frac{1}{N}\sum_i |p_k(T(x_i)) - p_k(x_i)|$")
    fig.suptitle(f"Invariance of non-perturbed pose dimensions — {EQUIVARIANCE_TRANSF}")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR_EQUIVARIANCE_INSTATIATION_PARAMETERS}/{EQUIVARIANCE_TRANSF}_invariance_other_dims_Seed_{SEED}.pdf",
                bbox_inches="tight")
    plt.show()