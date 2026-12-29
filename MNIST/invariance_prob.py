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
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def _sample_T_R(B, H, W, dxdy, angle, scale, shear, device, pose_dim):

    tx = dxdy[0]
    ty = dxdy[1]
    dx_norm = tx / (W / 2.0)
    dy_norm = ty / (H / 2.0)

    r_theta = torch.tensor(angle * torch.pi / 180, device=device)
    #theta = angle * torch.pi / 180
    cos_theta = torch.cos(r_theta)
    sin_theta = torch.sin(r_theta)

    sx_theta = torch.tensor(shear[0] * torch.pi / 180, device=device)
    sy_theta = torch.tensor(shear[1] * torch.pi / 180, device=device)
    shear_x = torch.tan(sx_theta)
    shear_y = torch.tan(sy_theta)

    T = torch.zeros(B, 2, 3, device=device)
    T[:, 0, 0] = cos_theta * scale
    T[:, 0, 1] = -sin_theta * scale + shear_x
    T[:, 1, 0] = sin_theta * scale + shear_y
    T[:, 1, 1] = cos_theta * scale
    T[:, 0, 2] = dx_norm
    T[:, 1, 2] = dy_norm

    return T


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
    T_in = _sample_T_R(B, H, W, [t_input[0],t_input[1]], t_input[2], t_input[3], [t_input[4],t_input[5]],
                       device, pose_dim)
    inp_image = _warp(imbatch, T_in, padding_mode_sift)

    # inp_image -> target 
    # _, R = _sample_T_R(B, H, W, dxdy, angle_range, scale_range, shear_range,
    #                          device, pose_dim)
    # target = _warp(inp_image, T, padding_mode_sift)

    return inp_image

def probs_com_transf(model, loader, transf_input):
    """p de cada cápsula para imagens transformadas (distribuição de treino)."""
    probs_list, labels_list = [], []
    identidade = torch.tensor([0., 0., 0., 1., 0., 0.], device=DEVICE)  # [tx, ty, angle, scale, shear_x, shear_y]
    with torch.no_grad():
        for img, labels in loader:
            img = img.to(DEVICE)
            dxy_id = identidade.repeat(img.size(0), 1)     # [B, 6], uma por imagem
            inp_img = BatchShift(img, padding_mode_sift, DEVICE, LEN_POSE, transf_input)
            _, prob, _ = model(inp_img, dxy_id, sep=True)
            probs_list.append(prob.squeeze(-1).cpu())     # [40, B]
            # labels_list.append(labels.cpu())
    # print(len(probs_list))
    all_prob_caps = torch.cat(probs_list, dim=1)                       # [40, N_teste]
    # classes = torch.cat(labels_list, dim=0)                      # [N_teste]
    return all_prob_caps

def probs_sem_transf(model, loader):
    """p de cada cápsula para as imagens originais (transformação identidade)."""
    identidade = torch.tensor([0., 0., 0., 1., 0., 0.], device=DEVICE)  # [tx, ty, angle, scale, shear_x, shear_y]
    probs_list, labels_list = [], []
    with torch.no_grad():
        for img, labels in loader:
            img = img.to(DEVICE)
            dxy_id = identidade.repeat(img.size(0), 1)     # [B, 6], uma por imagem
            _, prob, _ = model(img, dxy_id, sep=True)
            probs_list.append(prob.squeeze(-1).cpu())
    all_prob_caps_without = torch.cat(probs_list, dim=1)
    return all_prob_caps_without

def print_delta_por_capsula(valor, x, d, p_mean):
    """Imprime |p(T(x)) - p(x)| médio de cada cápsula para uma magnitude da transformação."""
    idx_v = np.where(np.isclose(x, valor))[0]           # isclose evita problemas com floats (ex.: 0.97)
    if len(idx_v) == 0:
        print(f"Valor {valor} não existe em {x.tolist()}")
        return
    i = idx_v[0]
    print(f"\n{INVARIANCE_TRANSF} = {valor}")
    print(f"{'Cápsula':>8} {'mean p':>8} {'delta':>8}")
    for k in range(d.shape[1]):
        print(f"{k:>8} {p_mean[k]:>8.3f} {d[i, k]:>8.4f}")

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
    INVARIANCE_TRANSF = args.invariance_transf
    set_seed(SEED)
    RESULTS_DIR = f'Results/{args.dataset}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{RANDOM_TRANSLATION}_{ROTATION_ANGLE}_{SCALE_MIN}_{SCALE_MAX}_{SHEAR}_{lr}_{42}_20'
    RESULTS_DIR_INVARIANCE_PROB = f'{RESULTS_DIR}/Invariance_Prob'
    os.makedirs(RESULTS_DIR_INVARIANCE_PROB, exist_ok=True)
    
    CONFIG = {
    'TX':      (0, (-2, 2),      "Translation $d_x$ (pixels)", [[-5, 0, 0, 1, 0, 0], [-4, 0, 0, 1, 0, 0], [-3, 0, 0, 1, 0, 0], [-2, 0, 0, 1, 0, 0], [-1, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0], [1, 0, 0, 1, 0, 0], [2, 0, 0, 1, 0, 0], [3, 0, 0, 1, 0, 0], [4, 0, 0, 1, 0, 0], [5, 0, 0, 1, 0, 0]]),
    'TY':      (1, (-2, 2),      "Translation $d_y$ (pixels)", [[0 , -3, 0, 1, 0, 0], [0, -2, 0, 1, 0, 0], [0, -1, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 0, 0], [0, 2, 0, 1, 0, 0], [0, 3, 0, 1, 0, 0]]),
    'ROTACAO': (2, (-15, 15),    "Rotation (degrees)", [[0 , 0, -20, 1, 0, 0], [0, 0, -15, 1, 0, 0], [0, 0, -10, 1, 0, 0], [0, 0, -5, 1, 0, 0], [0, 0, 0, 1, 0, 0], [0 , 0, 5, 1, 0, 0], [0, 0, 10, 1, 0, 0], [0, 0, 15, 1, 0, 0], [0, 0, 20, 1, 0, 0]]),
    'SCALE':   (3, (0.95, 1.2),  "Scale factor", [[0 , 0, 0, 1.3, 0, 0], [0, 0, 0, 1.2, 0, 0], [0, 0, 0, 1.1, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0.97, 0, 0], [0 , 0, 0, 0.95, 0, 0], [0, 0, 0, 0.9, 0, 0]]),
    'SX':      (4, (-10, 10),    "Horizontal shear (degrees)", [[0 , 0, 0, 1, -15, 0], [0, 0, 0, 1, -10, 0], [0, 0, 0, 1, -5, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 5, 0], [0, 0, 0, 1, 10, 0], [0 , 0, 0, 1, 15, 0]]),
    'SY':      (5, (-10, 10),    "Vertical shear (degrees)", [[0 , 0, 0, 1, 0, -15], [0, 0, 0, 1, 0, -10], [0, 0, 0, 1, 0, -5], [0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 5], [0, 0, 0, 1, 0, 10], [0 , 0, 0, 1, 0, 15]]),
}
   
    idx, train_range, xlabel, grafico_transf = CONFIG[INVARIANCE_TRANSF]
    padding_mode_sift = 'zeros'    
    dataset_class = getattr(datasets, DATASET)
    test_set = dataset_class(root="tmp", train=False, download=True, transform=ToTensor())
        
    testeloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    sample = testeloader.dataset[0][0]  # (C, H, W)
    IN_DIM = sample.numel()  # total number of pixels (C*H*W)
    IMG_C, IMG_H, IMG_W = sample.shape

    capL_test = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE)
    capL_test = capL_test.to(DEVICE)
    capL_test.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
    capL_test.eval()

    all_prob_caps_without = probs_sem_transf(capL_test, testeloader)
    transf_caps_all_prob = []
    for transf in grafico_transf:
        all_prob_caps = probs_com_transf(capL_test, testeloader, transf)
        # all_prob_caps -> [num_caps, N_teste_images]
        transf_caps_all_prob.append(all_prob_caps)

    #print(transf_caps_all_prob[0].shape) #torch.Size([40, 10000])

    p0 = all_prob_caps_without                                  # (40, 10000)
    p_mean = p0.mean(dim=1).detach().cpu().numpy()     # (40,) p médio de cada cápsula

    delta = torch.stack([(pT - p0).abs().mean(dim=1)           # (40,) por transformação
                     for pT in transf_caps_all_prob])       # -> (7, 40)
    
    # print(delta.shape)  # torch.Size([7, 40])

    mags = [t[idx] for t in grafico_transf]                                   # -3 ... 3 (eixo x)
    # print(delta[3].abs().max())   tensor(8.0391e-08)     
    # print(torch.equal(transf_caps_all_prob[3], p0)) False -> Deu false porque a imagem de p0 é a original, e a de pT é a transformada (mesmo que seja identidade, a imagem é diferente).
    # print(torch.allclose(transf_caps_all_prob[3], p0, atol=1e-6))   # True

    d = delta.detach().cpu().numpy()          # (7, 40) — o matplotlib precisa de numpy em CPU
    x = np.array(mags)                        # (7,)  → -3 ... 3
    print_delta_por_capsula(-15, x, d, p_mean)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

    # (a) todas as cápsulas
    ax = axes[0]
    for c in range(d.shape[1]):
        if p_mean[c] > 0.50:
            ax.plot(x, d[:, c], color="red", alpha=0.7, linewidth=1.2)
        else:
            ax.plot(x, d[:, c], color="gray", alpha=0.35, linewidth=1)
    ax.set_title("(a) Per-capsule")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\frac{1}{N}\sum_i |p(T(x_i)) - p(x_i)|$")

    # (b) agregado: mediana + intervalo interquartil
    ax = axes[1]
    med = np.median(d, axis=1)
    q25, q75 = np.percentile(d, [25, 75], axis=1)
    ax.plot(x, med, marker="o", color="C0", label="Median over capsules")
    ax.fill_between(x, q25, q75, color="C0", alpha=0.25, label="IQR (25–75%)")
    ax.set_title("(b) Aggregate (40 capsules)")
    ax.set_xlabel(xlabel)
    n_high = (p_mean > 0.50).sum()
    # ax.legend(handles=[Line2D([], [], color="red",  label=f"mean p > 0.50 ({n_high})"),
    #                Line2D([], [], color="gray", label=f"mean p ≤ 0.50 ({40 - n_high})")])
    
    axes[0].legend(handles=[Line2D([], [], color="red",  label=f"mean p > 0.50 ({n_high})"),
                        Line2D([], [], color="gray", label=f"mean p ≤ 0.50 ({40 - n_high})")])
    axes[1].legend()

    for ax in axes:
        ax.axvspan(train_range[0], train_range[1], color="green", alpha=0.08)   # gama de treino (ajusta ao teu valor)
        ax.set_xticks(x)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR_INVARIANCE_PROB}/{INVARIANCE_TRANSF}_Seed_{SEED}.pdf", bbox_inches="tight")
    plt.show()
    plt.close(fig)