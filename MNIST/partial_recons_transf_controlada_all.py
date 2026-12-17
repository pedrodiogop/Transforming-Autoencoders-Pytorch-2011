
import os
import torch
import torchvision
import matplotlib.pyplot as plt
from aux_functions import Get_Args, BatchShift_torch_Rotation, plot_feature_maps_rows, Input_Target_Output_Images, set_seed, plot_capsule_outputs #, PlotGenerativeFeatureMaps,
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from Feature_Map_CapLayer import Feature_Map_CapLayer
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision.utils import save_image
import torch.nn.functional as F
import numpy as np
from torchvision.transforms.functional import to_pil_image


def _sample_T_R(B, H, W, device, pose_dim, shifts_px):
    # ── 1. Amostrar parâmetros ────────────────────────────────────────────────
    #tx = torch.randint(low=dxdy[0], high=dxdy[1]+1, size=(B,), device=device).float()
    #ty = torch.randint(low=dxdy[0], high=dxdy[1]+1, size=(B,), device=device).float()
    shifts = torch.tensor(shifts_px, dtype=torch.float32, device=device)

    # ── 2. Normalizar translação ──────────────────────────────────────────────
    # dx_norm = shifts / (W / 2.0)
    dx_norm = shifts[0]
    dy_norm = shifts[1]
    dx_norm = dx_norm / (H / 2.0)
    dy_norm = dy_norm / (W / 2.0)

    # angle_deg = (
    #     torch.rand(B, device=device)
    #     * (angle_range[1] - angle_range[0])
    #     + angle_range[0]
    # )
    angle_deg = shifts[2]
    angle_normalized = angle_deg / 180.0
    theta = angle_deg * torch.pi / 180
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)

    #scale = torch.rand(B, device=device) * (scale_range[0] - scale_range[1]) + scale_range[1]
    scale = shifts[3]
    #shear_angle_deg_x = torch.rand(B, device=device) * (shear_range[1] - shear_range[0]) + shear_range[0]
    #shear_angle_deg_y = torch.rand(B, device=device) * (shear_range[1] - shear_range[0]) + shear_range[0]
    shear_angle_deg_x = shifts[4]
    shear_angle_deg_y = shifts[5]
    shear_x = torch.tan(shear_angle_deg_x * torch.pi / 180)
    shear_y = torch.tan(shear_angle_deg_y * torch.pi / 180)

    # ── 3. Vetor de pose ──────────────────────────────────────────────────────
    R = torch.zeros(B, pose_dim, device=device)
    R[:, 0] = - dx_norm
    R[:, 1] = dy_norm
    R[:, 2] = angle_normalized
    R[:, 3] = 1.0 - scale
    R[:, 4] = shear_x
    R[:, 5] = shear_y

    # ── 4. Matriz T ───────────────────────────────────────────────────────────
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


# def BatchShift_torch_Rotation(imbatch: torch.Tensor,
#                               dxdy = [-5, 5], angle_range=[-45, 45], scale_range=[0.85, 1.5], shear_range=[-25, 25],           # imbatch    -> inp_image
#                               padding_mode_sift= 'zeros', device='cuda', pose_dim = 6,
#                               dxdy_i = [-2, 2], angle_range_i = [-15, 15], scale_range_i = [0.95, 1.2], shear_range_i = [-10, 10],   # inp_image  -> target
#                             ):
def BatchShift_torch_test(imbatch: torch.Tensor, shifts_px, padding_mode_sift= 'zeros', device='cuda', pose_dim = 6):
    #B, _, H, W = imbatch.shape
    #imbatch = imbatch.repeat(len(shifts_px), 1, 1, 1)
    B, _, H, W = imbatch.shape

    # inp_image -> target 
    T, R = _sample_T_R(B, H, W, device, pose_dim, shifts_px)
    target = _warp(imbatch, T, padding_mode_sift)

    return target, R




if __name__ == '__main__':
    args = Get_Args()
    # If you want to see your GPU or CPU in action, you can use the following code to check if PyTorch recognizes it and to set the device accordingly:
    # device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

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
    SCALE_MIN = args.scale_min
    SCALE_MAX = args.scale_max
    SHEAR = args.shear
    SHEAR = args.shear
    CAPS_VISUALIZATION_TRANSFORMATION = args.caps_visualization_transf

    lr = args.lr
    set_seed(SEED)

    
    RESULTS_DIR = f'Results/{args.dataset}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{RANDOM_TRANSLATION}_{ROTATION_ANGLE}_{SCALE_MIN}_{SCALE_MAX}_{SHEAR}_{lr}_{42}_20'
    RESULTS_DIR_PARTIAL_RECONSTRUCTIONS = f'{RESULTS_DIR}/Partial_Reconstructions'

    padding_mode_sift = 'zeros'

    dataset_class = getattr(datasets, DATASET)
    test_set = dataset_class(root="tmp", train=False, download=True, transform=ToTensor())
    testeloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # targets = torch.as_tensor(test_set.targets)
    # first_indices = {c: torch.where(targets == c)[0][:5].tolist() for c in range(10)}
    # for c, idx in first_indices.items():
    #     print(f"Class {c}: {idx}")
    # exit()
    # Class 0: [3, 10, 13, 25, 28]
    # Class 1: [2, 5, 14, 29, 31]
    # Class 2: [1, 35, 38, 43, 47]
    # Class 3: [18, 30, 32, 44, 51]
    # Class 4: [4, 6, 19, 24, 27]
    # Class 5: [8, 15, 23, 45, 52]
    # Class 6: [11, 21, 22, 50, 54]
    # Class 7: [0, 17, 26, 34, 36]
    # Class 8: [61, 84, 110, 128, 134]
    # Class 9: [7, 9, 12, 16, 20]
    targets = torch.as_tensor(test_set.targets)
    first_indices = {c: torch.where(targets == c)[0][:5].tolist() for c in range(10)}
    #for c, idx in first_indices.items():
    #    print(f"Class {c}: {idx}")
    image_index = 0 # Index of the image to visualize
    # testeloader.dataset[i][j] -> (image,label)
    sample = testeloader.dataset[image_index][0]  # (C, H, W)
    # label = testeloader.dataset[image_index][1]
    # print(label)
    # print(testeloader.dataset.targets[:70])
    
    IN_DIM = sample.numel()  # total number of pixels (C*H*W)
    IMG_C, IMG_H, IMG_W = sample.shape

    capL_feature_map = Feature_Map_CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE)
    capL_feature_map = capL_feature_map.to(DEVICE)

    capL_feature_map.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
    capL_feature_map.eval()

#     CONFIG = {
#     #           índice, gama de treino,  rótulo do eixo x
#     'I':   ("Identidade", [0, 0, 0, 1, 0, 0]),
#     'TX':           ("T_X", [4, 0, 0, 1, 0, 0]),
#     'TY':           ("T_Y", [0, 4, 0, 1, 0, 0]),
#     'R':            ("R", [0, 0, 30, 1, 0, 0]),
#     'S':            ("S", [0, 0, 0, 0.60, 0, 0]),
#     'SX':           ("SX", [0, 0, 0, 1, 20, 0]),
#     'SY':           ("SY", [0, 0, 0, 1, 0, 20]),
# }
    # transformacao_controlada_string, vector_shift  = CONFIG[CAPS_VISUALIZATION_TRANSFORMATION]
    # apenas transformar uma opreação
        # Cada entrada: nome legível -> vetor [tx, ty, rot, scale, shear_x, shear_y]
    # TRANSFORMS = {
    #     'identity':   [0,  0,   0, 1.0,   0,   0],
    #     'tx_+4':      [4,  0,   0, 1.0,   0,   0],
    #     'tx_-4':      [-4, 0,   0, 1.0,   0,   0],
    #     'ty_+4':      [0,  4,   0, 1.0,   0,   0],
    #     'ty_-4':      [0, -4,   0, 1.0,   0,   0],
    #     'rot_+30':    [0,  0,  30, 1.0,   0,   0],
    #     'rot_-30':    [0,  0, -30, 1.0,   0,   0],
    #     'scale_1.5':  [0,  0,   0, 1.5,   0,   0],
    #     'scale_0.85': [0,  0,   0, 0.85,  0,   0],
    #     'shx_+20':    [0,  0,   0, 1.0,  20,   0],
    #     'shx_-20':    [0,  0,   0, 1.0, -20,   0],
    #     'shy_+20':    [0,  0,   0, 1.0,   0,  20],
    #     'shy_-20':    [0,  0,   0, 1.0,   0, -20],
    # }
    TRANSFORMS = {
        'scale_2':  [0,  0,   0, 2,   0,   0],
        'scale_0.65': [0,  0,   0, 0.65,  0,   0],
        'scale_1.5':  [0,  0,   0, 1.5,   0,   0],
        'scale_0.85': [0,  0,   0, 0.85,  0,   0],
    }

    CLASS_ID = 8
    image_index = first_indices[CLASS_ID][0]          # primeiro dígito da classe 8 (índice 61)

    sample = testeloader.dataset[image_index][0]      # (C, H, W)
    label = testeloader.dataset[image_index][1]

    with torch.no_grad():
        sample = sample.unsqueeze(0).to(DEVICE)       # (1, C, H, W)
        inp_img = sample                              # a imagem de entrada NÃO é transformada

        for name, shift in TRANSFORMS.items():
            target, transformations = BatchShift_torch_test(
                inp_img, shift, padding_mode_sift, DEVICE, LEN_POSE
            )

            capsule_stacked, reconstruction_image, all_probs, _ = capL_feature_map(inp_img, transformations)
            reconstruction_image = reconstruction_image.view(-1, IMG_C, IMG_H, IMG_W)

            num_caps = capsule_stacked.shape[0]
            caps_imgs = capsule_stacked.view(num_caps, IMG_C, IMG_H, IMG_W)

            # pasta por transformação, ex.: .../Controlled_Transforms/8_61/rot_+30
            file_path = f'{RESULTS_DIR_PARTIAL_RECONSTRUCTIONS}/Controlled_Transforms/{label}_{image_index}/{name}'

            plot_capsule_outputs(caps_imgs, all_probs, file_path)
            Input_Target_Output_Images(inp_img, target, reconstruction_image, file_path)