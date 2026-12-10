import os
import torch
from torchvision.utils import make_grid, save_image
from Class_Small_Norb_Custom import SmallNORBPairDataset_Custom
from aux_functions import Get_Args_SmallNorb
from CapLayer import CapLayer


# ── Conversão índice bruto -> valor normalizado (igual a Class_Small_Norb_Custom) ──
# Se mudares a normalização no dataset, muda também aqui.
LIGHT_MAP = {1: 0.3, 2: -0.9, 4: -0.3, 5: 0.9}   # = ilum_map do dataset (0 e 3 não são usados)

def elev_norm(e):
    return ((e + 30 + e * 4) - 50) / 25           # passo de 1 índice = 0.2

def azim_norm(a):
    return ((a * 10) - 160) / 200                  # passo de 2 índices (20°) = 0.1

ELEV_RAW = range(0, 9)          # 0..8
AZIM_RAW = range(0, 36, 2)      # 0, 2, ..., 34
WRAP_AZIM = False                # azimute é circular: 360° == 0°
FACTOR_POS = {'elev': 1, 'azim': 2, 'light': 3}   # posição em info = (ins, elev, azim, light)
MISSING_VALUE = 0.25            # cor da imagem quando não existe ground truth


def target_raw(name, src_raw, p, tol=1e-4):
    """Índice bruto do fator `name` cujo valor normalizado é src + p, ou None se não existir."""
    # if abs(p) < tol:          # perturbação nula -> o destino é a própria imagem de entrada
    #     return src_raw
    if name == 'elev':
        goal = elev_norm(src_raw) + p
        for e in ELEV_RAW:
            if abs(elev_norm(e) - goal) < tol:
                return e
    elif name == 'azim':
        goal = azim_norm(src_raw) + p
        cands = range(-36, 72, 2) if WRAP_AZIM else AZIM_RAW
        for a in cands:
            if abs(azim_norm(a) - goal) < tol:
                return a % 36
    elif name == 'light':
        if src_raw not in LIGHT_MAP:
            return None
        goal = LIGHT_MAP[src_raw] + p
        for l, v in LIGHT_MAP.items():
            if abs(v - goal) < tol:
                return l
    return None


def build_lookup(ds):
    """(categoria, instância, elev, azim, luz) -> índice da imagem em ds."""
    lookup = {}
    for j in range(len(ds.info)):
        key = (int(ds.categories[j]),) + tuple(int(v) for v in ds.info[j])
        lookup[key] = j
    return lookup


def src_index(ds, k):
    """Índice da imagem de entrada devolvida por ds[k] (mesma lógica do __getitem__)."""
    n = ds.n_por_grupo
    g, r = divmod(k, n * n)
    a, _ = divmod(r, n)
    return ds.group_idx[g, a]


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
    PATH_DATASET_NORB = args.dataset_path
    IMAGE_SIZE = args.img_size
    CROP = 80
    N_SAMPLES = 25
    SPLITS = ['train', 'test']

    ELEV_IDX = [2, 3, 4, 6]                           # (0 to 8)
    AZIM_IDX = [4, 6, 8, 10, 12, 14, 18, 20, 22, 28]  # (0, 2, 4, ..., 34)
    LIGHT_IDX = [ 1, 2, 4, 5]                          # (0 to 5)

    def idx_str(lst):
        return '_'.join(map(str, lst))

    RESULTS_DIR = (
        f'Results/{DATASET}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_'
        f'{IMAGE_SIZE}_{CROP}_{lr}_{SEED}_relu_transformations_'
        f'ele_{idx_str(ELEV_IDX)}_azim_{idx_str(AZIM_IDX)}_light_{idx_str(LIGHT_IDX)}'
    )
    LIGHT_IDX = [0, 1, 2, 4, 5]                          # (0 to 5)


    ELEV_IDX = [6]   # 0.2
    PERTURB_ELEV = [-1.6, -1.2, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 2.0, 2.4]

    # ELEV_IDX = [1]   # 0.2
    # PERTURB_ELEV = [-1.4, -1.0, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 2.2, 2.6]

    # ELEV_IDX = [6]   # 0.2 # 10_1
    # PERTURB_ELEV = [-2.4, -2.0, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 1.2, 1.6]

    # ELEV_IDX = [4]   # 0.2 # 20_5
    # PERTURB_ELEV = [-2, -1.6, -0.8 ,-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.6, 2.0]

    AZIM_IDX = [22]   # 0.1
    PERTURB_AZIM = [-0.5, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                    1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8]

    # AZIM_IDX = [2]   # 0.1
    # PERTURB_AZIM = [-0.4, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    #                 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.9]

    LIGHT_IDX = [5]  # 0.6  ilum_map = {2: -0.9, 4: -0.3, 1: 0.3, 5: 0.9} # 2_20
    PERTURB_LIGHT = [-3.8, -3, -2.7, -2.4, -2.1, -1.8, -1.5, -1.2, -0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9, 1.2, 3]

    # LIGHT_IDX = [1]  # 0.6  ilum_map = {2: -0.9, 4: -0.3, 1: 0.3, 5: 0.9} 3_14
    # PERTURB_LIGHT = [-3.2, -2.4, -2.1, -1.8, -1.5, -1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.6]

    # LIGHT_IDX = [0]  # 0.6  ilum_map = {2: -0.9, 4: -0.3, 1: 0.3, 5: 0.9} 6_22
    # PERTURB_LIGHT = [-2.4, -2.1, -1.8, -1.5, -1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4]

    DIM_NAMES = ['elev', 'azim', 'light']
    PERTURB_VALUES = {
        'elev':  torch.tensor(PERTURB_ELEV, dtype=torch.float32),
        'azim':  torch.tensor(PERTURB_AZIM, dtype=torch.float32),
        'light': torch.tensor(PERTURB_LIGHT, dtype=torch.float32),
    }

    def make_dataset(split, elev=None, azim=None, light=None):
        return SmallNORBPairDataset_Custom(
            PATH_DATASET_NORB,
            split=split,
            image_size=IMAGE_SIZE,
            crop_size=CROP,
            elev_idx=elev,
            azim_idx=azim,
            light_idx=light
        )

    # Imagens de entrada (pose fixa) e dataset completo (para ir buscar o ground truth)
    datasets = {split: make_dataset(split, ELEV_IDX, AZIM_IDX, LIGHT_IDX) for split in SPLITS}
    full_datasets = {split: make_dataset(split) for split in SPLITS}
    lookups = {split: build_lookup(full_datasets[split]) for split in SPLITS}

    sample, _, _ = datasets['train'][0]  # (C, H, W)
    IN_DIM = sample.numel()               # total number of pixels (C*H*W)
    IMG_C, IMG_H, IMG_W = sample.shape

    capL_test = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE).to(DEVICE)
    capL_test.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
    capL_test.eval()

    with torch.no_grad():
        for split, dataset in datasets.items():
            full = full_datasets[split]
            lookup = lookups[split]
            OUT_DIR = f'{RESULTS_DIR}/{split.capitalize()}/Ele{str(ELEV_IDX)}_Azim{str(AZIM_IDX)}_Light{str(LIGHT_IDX)}/Latent_Space_Manipulation_Images'
            os.makedirs(OUT_DIR, exist_ok=True)
            print(f'[{split}] {len(dataset)} amostras')

            for idx in range(min(N_SAMPLES, len(dataset))):
                sample, _, _ = dataset[idx]
                x = sample.unsqueeze(0).to(DEVICE)  # (1, C, H, W)
                x_flat = x.view(1, -1)              # (1, C*H*W)

                # Categoria e (ins, elev, azim, luz) brutos da imagem de entrada
                i_src = src_index(dataset, idx)
                cat = int(dataset.categories[i_src])
                src = [int(v) for v in dataset.info[i_src]]

                #out_dir_idx = os.path.join(OUT_DIR, f'{idx}')
                #os.makedirs(out_dir_idx, exist_ok=True)

                for d, name in enumerate(DIM_NAMES):
                    values = PERTURB_VALUES[name]
                    n_vals = len(values)

                    # ── Saída do modelo ──
                    transf = torch.zeros((n_vals, LEN_POSE), device=DEVICE)
                    transf[:, d] = values.to(DEVICE)
                    out = capL_test(x_flat.expand(n_vals, -1), transf)
                    out = out.view(n_vals, IMG_C, IMG_H, IMG_W).clamp(0, 1)

                    # ── Ground truth do dataset ──
                    pos = FACTOR_POS[name]
                    gt_imgs = []
                    for p in values.tolist():
                        j = None
                        t = target_raw(name, src[pos], p)
                        if t is not None:
                            key = src.copy()
                            key[pos] = t
                            j = lookup.get((cat, *key))
                        if j is None:
                            gt_imgs.append(torch.full_like(sample, MISSING_VALUE))
                        else:
                            gt_imgs.append(full.base_transform(full.l_images[j]))
                    gt = torch.stack(gt_imgs)  # (n_vals, C, H, W)

                    # Linha 1: input + ground truth | Linha 2: input + saída do modelo
                    row_gt = torch.cat([torch.full_like(sample, MISSING_VALUE).unsqueeze(0), gt], dim=0)
                    row_out = torch.cat([x, out], dim=0).cpu()
                    grid = make_grid(torch.cat([row_gt, row_out], dim=0),
                                     nrow=n_vals + 1, normalize=False, padding=2, pad_value=0.5)

                    save_image(grid, os.path.join(OUT_DIR, f'{idx}_perturb_{name}.pdf'))




# import os
# import torch
# from torchvision.utils import make_grid, save_image
# from Class_Small_Norb_Custom import SmallNORBPairDataset_Custom
# from aux_functions import Get_Args_SmallNorb
# from CapLayer import CapLayer


# LIGHT_MAP = {1: 0.3, 2: -0.9, 4: -0.3, 5: 0.9}   # = ilum_map do dataset

# def elev_norm(e):
#     return ((e + 30 + e * 4) - 50) / 25

# def azim_norm(a):
#     return ((a * 10) - 160) / 200

# ELEV_RAW = range(0, 9)          # 0..8
# AZIM_RAW = range(0, 36, 2)      # 0, 2, ..., 34
# WRAP_AZIM = True
# FACTOR_POS = {'elev': 1, 'azim': 2, 'light': 3}
# MISSING_VALUE = 0.25


# if __name__ == '__main__':
#     args = Get_Args_SmallNorb()


#     # The architecture and hyperparameters must be the same as those used in training; 
#     # The folder name where the model is stored contains all the necessary data.
#     DEVICE = args.device
#     BATCH_SIZE = args.batch_size
#     NUM_CAPS = args.num_caps
#     CAP_REC = args.cap_rec
#     CAP_GEN = args.cap_gen
#     DATASET = args.dataset
#     LEN_POSE = args.len_pose  
#     lr = args.lr
#     SEED = args.seed
#     DATASET = args.dataset 
#     PATH_DATASET_NORB = args.dataset_path
#     IMAGE_SIZE = args.img_size
#     CROP = 80
#     #LATENTE_SPLIT = args.latente_split
#     N_SAMPLES = 25
#     SPLITS = ['train', 'test']

#     ELEV_IDX = [2, 3, 4, 6] # (0 to 8)
#     AZIM_IDX = [4, 6, 8, 10, 12, 14, 18, 20, 22, 28] # (0, 2, 4, ..., 34)
#     LIGHT_IDX = [1, 2, 4, 5] # (0 to 5)

#     def idx_str(lst):
#         return '_'.join(map(str, lst))

#     # RESULTS_DIR = f'Results/{DATASET}/{BATCH_SIZE}_{EVAL_BATCHES}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{IMAGE_SIZE}_{CROP}_{lr}_{SEED}'
#     RESULTS_DIR = (
#         f'Results/{DATASET}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_'
#         f'{IMAGE_SIZE}_{CROP}_{lr}_{SEED}_relu_transformations_'
#         f'ele_{idx_str(ELEV_IDX)}_azim_{idx_str(AZIM_IDX)}_light_{idx_str(LIGHT_IDX)}'
# )

#     ELEV_IDX = [2]  # 0.2
#     PERTURB_ELEV = [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]  # Perturbations for elevation

#     AZIM_IDX = [4]  # 0.1
#     PERTURB_AZIM = [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7]  # Perturbations for azimuth

#     LIGHT_IDX = [5] # 0.6 ilum_map = {2: -0.9, 4: -0.3, 1: 0.3, 5: 0.9}
#     PERTURB_LIGHT = [-2.4 , -2.1, -1.8, -1.5, -1.2, -0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9, 1.2]  # Perturbations for light

#     DIM_NAMES = ['elev', 'azim', 'light']

#     PERTURB_VALUES = {
#         'elev':  torch.tensor(PERTURB_ELEV, dtype=torch.float32),
#         'azim':  torch.tensor(PERTURB_AZIM, dtype=torch.float32),
#         'light': torch.tensor(PERTURB_LIGHT, dtype=torch.float32),
#     }

#     datasets = {
#         split: SmallNORBPairDataset_Custom(
#             PATH_DATASET_NORB,
#             split=split,
#             image_size=IMAGE_SIZE,
#             crop_size=CROP,
#             elev_idx=ELEV_IDX,
#             azim_idx=AZIM_IDX,
#             light_idx=LIGHT_IDX
#         )
#         for split in SPLITS
#     }

#     sample, _, _= datasets['train'][0]  # (C, H, W)
#     IN_DIM = sample.numel()  # total number of pixels (C*H*W)
#     IMG_C, IMG_H, IMG_W = sample.shape

#     capL_test = CapLayer(NUM_CAPS, IN_DIM, CAP_REC, CAP_GEN, LEN_POSE).to(DEVICE)
#     capL_test.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
#     capL_test.eval()

#     with torch.no_grad():
#         for split, dataset in datasets.items():
#             OUT_DIR = f'{RESULTS_DIR}/{split.capitalize()}/Latent_Space_Manipulation_Images'
#             print(f'[{split}] {len(dataset)} amostras')

#             for idx in range(min(N_SAMPLES, len(dataset))):
#                 sample, _, _ = dataset[idx]
#                 x = sample.unsqueeze(0).to(DEVICE)  # (1, C, H, W)
#                 x_flat = x.view(1, -1)              # (1, C*H*W)

#                 out_dir_idx = os.path.join(OUT_DIR, f'{idx}')
#                 os.makedirs(out_dir_idx, exist_ok=True)

#                 for d, name in enumerate(DIM_NAMES):
#                     values = PERTURB_VALUES[name]
#                     n_vals = len(values)

#                     # Um batch com todos os valores: só a coluna d é diferente de zero
#                     transf = torch.zeros((n_vals, LEN_POSE), device=DEVICE)
#                     transf[:, d] = values.to(DEVICE)

#                     out = capL_test(x_flat.expand(n_vals, -1), transf)
#                     out = out.view(n_vals, IMG_C, IMG_H, IMG_W).clamp(0, 1)

#                     row = torch.cat([x, out], dim=0).cpu()
#                     grid = make_grid(row, nrow=row.size(0), normalize=False, padding=2, pad_value=0.5)

#                     path = os.path.join(out_dir_idx, f'perturb_{name}.png')
#                     save_image(grid, path)
#                 #print(f' Amostra {idx} -> {out_dir_idx}')


#     # x = sample.unsqueeze(0).to(DEVICE)  # (1, C, H, W)
    
#     # trans_identidade = torch.zeros((1, LEN_POSE), device=DEVICE)  # (1, 3)
#     # transf = torch.tensor([[0, 0.2, 0]], device=DEVICE)  # (1, 3)
#     # with torch.no_grad():
#     #     identidade = capL_test(x.view(1, -1), trans_identidade).view(1, IMG_C, IMG_H, IMG_W)
#     #     out = capL_test(x.view(1, -1), transf).view(1, IMG_C, IMG_H, IMG_W)
#     # identidade = identidade.clamp(0, 1)
#     # out = out.clamp(0, 1)

#     # grid = make_grid(torch.cat([x, identidade, out], dim=0).cpu(), nrow=3, normalize=False, padding=2, pad_value=0.5)

#     # os.makedirs(OUT_DIR, exist_ok=True)
#     # save_image(grid, f'{OUT_DIR}/img.png')
#     # print(f'Guardado em {OUT_DIR}/img.png')