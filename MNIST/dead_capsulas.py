#   Transformação T1 (aplicada a original image) Original Image -> T1 -> Input Image 
#   Horizontal and vertical translation (pixels) [−2, 2]; 
#   Rotation (degrees) [−15, 15], 
#   Scale [0.95, 1.2]; 
#   Horizontal and vertical shear (degrees) [−10, 10]
import numpy as np
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from aux_functions import Get_Args, set_seed, BatchShift_torch_Rotation
import torch
from CapLayer import CapLayer
import torch.nn as nn
import os
import torchvision
import matplotlib.pyplot as plt
# import torch.nn.functional as F
import pandas as pd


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
            labels_list.append(labels.cpu())
    P = torch.cat(probs_list, dim=1)
    Y = torch.cat(labels_list, dim=0)
    return P, Y

def guardar_resultados(frac, Y, thr, name_file, nome, seed, n_classes=10):
    """Heatmap (PDF) da fração de inatividade por cápsula e classe."""
    n_caps = frac.shape[0]                              # número de cápsulas
    media_por_classe = frac.mean(axis=0)                # [10] média das cápsulas por classe
    media_por_capsula = frac.mean(axis=1)               # [40] média das classes por cápsula
    media_global = frac.mean()                          # média de tudo (canto inferior direito)

    # --- heatmap ---
    fig, ax = plt.subplots(figsize=(16, 5.5))
    im = ax.imshow(frac.T, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    ax.set_xlim(-0.5, n_caps + 0.5)                     # espaço para a coluna extra
    ax.set_ylim(n_classes + 0.5, -0.5)                  # espaço para a linha extra (eixo y invertido)
    ax.set_xticks(list(range(n_caps)) + [n_caps])
    ax.set_xticklabels([str(k) for k in range(n_caps)] + ["Mean"])
    ax.set_yticks(list(range(n_classes)) + [n_classes])
    ax.set_yticklabels([str(c) for c in range(n_classes)] + ["Mean"])
    ax.set_xlabel("Capsule");  ax.set_ylabel("Class")
    ax.set_title(f"Fraction of images with p < {thr}; {nome}; Seed={seed}")
    fig.colorbar(im, ax=ax, label="Inactive Fraction")

    # --- valores em cada célula ---
    for c in range(n_classes):                          # linhas = classes
        for k in range(n_caps):                         # colunas = cápsulas
            ax.text(k, c, f"{frac[k, c]:.2f}", ha="center", va="center", fontsize=6, fontweight="bold",
                    color="white" if frac[k, c] > 0.5 else "black")
        # última coluna: média da classe sobre as cápsulas
        ax.text(n_caps, c, f"{media_por_classe[c]:.2f}", ha="center", va="center",
                fontsize=6, fontweight="bold", color="black")

    # última linha: média da cápsula sobre as classes
    for k in range(n_caps):
        ax.text(k, n_classes, f"{media_por_capsula[k]:.2f}", ha="center", va="center",
                fontsize=6, fontweight="bold", color="black")
    # canto: média global
    ax.text(n_caps, n_classes, f"{media_global:.2f}", ha="center", va="center",
            fontsize=6, fontweight="bold", color="black")

    ax.axvline(n_caps - 0.5, color="black", linewidth=1)      # separador vertical
    ax.axhline(n_classes - 0.5, color="black", linewidth=1)   # separador horizontal
    plt.tight_layout()
    os.makedirs(f"{RESULTS_DIR_DEAD_CAPS}/HEAT_MAP_SEED_{seed}", exist_ok=True)
    plt.savefig(f"{RESULTS_DIR_DEAD_CAPS}/HEAT_MAP_SEED_{seed}/TH_{thr}.pdf")
    # plt.show()
    plt.close(fig)
    # --- tabela ---
    #df = pd.DataFrame(contagens.T,                     # [10 classes, 40 cápsulas]
                      #index=[f"classe {c}" for c in range(n_classes)],
                      #columns=[f"{k}" for k in range(n_caps)])
    #df["N imagens"] = n_por_classe                     # total por classe, para referência
    #df.to_excel(f"{RESULTS_DIR_DEAD_CAPS}/capsulas_inativas_{name_file}.xlsx")
    #return df


def probs_com_transf(model, loader):
    """p de cada cápsula para imagens transformadas (distribuição de treino)."""
    probs_list, labels_list = [], []
    with torch.no_grad():
        for img, labels in loader:
            img = img.to(DEVICE)
            _, dxy, inp_img = BatchShift_torch_Rotation(
                img, [-RANDOM_TRANSLATION, RANDOM_TRANSLATION],
                [-ROTATION_ANGLE, ROTATION_ANGLE], [SCALE_MIN, SCALE_MAX],
                [-SHEAR, SHEAR], padding_mode_sift, DEVICE, LEN_POSE)
            _, prob, _ = model(inp_img, dxy, sep=True)
            probs_list.append(prob.squeeze(-1).cpu())     # [40, B]
            labels_list.append(labels.cpu())
    # print(len(probs_list))
    all_prob_caps = torch.cat(probs_list, dim=1)                       # [40, N_teste]
    classes = torch.cat(labels_list, dim=0)                      # [N_teste]
    return all_prob_caps, classes 


def contar_inativas(all_prob_caps, vector_classes, thr, n_classes=10):
    """Contagens e frações de imagens com p < thr, por cápsula e classe."""
    contagens = np.zeros((all_prob_caps.shape[0], n_classes), dtype=int)   # [40, 10]
    for k in range(all_prob_caps.shape[0]):
        for c in range(n_classes):
            contagens[k, c] = (all_prob_caps[k, vector_classes == c] < thr).sum().item()
    n_por_classe = np.array([(vector_classes == c).sum().item() for c in range(n_classes)])
    frac = contagens / n_por_classe
    return contagens, frac

def n_mortas(P, Y, thr, frc):
    _, frac = contar_inativas(P, Y, thr)          # frac: [40, 10]
    mortas = (frac >= frc).all(axis=1)            # [40] True se morta para todas as classes
    # print(f" {mortas} dead capsules")
    return int(mortas.sum())

def grafico_sensibilidade(P_com, P_sem, Y, thresholds, frc, seed):
    """Nº de cápsulas mortas em função do threshold, com e sem transformações."""
    mortas_com = [n_mortas(P_com, Y, t, frc) for t in thresholds]
    mortas_sem = [n_mortas(P_sem, Y, t, frc) for t in thresholds]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, mortas_sem, marker="o", label="without transformations")
    ax.plot(thresholds, mortas_com, marker="s", label="with transformations")
    ax.set_xticks(thresholds)
    ax.tick_params(axis="x", rotation=45)                  # evita sobreposição dos 20 ticks
    ax.set_ylim(0, P_com.shape[0])                         # eixo y de 0 ao nº de cápsulas
    ax.set_xlabel("Threshold on P")
    ax.set_ylabel("N. of dead capsules")
    ax.set_title(f"Threshold sensitivity (frc = {frc}); Seed={seed}")
    ax.grid(alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR_DEAD_CAPS_SENSIBILIDADE}/_frc{frc}.pdf")
    plt.close(fig)

    return mortas_com, mortas_sem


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
    SCALE_MIN = args.scale_min
    SCALE_MAX = args.scale_max
    SHEAR = args.shear
    SEED = args.seed


    lr = args.lr
    set_seed(SEED)

    RESULTS_DIR = f'Results/{args.dataset}/{BATCH_SIZE}_{NUM_CAPS}_{CAP_REC}_{CAP_GEN}_{LEN_POSE}_{RANDOM_TRANSLATION}_{ROTATION_ANGLE}_{SCALE_MIN}_{SCALE_MAX}_{SHEAR}_{lr}_{42}_20'
    RESULTS_DIR_DEAD_CAPS = f'{RESULTS_DIR}/Dead_Caps'
    RESULTS_DIR_DEAD_CAPS_SENSIBILIDADE = f'{RESULTS_DIR}/Dead_Caps/Grafico_Sensibilidade_SEED_{SEED}'
    os.makedirs(RESULTS_DIR_DEAD_CAPS, exist_ok=True)
    os.makedirs(RESULTS_DIR_DEAD_CAPS_SENSIBILIDADE, exist_ok=True)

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


    all_prob_caps, vector_classes = probs_com_transf(capL_test, testeloader)
    all_prob_caps_without, _ = probs_sem_transf(capL_test, testeloader)
    # all_prob_caps -> [num_caps, N_teste]
    # vector_classes -> [N_teste]

    #THR = 0.95
    THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)
    for t in THRESHOLDS:
        _, media_prob_classe = contar_inativas(all_prob_caps, vector_classes, t)
        #print(contagens_com.shape, media_prob_classe.shape) # (40, 10) (40, 10)
        guardar_resultados(media_prob_classe, vector_classes, t, "with_transformation", "With Transformation", SEED)


    # grafico com diferentes thresholds
    # grafico com diferentes thresholds
    FRAC = [0.9, 0.95, 0.99, 1.0]
    for frc in FRAC:
        mortas_com, mortas_sem = grafico_sensibilidade(all_prob_caps, all_prob_caps_without,
                                                   vector_classes, THRESHOLDS, frc, SEED)
    # P_sem, _ = probs_sem_transf(capL_test, testeloader)
    #contagens_sem, frac_sem = contar_inativas(P_sem, vector_classes, THR)
    #guardar_resultados(contagens_sem, frac_sem, vector_classes, THR, "without transformation", SEED)


    # with torch.no_grad():
    #     for i, (img, labels) in enumerate(testeloader):
    #         img = img.to(DEVICE)
    #         target, dxy, inp_img = BatchShift_torch_Rotation(img, [-RANDOM_TRANSLATION, RANDOM_TRANSLATION], [-ROTATION_ANGLE, ROTATION_ANGLE], [SCALE_MIN, SCALE_MAX], [-SHEAR, SHEAR], padding_mode_sift, DEVICE, LEN_POSE)
    #         _, prob = capL_test(inp_img, dxy, sep = True)
    #         _, prob_without_transf = capL_test(img, without_transf, sep = True)

    #         probs_list.append(prob.squeeze(-1).cpu())   # [40, 256, 1] -> [40, 256]
    #         probs_list_without_transf.append(prob_without_transf.squeeze(-1).cpu())   # [40, 256, 1] -> [40, 256]
    #         labels_list.append(labels.cpu())

    #         # print([tuple(p.shape) for p in probs_list])
    #     P = torch.cat(probs_list, dim=1)   # [num_caps, 256]
    #     P_without_transf = torch.cat(probs_list_without_transf, dim=1)   # [num_caps, 256]
    #     Y = torch.cat(labels_list, dim=0)  # [N_teste]
    #     # print(P.shape, Y.shape) torch.Size([40, 10000]) torch.Size([10000])

    # contagens = np.zeros((P.shape[0], 10), dtype=int)   # [40, 10]
    # for k in range(P.shape[0]):
    #     for c in range(10):
    #         contagens[k, c] = (P[k, Y == c] < THR).sum().item()
    # n_por_classe = np.array([(Y == c).sum().item() for c in range(10)])
    # frac = contagens / n_por_classe  

    # contagens = np.zeros((P_without_transf.shape[0], 10), dtype=int)   # [40, 10]
    # for k in range(P_without_transf.shape[0]):
    #     for c in range(10):
    #         contagens[k, c] = (P_without_transf[k, Y == c] < THR).sum().item()
    # n_por_classe = np.array([(Y == c).sum().item() for c in range(10)])
    # frac = contagens / n_por_classe  

    # for k in range(P.shape[0]):                  # 40 cápsulas
    #     n_inativa = (P[k] < THR).sum().item()    # nº de imagens com p < THR
    #     print(f"cápsula {k:02d}: inativa em {n_inativa}/{P.shape[1]} imagens")

    # for k in range(P.shape[0]):
    #     contagens = []
    #     for c in range(10):
    #         n = (P[k, Y == c] < THR).sum().item()
    #         contagens.append(n)
    #     print(k, contagens)