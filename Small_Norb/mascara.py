import os
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image
from Class_Small_Norb_Custom import SmallNORBPairDataset_Custom
from aux_functions import Get_Args_SmallNorb


def fg_mask(img, thr):
    bg = img.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)  # (B, 1, 1, 1) -> mediana de cada imagem
    return ((img - bg).abs() > thr).float()


def make_mask(x, target, thr, k, union=False):
    with torch.no_grad():
        if union:
            m = torch.maximum(fg_mask(x, thr), fg_mask(target, thr))  # input OU target
        else:
            m = fg_mask(target, thr)                                    # só target
        m = F.max_pool2d(m, k, stride=1, padding=k // 2)                # dilatação (k ímpar)
    return m


def to_rgb(img):
    """(B, 1, H, W) -> (B, 3, H, W) para poder misturar com imagens coloridas na grelha."""
    return img.repeat(1, 3, 1, 1) if img.size(1) == 1 else img


def overlay(img, m, alpha=0.5):
    """Pinta a vermelho os píxeis da máscara por cima da imagem."""
    rgb = to_rgb(img)
    red = torch.zeros_like(rgb)
    red[:, 0] = 1.0
    return torch.where(m.bool().expand_as(rgb), (1 - alpha) * rgb + alpha * red, rgb)


if __name__ == '__main__':
    args = Get_Args_SmallNorb()
    PATH_DATASET_NORB = args.dataset_path
    IMAGE_SIZE = args.img_size
    CROP = 80

    ELEV_IDX = [2, 3, 4, 6]
    AZIM_IDX = [4, 6, 8, 10, 12, 14, 18, 20, 22, 28]
    LIGHT_IDX = [1, 2, 4, 5]

    # ── Valores a testar ──
    THRS = [0.02, 0.05, 0.10]   # limiar da diferença ao fundo
    KS = [1, 5, 9]              # tamanho da dilatação (1 = sem dilatação)
    N_SHOW = 8                  # nº de pares (linhas) por imagem
    SEED = 0
    OUT_DIR = 'Mask_Check'
    os.makedirs(OUT_DIR, exist_ok=True)

    dataset = SmallNORBPairDataset_Custom(
        PATH_DATASET_NORB,
        split='train',
        image_size=IMAGE_SIZE,
        crop_size=CROP,
        elev_idx=ELEV_IDX,
        azim_idx=AZIM_IDX,
        light_idx=LIGHT_IDX
    )

    # Os mesmos pares para todas as combinações de thr e k, para poder comparar
    torch.manual_seed(SEED)
    idxs = torch.randint(len(dataset), (N_SHOW,)).tolist()
    pares = [dataset[i] for i in idxs]
    x = torch.stack([p[0] for p in pares])        # (N, C, H, W)
    target = torch.stack([p[1] for p in pares])   # (N, C, H, W)

    # Colunas: input | target | máscara target | máscara união | overlay target | overlay união
    for thr in THRS:
        for k in KS:
            m_t = make_mask(x, target, thr, k)
            m_u = make_mask(x, target, thr, k, union=True)

            cols = [to_rgb(x), to_rgb(target), to_rgb(m_t), to_rgb(m_u),
                    overlay(target, m_t), overlay(target, m_u)]
            rows = torch.stack(cols, dim=1).flatten(0, 1)   # (N * 6, 3, H, W), ordem linha a linha
            grid = make_grid(rows, nrow=len(cols), padding=2, pad_value=0.5)

            path = os.path.join(OUT_DIR, f'mask_thr_{thr}_k_{k}.png')
            save_image(grid, path)
            print(f'thr={thr:.2f} k={k}  objeto: target={m_t.mean():.1%}  união={m_u.mean():.1%}  -> {path}')