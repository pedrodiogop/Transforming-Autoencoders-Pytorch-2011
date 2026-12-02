from Class_Small_Norb_Custom import SmallNORBPairDataset_Custom
import torchvision
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import RandomSampler, DataLoader
import matplotlib.pyplot as plt
import math

def Save_Variantes(imgs, labels, nome, ncols=None, titulo=None):
    os.makedirs('Experimento_Small_Norb', exist_ok=True)
    n     = len(imgs)
    ncols = ncols or n
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.0 * ncols, 2.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis('off')
    for ax, im, lab in zip(axes, imgs, labels):
        ax.imshow(im.squeeze(0).cpu().numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(lab, fontsize=9)

    if titulo is not None:
        fig.suptitle(titulo, fontsize=12)
    plt.tight_layout()
    fig.savefig(f'Experimento_Small_Norb/{nome}.pdf', bbox_inches='tight')
    plt.close(fig)


def Save_In_Out_Target_iluminacao(imgs, lights, label='Lighting', titulo=None):
    os.makedirs('Experimento_Small_Norb', exist_ok=True)

    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.6))
    for ax, im, l in zip(np.atleast_1d(axes), imgs, lights):
        ax.imshow(im.squeeze(0).cpu().numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'{label} = {int(l)}', fontsize=9)
        ax.axis('off')

    if titulo is not None:
        fig.suptitle(titulo, fontsize=11)

    plt.tight_layout()
    luz = '_'.join(f'{float(l):+.1f}' for l in lights)
    fig.savefig(f'Experimento_Small_Norb/small_norb_ele_{luz}.pdf', bbox_inches='tight')
    plt.close(fig)



PATH_DATASET_NORB = 'tmp/data_small_norb'
IMAGE_SIZE = 96

    

trainset = SmallNORBPairDataset_Custom(   # ajusta o import ao nome/ficheiro real da classe
    PATH_DATASET_NORB,
    split='train',
    image_size=IMAGE_SIZE,
    crop_size=96,
    elev_idx=[0, 1, 2, 3, 4, 5, 6, 7, 8],                  # obrigatório: o ilum_map só conhece {2, 4, 5}
)

idx = 0   # imagem de referência (define objeto, elevação/azimute fixos e iluminação)

# Azimutes: 18 imagens, elevação e iluminação fixas
imgs, raw, _ = trainset.get_variants(idx, 'azim')
Save_Variantes(imgs, [f'Azimuth = {int(a) * 10}°' for a in raw],
               'small_norb_azimutes', ncols=9,
               titulo='Same object, elevation and lighting; varying azimuth')

# Elevações: 9 imagens, azimute e iluminação fixos
imgs, raw, _ = trainset.get_variants(idx, 'elev')
Save_Variantes(imgs, [f'Elevation = {30 + 5 * int(e)}°' for e in raw],
               'small_norb_elevacoes', ncols=9,
               titulo='Same object, azimuth and lighting; varying elevation')

# imgs, lights, idxs = trainset.get_lighting_variants(37)   # 0 = qualquer imagem de referência
# print(idxs, lights)
# Save_In_Out_Target_iluminacao(imgs, lights, label='Label')
# # Save_In_Out_Target_iluminacao(imgs, lights)


# train_sampler = RandomSampler(trainset, replacement=True, num_samples=10 * 64)
# trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=1, pin_memory=True, persistent_workers=True)

# for i, (x, target, tansf) in enumerate(trainloader):
#     Save_In_Out_Target_Images(x, target, i)

    
#info_categoria_l, info_categoria_r = trainset.teste()
#print(info_categoria_l[0:10])
#print()
#print()
#print(info_categoria_r[0:10])
# print(trainset[4][0].max())
# print(trainset[4][0].min())

# print(trainset[20][0].max())
# print(trainset[20][0].min())

#valores_unicos, indices = np.unique(info_categoria[:, 4], return_index=True)


# print(len(trainset)) # 24300
# print(len(trainset[4])) # 4