import os
import struct
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import math

class SmallNORBPairDataset_Custom(Dataset):

    _FILES = {
        'train': {
            'dat':  'smallnorb-5x46789x9x18x6x2x96x96-training-dat.mat',
            'cat':  'smallnorb-5x46789x9x18x6x2x96x96-training-cat.mat',
            'info': 'smallnorb-5x46789x9x18x6x2x96x96-training-info.mat',
        },
        'test': {
            'dat':  'smallnorb-5x01235x9x18x6x2x96x96-testing-dat.mat',
            'cat':  'smallnorb-5x01235x9x18x6x2x96x96-testing-cat.mat',
            'info': 'smallnorb-5x01235x9x18x6x2x96x96-testing-info.mat',
        }
    }

    def __init__(self, dataset_root, split, image_size, crop_size, elev_idx=None, azim_idx=None, light_idx=None):

        assert split    in ('train', 'test')

        self.dataset_root = dataset_root
        self.split        = split
        self.image_size   = image_size
        self.crop_size    = crop_size  # tamanho original das imagens SmallNORB

        self.base_transform = transforms.Compose([
            transforms.ToPILImage(), # Converter imagens array em PIL para trabalhar em pytorch
            transforms.CenterCrop(self.crop_size),
            transforms.Resize((image_size, image_size)), # redimensionar para o tramanho desejado 
            transforms.ToTensor(),  # Converter imagens PIL em tensores PyTorch (C, H, W) e normalizar para [0, 1]
        ])

        # Carregar dados brutos
        self.l_images     = self._load_l_images()    # 24300x96x96
        # self.r_images     = self._load_r_images()    # 24300x96x96
        self.categories = self._load_categories()    # (N,) todas as categorias
        self.info       = self._load_info()          # (N, 4): instance, elev, azim, light

        self._filter_subset(elev_idx, azim_idx, light_idx)
        
        self._pre_processemnt_join_img_labels()

        # Construir lista de pares válidos
        # self.pairs = self._build_pairs()

    # ── Leitura dos ficheiros binários ────────────────────────────────────────
    def _path(self, key):
        return os.path.join(self.dataset_root, self._FILES[self.split][key])

    # lê o ficheiro .mat e retorna um array numpy contendo todas as dat, cat, info
    def _load_mat(self, filepath): 
        with open(filepath, 'rb') as f:
            magic = struct.unpack('<i', f.read(4))[0] # lê o número mágico do ficheiro .mat (4 bytes, little-endian), identifica o tipo de dados armazenados 
            ndim  = struct.unpack('<i', f.read(4))[0] # lê o número de dimensões do array (4 bytes, little-endian)
            dims  = [struct.unpack('<i', f.read(4))[0] for _ in range(max(ndim, 3))] # lê as dimensões do array (4 bytes cada, little-endian), garante que pelo menos 3 dimensões são lidas para compatibilidade com arrays 2D e 3D
            dims  = dims[:ndim] # corta a lista de dimensões para o número real de dimensões do array
            # dims = [24300, 2, 96, 96]

            # Mapeamento correcto conforme especificação NYU
            dtype_map = {
                0x1E3D4C51: np.float32,   # single precision
                0x1E3D4C52: np.uint8,     # packed
                0x1E3D4C53: np.float64,   # double precision
                0x1E3D4C54: np.int32,     # integer
                0x1E3D4C55: np.uint8,     # byte matrix 
                0x1E3D4C56: np.int16,     # short
            }
            if magic not in dtype_map:
                raise ValueError(f"Magic number desconhecido: {hex(magic)}")
            dtype = dtype_map[magic]

            data = np.frombuffer(f.read(), dtype=dtype).reshape(dims) # lê os dados restantes do ficheiro e converte para um array numpy com o tipo de dados correto e as dimensões apropriadas
            # data.shape([24300, 2, 96, 96])
        return data

    def _load_l_images(self):
        raw = self._load_mat(self._path('dat'))
        return raw[:, 0, :, :] # 24300x96x96

    def _load_r_images(self):
        raw = self._load_mat(self._path('dat'))
        return raw[:, 1, :, :] # 24300x96x96

    def _load_categories(self):
        return self._load_mat(self._path('cat')).flatten()

    def _load_info(self):
        return self._load_mat(self._path('info'))   # (N, 4)

    def _filter_subset(self, elev_idx, azim_idx, light_idx):
        """Mantém apenas as imagens cujos índices de (elevação, azimute,
        iluminação) pertencem aos conjuntos indicados. None = sem restrição."""
        info = self.info.reshape(len(self.info), -1)   # (N, 4): ins, elev, azim, light
        mask = np.ones(len(info), dtype=bool)

        if elev_idx is not None:
            mask &= np.isin(info[:, 1], elev_idx)
        if azim_idx is not None:
            mask &= np.isin(info[:, 2], azim_idx)
        if light_idx is not None:
            mask &= np.isin(info[:, 3], light_idx)

        self.l_images   = self.l_images[mask]
        self.categories = self.categories[mask]
        self.info       = info[mask]

        # print(self.info.shape)                 # esperado: (675, 4)
        # print(np.unique(self.info[:, 1]))      # elevação: 0..8
        # print(np.unique(self.info[:, 2]))      # azimute: 0,2,...,34
        # print(np.unique(self.info[:, 3]))      # iluminação: 0..5
        # print(mask.sum(), self.l_images.shape) # esperado: 675, (675, 96, 96)

    def _pre_processemnt_join_img_labels(self):
        categorias = self.categories
        info = self.info

        # info_categoria: [instancia, categoria, ele, azim, ilum]
        info_categoria = np.insert(info, 1, categorias, axis=1)
        info_categoria = info_categoria.astype(np.float32)

        # ilum_map = {1: 0.1, 2: -0.3, 4: -0.1, 5: 0.3} # Mapeamento correto das iluminações (0, 2, 4, 5) para (0, 2, 4, 5)
        ilum_map = {2: -0.2, 4: 0, 5: 0.2} # Mapeamento correto das iluminações (0, 2, 4, 5) para (0, 2, 4, 5)
        ilum_raw = info_categoria[:, 4]

        ilum_new = np.full_like(ilum_raw, np.nan)       # NaN = "não mapeado"
        for k, v in ilum_map.items():
            ilum_new[ilum_raw == k] = v

        #assert not np.isnan(ilum_new).any(), "Existem índices de iluminação fora de {2, 4, 5}"
        info_categoria[:, 4] = ilum_new

        # normalização da elevação e do azimute
        info_categoria[:, 2] = ((info_categoria[:, 2] + 30 + info_categoria[:, 2] * 4) - 50) / 25
        info_categoria[:, 3] = ((info_categoria[:, 3] * 10) - 160) / 200
        
        
        info_categoria_l = info_categoria.copy()

        
        # colunas de info_categoria_l: [ins, categ, ele, azim, ilum]

        # ---------- agrupamento por (categoria, instância) ----------
        ins   = info_categoria_l[:, 0]        # (24300,) instância de cada imagem
        categ = info_categoria_l[:, 1]        # (24300,) categoria de cada imagem

        # (24300, 2): uma linha (categ, ins) por imagem
        pares_grupo = np.stack([categ, ins], axis=1)
        # print(pares_grupo.shape) # (24300, 2)

        # número do grupo (0..24) de cada imagem
        _, grupo = np.unique(pares_grupo, axis=0, return_inverse=True)
        # [ 3  8 10 17 23  3  9 12 17 21  1  6 11 19 23  1  6 10 16 21  0  7 10 16 20  1  8 12 15 22  0]
        # print(grupo[:31])
        # print(grupo.shape) (24300,)
        # unique/return_inverse -> The indices from the set of unique elements that reconstruct x. Ou seja devolve o indice do elemento no array unique
        grupo = grupo.ravel()

        # índices das imagens ordenados por grupo
        # argsort -> retorna os indice que ordenava o array 
        order = np.argsort(grupo, kind="stable")
        # print(order.shape) (24300,)
        # [ 20  30  80  90 100 125 135 145 160 165 180 190 210 215 250 265 320 340 370 390]
        # print(order[:20]) 
        # Os primeiros 972 são as imagens do grupo 0, os 972 seguintes do grupo 1, e assim por diante

        # print(grupo.max()) 24
        self.n_grupos = int(grupo.max()) + 1                 # 25
        self.n_por_grupo = len(order) // self.n_grupos       # 972 -> Existem 972 imagens num grupo(instancia e categoria)

        # (25, 972): linha g = índices globais das imagens do grupo g
        self.group_idx = order.reshape(self.n_grupos, self.n_por_grupo)
        # print(self.group_idx.shape) (25, 972)

        # atributos (ele, azim, pixel) de cada imagem
        self.attrs_l = info_categoria_l[:, 2:5].astype(np.float32)   # (24300, 3)
        # self.attrs_r = info_categoria_r[:, 2:5].astype(np.float32)   # (24300, 3)

    def __len__(self): # return the number of pairs in the dataset
        return self.n_grupos * self.n_por_grupo ** 2
        # return len(self.pairs)

    def __getitem__(self, k):
            n = self.n_por_grupo # 972
            # divmod (x // y, x % y)
            # explicação de como o k restringe os valores de "g", "a" e "b" nas notas
            g, r = divmod(k, n * n)
            a, b = divmod(r, n)
            i = self.group_idx[g, a]
            t = self.group_idx[g, b]

            transf_l = self.attrs_l[t] - self.attrs_l[i]
            # transf_r = self.attrs_r[t] - self.attrs_r[i]
            return (self.base_transform(self.l_images[i]), self.base_transform(self.l_images[t]), transf_l)
            # return (self.base_transform(self.l_images[i]), self.base_transform(self.l_images[t]), self.base_transform(self.r_images[i]), self.base_transform(self.r_images[t]), transf_l, transf_r)

    # def get_lighting_variants(self, idx):
    #     """Devolve a imagem idx e todas as imagens do mesmo objeto
    #     (categoria + instância) com a mesma pose (elevação e azimute),
    #     variando apenas a iluminação. Ordenadas por iluminação."""
    #     ins, elev, azim, _ = self.info[idx]          # info: (N, 4) = ins, elev, azim, light
    #     cat = self.categories[idx]

    #     mask = ((self.categories == cat) &
    #             (self.info[:, 0] == ins) &
    #             (self.info[:, 1] == elev) &
    #             (self.info[:, 2] == azim))
    #     idxs = np.flatnonzero(mask)
    #     idxs = idxs[np.argsort(self.attrs_l[idxs, 2])]   # ordenar pela iluminação normalizada

    #     imgs   = torch.stack([self.base_transform(self.l_images[j]) for j in idxs])  # (L, 1, H, W)
    #     lights = self.attrs_l[idxs, 2]                    # ex.: [-0.5, 0.0, 0.5]
    #     return imgs, lights, idxs
    # _FACTOR_COL = {'elev': 1, 'azim': 2, 'light': 3}   # colunas de self.info
    
    # def get_variants(self, idx, factor):
    #     """Imagens do mesmo objeto (categoria + instância) que a imagem idx,
    #     variando apenas `factor` ('elev', 'azim' ou 'light');
    #     os outros dois fatores ficam fixos. Ordenadas pelo fator."""
    #     col = self._FACTOR_COL[factor]
    #     ref = self.info[idx]

    #     mask = (self.categories == self.categories[idx]) & (self.info[:, 0] == ref[0])
    #     for c in (1, 2, 3):
    #         if c != col:
    #             mask &= self.info[:, c] == ref[c]

    #     idxs = np.flatnonzero(mask)
    #     idxs = idxs[np.argsort(self.info[idxs, col])]
    #     imgs = torch.stack([self.base_transform(self.l_images[j]) for j in idxs])  # (K, 1, H, W)
    #     raw  = self.info[idxs, col]          # índices brutos do fator
    #     return imgs, raw, idxs