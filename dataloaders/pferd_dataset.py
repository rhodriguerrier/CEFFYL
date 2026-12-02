import glob
import os

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image



SEQS_W_BAD_MASKS = [
    "20201128_ID_3_0004_Miqus_46_23350_000",
    "20201128_ID_3_0004_Miqus_46_23350_001",
    "20201128_ID_3_0004_Miqus_46_23350_002",
    "20201128_ID_3_0004_Miqus_46_23350_003",
    "20201128_ID_3_0004_Miqus_46_23350_004",
    "20201128_ID_3_0005_Miqus_46_23350_000",
    "20201128_ID_3_0005_Miqus_46_23350_001",
    "20201128_ID_3_0005_Miqus_46_23350_002",
    "20201128_ID_3_0005_Miqus_46_23350_003",
    "20201128_ID_3_0005_Miqus_46_23350_004",
    "20201129_ID_5_0004_Miqus_46_23350_002",
    "20201129_ID_5_0005_Miqus_46_23350_003",
    "20201129_ID_5_0005_Miqus_46_23350_004",
    "20201129_ID_5_0005_Miqus_46_23350_005",
    "20201129_ID_5_0005_Miqus_46_23350_006",
    "20201129_ID_5_0005_Miqus_46_23350_007",
    "20201129_ID_5_0005_Miqus_46_23350_001",
    "20201129_ID_5_0007_Miqus_46_23350_004",
    "20201129_ID_5_0007_Miqus_46_23350_005",
    "20201129_ID_5_0007_Miqus_46_23350_006",
    "20201129_ID_5_0004_Miqus_46_23350_004",
    "20201129_ID_5_0007_Miqus_46_23350_003",
    "20201129_ID_5_0003_Miqus_46_23350_004",
    "20201128_ID_3_0003_Miqus_46_23350_002",
    "20201129_ID_5_0007_Miqus_46_23350_002"
]

hard_set = [
    '20201128_ID_1_0004_Miqus_46_23350_004',
    '20201128_ID_1_0004_Miqus_46_23350_005',
    '20201128_ID_1_0005_Miqus_46_23350_008',
    '20201128_ID_1_0006_Miqus_46_23350_008',
    '20201128_ID_3_0003_Miqus_46_23350_001',
    '20201128_ID_3_0003_Miqus_46_23350_002',
    '20201128_ID_3_0003_Miqus_46_23350_003',
    '20201129_ID_5_0003_Miqus_46_23350_006',
    '20201129_ID_5_0003_Miqus_46_23350_005',
    '20201129_ID_5_0004_Miqus_46_23350_001'
] # Decided based on L=2 transformer accuracy (d_avg = )



class PFERDDataset(Dataset):
    def __init__(
        self,
        data_root="/media/cibo/DATA/Rhodri/dualpm_stuff/pferd_eval_data/seqs",
        seq_limit=None,
        frame_limit=None,
        use_hard_set=False
    ):
        self.data_root = data_root
        self.frame_limit = frame_limit

        if use_hard_set:
            self.seq_names = hard_set
            print(f"Using {len(self.seq_names)} from hard set...")
        else:
            self.seq_names = sorted([
                p.split("/")[-1]
                for p in glob.glob(f"{data_root}/*")
                if p.split("/")[-1] not in SEQS_W_BAD_MASKS
            ])

            for seq_name in self.seq_names:
                if not os.path.isfile(f"{data_root}/{seq_name}/annots.npz"):
                    self.seq_names.remove(seq_name)

            #self.seq_folders = sorted(glob.glob(f"{self.data_root}/*"))
            print(f"Found {len(self.seq_names)} PFERD sequences...")
            if seq_limit is not None:
                seq_idx = np.linspace(0, len(self.seq_names)-1, seq_limit).astype(int)
                print(seq_idx)
                self.seq_names = [self.seq_names[i] for i in seq_idx]
                print(f"Limiting PFERD sequences to {len(self.seq_names)}...")

    def __len__(self):
        return len(self.seq_names)
    
    def __getitem__(self, index):
        seq_name = self.seq_names[index]
        seq_folder = f"{self.data_root}/{seq_name}"
        #seq_folder = self.seq_folders[index]
        #seq_name = seq_folder.split("/")[-1]
        annots = np.load(f"{seq_folder}/annots.npz", allow_pickle=True)
        trajs = annots["points"]

        # TODO - check this
        #trajs[:,:,0] *= (518.0 / 1920.0)
        #trajs[:,:,1] *= (518.0 / 1088.0)

        trajs_crop = annots["points_crop"]
        visibs = annots["visibs"]

        # Load crop info
        crop_info = {}
        with open(f"{seq_folder}/crop_info.txt", "r") as f:
            for line in f:
                file_frame_idx = int(line.split("rgb_file_name=")[-1].split(",")[0])
                crop_info[file_frame_idx] = {
                    "xmin": int(line.split("xmin=")[-1].split(",")[0]),
                    "xmax": int(line.split("xmax=")[-1].split(",")[0]),
                    "ymin": int(line.split("ymin=")[-1].split(",")[0]),
                    "ymax": int(line.split("ymax=")[-1].split("\n")[0])
                }

        S, N = visibs.shape
        rgb_ls, rgb_crop_ls = [], []
        mask_crop_ls = []
        for frame_idx in range(S):
            frame_name = str(frame_idx).zfill(5)
            temp_rgb = np.array(Image.open(
                f"{seq_folder}/rgbs/{frame_name}.jpg"
            ))
            rgb_ls.append(temp_rgb[None])

            temp_rgb_crop = np.array(Image.open(
                f"{seq_folder}/rgbs_crop/{frame_name}.jpg"
            ))
            rgb_crop_ls.append(temp_rgb_crop[None])

            temp_mask_crop = np.array(Image.open(
                f"{seq_folder}/masks_crop/{frame_name}.png"
            ))
            mask_crop_ls.append(temp_mask_crop[None])

        rgbs = torch.from_numpy(np.concatenate(rgb_ls, axis=0)).permute(0,3,1,2)
        rgbs_crop = torch.from_numpy(np.concatenate(rgb_crop_ls, axis=0)).permute(0,3,1,2)
        masks_crop = torch.from_numpy(np.concatenate(mask_crop_ls, axis=0))

        #print(f"{rgbs.shape=}, {rgbs_crop.shape=}, {trajs.shape=}, {trajs_crop.shape=}, {visibs.shape=}, {masks_crop.shape=}")
        if self.frame_limit is not None:
            rgbs = rgbs[:self.frame_limit]
            rgbs_crop = rgbs_crop[:self.frame_limit]
            trajs = trajs[:self.frame_limit]
            trajs_crop = trajs_crop[:self.frame_limit]
            visibs = visibs[:self.frame_limit]
            masks_crop = masks_crop[:self.frame_limit]
        #print(f"{rgbs.shape=}, {rgbs_crop.shape=}, {trajs.shape=}, {trajs_crop.shape=}, {visibs.shape=}, {masks_crop.shape=}")

        #print(f"{rgbs.shape=}")
        #print(f"{rgbs_crop.shape=}")
        #print(f"{masks_crop.shape=}")

        return dict(
            seq_name=seq_name,
            rgbs=rgbs,
            rgbs_crop=rgbs_crop,
            trajs=trajs,
            trajs_crop=trajs_crop,
            valids=visibs,
            visibs=visibs,
            crop_info=crop_info,
            masks_crop=masks_crop
        )
