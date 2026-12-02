import os
import glob

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class SGBenchmark(Dataset):
    """Args:
        data_root:   Showground root holding one folder per species
        species:     subset name under root (horse, dog or cat)
        limit_seqs:  optional list of sequence names to keep
        crop_folder: crop folder inside data_root
        crop_res:    crop resolution the network sees (518 for CEFFYL)
        edge_px:     points within this many px of the frame edge are treated as not visible (2, as Horse10)
    """
    def __init__(
        self,
        data_root,
        species="horse",
        limit_seqs=None,
        crop_folder="imgs_masks_centre_10_crop",
        crop_res=518,
        edge_px=2,
        verbose=True
    ):
        self.data_root = f"{data_root}/{species}"
        self.species = species
        self.crop_imgs_folder = f"{self.data_root}/{crop_folder}"
        self.crop_res = crop_res
        self.edge_px = edge_px
        self.seq_names = sorted(
            p.split("/")[-1][:-4]
            for p in glob.glob(f"{self.data_root}/annotations/*.npz")
        )

        if limit_seqs is not None:
            self.seq_names = [s for s in self.seq_names if s in limit_seqs]

        assert len(self.seq_names) > 0, f"no annotations found in {self.data_root}/annotations"
        if verbose:
            print(f"found {len(self.seq_names)} SG {self.species} sequences in {self.data_root}: {self.seq_names}")

    def __len__(self):
        return len(self.seq_names)

    def read_crop_info(self, seq_name):
        crop_info = {}
        with open(f"{self.crop_imgs_folder}/{seq_name}/crop_info.txt", "r") as f:
            for line in f:
                file_frame_idx = int(line.split("rgb_file_name=")[-1].split("_rgb")[0])
                crop_info[file_frame_idx] = {
                    "xmin": int(line.split("xmin=")[-1].split(",")[0]),
                    "xmax": int(line.split("xmax=")[-1].split(",")[0]),
                    "ymin": int(line.split("ymin=")[-1].split(",")[0]),
                    "ymax": int(line.split("ymax=")[-1].split("\n")[0])
                }
        return crop_info

    def __getitem__(self, index):
        seq_name = self.seq_names[index]
        annots = np.load(f"{self.data_root}/annotations/{seq_name}.npz")
        trajs = annots["trajs"].copy()                       # [S, N, 2] full-frame pixels, [-1, -1] = not in frame
        visibs = annots["visibs"].copy().astype(np.float32)  # [S, N]
        valids = annots["valids"].copy().astype(np.float32)  # [S, N] annotated
        frame_ids = annots["frame_ids"]                      # [S] video frame index
        H, W = int(annots["height"]), int(annots["width"])

        # avoid the frame edge, as for Horse10 / DogTracking
        e = self.edge_px
        oob = (trajs[..., 0] < e) | (trajs[..., 0] >= W - e) | (trajs[..., 1] < e) | (trajs[..., 1] >= H - e)
        visibs[oob] = 0
        valids = visibs * valids                             # only score visible points

        crop_info = self.read_crop_info(seq_name)
        R = self.crop_res
        trajs_crop = trajs.copy()
        crop_rgb_ls, crop_mask_ls = [], []
        for s, t in enumerate(frame_ids):
            crop_rgb_ls.append(np.array(Image.open(
                f"{self.crop_imgs_folder}/{seq_name}/{str(t).zfill(4)}_rgb.jpg"
            ).resize((R, R), Image.Resampling.LANCZOS))[None])
            crop_mask_ls.append(np.array(Image.open(
                f"{self.crop_imgs_folder}/{seq_name}/{str(t).zfill(4)}_mask.png"
            ).resize((R, R), Image.Resampling.NEAREST))[None])
            ci = crop_info[int(t)]
            trajs_crop[s, :, 0] = (trajs_crop[s, :, 0] - ci["xmin"]) * (float(R) / (ci["xmax"] - ci["xmin"]))
            trajs_crop[s, :, 1] = (trajs_crop[s, :, 1] - ci["ymin"]) * (float(R) / (ci["ymax"] - ci["ymin"]))

        return {
            "seq_name": seq_name,
            "frame_ids": torch.from_numpy(frame_ids),
            "rgbs_crop": torch.from_numpy(np.concatenate(crop_rgb_ls, axis=0)).permute(0, 3, 1, 2),
            "masks_crop": torch.from_numpy(np.concatenate(crop_mask_ls, axis=0)),
            "trajs": torch.from_numpy(trajs),
            "trajs_crop": torch.from_numpy(trajs_crop),
            "valids": torch.from_numpy(valids),
            "visibs": torch.from_numpy(visibs),
            "crop_info": crop_info,
            "height": H,
            "width": W,
        }
