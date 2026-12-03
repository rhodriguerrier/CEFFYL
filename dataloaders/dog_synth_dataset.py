import os
import glob
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import ColorJitter
import numpy as np
from PIL import Image
from tqdm import tqdm

from dataloaders.varen_poser_dataset import (
    print_stride_stats, eraser_aug, replacer_aug, jitter_crop_aug, zoom_crop_aug
)


# Reader for DualPM-style sparse COO pointmap .npz files: copied from dualpm_paper/alt_dataset.py
# (DualPM_Paper, Copyright 2025 University of Oxford, Author: Ben Kaye, BSD-3-Clause).
def _read_coo_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Return a dense tensor, and matching mask for a given sparse COO npz file.
    contains keys: shape tuple[int, ...], indices (N,len(shape)), values (N, C)

    returns:
        tensor: (*shape)
        mask: (*shape[:-1])
    """

    data = np.load(path)
    shape = data["shape"]
    indices = data["indices"]
    values = data["values"]

    tensor = np.zeros(shape, dtype=values.dtype)
    mask = np.zeros(shape[:-1], dtype=np.bool_)

    if indices.shape[-1] == 3:
        tensor[indices[:, 0], indices[:, 1], indices[:, 2]] = values
        mask[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    elif indices.shape[-1] == 2:
        tensor[indices[:, 0], indices[:, 1]] = values
        mask[indices[:, 0], indices[:, 1]] = True
    else:
        raise ValueError(f"Invalid indices shape: {indices.shape}")

    return tensor, mask


class DogSynth_w_strides(Dataset):
    """Synthetic dog sequences (/projects/b5db/rhodri/dog_training/sequences_interp/<breed>/<dog>/seq_XXX/), with the
    same striding / limit_seqs / augmentation behaviour as VarenPoser_w_strides. Every sample's frames come from one
    sequence (so one dog / breed).

    Per sequence: rgbs/frame_XXX.jpg (518x518), masks/frame_XXX.png (0/255), pointmaps_{original,standardised}/frame_XXX.npz
    (DualPM sparse COO [518,518,4,7]: canon xyz, posed xyz, alpha), penetration.npz (per-frame self-penetration flags).

    Returns (as VarenPoser_w_strides):
        canon [S, 518, 518, 4, 3] float32, occup [S, 518, 518, 4] bool, imgs [S, 518, 518, 3] uint8, masks [S, 518, 518] uint8 (0/1)
    """
    def __init__(
        self,
        data_root="/projects/b5db/rhodri/dog_training/sequences_interp",
        img_size=518,
        seq_len=2,
        pointmap_type="standardised",   # "standardised" (common rest pose / canonical cube) or "original"
        strides=[1],
        limit_seqs=None,
        add_occ_augs=False,
        add_jitter_augs=False,
        add_zoom_augs=False,
        skip_penetrating=False,         # drop samples containing a frame flagged for self-penetration
        hold_out_dogs=None              # e.g. ["dog_30_beagle"] or ["beagle"]: sequences whose path contains any are excluded
    ):
        assert pointmap_type in ("standardised", "original")
        self.data_root = data_root
        self.img_size = img_size
        self.seq_len = seq_len
        self.pointmap_folder = f"pointmaps_{pointmap_type}"

        # Occlusion handling augmentations
        self.add_occ_augs = add_occ_augs
        self.occ_bounds = [2, 100]
        self.occ_prob = 0.5
        self.occ_max = 5
        self.colour_jitter = ColorJitter(
            brightness=0.5,
            contrast=0.5,
            saturation=0.5,
            hue=0.1
        )

        # Jitter augmentations
        self.add_jitter_augs = add_jitter_augs
        self.jitter_prob = 0.5

        # Zoom augmentations
        self.add_zoom_augs = add_zoom_augs
        self.zoom_prob = 0.5

        seq_folders = sorted(glob.glob(f"{self.data_root}/*/*/seq_*"))
        print(f"Found {len(seq_folders)} sequence folders...")

        if hold_out_dogs is not None:
            seq_folders = [
                s for s in seq_folders
                if not any(d in os.path.relpath(s, self.data_root) for d in hold_out_dogs)
            ]
            print(f"Found {len(seq_folders)} sequence folders, after holding out {hold_out_dogs=}")

        self.samples = []
        num_skipped_pen = 0
        for seq_folder in tqdm(seq_folders):
            pointmap_files = np.array(sorted(glob.glob(f"{seq_folder}/{self.pointmap_folder}/*.npz")))
            if len(pointmap_files) == 0:
                continue
            pen_ok = None
            if skip_penetrating:
                pen_ok = np.load(f"{seq_folder}/penetration.npz")["ok"]

            ###
            seq_idx = []
            for stride in strides:
                for i in range(len(pointmap_files)):
                    idx = []
                    for j in range(seq_len):
                        temp_idx = i + (stride * j)
                        if temp_idx + 1 < len(pointmap_files):
                            idx.append(temp_idx)
                    if len(idx) != seq_len:
                        continue
                    seq_idx.append(idx)
            ###

            for seq_ids in seq_idx:
                if pen_ok is not None and not pen_ok[seq_ids].all():
                    num_skipped_pen += 1
                    continue
                pointmap_paths = pointmap_files[seq_ids]
                img_paths, mask_paths = [], []
                for pointmap_path in pointmap_paths:
                    frame_name = os.path.basename(pointmap_path)[:-len(".npz")]  # frame_XXX
                    img_paths.append(f"{seq_folder}/rgbs/{frame_name}.jpg")
                    mask_paths.append(f"{seq_folder}/masks/{frame_name}.png")

                self.samples.append({
                    "pointmap_paths": list(pointmap_paths),
                    "img_paths": img_paths,
                    "mask_paths": mask_paths,
                    "stride": int(seq_ids[1] - seq_ids[0]) if seq_len > 1 else 0
                })
        if skip_penetrating:
            print(f"Skipped {num_skipped_pen} samples containing a self-penetrating frame")
        print(f"Found {len(self.samples)} unique samples of {seq_len=} for {strides=}")

        if limit_seqs is not None:
            num_before = len(self.samples)

            print_stride_stats(self.samples, title="BEFORE limit_seqs")

            samples = self.samples

            # extract stride per sample
            strides_arr = np.array([s["stride"] for s in samples], dtype=np.float32)

            # MASt3R-like idea: prefer larger strides
            alpha = 1.5
            weights = strides_arr ** alpha

            weights = weights / weights.sum()

            chosen_idx = np.random.choice(
                len(samples),
                size=min(limit_seqs, len(samples)),
                replace=False,
                p=weights
            )
            self.samples = [samples[i] for i in chosen_idx]
            print(f"Limited samples from {num_before} -> {len(self.samples)}")
            print_stride_stats(self.samples, title="AFTER limit_seqs (weighted)")

    def __len__(self):
        return len(self.samples)

    def _load_img(self, path):
        img = Image.open(path).convert("RGB")
        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
        return img

    def __getitem__(self, index):
        sample_info = self.samples[index]

        canons, occups = [], []
        imgs, masks = [], []
        for i in range(self.seq_len):
            pointmap, occup = _read_coo_npz(sample_info["pointmap_paths"][i])  # [H,W,A,7], [H,W,A]
            canon = pointmap[..., :3]                                          # [H,W,A,3]

            mask = Image.open(sample_info["mask_paths"][i])
            if mask.size != (self.img_size, self.img_size):
                mask = mask.resize((self.img_size, self.img_size), Image.Resampling.NEAREST)
            mask = np.array(mask) > 128

            img = np.array(self._load_img(sample_info["img_paths"][i]))

            if self.add_occ_augs and np.random.rand() < self.occ_prob:
                img = eraser_aug(
                    img,
                    mask,
                    self.occ_bounds,
                    self.occ_max,
                    self.img_size,
                    self.img_size
                )
            if self.add_occ_augs and np.random.rand() < self.occ_prob:
                alt_sample_id = np.random.randint(0, len(self.samples))
                img_alt = self._load_img(self.samples[alt_sample_id]["img_paths"][0])
                img_alt = self.colour_jitter(img_alt)
                img_alt = self.colour_jitter(img_alt)

                img = replacer_aug(
                    img,
                    np.array(img_alt),
                    mask,
                    self.occ_bounds,
                    self.occ_max,
                    self.img_size,
                    self.img_size
                )

            # Jitter crop augmentation
            if self.add_jitter_augs and np.random.rand() < self.jitter_prob:
                img, mask, canon, occup = jitter_crop_aug(
                    img, mask, canon, occup,
                    dx=np.random.randint(-32, 32),
                    dy=np.random.randint(-32, 32),
                    H=518, W=518
                )

            if self.add_zoom_augs and np.random.rand() < self.zoom_prob:
                scale = np.random.normal(1.0, 0.1)
                scale = np.clip(scale, 0.8, 1.2)
                img, mask, canon, occup = zoom_crop_aug(
                    img, mask, canon, occup,
                    scale=scale,
                    H=518, W=518
                )

            imgs.append(img)
            masks.append(mask)
            canons.append(canon)
            occups.append(occup)

        canons = np.stack(canons, axis=0).astype(np.float32)   # [S, H, W, A, 3]
        occups = np.stack(occups, axis=0).astype(bool)         # [S, H, W, A]
        imgs = np.stack(imgs, axis=0)                          # [S, H, W, 3]
        masks = np.stack(masks, axis=0).astype(np.uint8)       # [S, H, W] values 0/1

        return {
            "canon": canons,
            "occup": occups,
            "imgs": imgs,
            "masks": masks
        }


if __name__ == "__main__":
    # Run from ~/CEFFYL:  python -m dataloaders.dog_synth_dataset
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_dataset = DogSynth_w_strides(
        seq_len=2,
        strides=[1, 2, 3, 4, 5],
        limit_seqs=100000,
    )
    dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)

    for sample_idx, sample in enumerate(dataloader):
        canon = sample["canon"].float()                         # [B, S, H, W, 4, 3]
        occup_gt = sample["occup"].float()                      # [B, S, H, W, 4]
        imgs = sample["imgs"].permute(0, 1, 4, 2, 3).float()    # [B, S, 3, H, W]
        masks = sample["masks"].float()                         # [B, S, H, W]
        print(canon.shape, occup_gt.shape, imgs.shape, masks.shape, masks.unique())

        fig = plt.figure(figsize=(9, 12))
        for s in range(2):
            ax = fig.add_subplot(3, 2, 1 + s); ax.imshow(imgs[0, s].permute(1, 2, 0).numpy().astype(np.uint8)); ax.axis("off")
            ax = fig.add_subplot(3, 2, 3 + s); ax.imshow(masks[0, s].numpy()); ax.axis("off")
            ax = fig.add_subplot(3, 2, 5 + s)
            first = occup_gt[0, s, ..., 0].bool()
            rgb = np.zeros((518, 518, 3), np.float32)
            rgb[first.numpy()] = (canon[0, s, ..., 0, :][first].numpy() + 1) / 2   # first-layer canon as colour
            ax.imshow(np.clip(rgb, 0, 1)); ax.axis("off")
        fig.tight_layout()
        fig.savefig("test_dog_synth_dataset.png")
        break
