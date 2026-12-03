"""Horse (VarenPoser) + dog (synthetic) + cat (synthetic) training data in one canonical space: the dog cube.

  VarenPoserDogCube   VarenPoser_w_strides whose canonical points are rotated + scaled into the dog cube of the
                      chosen pointmap type before any augmentation (per-sample transforms from
                      dataloaders/varen_to_dog_cube.py): original = the horse's own bounding box -> [-1, 1] per axis,
                      standardised = the horse's landmarks onto the dog template
  CatSynthDogCube     CatSynth_w_strides with the canonical points mapped into the dog cube of the chosen pointmap type
                      (dataloaders/cat_to_dog_cube.py): original = identity (own bounding box -> [-1, 1], as the dogs),
                      standardised = per-mesh landmark fit onto the same dog template as the horses
  HorseDogCatMix      concatenation of the three datasets, same output types for all, plus "species"
                      (0 = horse, 1 = dog, 2 = cat); sample_weights(fracs) gives a WeightedRandomSampler the weights for
                      set fractions of horse / dog / cat samples

Every sample is a sequence from a single animal; batches mix the three.

Returns: canon [S, 518, 518, 4, 3] float32 (dog cube), occup [S, 518, 518, 4] bool, imgs [S, 518, 518, 3] uint8,
         masks [S, 518, 518] uint8 (0/1), species int
"""
import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from dataloaders.varen_poser_dataset import (
    VarenPoser_w_strides, eraser_aug, replacer_aug, jitter_crop_aug, zoom_crop_aug
)
from dataloaders.varen_to_dog_cube import load_transforms, horse_to_dog_cube, DEFAULT_TRANSFORMS
from dataloaders.cat_synth_dataset import CatSynth_w_strides
from dataloaders.cat_to_dog_cube import load_cat_transforms, cat_to_dog_cube, DEFAULT_CAT_TRANSFORMS


class VarenPoserDogCube(VarenPoser_w_strides):
    """VarenPoser_w_strides with the canonical points in the dog cube. Same arguments, plus pointmap_type (the dog
    pointmap type the horses are mixed with: "original" or "standardised") and cube_transforms (the npz written by
    `python -m dataloaders.varen_to_dog_cube`)."""
    def __init__(self, *args, pointmap_type="standardised", cube_transforms=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.return_canon_maps, "canon_idx correspondences are not supported here"
        self.pointmap_type = pointmap_type
        self.cube_transforms = load_transforms(cube_transforms or DEFAULT_TRANSFORMS, pointmap_type)
        print(f"VarenPoserDogCube: horse canonicals mapped into the dog '{pointmap_type}' cube")
        missing = {self._sample_name(s) for s in self.samples} - set(self.cube_transforms)
        assert not missing, f"no dog-cube transform for {len(missing)} samples, e.g. {sorted(missing)[:3]}"

    @staticmethod
    def _sample_name(sample_info):
        # .../pointmaps_518_keep_prob_0.1/sample_00000000/000005.npz -> sample_00000000
        return os.path.basename(os.path.dirname(sample_info["pointmap_paths"][0]))

    def __getitem__(self, index):
        # VarenPoser_w_strides.__getitem__, with the canonical points moved into the dog cube straight after loading
        sample_info = self.samples[index]
        scale, offset = self.cube_transforms[self._sample_name(sample_info)]

        canons, occups = [], []
        imgs, masks = [], []
        for i in range(self.seq_len):
            pointmaps = np.load(sample_info["pointmap_paths"][i], allow_pickle=True)
            occup = pointmaps["occup"]
            canon = horse_to_dog_cube(pointmaps["canon"], scale, offset, occup)

            mask = (np.array(Image.open(
                sample_info["mask_paths"][i]
            ).resize((self.img_size, self.img_size), Image.Resampling.NEAREST)) > 128)

            img = np.array(Image.open(
                sample_info["img_paths"][i]
            ).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.LANCZOS))

            if self.add_occ_augs and np.random.rand() < self.occ_prob:
                img = eraser_aug(img, mask, self.occ_bounds, self.occ_max, self.img_size, self.img_size)
            if self.add_occ_augs and np.random.rand() < self.occ_prob:
                alt_sample_id = np.random.randint(0, len(self.samples))
                img_alt = Image.open(
                    self.samples[alt_sample_id]["img_paths"][0]
                ).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
                img_alt = self.colour_jitter(img_alt)
                img_alt = self.colour_jitter(img_alt)
                img = replacer_aug(img, np.array(img_alt), mask, self.occ_bounds, self.occ_max,
                                   self.img_size, self.img_size)

            if self.add_jitter_augs and np.random.rand() < self.jitter_prob:
                img, mask, canon, occup = jitter_crop_aug(
                    img, mask, canon, occup,
                    dx=np.random.randint(-32, 32),
                    dy=np.random.randint(-32, 32),
                    H=518, W=518
                )

            if self.add_zoom_augs and np.random.rand() < self.zoom_prob:
                scale_aug = np.clip(np.random.normal(1.0, 0.1), 0.8, 1.2)
                img, mask, canon, occup = zoom_crop_aug(
                    img, mask, canon, occup,
                    scale=scale_aug,
                    H=518, W=518
                )

            imgs.append(img)
            masks.append(mask)
            canons.append(canon)
            occups.append(occup)

        return {
            "canon": np.stack(canons, axis=0).astype(np.float32),   # [S, H, W, A, 3] dog cube
            "occup": np.stack(occups, axis=0).astype(bool),         # [S, H, W, A]
            "imgs": np.stack(imgs, axis=0).astype(np.uint8),        # [S, H, W, 3]
            "masks": np.stack(masks, axis=0).astype(np.uint8),      # [S, H, W] values 0/1
        }


class CatSynthDogCube(CatSynth_w_strides):
    """CatSynth_w_strides with the canonical points in the dog cube. Same arguments, plus cube_transforms (the npz
    written by `python -m dataloaders.cat_to_dog_cube`). The transform is a per-axis scale + offset, applied to the
    occupied entries after loading and augmentation (the crop augmentations only move pixels, so this is the same as
    applying it first); unoccupied entries stay 0."""
    def __init__(self, *args, pointmap_type="standardised", cube_transforms=None, **kwargs):
        super().__init__(*args, pointmap_type=pointmap_type, **kwargs)
        self.cube_transforms = load_cat_transforms(cube_transforms or DEFAULT_CAT_TRANSFORMS, pointmap_type)
        print(f"CatSynthDogCube: cat canonicals mapped into the dog '{pointmap_type}' cube")
        missing = {self._mesh_name(s) for s in self.samples} - set(self.cube_transforms)
        assert not missing, f"no dog-cube transform for cat meshes {sorted(missing)}"

    @staticmethod
    def _mesh_name(sample_info):
        # .../sequences_interp/<coat_type>/<cat>/seq_XXX/pointmaps_<type>/frame_XXX.npz -> <cat>
        return sample_info["pointmap_paths"][0].split(os.sep)[-4]

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        scale, offset = self.cube_transforms[self._mesh_name(self.samples[index])]
        sample["canon"] = cat_to_dog_cube(sample["canon"], scale, offset, sample["occup"])
        return sample


class HorseDogCatMix(Dataset):
    """Indices [0, len(horse)) are horse samples, then dog samples, then cat samples."""
    SPECIES = {"horse": 0, "dog": 1, "cat": 2}

    def __init__(self, horse_dataset, dog_dataset, cat_dataset):
        self.parts = [horse_dataset, dog_dataset, cat_dataset]
        self.starts = np.cumsum([0] + [len(p) for p in self.parts])
        print(f"HorseDogCatMix: {len(horse_dataset)} horse + {len(dog_dataset)} dog + {len(cat_dataset)} cat samples")

    def __len__(self):
        return int(self.starts[-1])

    def __getitem__(self, index):
        species = int(np.searchsorted(self.starts, index, side="right") - 1)
        sample = self.parts[species][index - self.starts[species]]
        return {
            "canon": sample["canon"].astype(np.float32),
            "occup": sample["occup"].astype(bool),
            "imgs": sample["imgs"].astype(np.uint8),
            "masks": sample["masks"].astype(np.uint8),
            "species": species,
        }

    def sample_weights(self, fracs=(1 / 3, 1 / 3, 1 / 3)):
        """Per-index weights so that a WeightedRandomSampler draws horse / dog / cat samples with probabilities fracs."""
        fracs = np.asarray(fracs, float)
        assert len(fracs) == 3 and (fracs >= 0).all() and abs(fracs.sum() - 1) < 1e-6, fracs
        return np.concatenate([np.full(len(p), f / max(len(p), 1)) for p, f in zip(self.parts, fracs)])
