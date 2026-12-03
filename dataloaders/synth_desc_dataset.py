import os

import numpy as np
from torch.utils.data import DataLoader, Dataset

from dataloaders.dog_synth_dataset import DogSynth_w_strides
from dataloaders.varen_poser_dataset import (
    compute_canon_idx, flatten_sample, compute_surface_keys, build_surface_lookup
)


def compute_canon_idx_int64(face_idx_A, bary_map_A, occupancy_A, face_idx_B, bary_map_B, occupancy_B,
                            mode="quantized", resolution=32, neighbour_bins=True):
    """compute_canon_idx (varen_poser_dataset.py), unchanged for mode="face". For mode="quantized" the same algorithm, but
    the neighbour-bin keys are built from Python ints: there (face << 16) | (np.int32 << 8) overflows int32 under NumPy 2
    once face ids exceed 32767 (the dog / cat meshes have up to ~86k faces, VAREN fewer)."""
    if mode != "quantized":
        return compute_canon_idx(face_idx_A, bary_map_A, occupancy_A, face_idx_B, bary_map_B, occupancy_B,
                                 mode=mode, resolution=resolution, neighbour_bins=neighbour_bins)
    H, W, A = face_idx_A.shape
    faceA, baryA, originalA = flatten_sample(face_idx_A, bary_map_A, occupancy_A)
    faceB, baryB, originalB = flatten_sample(face_idx_B, bary_map_B, occupancy_B)
    idsA = np.full(len(faceA), -1, dtype=np.int32)
    idsB = np.full(len(faceB), -1, dtype=np.int32)
    keysB, _ = compute_surface_keys(faceB, baryB, resolution)
    lookup = build_surface_lookup(keysB)
    _, qbA = compute_surface_keys(faceA, baryA, resolution)
    offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)] if neighbour_bins else [(0, 0)]
    next_id = 0
    for i, (face, q) in enumerate(zip(faceA, qbA)):
        q0, q1 = int(q[0]), int(q[1])
        for dx, dy in offsets:
            x, y = q0 + dx, q1 + dy
            if x < 0 or x >= resolution or y < 0 or y >= resolution:
                continue
            candidates = lookup.get((int(face) << 16) | (x << 8) | y)
            if candidates is None or len(candidates) == 0:
                continue
            j = candidates.popleft()
            idsA[i] = next_id
            idsB[j] = next_id
            next_id += 1
            break
    canon_idx = np.full((2, H, W, A), -1, dtype=np.int32)
    canon_idx[0].reshape(-1)[originalA] = idsA
    canon_idx[1].reshape(-1)[originalB] = idsB
    return canon_idx


class SynthDesc_w_strides(DogSynth_w_strides):
    """DogSynth_w_strides (synthetic dogs, or cats: same format) + canon_idx correspondences for the descriptor-head stage,
    built exactly as VarenPoser_w_strides(return_canon_maps=True) does: compute_canon_idx on per-pixel/layer hit face ids
    and barycentrics of the query and target frame (seq_len=2 only, as there).

    The face ids / barycentrics come from <corres_root>/<type>/<mesh>/seq_NNN/corres.npz (~/CEFFYL/make_corres.py):
    face_NNN (N,) int32 and bary_NNN (N, 3) float16, in the order of pointmaps_original/frame_NNN.npz `indices` (the
    standardised pointmaps share the same indices). Sequences without corres.npz are dropped.

    Returns DogSynth_w_strides' canon / occup / imgs / masks plus canon_idx [2, 518, 518, 4] int32 (-1 = no match).
    """
    def __init__(self, corres_root, corres_mode="quantized", **kwargs):
        assert not kwargs.get("add_jitter_augs") and not kwargs.get("add_zoom_augs"), \
            "jitter / zoom augs move pixels, the face / barycentric maps would need the same transform"
        kwargs.setdefault("seq_len", 2)
        assert kwargs["seq_len"] == 2, "compute_canon_idx only handles seq_len=2"
        self.corres_root = corres_root
        self.corres_mode = corres_mode
        super().__init__(**kwargs)

        num_before = len(self.samples)
        self.samples = [s for s in self.samples if os.path.isfile(self._corres_path(s["pointmap_paths"][0]))]
        print(f"Kept {len(self.samples)} / {num_before} samples with correspondences in {corres_root}")

    def _corres_path(self, pointmap_path):
        seq_folder = os.path.dirname(os.path.dirname(pointmap_path))
        return os.path.join(self.corres_root, os.path.relpath(seq_folder, self.data_root), "corres.npz")

    def _surface_maps(self, pointmap_path):
        frame = os.path.basename(pointmap_path)[len("frame_"):-len(".npz")]
        idx = np.load(pointmap_path)["indices"].astype(np.int64)
        corres = np.load(self._corres_path(pointmap_path))
        face_ls, bary_ls = corres[f"face_{frame}"], corres[f"bary_{frame}"]
        assert len(face_ls) == len(idx), pointmap_path
        H = W = self.img_size
        face_idx = np.full((H, W, 4), -1, np.int32)
        bary_map = np.zeros((H, W, 4, 3), np.float32)
        face_idx[idx[:, 0], idx[:, 1], idx[:, 2]] = face_ls
        bary_map[idx[:, 0], idx[:, 1], idx[:, 2]] = bary_ls
        return face_idx, bary_map

    def __getitem__(self, index):
        out = super().__getitem__(index)
        paths = self.samples[index]["pointmap_paths"]
        (face_a, bary_a), (face_b, bary_b) = self._surface_maps(paths[0]), self._surface_maps(paths[1])
        out["canon_idx"] = compute_canon_idx_int64(
            face_a, bary_a, out["occup"][0] & (face_a >= 0),
            face_b, bary_b, out["occup"][1] & (face_b >= 0),
            mode=self.corres_mode,
            resolution=32,
            neighbour_bins=True
        )
        return out


class HorseDogCatDescMix(Dataset):
    """Indices [0, len(horse)) are horse samples (VarenPoser_w_strides(return_canon_maps=True)), then dog, then cat
    (SynthDesc_w_strides), as HorseDogCatMix (horse_dog_cat_mix_dataset.py) but with canon_idx, for the descriptor-head
    stage of the joint horse + dog + cat model."""
    def __init__(self, horse_dataset, dog_dataset, cat_dataset):
        self.parts = [horse_dataset, dog_dataset, cat_dataset]
        self.starts = np.cumsum([0] + [len(p) for p in self.parts])
        print(f"HorseDogCatDescMix: {len(horse_dataset)} horse + {len(dog_dataset)} dog + {len(cat_dataset)} cat samples")

    def __len__(self):
        return int(self.starts[-1])

    def __getitem__(self, index):
        species = int(np.searchsorted(self.starts, index, side="right") - 1)
        sample = self.parts[species][index - self.starts[species]]
        return {
            "canon": sample["canon"].astype(np.float32),
            "canon_idx": sample["canon_idx"].astype(np.int32),
            "occup": sample["occup"].astype(bool),
            "imgs": sample["imgs"].astype(np.uint8),
            "masks": sample["masks"].astype(np.uint8),
            "species": species,
        }


if __name__ == "__main__":
    # Run from ~/CEFFYL:  python -m dataloaders.synth_desc_dataset <data_root> <corres_root>
    import sys
    ds = SynthDesc_w_strides(corres_root=sys.argv[2], data_root=sys.argv[1], seq_len=2, strides=[1, 2, 3, 4, 5],
                             pointmap_type="original", limit_seqs=None)
    sample = next(iter(DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)))
    print({k: (tuple(v.shape), v.dtype) for k, v in sample.items()})
    ci = sample["canon_idx"]
    for b in range(ci.shape[0]):
        n_q = (sample["occup"][b, 0]).sum().item()
        n_match = (ci[b, 0] >= 0).sum().item()
        print(f"sample {b}: query points {n_q}, matched {n_match} ({100 * n_match / max(n_q, 1):.1f}%), "
              f"ids equal sets: {set(ci[b, 0][ci[b, 0] >= 0].tolist()) == set(ci[b, 1][ci[b, 1] >= 0].tolist())}")
