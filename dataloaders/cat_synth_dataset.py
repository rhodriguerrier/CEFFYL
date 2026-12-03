from torch.utils.data import DataLoader

from dataloaders.dog_synth_dataset import DogSynth_w_strides


class CatSynth_w_strides(DogSynth_w_strides):
    """Synthetic cat sequences (/projects/b5db/rhodri/cat_training/sequences_interp/<coat_type>/<cat>/seq_XXX/), identical
    format and behaviour to DogSynth_w_strides (striding, limit_seqs, occlusion / jitter / zoom augmentations,
    skip_penetrating via penetration.npz). 8 meshes, 7 coat types (brown_tabby x2, calico, silver_tabby, orange_tabby,
    sphynx, somali, black_cat), 1000 sequences x 120 frames.

    hold_out_cats: e.g. ["cat_06_sphynx"] or ["sphynx"]: sequences whose path contains any are excluded.

    Returns: canon [S, 518, 518, 4, 3] float32, occup [S, 518, 518, 4] bool, imgs [S, 518, 518, 3] uint8, masks [S, 518, 518] uint8 (0/1)
    """
    def __init__(
        self,
        data_root="/projects/b5db/rhodri/cat_training/sequences_interp",
        img_size=518,
        seq_len=2,
        pointmap_type="standardised",   # "standardised" (common cat rest pose / cube) or "original" (bind pose bbox)
        strides=[1],
        limit_seqs=None,
        add_occ_augs=False,
        add_jitter_augs=False,
        add_zoom_augs=False,
        skip_penetrating=False,
        hold_out_cats=None
    ):
        super().__init__(data_root=data_root, img_size=img_size, seq_len=seq_len, pointmap_type=pointmap_type,
                         strides=strides, limit_seqs=limit_seqs, add_occ_augs=add_occ_augs,
                         add_jitter_augs=add_jitter_augs, add_zoom_augs=add_zoom_augs,
                         skip_penetrating=skip_penetrating, hold_out_dogs=hold_out_cats)


if __name__ == "__main__":
    # Run from ~/CEFFYL:  python -m dataloaders.cat_synth_dataset
    ds = CatSynth_w_strides(seq_len=2, strides=[1, 2, 3, 4, 5], limit_seqs=1000)
    sample = next(iter(DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)))
    print({k: (tuple(v.shape), v.dtype) for k, v in sample.items()})
