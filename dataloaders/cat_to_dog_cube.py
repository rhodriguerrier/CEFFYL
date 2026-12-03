"""Map the synthetic-cat canonical points into the synthetic-dog canonical cube (the space the horses are mapped into by
dataloaders/varen_to_dog_cube.py), for either pointmap type.

Cats and dogs share the axes (x = the animal's left, y = up, z = forward) and the two pointmap types:
  original      the mesh bind pose, each axis bounding-box normalised to [-1, 1] per mesh. This is already the dog
                (and horse) convention, so the transform is the identity.
  standardised  the cat rest pose in the CAT template cube (landmark-aligned across cat meshes). Each cat mesh is fitted
                onto the DOG template with the same landmarks and per-axis least squares as the horses
                (varen_to_dog_cube.landmarks / fit_axis_affine). The template is the one stored in the horse transforms
                file, so horses and cats target exactly the same dog template.
One transform per cat mesh (all sequences of a mesh share its canonical space).

Run once (from ~/CEFFYL, CPU only):
  python -m dataloaders.cat_to_dog_cube
which saves dataloaders/cat_to_dog_cube.npz (meshes, scale_<type> (M,3), offset_<type> (M,3), landmarks, template,
residuals). CatSynthDogCube (dataloaders/horse_dog_cat_mix_dataset.py) reads it.
"""
import os
import glob
import argparse

import numpy as np

from dataloaders.varen_to_dog_cube import landmarks, fit_axis_affine, LANDMARKS, DEFAULT_TRANSFORMS, POINTMAP_TYPES

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CAT_TRANSFORMS = os.path.join(HERE, "cat_to_dog_cube.npz")


def cat_to_dog_cube(canon, scale, offset, occup=None):
    """canon [..., 3] cat canonical -> dog cube. Entries with occup == False are left at 0."""
    out = canon * scale + offset
    if occup is not None:
        out = out * occup[..., None]
    return out.astype(np.float32)


def load_cat_transforms(path=DEFAULT_CAT_TRANSFORMS, pointmap_type="standardised"):
    """{cat mesh name (e.g. cat_06_sphynx): (scale (3,), offset (3,))} for the pointmap type."""
    assert pointmap_type in POINTMAP_TYPES, pointmap_type
    d = np.load(path)
    return {str(n): (s, o) for n, s, o in zip(d["meshes"], d[f"scale_{pointmap_type}"], d[f"offset_{pointmap_type}"])}


if __name__ == "__main__":
    from dataloaders.dog_synth_dataset import _read_coo_npz
    parser = argparse.ArgumentParser("synthetic cat -> dog cube transforms")
    parser.add_argument("--cat_root", default="/projects/b5db/rhodri/cat_training/sequences_interp")
    parser.add_argument("--horse_transforms", default=DEFAULT_TRANSFORMS, help="holds the dog template")
    parser.add_argument("--seqs_per_cat", default=3, type=int)
    parser.add_argument("--frame_step", default=6, type=int)
    parser.add_argument("--out", default=DEFAULT_CAT_TRANSFORMS)
    args = parser.parse_args()

    template = np.load(args.horse_transforms)["template"]
    meshes, lms = [], []
    for cat in sorted(d for d in glob.glob(f"{args.cat_root}/*/*") if os.path.isdir(d)):
        pts = []
        for seq in sorted(glob.glob(f"{cat}/seq_*"))[:args.seqs_per_cat]:
            for f in sorted(glob.glob(f"{seq}/pointmaps_standardised/*.npz"))[::args.frame_step]:
                pm, m = _read_coo_npz(f)
                pts.append(pm[..., :3][m])
        meshes.append(os.path.basename(cat)); lms.append(landmarks(np.concatenate(pts)))
        print(f"  cat landmarks: {meshes[-1]}", flush=True)
    lms = np.array(lms)
    st = [fit_axis_affine(lm, template) for lm in lms]
    scale_st, offset_st = np.array([s for s, _ in st]), np.array([o for _, o in st])
    resid = np.abs(lms * scale_st[:, None] + offset_st[:, None] - template).mean((1, 2))
    resid_before = np.abs(lms - template).mean((1, 2))
    n = len(meshes)
    np.savez(args.out, meshes=np.array(meshes),
             scale_standardised=scale_st, offset_standardised=offset_st,
             scale_original=np.ones((n, 3), np.float32), offset_original=np.zeros((n, 3), np.float32),
             landmarks_cat=lms, template=template, landmark_names=np.array(LANDMARKS),
             residual_standardised=resid, residual_before=resid_before)
    print(f"saved {args.out}")
    for m, s, o, r0, r in zip(meshes, scale_st, offset_st, resid_before, resid):
        print(f"  {m:24s} scale {s.round(3)} offset {o.round(3)}  landmark residual {r0:.3f} -> {r:.3f}")
