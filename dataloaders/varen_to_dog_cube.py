"""Map VarenPoser (horse) canonical points into the synthetic-dog canonical cube, for either dog pointmap type.

The dog canonical (/projects/b5db/rhodri/dog_training/sequences_interp/*/*/seq_*/pointmaps_<type>) is a cube with
x = the dog's left, y = up, z = forward (nose towards +z). There are two types (scripts/make_pointmaps.py):
  original      the mesh bind pose, each axis bounding-box normalised to [-1, 1] per mesh (centre / half extent);
                nothing else is aligned between breeds
  standardised  a common rest pose, put in the cube with a per-axis scale + offset per mesh that maps its landmarks
                onto a common (mean-dog) template (scripts/standardise_rest.py)

The VarenPoser canonical (VAREN zero pose with the sample's own shape betas) is in VAREN units with x = forward,
y = the horse's left, z = up, and its size changes with the betas. For every VarenPoser sample:
  1. rotate into the dog axes: (x, y, z)_dog = (y, z, x)_horse (a proper rotation, so left stays left);
  2. per-axis scale + offset:
       original      the sample's own canonical bounding box -> [-1, 1] on each axis (as the dog meshes)
       standardised  least squares fit of the sample's landmarks onto the dog template (as the dog breeds)

The bounding box is taken over all canonical points (every layer) of every frame of the sample. Landmarks are computed
the same way for both species from such a point cloud: 4 feet (legs = bottom quarter of the height, split front/back by
2-means on z and left/right by the sign of x; each foot = the lowest 6% of the height within its leg), nose (front 2%
along z), and the midline top of the back and bottom of the belly, half way between the front and back legs. The dog
template is the mean over the 13 dog meshes (standardised pointmaps).

Run once (from ~/CEFFYL, CPU only) to write the per-sample transforms for both types:
  python -m dataloaders.varen_to_dog_cube --workers 48
which saves dataloaders/varen_to_dog_cube_keep_prob_0.1.npz (sample names, scale_<type> (N,3), offset_<type> (N,3),
landmarks, template, bounding boxes). VarenPoserDogCube (dataloaders/horse_dog_cat_mix_dataset.py) reads it.
"""
import os
import glob
import argparse
from multiprocessing import Pool

import numpy as np


POINTMAP_TYPES = ("original", "standardised")
LANDMARKS = ["paw_FL", "paw_FR", "paw_BL", "paw_BR", "nose", "back_mid", "belly_mid"]

# dog = horse @ R_HORSE_TO_DOG.T  ->  (x, y, z)_dog = (y, z, x)_horse
R_HORSE_TO_DOG = np.array([
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 0],
], dtype=np.float32)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRANSFORMS = os.path.join(HERE, "varen_to_dog_cube_keep_prob_0.1.npz")


def landmark_masks(P):
    """P [N, 3] canonical points in the dog axes (x left, y up, z forward). Returns {landmark name: bool mask [N]}."""
    lo, hi = P.min(0), P.max(0)
    ext = hi - lo
    out = {}

    # legs: bottom quarter of the height (below the belly), split into front / back by 2-means on z and left / right
    # by the sign of x; each foot is the bottom 6% (of the full height) of its own leg, so a raised foot is still found
    legs = P[:, 1] < lo[1] + 0.25 * ext[1]
    zs = P[legs, 2]
    c = np.array([zs.min(), zs.max()])
    for _ in range(20):
        a = np.abs(zs[:, None] - c[None]).argmin(1)
        c = np.array([zs[a == k].mean() for k in (0, 1)])
    z_split = c.mean()
    for name, front, left in [("paw_FL", True, True), ("paw_FR", True, False),
                              ("paw_BL", False, True), ("paw_BR", False, False)]:
        leg = legs & ((P[:, 2] > z_split) == front) & ((P[:, 0] > 0) == left)
        out[name] = leg & (P[:, 1] < P[leg, 1].min() + 0.06 * ext[1])

    # nose: front 2% along z
    out["nose"] = P[:, 2] > hi[2] - 0.02 * ext[2]

    # top of the back / bottom of the belly on the midline, half way between the front and back legs
    band = (np.abs(P[:, 2] - z_split) < 0.03 * ext[2]) & (np.abs(P[:, 0]) < 0.08 * ext[0])
    yb = P[band, 1]
    out["back_mid"] = band & (P[:, 1] > np.percentile(yb, 97))
    out["belly_mid"] = band & (P[:, 1] < np.percentile(yb, 3))
    return out


def landmarks(P):
    """[L, 3] landmark positions (order LANDMARKS) of the point cloud P [N, 3] (dog axes)."""
    masks = landmark_masks(P)
    return np.stack([P[masks[n]].mean(0) for n in LANDMARKS])


def fit_axis_affine(src, dst):
    """Per-axis least squares dst ~ src * scale + offset. src, dst [L, 3]. Returns scale (3,), offset (3,)."""
    sol = np.array([np.polyfit(src[:, a], dst[:, a], 1) for a in range(3)])
    return sol[:, 0].astype(np.float32), sol[:, 1].astype(np.float32)


def bbox_affine(lo, hi):
    """Per-axis scale + offset mapping the box [lo, hi] onto [-1, 1] (as the 'original' dog pointmaps)."""
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    return (1.0 / half).astype(np.float32), (-centre / half).astype(np.float32)


def horse_to_dog_cube(canon, scale, offset, occup=None):
    """canon [..., 3] VarenPoser canonical -> dog cube. Entries with occup == False are left at 0."""
    out = (canon @ R_HORSE_TO_DOG.T) * scale + offset
    if occup is not None:
        out = out * occup[..., None]
    return out.astype(np.float32)


def load_transforms(path=DEFAULT_TRANSFORMS, pointmap_type="standardised"):
    """{sample folder name: (scale (3,), offset (3,))} for the dog pointmap type (original / standardised)."""
    assert pointmap_type in POINTMAP_TYPES, pointmap_type
    d = np.load(path)
    return {str(n): (s, o) for n, s, o in zip(d["samples"], d[f"scale_{pointmap_type}"], d[f"offset_{pointmap_type}"])}


#################### precompute ####################

def dog_template(dog_root, seqs_per_dog=3, frame_step=6):
    """Mean landmarks over the dog meshes, from their standardised canonical pointmaps."""
    from dataloaders.dog_synth_dataset import _read_coo_npz
    per_dog = {}
    for dog in sorted(d for d in glob.glob(f"{dog_root}/*/*") if os.path.isdir(d)):
        pts = []
        for seq in sorted(glob.glob(f"{dog}/seq_*"))[:seqs_per_dog]:
            for f in sorted(glob.glob(f"{seq}/pointmaps_standardised/*.npz"))[::frame_step]:
                pm, m = _read_coo_npz(f)
                pts.append(pm[..., :3][m])
        if pts:
            per_dog[os.path.relpath(dog, dog_root)] = landmarks(np.concatenate(pts))
            print(f"  dog landmarks: {os.path.relpath(dog, dog_root)}", flush=True)
    return np.mean(list(per_dog.values()), 0), per_dog


def _horse_stats(job):
    """Landmarks and bounding box (dog axes, VAREN units) of one VarenPoser sample's canonical points."""
    folder, frame_step = job
    pts = []
    for f in sorted(glob.glob(f"{folder}/*.npz"))[::frame_step]:
        d = np.load(f, allow_pickle=True)
        pts.append(d["canon"][d["occup"]])
    P = np.concatenate(pts) @ R_HORSE_TO_DOG.T
    return os.path.basename(folder), landmarks(P), P.min(0), P.max(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("VarenPoser -> dog cube transforms")
    parser.add_argument("--horse_root", default="/projects/b5db/rhodri/equine4d_dataset")
    parser.add_argument("--keep_prob", default=0.1, type=float)
    parser.add_argument("--dog_root", default="/projects/b5db/rhodri/dog_training/sequences_interp")
    parser.add_argument("--frame_step", default=1, type=int, help="use every n-th frame of each horse sample")
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_path = args.out or os.path.join(HERE, f"varen_to_dog_cube_keep_prob_{args.keep_prob}.npz")

    template, per_dog = dog_template(args.dog_root)
    print("dog template (standardised cube units):")
    for n, t in zip(LANDMARKS, template):
        print(f"  {n:10s} {t.round(3)}")

    folders = sorted(glob.glob(f"{args.horse_root}/pointmaps_518_keep_prob_{args.keep_prob}/sample_*"))
    print(f"{len(folders)} VarenPoser samples")
    with Pool(args.workers) as pool:
        res = pool.map(_horse_stats, [(f, args.frame_step) for f in folders], chunksize=4)

    names = [r[0] for r in res]
    lms = np.array([r[1] for r in res])
    lo, hi = np.array([r[2] for r in res]), np.array([r[3] for r in res])
    out = {}
    # standardised: landmarks onto the dog template
    st = [fit_axis_affine(lm, template) for lm in lms]
    out["scale_standardised"], out["offset_standardised"] = np.array([s for s, _ in st]), np.array([o for _, o in st])
    resid = np.abs(lms * out["scale_standardised"][:, None] + out["offset_standardised"][:, None] - template).mean((1, 2))
    # original: own bounding box onto [-1, 1]
    bb = [bbox_affine(a, b) for a, b in zip(lo, hi)]
    out["scale_original"], out["offset_original"] = np.array([s for s, _ in bb]), np.array([o for _, o in bb])

    np.savez(out_path, samples=np.array(names), **out, landmarks_horse=lms, residual_standardised=resid,
             bbox_min=lo, bbox_max=hi, template=template, landmark_names=np.array(LANDMARKS),
             rotation=R_HORSE_TO_DOG, dog_names=np.array(list(per_dog)),
             dog_landmarks=np.array(list(per_dog.values())))
    print(f"saved {out_path}")
    for t in POINTMAP_TYPES:
        s, o = out[f"scale_{t}"], out[f"offset_{t}"]
        print(f"{t}: scale mean {s.mean(0).round(3)} (min {s.min(0).round(3)}, max {s.max(0).round(3)}), "
              f"horse extent in the cube: min {(lo * s + o).min(0).round(3)}, max {(hi * s + o).max(0).round(3)}")
    print(f"standardised landmark residual (cube units): mean {resid.mean():.3f}, max {resid.max():.3f}")
    worst = np.argsort(resid)[::-1][:5]
    print("largest residuals: " + ", ".join(f"{names[k]} {resid[k]:.3f}" for k in worst))
