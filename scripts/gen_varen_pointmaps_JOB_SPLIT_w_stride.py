import argparse
import os
import glob
import json
import tarfile
from pathlib import Path
import sys
from collections import defaultdict
import time

import numpy as np
import torch
from varen import VAREN
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from tqdm import tqdm
import trimesh
import trimesh.triangles as tri


def scale_K(K, old, new):
    K = K.copy().astype(np.float64)
    s = new / old

    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] *= s
    K[1, 2] *= s
    return K


#####################
def sample_pixels_masked(
    mask,
    keep_prob=0.25,
    generator=None,
    device=None
):
    mask = torch.as_tensor(mask, device=device)

    ys, xs = torch.where(mask)

    keep = torch.rand(
        len(xs),
        device=device,
        generator=generator
    ) < keep_prob

    xs = xs[keep]
    ys = ys[keep]

    full_idx = ys * mask.shape[1] + xs

    pix = torch.stack([
        xs,
        ys,
        torch.ones_like(xs)
    ], dim=1).float()

    return pix, xs, ys, full_idx


def generate_rays_from_pixels(pixels, K):
    K = torch.tensor(K, dtype=torch.float32, device=pixels.device)
    K_inv = torch.inverse(K)

    rays = (K_inv @ pixels.T).T
    rays = rays / (rays.norm(dim=1, keepdim=True) + 1e-8)

    origins = torch.zeros_like(rays)
    return origins, rays

def scatter_to_full(amodal_small, xx, yy, H, W, A):
    full = torch.zeros((H, W, A, 3), device=amodal_small.device)

    xs = xx.reshape(-1)
    ys = yy.reshape(-1)

    full[ys, xs] = amodal_small

    return full

def get_posed_pm_sampled(
    verts_cam,
    faces,
    K,
    H,
    W,
    mask,
    A=4,
    mesh_cache=None,
    keep_prob=0.25,
    seed_num=0
):

    if H != 256:
        K = scale_K(K, old=256, new=H)

    if mesh_cache is None:
        mesh_cache = trimesh.Trimesh(
            vertices=verts_cam,
            faces=faces,
            process=False,
            use_embree=True
        )
    else:
        mesh_cache.vertices = verts_cam

    mesh = mesh_cache

    # -------------------------
    # SAMPLE PIXELS
    # -------------------------
    g = torch.Generator(device="cpu")
    g.manual_seed(seed_num)
    pixels, xx, yy, full_idx = sample_pixels_masked(
        mask=mask,
        keep_prob=keep_prob,
        generator=g
    )

    ro, rd = generate_rays_from_pixels(pixels, K)

    ro = ro.numpy()
    rd = rd.numpy()

    # -------------------------
    # EMBREE ON REDUCED SET
    # -------------------------
    locations, ray_idx_sampled, face_idx = mesh.ray.intersects_location(
        ray_origins=ro,
        ray_directions=rd,
        multiple_hits=True
    )
    ray_idx_full = full_idx.numpy()[ray_idx_sampled]

    if len(locations) == 0:
        return None, None, None, None, mesh

    depths = np.linalg.norm(locations, axis=1)
    order = np.lexsort((depths, ray_idx_sampled))

    locations = locations[order]
    #ray_idx = ray_idx[order]
    ray_idx_sampled = ray_idx_sampled[order]
    ray_idx_full = ray_idx_full[order]
    face_idx = face_idx[order]

    # -------------------------
    # BUILD SMALL AMODAL
    # -------------------------
    N = H * W
    amodal_small = np.zeros((pixels.shape[0], A, 3), dtype=np.float32)

    change = np.diff(ray_idx_sampled, prepend=-1)
    starts = np.where(change != 0)[0]
    ends = np.append(starts[1:], len(ray_idx_sampled))

    for s, e in zip(starts, ends):
        r = ray_idx_sampled[s]
        n = min(A, e - s)
        amodal_small[r, :n] = locations[s:s+n]

    # -------------------------
    # SCATTER BACK TO FULL GRID
    # -------------------------
    amodal_small = torch.tensor(amodal_small)

    full = scatter_to_full(amodal_small, xx, yy, H, W, A)

    return full, locations, ray_idx_full, face_idx, mesh

######################

def get_canon_pm(global_orient_i, pose_i, shape_i, faces, locations, ray_idx, face_idx, mesh):
    with torch.no_grad():
        canon_out = model(
            global_orient=torch.zeros_like(global_orient_i),
            body_pose=torch.zeros_like(pose_i),
            betas=shape_i
        )

    canon_verts = canon_out.vertices[0].detach().cpu().numpy()

    tri_vertices = mesh.triangles[face_idx]

    bary = tri.points_to_barycentric(tri_vertices, locations)

    depths = np.linalg.norm(locations, axis=1)

    # FAST SORT (ray, depth)
    order = np.lexsort((depths, ray_idx))
    ray_idx = ray_idx[order]
    face_idx = face_idx[order]
    bary = bary[order]

    unique_rays, start_idx = np.unique(ray_idx, return_index=True)

    face_vertices = faces[face_idx]
    p0 = canon_verts[face_vertices[:, 0]]
    p1 = canon_verts[face_vertices[:, 1]]
    p2 = canon_verts[face_vertices[:, 2]]

    canon_points = (
        bary[:, 0:1] * p0 +
        bary[:, 1:2] * p1 +
        bary[:, 2:3] * p2
    )

    amodal_canon = np.zeros((len(locations), 0), dtype=np.float32)  # dummy not used

    amodal_canon = np.zeros((H * W, 4, 3), dtype=np.float32)

    face_id_map = np.zeros((H * W, A), dtype=np.int32)
    bary_map = np.zeros((H * W, A, 3), dtype=np.float32)

    for i in range(len(unique_rays)):
        r0 = start_idx[i]
        r1 = start_idx[i + 1] if i + 1 < len(unique_rays) else len(ray_idx)

        r = unique_rays[i]
        n = min(A, r1 - r0)

        amodal_canon[r, :n] = canon_points[r0:r0 + n]
        face_id_map[r, :n] = face_idx[r0:r0 + n]
        bary_map[r, :n] = bary[r0:r0 + n]

    return amodal_canon.reshape(H, W, 4, 3), face_id_map.reshape(H, W, 4), bary_map.reshape(H, W, 4, 3)


def load_metadata(tar_path):
    with tarfile.open(tar_path, "r:gz") as tar:
        json_member = next(
            m for m in tar.getmembers()
            if m.isfile() and m.name.endswith(".json")
        )
        with tar.extractfile(json_member) as f:
            metadata = json.load(f)
    return metadata


def load_mask(tar_path, frame_idx, img_size):
    with tarfile.open(tar_path, "r:gz") as tar:
        mask_member = next(
            m for m in tar.getmembers()
            if m.isfile() and m.name.endswith(f"mask.{str(frame_idx).zfill(4)}.png")
        )
        with tar.extractfile(mask_member) as f:
            mask = (np.array(Image.open(f).resize((img_size,img_size), Image.Resampling.NEAREST)) > 128)
    return mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset_root", default="/your/path/to/equine4d_dataset/videov4_tar")  # VarenPoser shard_*.tar.gz
    parser.add_argument("--varen_path", default="/your/path/to/varen_models/")  # VAREN model files (registration needed)
    parser.add_argument("--save_root", default="/your/path/to/equine4d_dataset")  # = --data_root of train_CEFFYL.py

    parser.add_argument("--img_size", default=518, type=int)
    parser.add_argument("--amodal_layers", default=4, type=int)
    parser.add_argument("--job_id", default=0, type=int)
    parser.add_argument("--num_jobs", default=20, type=int)  # 20 (as CEFFYL): shards 0-1159; the last 11 are held out
    parser.add_argument("--keep_prob", default=0.1, type=float)
    parser.add_argument("--stride", default=5, type=int)
    parser.add_argument("--subtract_depth", action="store_true")
    args = parser.parse_args()

    save_folder = f"{args.save_root}/pointmaps_{args.img_size}_keep_prob_{str(args.keep_prob)}" + ("_subtract_depth_True" if args.subtract_depth else "")  # folder name read by dataloaders/varen_poser_dataset.py

    H = W = args.img_size
    A = args.amodal_layers

    sample_paths = sorted(glob.glob(f"{args.dataset_root}/*.tar.gz"))

    num_jobs = args.num_jobs
    seqs_to_run = len(sample_paths) // num_jobs

    folder_start = (args.job_id * seqs_to_run)
    folder_end = (folder_start + seqs_to_run)
    sample_paths = sample_paths[folder_start:folder_end]

    model = VAREN(args.varen_path, use_muscle_deformations=True)

    print(f"### {args.keep_prob=} ###")
    print(f"Found {len(sample_paths)} sequences to process...")
    print(f"Processing samples {sample_paths[0]} -> {sample_paths[-1]} ({len(sample_paths)})...")

    for sample_idx, sample_path in enumerate(sample_paths):
        sample_num = sample_path.split("shard_")[-1].split(".tar")[0]

        folder_name = f"{save_folder}/sample_{sample_num}"
        os.makedirs(folder_name, exist_ok=True)

        meta = load_metadata(Path(sample_path))

        pose = np.array(meta["pose"])
        shape = np.array(meta["shape"])
        trans = np.array(meta["trans"])

        intrinsics = np.array(meta["K"])

        S = pose.shape[0]

        print(sample_path)
        for frame_idx in tqdm(range(0, S, args.stride)):

            if os.path.isfile(f"{folder_name}/{str(frame_idx).zfill(6)}.npz"):
                print(f"Skipping {folder_name}/{str(frame_idx).zfill(6)}.npz, already done...")
                continue

            mask = load_mask(Path(sample_path), frame_idx, args.img_size)
            
            K = intrinsics[frame_idx]

            global_orient_i = torch.tensor(pose[frame_idx, :3]).float().unsqueeze(0)
            pose_i = torch.tensor(pose[frame_idx, 3:]).float().unsqueeze(0)
            shape_i = torch.tensor(shape[frame_idx]).float().unsqueeze(0)
            trans_i = torch.tensor(trans[frame_idx]).float().unsqueeze(0)

            with torch.no_grad():
                output = model(
                    global_orient=global_orient_i,
                    body_pose=pose_i,
                    betas=shape_i
                )

            faces = model.faces
            vertices = output.vertices[0]
            verts_cam = (vertices + trans_i[0]).detach().cpu().numpy()
           
            posed_pm, locations, ray_idx, face_idx, posed_mesh = get_posed_pm_sampled(
                verts_cam,
                faces,
                K,
                H,
                W,
                mask,
                A=4,
                mesh_cache=None,
                keep_prob=args.keep_prob,
                seed_num=(hash((int(sample_num), frame_idx)) & 0xffffffff)
            )
            
            canon_pm, face_idx_map, bary_map = get_canon_pm(
                global_orient_i, pose_i, shape_i,
                faces, locations,
                ray_idx, face_idx, posed_mesh
            )

            occup_pm = (posed_pm.sum(axis=-1) != 0) 

            if args.subtract_depth:
                posed_pm = posed_pm - (trans_i[0][None, None, None, :] * occup_pm[..., None])

            np.savez_compressed(
                f"{save_folder}/sample_{sample_num}/{str(frame_idx).zfill(6)}.npz",
                canon=canon_pm,
                posed=posed_pm,
                occup=occup_pm,
                face_idx=face_idx_map,
                bary_map=bary_map
            )
