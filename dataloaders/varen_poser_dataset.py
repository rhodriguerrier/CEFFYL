import os
import glob
import json

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import ColorJitter
import numpy as np
from PIL import Image, ImageDraw
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

from collections import Counter, defaultdict, deque


################ canon_idx builder ################

###############################################################################
# Flatten sample while keeping original indices
###############################################################################

def flatten_sample(face_idx, bary_map, occupancy):
    """
    Converts a sample:

        face_idx : [H,W,A]
        bary_map : [H,W,A,3]
        occupancy: [H,W,A]

    into valid flattened points only.

    Returns
    -------
    face      : [N]
    bary      : [N,3]
    indices   : [N]   original flattened indices
    """
    valid = occupancy.reshape(-1) > 0
    face = face_idx.reshape(-1)[valid]
    bary = bary_map.reshape(-1,3)[valid]
    indices = np.where(valid)[0]
    return face, bary, indices

###############################################################################
# Face-only lookup
###############################################################################

def build_face_lookup(face):
    lookup = defaultdict(deque)
    for idx, f in enumerate(face):
        lookup[int(f)].append(idx)
    return lookup

###############################################################################
# Quantized face+bary lookup
###############################################################################

def compute_surface_keys(face, bary, resolution=32):
    qb = np.floor(bary * resolution).astype(np.int32)
    qb[:,0] = np.clip(qb[:,0], 0, resolution-1)
    qb[:,1] = np.clip(qb[:,1], 0, resolution-1)
    keys = (
        (face.astype(np.int64) << 16)
        |
        (qb[:,0] << 8)
        |
        qb[:,1]
    )
    return keys, qb


def build_surface_lookup(keys):
    lookup = defaultdict(deque)
    for idx, k in enumerate(keys):
        lookup[int(k)].append(idx)
    return lookup

###############################################################################
# Main correspondence function
###############################################################################

def compute_canon_idx(
    face_idx_A,
    bary_map_A,
    occupancy_A,
    face_idx_B,
    bary_map_B,
    occupancy_B,
    mode="quantized",
    resolution=32,
    neighbour_bins=True,
):
    """
    Computes shared canonical correspondence IDs.

    Returns
    -------
    canon_idx : [2,H,W,A] int32

        Same integer means correspondence.

        -1 means no correspondence.
    """
    H, W, A = face_idx_A.shape
    ###########################################################################
    # Flatten valid points
    ###########################################################################
    faceA, baryA, originalA = flatten_sample(
        face_idx_A,
        bary_map_A,
        occupancy_A,
    )
    faceB, baryB, originalB = flatten_sample(
        face_idx_B,
        bary_map_B,
        occupancy_B,
    )
    ###########################################################################
    # Storage for IDs
    ###########################################################################
    idsA = np.full(
        len(faceA),
        -1,
        dtype=np.int32,
    )
    idsB = np.full(
        len(faceB),
        -1,
        dtype=np.int32,
    )
    ###########################################################################
    # FACE MODE
    ###########################################################################
    if mode == "face":
        lookup = build_face_lookup(faceB)
        next_id = 0
        for i, f in enumerate(faceA):
            candidates = lookup.get(int(f))
            if candidates is None or len(candidates) == 0:
                continue
            j = candidates.popleft()
            idsA[i] = next_id
            idsB[j] = next_id
            next_id += 1
    ###########################################################################
    # QUANTIZED MODE
    ###########################################################################
    elif mode == "quantized":
        keysB, _ = compute_surface_keys(
            faceB,
            baryB,
            resolution,
        )
        lookup = build_surface_lookup(keysB)
        _, qbA = compute_surface_keys(
            faceA,
            baryA,
            resolution,
        )
        next_id = 0
        for i, (face, q) in enumerate(zip(faceA, qbA)):
            q0, q1 = q[0], q[1]
            found = False
            if neighbour_bins:
                for dx in (-1,0,1):
                    if found:
                        break

                    for dy in (-1,0,1):
                        x = q0 + dx
                        y = q1 + dy
                        if x < 0 or x >= resolution:
                            continue
                        if y < 0 or y >= resolution:
                            continue
                        key = (
                            (int(face) << 16)
                            |
                            (x << 8)
                            |
                            y
                        )
                        candidates = lookup.get(key)
                        if candidates is None or len(candidates) == 0:
                            continue

                        j = candidates.popleft()
                        idsA[i] = next_id
                        idsB[j] = next_id
                        next_id += 1
                        found = True
                        break
            else:
                key = (
                    (int(face) << 16)
                    |
                    (q0 << 8)
                    |
                    q1
                )
                candidates = lookup.get(key)
                if candidates is not None and len(candidates):
                    j = candidates.popleft()

                    idsA[i] = next_id
                    idsB[j] = next_id
                    next_id += 1
    else:
        raise ValueError(
            "mode must be 'face' or 'quantized'"
        )
    ###########################################################################
    # Scatter IDs back into original H,W,A layout
    ###########################################################################
    canon_idx = np.full(
        (2,H,W,A),
        -1,
        dtype=np.int32,
    )
    flatA = canon_idx[0].reshape(-1)
    flatB = canon_idx[1].reshape(-1)
    flatA[originalA] = idsA
    flatB[originalB] = idsB
    return canon_idx

###################################################


def print_stride_stats(samples, title=""):
    strides = [s["stride"] for s in samples]
    c = Counter(strides)

    print(f"\n[{title}] stride counts:")
    for k in sorted(c.keys()):
        print(f"  stride {k}: {c[k]}")


########################
def eraser_aug(img, mask, eraser_bounds, eraser_max, H, W):
    mask_y, mask_x = np.where(mask == 1)
    for _ in range(np.random.randint(1, eraser_max + 1)):
        xc = mask_x[np.random.randint(0, len(mask_x))]
        yc = mask_y[np.random.randint(0, len(mask_y))]
        dx = np.random.randint(eraser_bounds[0], eraser_bounds[1])
        dy = np.random.randint(eraser_bounds[0], eraser_bounds[1])
        x0 = np.clip(xc - dx / 2, 0, W - 1).round().astype(np.int32)
        x1 = np.clip(xc + dx / 2, 0, W - 1).round().astype(np.int32)
        y0 = np.clip(yc - dy / 2, 0, H - 1).round().astype(np.int32)
        y1 = np.clip(yc + dy / 2, 0, H - 1).round().astype(np.int32)
        mean_color = np.mean(
            img[y0:y1, x0:x1, :].reshape(-1, 3), axis=0
        )
        img[y0:y1, x0:x1, :] = mean_color
        
    return img


def replacer_aug(img, img_alt, mask, replacer_bounds, replacer_max, H, W):   
    mask_y, mask_x = np.where(mask == 1)
    for _ in range(np.random.randint(1, replacer_max + 1)):
        xc = mask_x[np.random.randint(0, len(mask_x))]
        yc = mask_y[np.random.randint(0, len(mask_y))]
        dx = np.random.randint(replacer_bounds[0], replacer_bounds[1])
        dy = np.random.randint(replacer_bounds[0], replacer_bounds[1])
        x0 = np.clip(xc - dx / 2, 0, W - 1).round().astype(np.int32)
        x1 = np.clip(xc + dx / 2, 0, W - 1).round().astype(np.int32)
        y0 = np.clip(yc - dy / 2, 0, H - 1).round().astype(np.int32)
        y1 = np.clip(yc + dy / 2, 0, H - 1).round().astype(np.int32)

        wid = x1 - x0
        hei = y1 - y0
        y00 = np.random.randint(0, H - hei)
        x00 = np.random.randint(0, W - wid)

        rep = img_alt[y00 : y00 + hei, x00 : x00 + wid, :]
        img[y0:y1, x0:x1, :] = rep

    return img
########################

#########################
def warp_trans(arr, dx, dy, interp, fill=0):
    """
    arr: [H,W,C]
    """
    H, W = arr.shape[:2]
    M = np.float32([
        [1, 0, dx],
        [0, 1, dy]
    ])
    return cv2.warpAffine(
        arr,
        M,
        (W, H),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill
    )

def jitter_crop_aug(img, mask, canon, occup, dx, dy, H, W):
    background = img.copy()
    background[mask] = 0

    background_new = cv2.inpaint(
        background.astype(np.uint8),
        mask.astype(np.uint8) * 255,
        inpaintRadius=5,
        flags=cv2.INPAINT_TELEA
    )

    foreground = np.zeros_like(img)
    foreground[mask] = img[mask]

    M = np.float32([
        [1, 0, dx],
        [0, 1, dy]
    ])

    foreground_move = cv2.warpAffine(
        foreground,
        M,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask_move = cv2.warpAffine(
        mask.astype(np.uint8),
        M,
        (W, H),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)

    img_move = background_new.copy()
    img_move[mask_move] = foreground_move[mask_move]

    # Adjust canon
    canon_move = warp_trans(
        canon.reshape(H,W,-1),
        dx, dy,
        cv2.INTER_LINEAR,
        fill=0
    ).reshape(H,W,4,3)

    # Adjust occup
    occup_move = warp_trans(
        occup.astype(np.float32),
        dx, dy,
        cv2.INTER_NEAREST,
        fill=0
    ).astype(bool)

    return img_move, mask_move, canon_move, occup_move


def zoom_crop_aug(img, mask, canon, occup, scale, H, W):
    """
    Zoom in/out around the image centre.

    scale > 1 : zoom in (tighter crop)
    scale < 1 : zoom out (more background)
    """

    # -------------------------------------------------
    # 1. Create background without horse
    # -------------------------------------------------
    background = img.copy()
    background[mask] = 0

    # Check if we need inpainting.
    # If the background contains holes (horse removed),
    # fill them.
    background_new = cv2.inpaint(
        background.astype(np.uint8),
        mask.astype(np.uint8) * 255,
        inpaintRadius=5,
        flags=cv2.INPAINT_TELEA
    )



    # -------------------------------------------------
    # 2. Extract foreground horse
    # -------------------------------------------------
    foreground = np.zeros_like(img)
    foreground[mask] = img[mask]


    # -------------------------------------------------
    # 3. Apply centred scaling
    # -------------------------------------------------
    cx, cy = W / 2, H / 2

    M = np.float32([
        [scale, 0, cx * (1 - scale)],
        [0, scale, cy * (1 - scale)]
    ])


    foreground_zoom = cv2.warpAffine(
        foreground,
        M,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    mask_zoom = cv2.warpAffine(
        mask.astype(np.uint8),
        M,
        (W, H),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


    # -------------------------------------------------
    # 4. Composite
    # -------------------------------------------------
    img_zoom = background_new.copy()
    img_zoom[mask_zoom] = foreground_zoom[mask_zoom]


    # -------------------------------------------------
    # 5. Warp pointmaps
    # -------------------------------------------------
    canon_zoom = cv2.warpAffine(
        canon.reshape(H,W,-1),
        M,
        (W,H),
        #flags=cv2.INTER_LINEAR,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).reshape(H,W,4,3)


    occup_zoom = cv2.warpAffine(
        occup.astype(np.float32),
        M,
        (W,H),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    canon_zoom[occup_zoom == 0] = 0


    return img_zoom, mask_zoom, canon_zoom, occup_zoom
#########################


class VarenPoser_w_strides(Dataset):
    def __init__(
        self,
        data_root="/projects/u6ev/rhodri/equine4d_dataset",
        img_size=518,
        seq_len=8,
        keep_prob=0.1,
        filter_by_prob=None,
        strides=[1],
        limit_seqs=None,
        add_occ_augs=False,
        add_jitter_augs=False,
        add_zoom_augs=False,
        return_canon_maps=False,
        corres_mode="quantized",
        hold_out_horse_ids=None
    ):
        self.data_root = data_root
        self.img_size = img_size
        self.seq_len = seq_len

        #seq_folders = sorted(glob.glob(f"{self.data_root}/pointmaps_518_keep_prob_0.1/*"))
        self.keep_prob = keep_prob
        self.filter_by_prob = filter_by_prob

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

        # canon_idx correspondences
        self.return_canon_maps = return_canon_maps
        self.corres_mode = corres_mode

        seq_folders = sorted(glob.glob(f"{self.data_root}/pointmaps_518_keep_prob_{keep_prob if filter_by_prob is None else filter_by_prob}/*"))
        #print(f"{self.data_root}/pointmaps_518_keep_prob_{keep_prob if filter_by_prob is None else filter_by_prob}/*")
        #print(seq_folders)
        print(f"Found {len(seq_folders)} samples folders...")

        # Exclude certain PFERD horse ids for fair evaluation
        if hold_out_horse_ids is not None:
            print(f"Filtering out the following horse IDs -> {hold_out_horse_ids}")
            seq_folders_new = []
            for seq_path in tqdm(seq_folders):
                folder_number = str(int(seq_path.split("sample_")[-1])).zfill(6)
                json_path = glob.glob(f"{self.data_root}/videov4_tar/sample_{folder_number}/*.json")[0]
                with open(json_path, "r") as f:
                    meta = json.load(f)
                    sequence_id = meta["sequence_id"]

                hold_out_horse = False
                for horse_id in hold_out_horse_ids:
                    if horse_id in sequence_id:
                        hold_out_horse = True
                        break

                if not hold_out_horse:
                    seq_folders_new.append(seq_path)

            seq_folders = seq_folders_new
            print(f"Found {len(seq_folders)} sample folders, after holding out horse_ids={hold_out_horse_ids}")
        ####################################################

        self.samples = []
        for seq_folder in tqdm(seq_folders): 
            folder_name = seq_folder.split("/")[-1]
            folder_number = str(int(folder_name.split("_")[-1])).zfill(6) # Because number of 0s different in folders

            pointmap_files = np.array(sorted(glob.glob(f"{seq_folder}/*.npz")))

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
                pointmap_paths = pointmap_files[seq_ids]

                # Added this as we have less frames with keep_prob=0.25 and want comparison
                if self.filter_by_prob is not None and self.filter_by_prob != self.keep_prob:
                    filtered_pointmap_paths = []
                    for path_idx, pointmap_path in enumerate(pointmap_paths):
                        pointmap_filename = pointmap_path.split(f"keep_prob_{self.filter_by_prob}/")[-1]
                        pointmap_path = f"{self.data_root}/pointmaps_518_keep_prob_{self.keep_prob}/{pointmap_filename}"
                        if os.path.isfile(pointmap_path):
                            filtered_pointmap_paths.append(pointmap_path)
                else:
                    filtered_pointmap_paths = pointmap_paths

                if len(filtered_pointmap_paths) != seq_len:
                    continue

                img_mask_root = f"{self.data_root}/videov4_tar/sample_{folder_number}"
                sample_id = glob.glob(f"{img_mask_root}/*json")[0].split("/")[-1].split("_")[0]
                img_paths = []
                mask_paths = []
                for pointmap_path in filtered_pointmap_paths:
                    pointmap_frame_idx = str(int(pointmap_path.split("/")[-1].split(".npz")[0])).zfill(4)
                    img_paths.append(f"{img_mask_root}/{sample_id}_0000.{pointmap_frame_idx}.jpg")
                    mask_paths.append(f"{img_mask_root}/{sample_id}_0000.mask.{pointmap_frame_idx}.png")

                self.samples.append({
                    "pointmap_paths": filtered_pointmap_paths,
                    "img_paths": img_paths,
                    "mask_paths": mask_paths,
                    "stride": int(seq_ids[1] - seq_ids[0])
                })
        print(f"Found {len(self.samples)} unique samples of {seq_len=} for {strides=}")

        if limit_seqs is not None:
            num_before = len(self.samples)

            print_stride_stats(self.samples, title="BEFORE limit_seqs")

            samples = self.samples

            # extract stride per sample
            strides_arr = np.array([s["stride"] for s in samples], dtype=np.float32)

            # MASt3R-like idea: prefer larger strides
            # (you can tune exponent; 1.0 = linear, >1 = stronger bias)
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

    def __getitem__(self, index):
        sample_info = self.samples[index]

        canons, occups = [], []
        face_idx_ls, bary_map_ls = [], []
        imgs, masks = [], []
        for i in range(self.seq_len):
            pointmap_path = sample_info["pointmap_paths"][i]
 
            pointmaps = np.load(pointmap_path, allow_pickle=True)
            canon = pointmaps["canon"]
            occup = pointmaps["occup"]
            # canon, posed, occup, face_idx, bary_map
            #canons.append(pointmaps["canon"])
            #occups.append(pointmaps["occup"])

            if self.return_canon_maps:
                face_idx_ls.append(pointmaps["face_idx"])
                bary_map_ls.append(pointmaps["bary_map"])

            mask = (np.array(Image.open(
                sample_info["mask_paths"][i]
            ).resize((self.img_size, self.img_size), Image.Resampling.NEAREST)) > 128)
            #masks.append(mask)

            img = np.array(Image.open(
                sample_info["img_paths"][i]
            ).resize((self.img_size, self.img_size), Image.Resampling.LANCZOS))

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
                img_alt = Image.open(
                    self.samples[alt_sample_id]["img_paths"][0]
                ).resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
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
                #print(f"Adding jitter aug...")
                img, mask, canon, occup = jitter_crop_aug(
                    img, mask, canon, occup,
                    dx=np.random.randint(-32, 32),
                    dy=np.random.randint(-32, 32),
                    H=518, W=518
                )

            if self.add_zoom_augs and np.random.rand() < self.zoom_prob:
                #print("Adding zoom aug...")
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

        canons = np.stack(canons, axis=0)   # [S, H, W, A, 3]
        occups = np.stack(occups, axis=0)   # [S, H, W, A]
        imgs = np.stack(imgs, axis=0)       # [S, H, W, 3]
        masks = np.stack(masks, axis=0)     # [S, H, W]
        #print(f"{canons.shape=}, {canons.dtype=}")
        #print(f"{occups.shape=}, {occups.dtype=}")

        return_dict = {
            "canon": canons,
            "occup": occups,
            "imgs": imgs,
            "masks": masks
        }

        if self.return_canon_maps:
            # TODO - this only handles seq_len=2
            # TODO - this does not include jitter augs
            canon_idx = compute_canon_idx(
                face_idx_ls[0],
                bary_map_ls[0],
                occups[0],
                face_idx_ls[1],
                bary_map_ls[1],
                occups[1],
                mode=self.corres_mode,
                resolution=32,
                neighbour_bins=True
            )
            return_dict["canon_idx"] = canon_idx

        return return_dict


class VarenPoser_w_pointmaps(Dataset):
    def __init__(
        self,
        data_root="/projects/u6ev/rhodri/equine4d_dataset",
        img_size=518,
        seq_len=8,
        keep_prob=0.1,
        filter_by_prob=None,
        return_posed_pms=False,
        subtract_depth=False
    ):
        self.data_root = data_root
        self.img_size = img_size
        self.seq_len = seq_len

        #seq_folders = sorted(glob.glob(f"{self.data_root}/pointmaps_518_keep_prob_0.1/*"))
        self.keep_prob = keep_prob
        self.filter_by_prob = filter_by_prob
        self.return_posed_pms = return_posed_pms
        self.subtract_depth = subtract_depth

        seq_folders = sorted(glob.glob(f"{self.data_root}/pointmaps_518_keep_prob_{keep_prob if filter_by_prob is None else filter_by_prob}/*"))

        self.samples = []
        for seq_folder in tqdm(seq_folders):
            folder_name = seq_folder.split("/")[-1]
            folder_number = str(int(folder_name.split("_")[-1])).zfill(6) # Because number of 0s different in folders

            img_mask_root = f"{self.data_root}/videov4_tar/sample_{folder_number}"
            meta_path = glob.glob(f"{img_mask_root}/*.json")[0]
            with open(meta_path, "r") as f:
                metadata = json.load(f)
                trans_i = np.array(metadata["trans"])

            sample_id = meta_path.split("/")[-1].split("_")[0]

            pointmap_files = sorted(glob.glob(f"{seq_folder}/*.npz"))

            for i in range(0, len(pointmap_files), seq_len):
                pointmap_paths = pointmap_files[i:(i+seq_len)]

                # Added this as we have less frames with keep_prob=0.25 and want comparison
                if self.filter_by_prob is not None and self.filter_by_prob != self.keep_prob:
                    filtered_pointmap_paths = []
                    for path_idx, pointmap_path in enumerate(pointmap_paths):
                        pointmap_filename = pointmap_path.split(f"keep_prob_{self.filter_by_prob}/")[-1]
                        pointmap_path = f"{self.data_root}/pointmaps_518_keep_prob_{self.keep_prob}/{pointmap_filename}"
                        if os.path.isfile(pointmap_path):
                            filtered_pointmap_paths.append(pointmap_path)
                else:
                    filtered_pointmap_paths = pointmap_paths

                if len(filtered_pointmap_paths) != seq_len:
                    continue

                #img_mask_root = f"{self.data_root}/videov4_tar/sample_{folder_number}"
                #sample_id = glob.glob(f"{img_mask_root}/*json")[0].split("/")[-1].split("_")[0]
                img_paths = []
                mask_paths = []
                trans_i_ls = []
                for pointmap_path in filtered_pointmap_paths:
                    pointmap_frame_idx = str(int(pointmap_path.split("/")[-1].split(".npz")[0])).zfill(4)
                    img_paths.append(f"{img_mask_root}/{sample_id}_0000.{pointmap_frame_idx}.jpg")
                    mask_paths.append(f"{img_mask_root}/{sample_id}_0000.mask.{pointmap_frame_idx}.png")
                    # Record trans_i if we want to subtract 
                    trans_i_ls.append(trans_i[int(pointmap_frame_idx)])

                self.samples.append({
                    "pointmap_paths": filtered_pointmap_paths,
                    "img_paths": img_paths,
                    "mask_paths": mask_paths,
                    "trans_i_ls": trans_i_ls
                })

        print(f"Found {len(self.samples)} unique samples of {seq_len=}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_info = self.samples[index]
        #print(sample_info)

        canons, poses, occups = [], [], []
        imgs, masks = [], []
        for i in range(self.seq_len):
            pointmap_path = sample_info["pointmap_paths"][i]

            #print(f"Original -> {pointmap_path}")
            #if self.filter_by_prob is not None and self.filter_by_prob != self.keep_prob:
            #    pointmap_filename = pointmap_path.split(f"keep_prob_{self.filter_by_prob}/")[-1]
            #    pointmap_path = f"{self.data_root}/pointmaps_518_keep_prob_{self.keep_prob}/{pointmap_filename}"
            #    #print(f"New -> {pointmap_path}")

            pointmaps = np.load(pointmap_path, allow_pickle=True)
            # canon, posed, occup, face_idx, bary_map
            canons.append(pointmaps["canon"])
            occups.append(pointmaps["occup"])
            if self.return_posed_pms:
                temp_posed_pm = pointmaps["posed"]
                if self.subtract_depth:
                    temp_posed_pm = pointmaps["posed"] - (sample_info["trans_i_ls"][i][None, None, None, :] * pointmaps["occup"][..., None])
                poses.append(temp_posed_pm)

            img = np.array(Image.open(
                sample_info["img_paths"][i]
            ).resize((self.img_size, self.img_size), Image.Resampling.LANCZOS))
            imgs.append(img)

            mask = (np.array(Image.open(
                sample_info["mask_paths"][i]
            ).resize((self.img_size, self.img_size), Image.Resampling.NEAREST)) > 128)
            masks.append(mask)

        canons = np.stack(canons, axis=0)   # [S, H, W, A, 3]
        occups = np.stack(occups, axis=0)   # [S, H, W, A]
        imgs = np.stack(imgs, axis=0)       # [S, H, W, 3]
        masks = np.stack(masks, axis=0)     # [S, H, W]

        return_dict = {
            "canon": canons,
            "occup": occups,
            "imgs": imgs,
            "masks": masks
        }

        if self.return_posed_pms:
            return_dict["posed"] = np.stack(poses, axis=0)

        return return_dict


class VarenPoser(Dataset):
    def __init__(
        self,
        data_root="/projects/u6ev/rhodri/equine4d_dataset/videov4_tar",
        img_size=518,
        seq_len=12,
        limit_seqs=10000
    ):
        self.data_root = data_root
        self.img_size = img_size
        self.seq_len = seq_len

        print(self.data_root)
        seq_folders = sorted([
            p.split("/")[-1]
            for p in glob.glob(f"{self.data_root}/*")
            if "." not in p
        ])

        self.samples = []
        for seq_folder_idx, seq_folder in tqdm(enumerate(seq_folders)):
            if seq_folder_idx > 250:
                continue
            json_file = glob.glob(f"{self.data_root}/{seq_folder}/*.json")[0]
            # 00000126_0000.meta.json
            sample_id = json_file.split("/")[-1].split("_")[0]
            with open(json_file, "r") as f:
                meta = json.load(f)
            all_points = np.array(meta["keypoint_2d"])
 
            for i in range(0, 600, seq_len):
                # Filter for those visible in first frame
                points_w_vis = all_points[i:(i+seq_len)]
                vis_0 = (points_w_vis[0,:,2] == 1)
                points_w_vis = points_w_vis[:, vis_0]
                
                # Filter for those points always in the frame
                x = points_w_vis[..., 0]
                y = points_w_vis[..., 1]
                inside = (
                    (x >= 0) & (x < 256) &
                    (y >= 0) & (y < 256)
                )
                valid_tracks = np.all(inside, axis=0)

                points_w_vis = points_w_vis[:, valid_tracks]

                if points_w_vis.shape[1] > 10:
                    self.samples.append({
                        "folder_name": seq_folder,
                        "start_idx": i,
                        "points_2d": points_w_vis[:,:,:2],
                        "visibs": points_w_vis[:,:,2],
                        "sample_id": sample_id
                    })
 
        print(f"Samples with {seq_len=} -> {len(self.samples)}")

        if limit_seqs is not None:
            self.samples = np.array(self.samples)
            rand_perm = np.random.permutation(len(self.samples))[:limit_seqs]
            self.samples = self.samples[rand_perm]

        print(f"Samples after filtering = {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_info = self.samples[index]
        folder_name = sample_info["folder_name"]
        sample_id = sample_info["sample_id"]
        sample_num = int(folder_name.split("sample_")[-1]) + 1
        start_idx = sample_info["start_idx"]

        rgbs = []
        masks = []
        for i in range(start_idx, start_idx+self.seq_len):
            # 00000001_0000.0003.jpg
            rgb = np.array(Image.open(
                f"{self.data_root}/{folder_name}/{sample_id}_0000.{str(i).zfill(4)}.jpg"
            ).resize((self.img_size, self.img_size), Image.Resampling.LANCZOS))
            rgbs.append(rgb)

            mask = (np.array(Image.open(
                f"{self.data_root}/{folder_name}/{sample_id}_0000.mask.{str(i).zfill(4)}.png"
            ).resize((self.img_size, self.img_size), Image.Resampling.NEAREST)) > 128)
            masks.append(mask)

        rgbs = np.stack(rgbs, axis=0)
        masks = np.stack(masks, axis=0)

        points_2d = sample_info["points_2d"]
        points_2d[:,:,0] *= (self.img_size / 256)
        points_2d[:,:,1] *= (self.img_size / 256)

        visibs = sample_info["visibs"]

        return {
            "rgbs": rgbs,
            "masks": masks,
            "points_2d": points_2d,
            "visibs": visibs
        }


if __name__ == "__main__":
    train_dataset = VarenPoser_w_strides(
        data_root="/projects/u6ev/rhodri/equine4d_dataset",
        img_size=518,
        seq_len=2,
        keep_prob=0.1,
        strides=[1,2,3,4,5],
        limit_seqs=100000,
        add_occ_augs=False,
        add_jitter_augs=False,
        add_zoom_augs=False,
        hold_out_horse_ids=["ID_5"]
    )
    sys.exit(0)

    #train_dataset = VarenPoser_w_strides(
    #    data_root="/projects/u6ev/rhodri/equine4d_dataset",
    #    img_size=518,
    #    seq_len=2,
    #    keep_prob=0.1,
    #    strides=[1],
    #    limit_seqs=10000,
    #    add_occ_augs=False,
    #    add_jitter_augs=True,
    #    add_zoom_augs=False,
        #return_canon_maps=True,
        #corres_mode="face"
    #)

    dataloader = DataLoader(train_dataset, batch_size=12, shuffle=False)

    for sample_idx, sample in enumerate(dataloader):  
        canon = sample["canon"].float()                         # [B, S, H, W, 4, 3]
        #canon_idx = sample["canon_idx"].long()                  # [B, S, H, W, 4]
        occup_gt = sample["occup"].float()                      # [B, S, H, W, 4]
        imgs = sample["imgs"].permute(0,1,4,2,3).float()        # [B, S, 3, H, W]
        masks = sample["masks"].float()                         # [B, S, H, W]

        print(canon.shape, occup_gt.shape, imgs.shape, masks.shape)
        continue
        # torch.Size([1, 2, 518, 518, 4, 3]) torch.Size([1, 2, 518, 518, 4]) torch.Size([1, 2, 3, 518, 518]) torch.Size([1, 2, 518, 518])

        fig = plt.figure()
        axs0 = fig.add_subplot(3, 2, 1)
        axs1 = fig.add_subplot(3, 2, 2)
        axs2 = fig.add_subplot(3, 2, 3)
        axs3 = fig.add_subplot(3, 2, 4)
        axs4 = fig.add_subplot(3, 2, 5, projection="3d")
        axs5 = fig.add_subplot(3, 2, 6, projection="3d")

        # Images
        axs0.imshow(imgs[0,0].permute(1,2,0).detach().cpu().numpy().astype(np.uint8))
        axs1.imshow(imgs[0,1].permute(1,2,0).detach().cpu().numpy().astype(np.uint8))

        # Masks
        axs2.imshow(masks[0,0].detach().cpu().numpy().astype(np.uint8))
        axs3.imshow(masks[0,1].detach().cpu().numpy().astype(np.uint8))

        # Canons
        canon0 = canon[0,0].detach().cpu().numpy()
        occup0 = occup_gt[0,0].detach().cpu().numpy()
        print(canon0.shape, occup0.shape)
        canon0_val = canon0[occup0.astype(bool)]
        canon0_val = canon0_val[np.random.permutation(canon0_val.shape[0])[:5000]]
        print(canon0_val.shape)

        canon1 = canon[0,1].detach().cpu().numpy()
        occup1 = occup_gt[0,1].detach().cpu().numpy()
        canon1_val = canon1[occup1.astype(bool)]
        rand_perm = np.random.permutation(canon1_val.shape[0])[:2500]
        canon1_val = canon1_val[rand_perm]

        axs4.scatter(canon0_val[:,0], canon0_val[:,1], canon0_val[:,2], s=0.5, c=(0.0,0.0,1.0,0.2))
        axs5.scatter(canon1_val[:,0], canon1_val[:,1], canon1_val[:,2], s=0.5, c=(0.0,0.0,1.0,0.2))

        plt.show()

        if sample_idx == 5:
            break

        continue

        # jitter augmentation
        img0 = imgs[0, 0].permute(1,2,0).detach().cpu().numpy() # [H,W,3]
        mask0 = masks[0,0].detach().cpu().numpy().astype(bool) # [H,W]
        print(img0.shape, mask0.shape, mask0.dtype)

        background = img0.copy()
        background[mask0] = 0
        background_new = cv2.inpaint(
            background.astype(np.uint8),
            mask0.astype(np.uint8) * 255,
            inpaintRadius=25,
            flags=cv2.INPAINT_TELEA
        )

        foreground = np.zeros_like(img0)
        foreground[mask0] = img0[mask0]

        print(background.shape, foreground.shape)

        dx, dy = 100, 100
        M = np.float32([
            [1, 0, dx],
            [0, 1, dy]
        ])
        H, W = 518, 518
        foreground_move = cv2.warpAffine(
            foreground,
            M,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        mask0_move = cv2.warpAffine(
            mask0.astype(np.uint8),
            M,
            (W, H),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)

        img0_move = background_new.copy()
        img0_move[mask0_move] = foreground_move[mask0_move]

        # Adjust canon
        canon0 = canon[0,0].detach().cpu().numpy()
        canon0_move = warp_trans(
            canon0.reshape(518,518,-1),
            dx, dy,
            cv2.INTER_LINEAR,
            fill=0
        ).reshape(518,518,4,3)

        # Adjust occup
        occup0 = occup_gt[0,0].detach().cpu().numpy()
        occup0_move = warp_trans(
            occup0,
            dx, dy,
            cv2.INTER_NEAREST,
            fill=0
        )
        print(occup0.shape, occup0_move.shape)

        # Get canon valids for visualisations
        print(canon0.shape, canon0_move.shape)
        canon0_val = canon0[occup0.astype(bool)]
        rand_perm = np.random.permutation(canon0_val.shape[0])[:2500]
        canon0_val = canon0_val[rand_perm]

        canon0_move_val = canon0_move[occup0_move.astype(bool)]
        rand_perm = np.random.permutation(canon0_move_val.shape[0])[:2500]
        canon0_move_val = canon0_move_val[rand_perm]

        print(canon0_val.shape, canon0_move_val.shape)

        # Adjust canon_idx
        #canon_idx0 = canon_idx[0,0].detach().cpu().numpy()
        #canon_idx0_move = warp_trans(
        #    canon_idx0,
        #    dx, dy,
        #    cv2.INTER_NEAREST,
        #    fill=-1
        #)

        fig = plt.figure()
        axs0 = fig.add_subplot(3, 2, 1)
        axs1 = fig.add_subplot(3, 2, 2)
        axs2 = fig.add_subplot(3, 2, 3)
        axs3 = fig.add_subplot(3, 2, 4)
        axs4 = fig.add_subplot(3, 2, 5, projection="3d")
        axs5 = fig.add_subplot(3, 2, 6, projection="3d")
        
        # Images
        axs0.imshow(img0.astype(np.uint8))
        axs1.imshow(img0_move.astype(np.uint8))

        # Masks
        axs2.imshow(mask0.astype(np.uint8))
        axs3.imshow(mask0_move.astype(np.uint8))

        # Canons
        axs4.scatter(canon0_val[:,0], canon0_val[:,1], canon0_val[:,2], s=0.5, c=(0.0,0.0,1.0,0.2))
        axs5.scatter(canon0_move_val[:,0], canon0_move_val[:,1], canon0_move_val[:,2], s=0.5, c=(0.0,0.0,1.0,0.2))

        plt.show()

        # zoom augmentation

        break
