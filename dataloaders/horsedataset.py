import os
import pickle
import glob

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image, ImageDraw
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt


def replace_invalid_xys_with_nearest(xys, valids):
    # replace invalid xys with nearby ones
    invalid_idx = np.where(valids==0)[0]
    valid_idx = np.where(valids==1)[0]
    for idx in invalid_idx:
        nearest = valid_idx[np.argmin(np.abs(valid_idx - idx))]
        xys[idx] = xys[nearest]
    return xys


def standardize_test_data(rgbs, trajs, visibs, valids, S_cap=600, only_first=False, seq_len=None):
    trajs = trajs.astype(np.float32) # S,N,2
    visibs = visibs.astype(np.float32) # S,N
    valids = valids.astype(np.float32) # S,N

    # only take tracks that make sense
    visval_ok = np.sum(valids*visibs, axis=0) > 1
    trajs = trajs[:,visval_ok]
    visibs = visibs[:,visval_ok]
    valids = valids[:,visval_ok]

    # fill in missing data (for visualization)
    N = trajs.shape[1]
    for ni in range(N):
        trajs[:,ni] = replace_invalid_xys_with_nearest(trajs[:,ni], valids[:,ni])

    # use S_cap or seq_len (legacy)
    if seq_len is not None:
        S = min(len(rgbs), seq_len)
    else:
        S = len(rgbs)
    S = min(S, S_cap)

    if only_first:
        # we'll find the best frame to start on
        best_count = 0
        best_ind = 0

        for si in range(0,len(rgbs)-64):
            # try this slice
            visibs_ = visibs[si:min(si+S,len(rgbs)+1)] # S,N
            valids_ = valids[si:min(si+S,len(rgbs)+1)] # S,N
            visval_ok0 = (visibs_[0]*valids_[0]) > 0 # N
            visval_okA = np.sum(visibs_*valids_, axis=0) > 1 # N
            all_ok = visval_ok0 & visval_okA
            # print('- slicing %d to %d; sum(ok) %d' % (si, min(si+S,len(rgbs)+1), np.sum(all_ok)))
            if np.sum(all_ok) > best_count:
                best_count = np.sum(all_ok)
                best_ind = si
        si = best_ind
        #print(f"{si=}, {(si+S)=}")
        rgbs = rgbs[si:si+S]
        trajs = trajs[si:si+S]
        visibs = visibs[si:si+S]
        valids = valids[si:si+S]
        vis_ok0 = visibs[0] > 0  # N
        trajs = trajs[:,vis_ok0]
        visibs = visibs[:,vis_ok0]
        valids = valids[:,vis_ok0]
        # print('- best_count', best_count, 'best_ind', best_ind)

    if seq_len is not None:
        rgbs = rgbs[:seq_len]
        trajs = trajs[:seq_len]
        valids = valids[:seq_len]

    # req two timesteps valid (after seqlen trim)
    visval_ok = np.sum(visibs*valids, axis=0) > 1
    trajs = trajs[:,visval_ok]
    valids = valids[:,visval_ok]
    visibs = visibs[:,visval_ok]

    return rgbs, trajs, visibs, valids, (si,si+S)


class Horse10(Dataset):
    def __init__(
            self,
            data_root='../datasets/horse10',
            crop_size=(384, 512),
            seq_len=None,
            only_first=False,
            centre_crop=False,
            crop_bias="centre",
            limit_seqs=None,
            crop_imgs_folder="/projects/b5db/rhodri/horse10_imgs_masks_NEW_centre_10_crop"
    ):
        print("loading horse dataset...")

        self.seq_len = seq_len
        self.only_first = only_first
        self.dname = 'hor'
        self.crop_size = crop_size
        self.centre_crop = centre_crop
        self.crop_bias = crop_bias
        if self.centre_crop:
            self.crop_size = (518, 518)

        self.dataset_location = data_root
        self.anno_path = os.path.join(self.dataset_location, "seq_annotation.pkl")
        with open(self.anno_path, "rb") as f:
            self.annotation = pickle.load(f)

        self.video_names = []

        for video_name in list(self.annotation.keys()):
            video = self.annotation[video_name]
            #if video_name != "ChestnutHorseLight":
            #    continue
            #if video_name not in ["ChestnutHorseLight", "Brownhorselight", "Chestnuthorseongrass"]:
            #    continue

            if limit_seqs is not None:
                if video_name not in limit_seqs:
                    continue
            print(video_name, len(video))

            rgbs = []
            trajs = []
            visibs = []
            for idx, sample in enumerate(video):
                img_path = sample["img_path"]
                img_path = self.dataset_location + '/' + img_path
                rgb = Image.open(img_path)
                rgbs.append(rgb)
                trajs.append(np.squeeze(sample["keypoints"], 0))
                visibs.append(np.squeeze(sample["keypoints_visible"], 0))

            rgbs = np.stack(rgbs, axis=0)
            trajs = np.stack(trajs, axis=0)
            visibs = np.stack(visibs, axis=0)
            valids = visibs.copy()

            S, H, W, C = rgbs.shape
            _, N, D = trajs.shape

            for si in range(S):
                # avoid 2px edge, since these are not really visible (according to adam)
                oob_inds = np.logical_or(
                    np.logical_or(trajs[si, :, 0] < 2, trajs[si, :, 0] >= W-2),
                    np.logical_or(trajs[si, :, 1] < 2, trajs[si, :, 1] >= H-2),
                )
                visibs[si, oob_inds] = 0

            rgbs, trajs, visibs, valids, video_slice = standardize_test_data(
                rgbs, trajs, visibs, valids, only_first=self.only_first, seq_len=self.seq_len
            )

            N = trajs.shape[1]
            if N > 0:
                self.video_names.append(video_name)
            
        print(f"found {len(self.annotation)} unique videos in {self.dataset_location}")
        #self.crop_imgs_folder = f"/horse10_imgs_masks_NEW_{self.crop_bias}_crop"
        self.crop_imgs_folder = crop_imgs_folder
        print(self.crop_imgs_folder)

    def __len__(self):
        return len(self.video_names)
        
    def __getitem__(self, index):
        seq_name = self.video_names[index]
        #if self.crop_bias != "centre":
        #    seq_name_folder = f"{seq_name}_{self.crop_bias}"
        #else:
        seq_name_folder = seq_name
        video = self.annotation[seq_name]

        rgbs = []
        trajs = []
        visibs = []
        for sample in video:
            img_path = sample["img_path"]
            img_path = self.dataset_location + '/' + img_path
            rgb = Image.open(img_path)
            rgbs.append(rgb)
            trajs.append(np.squeeze(sample["keypoints"], 0))
            visibs.append(np.squeeze(sample["keypoints_visible"], 0))

        rgbs = np.stack(rgbs, axis=0)
        trajs = np.stack(trajs, axis=0)
        visibs = np.stack(visibs, axis=0)
        valids = visibs.copy()
        
        S, H, W, C = rgbs.shape
        _, N, D = trajs.shape

        for si in range(S):
            # avoid 2px edge, since these are not really visible (according to adam)
            oob_inds = np.logical_or(
                np.logical_or(trajs[si, :, 0] < 2, trajs[si, :, 0] >= W-2),
                np.logical_or(trajs[si, :, 1] < 2, trajs[si, :, 1] >= H-2),
            )
            visibs[si, oob_inds] = 0

        rgbs, trajs, visibs, valids, video_slice = standardize_test_data(
            rgbs, trajs, visibs, valids, only_first=self.only_first, seq_len=self.seq_len
        )

        crop_info = {}
        rgbs_crop = None
        trajs_crop = None
        if self.centre_crop:
            trajs_crop = trajs.copy()
            #root = "/projects/u6ev/rhodri"
            #with open(f"{root}/horse10_imgs_masks_NEW_centre_crop/{seq_name}/crop_info.txt", "r") as f:
            with open(f"{self.crop_imgs_folder}/{seq_name_folder}/crop_info.txt", "r") as f:
                for line in f:
                    file_frame_idx = int(line.split("rgb_file_name=")[-1].split("_rgb")[0])
                    crop_info[file_frame_idx] = {
                        "xmin": int(line.split("xmin=")[-1].split(",")[0]),
                        "xmax": int(line.split("xmax=")[-1].split(",")[0]),
                        "ymin": int(line.split("ymin=")[-1].split(",")[0]),
                        "ymax": int(line.split("ymax=")[-1].split("\n")[0])
                    }
            # Adjust trajectories to match range of crop and load new crops
            crop_rgb_ls = []
            crop_mask_ls = []
            for idx in range(rgbs.shape[0]):
                frame_nums = sorted([
                    path.split("/")[-1].split(".")[0]
                    for path in glob.glob(f"{self.dataset_location}/labeled-data/{seq_name}/*.png")
                ])
                start_frame = int(frame_nums[video_slice[0]])
                frame_idx = idx + start_frame

                temp_img = np.array(Image.open(f"{self.crop_imgs_folder}/{seq_name_folder}/{str(frame_idx).zfill(4)}_rgb.jpg").resize((518,518), Image.Resampling.LANCZOS))
                crop_rgb_ls.append(temp_img[None])
                temp_mask = np.array(Image.open(f"{self.crop_imgs_folder}/{seq_name_folder}/{str(frame_idx).zfill(4)}_mask.png").resize((518,518), Image.Resampling.NEAREST))
                crop_mask_ls.append(temp_mask[None])

                crop_x = crop_info[frame_idx]["xmax"] - crop_info[frame_idx]["xmin"]
                crop_y = crop_info[frame_idx]["ymax"] - crop_info[frame_idx]["ymin"]

                trajs_crop[idx,:,0] -= crop_info[frame_idx]["xmin"]
                trajs_crop[idx,:,1] -= crop_info[frame_idx]["ymin"]

                trajs_crop[idx,:,0] *= (518.0 / crop_x)
                trajs_crop[idx,:,1] *= (518.0 / crop_y)

            rgbs_crop = torch.from_numpy(
                np.concatenate(crop_rgb_ls, axis=0)
            ).permute(0,3,1,2)
            masks_crop = torch.from_numpy(np.concatenate(crop_mask_ls, axis=0))
            rgbs = torch.from_numpy(rgbs).permute(0, 3, 1, 2).float()
        else:
            H, W = rgbs[0].shape[:2]
            trajs[:,:,0] /= W-1
            trajs[:,:,1] /= H-1
            rgbs = [
                cv2.resize(rgb, (self.crop_size[1], self.crop_size[0]), interpolation=cv2.INTER_LINEAR)
                for rgb in rgbs
            ]
            rgbs = np.stack(rgbs)
            H,W = rgbs[0].shape[:2]
            trajs[:,:,0] *= W-1
            trajs[:,:,1] *= H-1

            rgbs = torch.from_numpy(rgbs).permute(0, 3, 1, 2).float()

        trajs = torch.from_numpy(trajs)
        trajs_crop = torch.from_numpy(trajs_crop)
        visibs = torch.from_numpy(visibs)
        valids = torch.from_numpy(valids)

        sample = {
            "seq_name": seq_name,
            "rgbs": rgbs,
            "rgbs_crop": rgbs_crop,
            "trajs": trajs,
            "trajs_crop": trajs_crop,
            "valids": valids,
            "visibs": visibs,
            "video_slice": video_slice,
            "crop_info": crop_info,
            "masks_crop": masks_crop
        }
        return sample
