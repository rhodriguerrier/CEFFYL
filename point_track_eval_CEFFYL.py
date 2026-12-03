import glob
import argparse
import os
import json
import random
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataloaders.horsedataset import Horse10
from dataloaders.pferd_dataset import PFERDDataset
from dataloaders.sg_benchmark import SGBenchmark
from models import SpatioTemporalNetwork


DINO_TRANSFORMS = transforms.Compose([
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])
R = 518  # crop resolution
L = 4    # amodal layers


def run_inference(imgs, model, dino_model, args):
    """
    input:
        - imgs --> [B, S, 3, H, W] (0-255)
    outputs:
        - canon -> [S, H, W, L, 3]
        - occup -> [S, H, W, L] (sigmoid)
        - desc --> [S, H, W, L, F] or None.
    """
    B, S, _, H, W = imgs.shape
    with torch.no_grad():
        imgs = imgs / 255.0
        imgs = DINO_TRANSFORMS(imgs.view(B * S, 3, H, W))
        out = dino_model.forward_features(imgs)
        ft = out["x_norm_patchtokens"].reshape(B, S, -1, args.dino_dim)

        pts3d, conf, occup, desc = model(ft, imgs.view(B, S, 3, H, W))

    return (
        pts3d[0].reshape(S, H, W, L, 3),
        torch.sigmoid(occup[0]).reshape(S, H, W, L),
        desc[0] if desc is not None else None,
    )


def get_sample(sample, args):
    """
    Common view of a sample from any benchmark
    Includes crops, masks, GT, crop boxes per frames, full-frame size."""
    rgbs_crop = sample["rgbs_crop"][0].cuda().float()       # [S, 3, 518, 518]
    masks_crop = sample["masks_crop"][0]                    # [S, 518, 518]
    trajs_g = sample["trajs"][0].float().clone()            # [S, N, 2] full-frame pixels
    trajs_g_crop = sample["trajs_crop"][0].float()          # [S, N, 2] 518 crop pixels
    valids = sample["valids"][0].float()                    # [S, N] scored = visible
    crop_info = sample["crop_info"]
    S = rgbs_crop.shape[0]

    if args.dname == "horse10":
        _, _, H, W = sample["rgbs"][0].shape
        # Horse10 truncates videos so need to choose start frame
        video_slice = sample["video_slice"]
        frame_nums = sorted([
            path.split("/")[-1].split(".")[0]
            for path in glob.glob(
                f"{args.horse_dloc}/labeled-data/{sample['seq_name'][0]}/*.png"
            )
        ])
        start_frame = int(frame_nums[video_slice[0][0].item()])
        frame_keys = [start_frame + s for s in range(S)]
    elif args.dname.startswith("sg_"):
        H, W = int(sample["height"][0]), int(sample["width"][0])
        frame_keys = [int(t) for t in sample["frame_ids"][0]]
    else:  # pferd
        _, _, H, W = sample["rgbs"][0].shape
        frame_keys = list(range(S))

    boxes = []
    for k in frame_keys:
        ci = crop_info[k]
        boxes.append((
            ci["xmin"][0].item(),
            ci["ymin"][0].item(),
            ci["xmax"][0].item(),
            ci["ymax"][0].item())
        )

    return rgbs_crop, masks_crop, trajs_g, trajs_g_crop, valids, boxes, H, W


def test_model_tracking(dataloader, model, dino_model, args, use_desc=False, TOPK=25):
    model.eval()
    dino_model.eval()

    thresholds = [1, 2, 4, 8, 16]
    tracking_acc = {f"d_{thr}": [] for thr in thresholds}
    tracking_acc["d_avg"] = []
    per_video = {}

    print(f"{use_desc=}, {TOPK=}, {args.filter_w_occup=}, {args.seq_len=}")

    pbar = tqdm(dataloader)
    for sample_idx, sample in enumerate(pbar):
        seq_name = sample["seq_name"][0]
        rgbs_crop, masks_crop, trajs_g, trajs_g_crop, valids, boxes, H, W = get_sample(
            sample,
            args
        )
        S, N, _ = trajs_g.shape

        query_coords = trajs_g_crop[0].int()
        if args.dname == "pferd":
            # Coords are in 518x518
            # skip videos with a query outside the crop (mainly for PFERD benchmark)
            oob = (query_coords[:, 0] < 0) | (query_coords[:, 0] >= R) | (query_coords[:, 1] < 0) | (query_coords[:, 1] >= R)
            if oob.any():
                print(f"Skipping {seq_name} with OOB query points...")
                continue

        query_coords = query_coords.clamp(0, R - 1).long().cuda()

        trajs_g[:, :, 0] *= (256 / W)
        trajs_g[:, :, 1] *= (256 / H)
        trajs_e = torch.zeros_like(trajs_g)

        # Dynamic for larger seq_len models    
        for i in range(1, S, args.seq_len - 1):
            # Get target frames for batch (pad the last chunk with previous frames)
            target_ids = list(range(i, min(i + args.seq_len - 1, S)))
            num_target_frames = len(target_ids)
            num_missing = (args.seq_len - 1) - num_target_frames
            pad_ids = [max(j, 0) for j in range(i - num_missing, i)]
            input_frames = rgbs_crop[[0] + pad_ids + target_ids].unsqueeze(0)  # [1, seq_len, 3, H, W]

            canon_pms, occups, desc_pms = run_inference(
                input_frames,
                model,
                dino_model,
                args
            )

            query_canon = canon_pms[0, query_coords[:, 1], query_coords[:, 0], 0] # [N, 3]
            if use_desc:
                query_desc = desc_pms[0, query_coords[:, 1], query_coords[:, 0], 0] # [N, F]

            for target_i, frame_s in enumerate(target_ids):
                pos = 1 + num_missing + target_i # index in the forward pass
                canon_pm = canon_pms[pos].permute(2, 0, 1, 3).reshape(-1, 3) # [L*H*W, 3]

                # Mask filter: own occupancy (< 0.9) or GT / SAM3 crop mask, x10 outside
                if args.filter_w_occup:
                    temp_occup = occups[pos].permute(2, 0, 1).reshape(-1) # [L*H*W]
                    mask_mul = torch.where(temp_occup < 0.9, 10.0, 1.0)
                else:
                    temp_mask = masks_crop[frame_s].cuda()
                    mask_mul = torch.where(
                        temp_mask != 1, 10.0, 1.0
                    )[None].expand(L, R, R).reshape(-1)

                canon_dists = torch.cdist(
                    query_canon[None],
                    canon_pm[None],
                    compute_mode="donot_use_mm_for_euclid_dist"
                )[0] * mask_mul  # [N, L*H*W]
                if use_desc:
                    # top-k canonical candidates, then the best descriptor (dot product)
                    desc_pm = desc_pms[pos].permute(2, 0, 1, 3).reshape(
                        -1,
                        desc_pms.shape[-1]
                    )
                    topk_idx = canon_dists.topk(TOPK, dim=-1, largest=False).indices # [N, K]
                    scores = (desc_pm[topk_idx] * query_desc[:, None]).sum(-1) # [N, K]
                    best = topk_idx.gather(1, scores.argmax(-1, keepdim=True))[:, 0]
                else:
                    best = canon_dists.argmin(-1)
                best = best.cpu().numpy() % (R * R) # drop the layer
                target_coords = np.stack([best % R, best // R], -1).astype(float) # [N, (x, y)] in 518 crop

                ### Uncrop and return to original image boundaries
                xmin, ymin, xmax, ymax = boxes[frame_s]
                # 1. From 518x518 crop -> cropped image pixels, 2. crop -> full original image
                target_coords[:, 0] = target_coords[:, 0] * ((xmax - xmin) / 518.0) + xmin
                target_coords[:, 1] = target_coords[:, 1] * ((ymax - ymin) / 518.0) + ymin
                # 3. From full original -> 256x256 full-frame
                target_coords[:, 0] *= (256 / W)
                target_coords[:, 1] *= (256 / H)
                trajs_e[frame_s] = torch.from_numpy(target_coords).float()

        # Calculate tracking accuracy across thresholds
        dists = torch.norm(trajs_g[1:] - trajs_e[1:], dim=-1)
        thr_perc_ls = []
        for thr in thresholds:
            within_thr = (dists < thr)
            thr_perc = ((torch.sum(within_thr * valids[1:]) / torch.sum(valids[1:])) * 100.0).item()
            thr_perc_ls.append(thr_perc)
            tracking_acc[f"d_{thr}"].append(thr_perc)
        tracking_acc["d_avg"].append(sum(thr_perc_ls) / len(thr_perc_ls))
        per_video[seq_name] = {key: val[-1] for key, val in tracking_acc.items()}
        print(f"{seq_name:40s} d_avg {tracking_acc['d_avg'][-1]:5.1f}")
        pbar.set_postfix(d_avg=(sum(tracking_acc["d_avg"]) / len(tracking_acc["d_avg"])))

    results = {key: sum(val) / len(val) for key, val in tracking_acc.items()}

    return results, per_video


def eval_model(ckpt_path, args, topk=25):
    # Set seed
    def seed_everything(seed):
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    seed_everything(args.seed)

    H, W = args.image_size
    num_patches = int(H / 14 * W / 14)

    model = SpatioTemporalNetwork(
        H=518,
        W=518,
        embed_dim=args.dino_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_patches=num_patches,
        pts_activation="linear",
        conf_activation="expp1",
        add_desc_head=args.add_desc_head,
        desc_dim=args.desc_dim,
        num_temporal_frames=args.seq_len,
        num_memory_tokens=args.num_memory_tokens,
        duplicate_dpt_mode=args.duplicate_dpt_mode,
        turn_off_temporal=args.turn_off_temporal
    ).cuda()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"No. Parameters = {num_params}")

    state_dict = torch.load(ckpt_path, map_location="cpu")
    new_state_dict = OrderedDict(
        (k.removeprefix("module."), v) for k, v in state_dict.items()
    )
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    print(f"missing keys: {missing}\nunexpected keys: {unexpected}")

    # a checkpoint with a descriptor head can be evaluated with canon only (desc head weights then unused)
    unexpected = [
        k for k in unexpected if not (not args.add_desc_head and k.startswith("desc_head."))
    ]
    assert not missing and not unexpected, "checkpoint does not match the model arguments"
    model.eval()

    # Load DINOv2 model for feature extraction
    dino_model = torch.hub.load("facebookresearch/dinov2", args.dino_model).cuda()
    dino_model.eval()

    if args.dname == "horse10":
        test_dataset = Horse10(
            data_root=args.horse_dloc,
            only_first=True,
            centre_crop=True,
            crop_bias="centre_10",
            crop_imgs_folder=args.horse_mloc
        )
    elif args.dname in ["sg_horse", "sg_dog", "sg_cat"]:
        test_dataset = SGBenchmark(
            data_root=args.showground_root,
            species=args.dname.split("_")[-1]
        ) 
    elif args.dname == "pferd":
        test_dataset = PFERDDataset(
            data_root=args.pferd_root,
            seq_limit=None,
            frame_limit=None,
            use_hard_set=True
        )
    else:
        raise Exception(f"Invalid {args.dname=}")

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    tracking_acc, per_video = test_model_tracking(
        test_loader,
        model,
        dino_model,
        args,
        use_desc=args.add_desc_head,
        TOPK=topk
    )

    print(
        f"{args.dname} ({'canon_desc, topk ' + str(topk) if args.add_desc_head else 'canon'}, "
        f"{'occupancy' if args.filter_w_occup else 'GT/SAM3 mask'} filter): "
        + "  ".join(f"{k} {v:.1f}" for k, v in tracking_acc.items())
    )

    return tracking_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser("CEFFYL point tracking evaluation")
    parser.add_argument("--ckpt_path", required=True, type=str)
    parser.add_argument(
        "--dname",
        default="sg_horse",
        choices=["horse10", "sg_horse", "sg_dog", "sg_cat", "pferd"]
    )
    parser.add_argument("--image_size", default=(518, 518))
    parser.add_argument("--dino_dim", default=1024, type=int)
    parser.add_argument("--dino_model", default="dinov2_vitl14")
    parser.add_argument("--num_heads", default=8, type=int)
    parser.add_argument("--num_layers", default=4, type=int)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--seq_len", default=2, type=int)
    parser.add_argument("--num_memory_tokens", default=64, type=int)
    parser.add_argument("--turn_off_temporal", action="store_true")
    parser.add_argument("--duplicate_dpt_mode", default=None, type=str)

    parser.add_argument("--add_desc_head", action="store_true")
    parser.add_argument("--desc_dim", default=64, type=int)
    parser.add_argument("--topk", default=25, type=int)
    parser.add_argument("--filter_w_occup", action="store_true")

    parser.add_argument(
        "--horse_dloc",
        default="/your/path/to/horse10"
    )
    parser.add_argument(
        "--horse_mloc",
        default="/your/path/to/horse10_imgs_masks_NEW_centre_10_crop"
    )
    parser.add_argument(
        "--showground_root",
        default="/your/path/to/showground_DENSE"
    )
    parser.add_argument(
        "--pferd_root",
        default="/your/path/to/pferd_eval_data/seqs_buffer_10"
    )
    args = parser.parse_args()

    print(f"### {args.dname=}, {args.ckpt_path=} ###")

    # python3 point_track_eval_CEFFYL.py --ckpt_path=<ckpt> --dname=sg_horse --add_desc_head --topk=25 --filter_w_occup

    eval_model(args.ckpt_path, args, topk=args.topk)
