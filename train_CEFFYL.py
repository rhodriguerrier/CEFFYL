import glob
from pathlib import Path
import argparse
import os
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import wandb

from dataloaders.varen_poser_dataset import VarenPoser_w_strides
from dataloaders.dog_synth_dataset import DogSynth_w_strides
from dataloaders.cat_synth_dataset import CatSynth_w_strides
from dataloaders.horse_dog_cat_mix_dataset import VarenPoserDogCube, CatSynthDogCube, HorseDogCatMix
from dataloaders.horsedataset import Horse10
from dataloaders.sg_benchmark import SGBenchmark
from models import SpatioTemporalNetwork


# In-training test sequences (the shortest of each Showground subset, so tests stay quick)
SG_TEST_SEQS = {
    "horse": ["jumping_florida_2014_Right_10"],
    "dog": ["HRb5KjzO_Zo_0031-0056", "M_ptAZRXttM_0012-0033", "HTifREV82gY_0008-0034"],
    "cat": ["HlzBGfAEKwA_19-33s", "IZ2Jf1WRfGc_5-19s", "Id6Kiu0t7P4_24-41s"],
}

DINO_TRANSFORMS = transforms.Compose([
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


def run_inference(imgs, model, dino_model, args):
    B, S, _, H, W = imgs.shape

    H, W = args.image_size
    num_patches = int(H/14 * W/14)

    with torch.no_grad():
        imgs = imgs / 255.0
        imgs = DINO_TRANSFORMS(imgs.view(B*S, 3, H, W))
        out = dino_model.forward_features(imgs)
        ft = out["x_norm_patchtokens"].reshape(B, S, -1, args.dino_dim)

        pts3d, conf, occup, _ = model(ft, imgs.view(B, S, 3, H, W))

    return (
        pts3d[0].reshape(S, H, W, 4, 3).detach().cpu().numpy(),
        conf[0].detach().cpu().numpy(),
        torch.sigmoid(occup[0]).detach().cpu().numpy()
    )


def test_model_tracking(dataloader, model, dino_model, args):
    model_was_training = model.training
    model.eval()
    dino_model.eval()

    thresholds = [1, 2, 4, 8, 16]
    tracking_acc = {f"d_{thr}": [] for thr in thresholds}
    tracking_acc["d_avg"] = []

    pbar = tqdm(dataloader)
    for sample_idx, sample in enumerate(pbar):
        seq_name = sample["seq_name"][0]
        rgbs_crop = sample["rgbs_crop"][0].cuda(non_blocking=True)           # [S, C, H, W]
        trajs_g = sample["trajs"][0].float()                # [S, N, 2]
        trajs_g_crop = sample["trajs_crop"][0].float()      # [S, N, 2]
        crop_info = sample["crop_info"]                     # []
        valids = sample["valids"][0].float()                # [S, N]
        visibs_g = sample["visibs"][0].float()              # [S, N]
        masks_crop = sample["masks_crop"][0].cuda(non_blocking=True).float() # [S, H, W]

        if "frame_ids" in sample:  # Showground (SGBenchmark): annotated frames, crop_info keyed by video frame
            H, W = int(sample["height"][0]), int(sample["width"][0])
        else:                      # Horse10: every frame of the clip
            _, _, H, W = sample["rgbs"][0].shape
        S, N, _ = trajs_g.shape

        trajs_g[:,:,0] *= (256 / W)
        trajs_g[:,:,1] *= (256 / H)

        query_coords = trajs_g_crop[0].int()
        if "frame_ids" in sample:
            frame_keys = [int(t) for t in sample["frame_ids"][0]]
        else:
            # Horse10 truncates videos so need to choose start frame
            video_slice = sample["video_slice"]
            frame_nums = sorted([
                path.split("/")[-1].split(".")[0]
                for path in glob.glob(f"{args.horse_dloc}/labeled-data/{seq_name}/*.png")
            ])
            start_frame = int(frame_nums[video_slice[0][0].item()])
            end_frame = int(frame_nums[min(video_slice[1][0].item(), len(frame_nums)-1)])
            frame_keys = [start_frame + s for s in range(S)]

        trajs_e = torch.zeros_like(trajs_g)
        trajs_e_crop = torch.zeros_like(trajs_g)

        for i in tqdm(range(1, S, args.seq_len-1)):

            # Get target frames for batch
            target_frames = rgbs_crop[i:(i + args.seq_len - 1)]
            num_target_frames = target_frames.shape[0]
            if num_target_frames != (args.seq_len - 1):
                # pad with previous frames
                num_missing = (args.seq_len - 1) - target_frames.shape[0]
                target_frames = torch.cat([
                    rgbs_crop[(i - num_missing):i],
                    target_frames
                ], dim=0)

            input_frames = torch.cat([
                rgbs_crop[0].unsqueeze(0), # [1,C,H,W]
                target_frames # [N-1,C,H,W]
            ], dim=0).float().unsqueeze(0) # [B, S, C, H, W]
            
            canon_pms, confs, occups = run_inference(
                input_frames,
                model,
                dino_model,
                args
            )

            query_canon_pm = canon_pms[0, :, :, 0, :] # [H, W, 3]

            target_canon_pms = canon_pms[-num_target_frames:]
            target_confs = confs[-num_target_frames:]
            target_occups = occups[-num_target_frames:] 

            for target_i in range(num_target_frames):
                target_frame_idx = frame_keys[i + target_i]

                canon_pm = np.transpose(target_canon_pms[target_i], (2,0,1,3))

                # Create mask filter with GT
                if "frame_ids" in sample:
                    temp_mask = sample["masks_crop"][0][i + target_i].numpy()
                else:
                    temp_mask = np.array(Image.open(
                        f"{args.horse_mloc}/{seq_name}/{str(target_frame_idx).zfill(4)}_mask.png"
                    ).resize(
                        (518,518),
                        Image.Resampling.NEAREST
                    ))
                mask_mul = np.ones_like(temp_mask)
                mask_mul[np.where(temp_mask != 1)] = 10.0

                # Find new coordinates based on nearest neighbour in canonical
                target_coords = np.zeros_like(query_coords) # [N, 2]
                for point_idx in range(query_coords.shape[0]):
                    orig_coord_3d = query_canon_pm[
                        query_coords[point_idx, 1],
                        query_coords[point_idx, 0],
                        :
                    ]
                    canon_dists = np.linalg.norm(
                        canon_pm - orig_coord_3d[None, None, None, :], axis=-1
                    ) * mask_mul
                    min_idx = np.unravel_index(
                        np.argmin(canon_dists), canon_dists.shape
                    ) # [layer_idx, y, x]
                    target_coords[point_idx] = np.array([
                        min_idx[2].item(),
                        min_idx[1].item()
                    ])

                ### Uncrop and return to original image boundaries
                target_coords_uncrop = target_coords.copy().astype(float)

                xmin = crop_info[target_frame_idx]["xmin"][0].item()
                ymin = crop_info[target_frame_idx]["ymin"][0].item()
                xmax = crop_info[target_frame_idx]["xmax"][0].item()
                ymax = crop_info[target_frame_idx]["ymax"][0].item()

                H_crop = ymax - ymin
                W_crop = xmax - xmin

                # 1. From 518x518 crop → cropped image pixels
                target_coords_uncrop[:, 0] *= (W_crop / 518.0)
                target_coords_uncrop[:, 1] *= (H_crop / 518.0)

                # 2. From crop → full original image
                target_coords_uncrop[:, 0] += xmin
                target_coords_uncrop[:, 1] += ymin

                # 3. From full original → 256x256 full-frame
                target_coords_uncrop[:, 0] *= (256 / W)
                target_coords_uncrop[:, 1] *= (256 / H)

                trajs_e_crop[i+target_i, :, :] = torch.from_numpy(target_coords)
                trajs_e[i+target_i, :, :] = torch.from_numpy(target_coords_uncrop)
 
        # Calculate tracking accuracy across thresholds
        dists = torch.norm(trajs_g[1:] - trajs_e[1:], dim=-1)
        thr_perc_ls = []
        for thr in thresholds:
            within_thr = (dists < thr)
            thr_perc  = ((torch.sum(within_thr * valids[1:]) / torch.sum(valids[1:])) * 100.0).item()
            thr_perc_ls.append(thr_perc)
            tracking_acc[f"d_{thr}"].append(thr_perc)
        tracking_acc[f"d_avg"].append(sum(thr_perc_ls) / len(thr_perc_ls))
    print(tracking_acc)

    if model_was_training:
        model.train()

    return {key: sum(val)/len(val) for key, val in tracking_acc.items()}


def save_model(model, args, suffix, output_folder):
    torch.save(
        model.state_dict(),
        f"{output_folder}/step_{suffix}.pth"
    )


def train(args):
    # Set seed
    def seed_everything(seed):
        import random
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed + worker_id)
        random.seed(worker_seed + worker_id)
    seed_everything(args.seed)
    g = torch.Generator()
    g.manual_seed(args.seed)

    H, W = args.image_size
    num_patches = int(H/14 * W/14)

    # wandb setup
    if args.wandb:
        wandb.init(
            project=f"CEFFYL_{args.animal}",
            config={
                "animal": args.animal,
                "pointmap_type": args.pointmap_type,
                "skip_penetrating": args.skip_penetrating,
                "horse_limit_seqs": args.horse_limit_seqs,
                "dog_limit_seqs": args.dog_limit_seqs,
                "cat_limit_seqs": args.cat_limit_seqs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "scheduler": args.scheduler,
                "n_heads": args.num_heads,
                "n_layers": args.num_layers,
                "n_patches": num_patches,
                "n_frames": args.seq_len,
                "pts_activation": args.pts_activation,
                "conf_activation": args.conf_activation,
                "clip_grad_norm": args.clip_grad_norm,
                "eta_min": args.eta_min,
                "num_memory_tokens": args.num_memory_tokens,
                "varen_poser_keep_prob": args.keep_prob,
                "frame_strides": args.frame_strides,
                "bg_occup_ratio": args.bg_occup_ratio,
                "dino_model": args.dino_model,
                "dino_dim": args.dino_dim,
                "duplicate_dpt_mode": args.duplicate_dpt_mode,
                "turn_off_temporal": args.turn_off_temporal,
            }
        )

    model = SpatioTemporalNetwork(
        H=518,
        W=518,
        embed_dim=args.dino_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_patches=num_patches,
        pts_activation=args.pts_activation,
        conf_activation=args.conf_activation,
        add_desc_head=False,
        num_temporal_frames=args.seq_len,
        num_memory_tokens=args.num_memory_tokens,
        duplicate_dpt_mode=args.duplicate_dpt_mode,
        turn_off_temporal=args.turn_off_temporal
    ).cuda()
    model.train()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"No. Parameters = {num_params}")

    # Setup for cosine annealing and warmup
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    # 1. Warmup: linearly increase LR from very small to full LR
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optim,
        start_factor=1e-8,  # effectively ~0
        end_factor=1.0,
        total_iters=args.warmup_steps
    )

    # 2. Cosine decay after warmup
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim,
        T_max=args.train_steps - args.warmup_steps,
        eta_min=args.eta_min
    )

    # 3. Chain them together
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optim,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_steps]
    )
   
    # Load DINOv2 model for feature extraction
    dino_model = torch.hub.load("facebookresearch/dinov2", args.dino_model).cuda()
    dino_model.eval()

    if args.animal == "horse":
        # CEFFYL: VarenPoser horses
        train_dataset = VarenPoser_w_strides(
            data_root=args.data_root,
            img_size=518,
            seq_len=args.seq_len,
            keep_prob=args.keep_prob,
            strides=args.frame_strides,
            limit_seqs=100000
        )
    elif args.animal in ["dog", "cat"]:
        # CEFFYL-dog / CEFFYL-cat: synthetic dog / cat sequences (same format, cats subclass the dog dataset)
        synth_dataset = DogSynth_w_strides if args.animal == "dog" else CatSynth_w_strides
        train_dataset = synth_dataset(
            data_root=args.dog_data_root if args.animal == "dog" else args.cat_data_root,
            seq_len=args.seq_len,
            pointmap_type=args.pointmap_type,
            strides=args.frame_strides,
            limit_seqs=100000,
            skip_penetrating=args.skip_penetrating
        )
    else:
        # CEFFYL-joint: horses + dogs + cats, horse and cat canonical points mapped into the dog cube of --pointmap_type
        horse_dataset = VarenPoserDogCube(
            pointmap_type=args.pointmap_type,
            data_root=args.data_root,
            img_size=518,
            seq_len=args.seq_len,
            keep_prob=args.keep_prob,
            strides=args.frame_strides,
            limit_seqs=args.horse_limit_seqs
        )
        dog_dataset = DogSynth_w_strides(
            data_root=args.dog_data_root,
            seq_len=args.seq_len,
            pointmap_type=args.pointmap_type,
            strides=args.frame_strides,
            limit_seqs=args.dog_limit_seqs,
            skip_penetrating=args.skip_penetrating
        )
        cat_dataset = CatSynthDogCube(
            data_root=args.cat_data_root,
            seq_len=args.seq_len,
            pointmap_type=args.pointmap_type,
            strides=args.frame_strides,
            limit_seqs=args.cat_limit_seqs,
            skip_penetrating=args.skip_penetrating
        )
        train_dataset = HorseDogCatMix(horse_dataset, dog_dataset, cat_dataset)
    print(f"Training CEFFYL-{args.animal} on {len(train_dataset)} samples")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=g
    )

    # Point tracking test set
    # In-training test set matching --animal: Horse10 for horse, Showground for dog / cat / joint
    if args.animal == "horse":
        test_dataset = Horse10(
            data_root=args.horse_dloc,
            only_first=True,
            centre_crop=True,
            limit_seqs=[
                "ChestnutHorseLight",
                "GreyHorseLightandShadow",
                "GreyHorseNoShadowBadLight"
            ],
            crop_imgs_folder=args.horse_mloc
        )
    else:
        species = ["horse", "dog", "cat"] if args.animal == "joint" else [args.animal]
        test_dataset = ConcatDataset([
            SGBenchmark(data_root=args.showground_root, species=sp, verbose=False,
                        limit_seqs=SG_TEST_SEQS[sp][:1] if args.animal == "joint" else SG_TEST_SEQS[sp])  # joint: 1 per species
            for sp in species
        ])
    print(f"In-training test set ({args.animal}): {len(test_dataset)} sequences")
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    num_iters = 0
    def dataloop():
        while True:
            for batch in train_loader:
                if num_iters >= args.train_steps:
                    return
                yield batch
 
    train_steps_label = f"{int(args.train_steps / 1000)}k"
    stride_label = f"_strides_{args.frame_strides[-1]}_WEIGHT"
    duplicate_dpt_label = f"_DPT_{args.duplicate_dpt_mode}" if args.duplicate_dpt_mode is not None else ""
    no_temporal_label = f"_NO_TEMPORAL" if args.turn_off_temporal else ""
    animal_label = "" if args.animal == "horse" else (
        f"_{args.animal.upper()}{'_SKIP_PEN' if args.skip_penetrating else ''}_pms_{args.pointmap_type}"
    )

    output_folder = f"{args.save_root}/amodal_H_{args.num_heads}_L_{args.num_layers}_B_{args.batch_size}_{args.dino_model}_lr_{args.lr}_S_{args.seq_len}_eta_min_{args.eta_min}_keep_prob_{args.keep_prob}_train_steps_{train_steps_label}{stride_label}{duplicate_dpt_label}_num_workers_{args.num_workers}{no_temporal_label}{animal_label}"

    if os.path.isdir(output_folder):
        output_folder = f"{output_folder}_RE_RUN"

    os.makedirs(output_folder, exist_ok=True)
    pbar = tqdm(dataloop(), desc="Training...", total=args.train_steps)
    print("Staring training...")
    for sample_idx, sample in enumerate(pbar):
        num_iters += 1
      
        canon = sample["canon"].float().cuda(non_blocking=True)                       # [B, S, H, W, 4, 3]
        occup_gt = sample["occup"].float().cuda(non_blocking=True)                    # [B, S, H, W, 4] 
        imgs = sample["imgs"].permute(0,1,4,2,3).float().cuda(non_blocking=True)      # [B, S, 3, H, W]
        masks = sample["masks"].float().cuda(non_blocking=True)                       # [B, S, H, W]

        B, S, H, W, _, _ = canon.shape

        # Get DINOv2 features
        with torch.no_grad():
            imgs = imgs / 255.0
            imgs = DINO_TRANSFORMS(imgs.view(B*S, 3, H, W))
            out = dino_model.forward_features(imgs)
            ft = out["x_norm_patchtokens"].view(B, S, num_patches, args.dino_dim)
        
        pts3d, conf, occup, _ = model(ft, imgs.view(B, S, 3, H, W))
        pts3d = pts3d.reshape(B, S, H, W, 4, 3)
        mask = masks.float().unsqueeze(-1).repeat(1,1,1,1,4)
         
        # Per-point smooth L1 loss
        canon_loss = F.smooth_l1_loss(canon, pts3d, reduction="none", beta=0.01).sum(-1)
        per_point_loss = (
            conf * canon_loss - args.conf_alpha * torch.log(conf)
        )
        # Apply mask
        loss_mask = mask * occup_gt
        per_point_loss = per_point_loss * loss_mask

        # Normalize by number of valid pixels (VERY IMPORTANT)
        num_valid = loss_mask.sum().clamp(min=1.0)
        geom_loss = (canon_loss * loss_mask).sum() / num_valid
        loss = per_point_loss.sum() / num_valid 

        # Occupancy loss (add equal number of background points to supervised mask)
        supervised = occup_gt[..., 0].bool()
        num_fg = supervised.sum().item()
        num_bg = min((~masks.bool()).sum().item(), int(num_fg * args.bg_occup_ratio))

        bg = (~masks.bool()).nonzero()
        bg = bg[torch.randperm(len(bg), device=bg.device)[:num_bg]]

        occup_loss_mask = supervised[..., None].expand_as(occup_gt).clone()
        occup_loss_mask[bg[:,0], bg[:,1], bg[:,2], bg[:,3]] = True

        occup_num_valid = occup_loss_mask.sum().clamp(min=1.0)

        occup_be_loss = F.binary_cross_entropy_with_logits(
            occup, occup_gt, reduction="none"
        ) # [B, S, H, W, L]
        occup_loss = (occup_be_loss * occup_loss_mask).sum() / occup_num_valid
        loss += occup_loss
        ############################
 
        loss.backward()

        if args.clip_grad:
            torch.nn.utils.clip_grad_value_(
                model.parameters(), 1.0
            )
        elif args.clip_grad_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optim.step()
        optim.zero_grad()

        if args.scheduler:
            scheduler.step()

        wandb_log_dict = {
            "loss": loss,
            "geometry_loss": geom_loss,
            "lr": optim.param_groups[0]["lr"],
            "occup_loss": occup_loss
        }

        if sample_idx % 500 == 0:
            print(f"{sample_idx=}, {loss=}, {geom_loss=}, {occup_loss=}")

        if (sample_idx + 1) % args.save_step == 0:
            save_model(model, args, str(sample_idx+1).zfill(6), output_folder)

        if (sample_idx + 1) % args.test_step == 0 or sample_idx == 0:
            tracking_acc = test_model_tracking(test_loader, model, dino_model, args)
            if args.wandb:
                for key, val in tracking_acc.items():
                    wandb_log_dict[f"test_{key}"] = val

        if args.wandb:
            wandb.log(wandb_log_dict, step=num_iters)

    print("Saving final checkpoint...")
    save_model(model, args, "FINAL", output_folder)
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser("DualPM Transformer")
    parser.add_argument("--lr", default=0.00005, type=float)
    parser.add_argument("--batch_size", default=12, type=int)
    parser.add_argument("--data_root", default="/projects/public/b5db/Rhodri/equine4d_dataset", type=str)
    parser.add_argument("--image_size", default=(518,518))
    parser.add_argument("--clip_grad", action="store_true")
    parser.add_argument("--clip_grad_norm", action="store_true")
    parser.add_argument("--scheduler", action="store_true")
    parser.add_argument("--dino_dim", default=1024, type=int)
    parser.add_argument("--dino_model", default="dinov2_vitl14")
    parser.add_argument("--num_heads", default=8, type=int)
    parser.add_argument("--num_layers", default=4, type=int)
    parser.add_argument("--conf_alpha", default=1.0, type=float)
    parser.add_argument("--save_root", default="/projects/b5db/rhodri/dualpm_single_transformer_w_varen_temporal")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--train_steps", default=50000, type=int)
    parser.add_argument("--save_step", default=5000, type=int)
    parser.add_argument("--test_step", default=5000, type=int)
    parser.add_argument("--warmup_steps", default=500, type=int)
    parser.add_argument("--pts_activation", default="linear", type=str)
    parser.add_argument("--conf_activation", default="expp1", type=str)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eta_min", default=0.000005, type=float)

    parser.add_argument("--horse_dloc", default="/projects/public/b5db/Rhodri/horse10_adam/horse10")
    parser.add_argument("--horse_mloc", default="/projects/public/b5db/Rhodri/horse10_imgs_masks_NEW_centre_10_crop")

    parser.add_argument("--seq_len", default=2, type=int)
    parser.add_argument("--num_memory_tokens", default=64, type=int)
    parser.add_argument("--keep_prob", default=0.1, type=float)
    parser.add_argument("--frame_strides", type=int, nargs="+", default=[1, 2, 3, 4, 5]) # Every 5 frames currently, so [1,2,3]=[5,10,15]
    parser.add_argument("--bg_occup_ratio", default=1.0, type=float)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--duplicate_dpt_mode", default=None) # For L=2, None=[0,0,0,1], 'balance'=[0,0,1,1], 'deep_bias'=[0,1,1,1]
    parser.add_argument("--turn_off_temporal", action="store_true")

    # Which CEFFYL model to train: horse (VarenPoser, --data_root), dog / cat (synthetic sequences) or joint (all three)
    parser.add_argument("--animal", default="horse", choices=["horse", "dog", "cat", "joint"])
    parser.add_argument("--showground_root", default="/your/path/to/showground_DENSE", type=str)  # in-training test (dog / cat / joint)
    parser.add_argument("--dog_data_root", default="/projects/public/b5db/Rhodri/synth_training/dog_training/sequences_interp", type=str)
    parser.add_argument("--cat_data_root", default="/projects/public/b5db/Rhodri/synth_training/cat_training/sequences_interp", type=str)
    parser.add_argument("--pointmap_type", default="standardised", choices=["standardised", "original"])  # dog / cat / joint
    parser.add_argument("--skip_penetrating", action="store_true")  # dog / cat / joint: drop self-penetrating frames
    # joint only: samples per species (33,333 + 33,333 + 33,334 = 100k, as the horse-only model)
    parser.add_argument("--horse_limit_seqs", default=33333, type=int)
    parser.add_argument("--dog_limit_seqs", default=33333, type=int)
    parser.add_argument("--cat_limit_seqs", default=33334, type=int)

    args = parser.parse_args()

    train(args)

