import glob
from pathlib import Path
import argparse
import os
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
from dataloaders.synth_desc_dataset import SynthDesc_w_strides, HorseDogCatDescMix
from dataloaders.horsedataset import Horse10
from dataloaders.sg_benchmark import SGBenchmark
from models import SpatioTemporalNetwork
from desc_loss import info_nce_query_target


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

    with torch.no_grad():
        imgs = imgs / 255.0
        imgs = DINO_TRANSFORMS(imgs.view(B*S, 3, H, W))
        out = dino_model.forward_features(imgs)
        ft = out["x_norm_patchtokens"].reshape(B, S, -1, args.dino_dim)

        pts3d, conf, occup, desc = model(ft, imgs.view(B, S, 3, H, W))

    return (
        pts3d[0].reshape(S, H, W, 4, 3).detach().cpu().numpy(),
        conf[0].detach().cpu().numpy(),
        torch.sigmoid(occup[0]).detach().cpu().numpy(),
        desc[0].detach().cpu().numpy()
    )


def test_model_tracking(dataloader, model, dino_model, args, use_desc=False):
    model_was_training = model.training
    model.eval()
    dino_model.eval()

    thresholds = [1, 2, 4, 8, 16]
    tracking_acc = {f"d_{thr}": [] for thr in thresholds}
    tracking_acc["d_avg"] = []
    print(f"{use_desc=}")
    pbar = tqdm(dataloader)
    for sample_idx, sample in enumerate(pbar):
        seq_name = sample["seq_name"][0]
        rgbs_crop = sample["rgbs_crop"][0].cuda()       # [S, C, H, W]
        trajs_g = sample["trajs"][0].float()            # [S, N, 2]
        trajs_g_crop = sample["trajs_crop"][0].float()  # [S, N, 2]
        crop_info = sample["crop_info"]                 # []
        valids = sample["valids"][0].float()            # [S, N]
        visibs_g = sample["visibs"][0].float()          # [S, N]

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
            ], dim=0).float() # [S, C, H, W]

            canon_pms, confs, occups, desc_pms = run_inference(
                input_frames.unsqueeze(0),
                model, dino_model, args
            )

            query_canon_pm = canon_pms[0, :, :, 0, :] # [H, W, 3]

            target_canon_pms = canon_pms[-num_target_frames:]
            target_confs = confs[-num_target_frames:]
            target_occups = occups[-num_target_frames:]

            if use_desc:
                query_desc_pm = desc_pms[0, :, :, 0, :]
                target_desc_pms = desc_pms[-num_target_frames:]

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

                if use_desc:
                    desc_pm = np.transpose(target_desc_pms[target_i], (2,0,1,3))
                    # Add code here to get topk using query and target canon_pm
                    # Then use descriptors to choose best and fill target_coords as below
                    TOPK = 25
                    target_coords = np.zeros_like(query_coords)  # [N,2]
                    for point_idx in range(query_coords.shape[0]):
                        qx = query_coords[point_idx, 0]
                        qy = query_coords[point_idx, 1]

                        # Query canonical point
                        orig_coord_3d = query_canon_pm[qy, qx, :]  # [3]
                        # Query descriptor
                        query_desc = query_desc_pm[qy, qx, :]      # [64]

                        # Canonical distance to every pixel/layer
                        canon_dists = (
                            np.linalg.norm(
                                canon_pm - orig_coord_3d[None, None, None, :],
                                axis=-1
                            ) * mask_mul
                        )  # [L,H,W]

                        # Get top-k canonical candidates
                        flat_dists = canon_dists.reshape(-1)
                        topk_idx = np.argpartition(flat_dists, TOPK)[:TOPK]

                        best_score = -1e10
                        best_coord = None
                        for idx in topk_idx:
                            layer_idx, y, x = np.unravel_index(
                                idx,
                                canon_dists.shape
                            )
                            target_desc = desc_pm[layer_idx, y, x, :]  # [64]
                            # cosine similarity
                            score = np.dot(query_desc, target_desc)
                            if score > best_score:
                                best_score = score
                                best_coord = np.array([x, y])
                        target_coords[point_idx] = best_coord
                else:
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
            project=f"CEFFYL_w_desc_{args.animal}",
            config={
                "animal": args.animal,
                "pointmap_type": args.pointmap_type,
                "skip_penetrating": args.skip_penetrating,
                "horse_limit_seqs": args.horse_limit_seqs,
                "dog_limit_seqs": args.dog_limit_seqs,
                "cat_limit_seqs": args.cat_limit_seqs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "n_heads": args.num_heads,
                "n_layers": args.num_layers,
                "n_patches": num_patches,
                "pts_activation": "linear",
                "conf_activation": "expp1",
                "clip_grad_norm": args.clip_grad_norm,
                "eta_min": args.eta_min,
                "cosine_lr": args.cosine_lr,
                "descriptor_dim": args.descriptor_dim,
                "seq_len": args.seq_len,
                "num_memory_tokens": args.num_memory_tokens,
                "vp_corres_mode": args.vp_corres_mode,
                "local_window": args.local_window
            }
        )

    # Create spatio-temporal transformer + new desc head
    model = SpatioTemporalNetwork(
        H=518,
        W=518,
        embed_dim=args.dino_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_patches=num_patches,
        pts_activation="linear",
        conf_activation="expp1",
        add_desc_head=True,
        desc_dim=args.descriptor_dim,
        num_temporal_frames=args.seq_len,
        num_memory_tokens=args.num_memory_tokens
    ) .cuda()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"No. Parameters = {num_params}")
    
    # Load CEFFYL w/o desc weights
    # Freeze everything apart from desc head weights
    print(f"Loading path from {args.ckpt_path=}...")
    state_dict = torch.load(args.ckpt_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    # freeze everything
    for p in model.parameters():
        p.requires_grad = False

    desc_head_params = []
    model.train()
    for name, p in model.named_parameters():
        if "desc_head" in name:
            p.requires_grad = True
            desc_head_params.append(p)
            continue

    # Setup optimiser for desc head
    optim_param_groups = [{"params": desc_head_params, "lr": args.lr, "weight_decay": 1e-4}] 
    optim = torch.optim.AdamW(optim_param_groups)

    if args.cosine_lr:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=args.train_steps, eta_min=args.lr/10
        )

    # SANITY CHECK
    trainable = []
    print("Trainable params:")
    for name, p in model.named_parameters():
        if p.requires_grad:
            print(name)
     
    # Load DINOv2 model for feature extraction
    dino_model = torch.hub.load("facebookresearch/dinov2", args.dino_model).cuda()
    dino_model.eval()
    
    # Load dataset 
    # Same data as the stage-1 model of --animal, with dense correspondences (canon_idx) for the descriptor loss.
    # horse: VAREN face / barycentric correspondences; dog / cat: make_corres.py correspondences (--dog/cat_corres_root).
    # Only the descriptor head is trained, so the canonical frame of each species does not matter (canon is not in the loss).
    def horse_desc_dataset(limit_seqs):
        return VarenPoser_w_strides(
            data_root=args.data_root,
            img_size=518,
            seq_len=args.seq_len,
            keep_prob=args.keep_prob,
            strides=args.frame_strides,
            limit_seqs=limit_seqs,
            return_canon_maps=True,
            corres_mode=args.vp_corres_mode
        )

    def synth_desc_dataset(animal, limit_seqs):
        return SynthDesc_w_strides(
            corres_root=args.dog_corres_root if animal == "dog" else args.cat_corres_root,
            corres_mode=args.vp_corres_mode,
            data_root=args.dog_data_root if animal == "dog" else args.cat_data_root,
            img_size=518,
            seq_len=args.seq_len,
            pointmap_type=args.pointmap_type,
            strides=args.frame_strides,
            limit_seqs=limit_seqs,
            add_occ_augs=False,
            skip_penetrating=args.skip_penetrating
        )

    if args.animal == "horse":
        train_dataset = horse_desc_dataset(10000)
    elif args.animal in ["dog", "cat"]:
        train_dataset = synth_desc_dataset(args.animal, 10000)
    else:
        train_dataset = HorseDogCatDescMix(
            horse_desc_dataset(args.horse_limit_seqs),
            synth_desc_dataset("dog", args.dog_limit_seqs),
            synth_desc_dataset("cat", args.cat_limit_seqs)
        )
    print(f"Training the descriptor head of CEFFYL-{args.animal} on {len(train_dataset)} samples")
 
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

    # In-training test set matching --animal: Horse10 for horse, Showground for dog / cat / joint
    if args.animal == "horse":
        test_dataset = dataset = Horse10(
            data_root=args.horse_dloc,
            only_first=True,
            centre_crop=True,
            limit_seqs=[
                "ChestnutHorseLight",
                "Brownhorselight",
                "Chestnuthorseongrass"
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

    # Training loop 
    train_steps_label = f"{int(args.train_steps / 1000)}k"
    corres_mode = f"_corres_mode_{args.vp_corres_mode}"
    strides_label = f"_strides_{len(args.frame_strides)}"
    animal_label = "" if args.animal == "horse" else (
        f"_{args.animal.upper()}{'_SKIP_PEN' if args.skip_penetrating else ''}_pms_{args.pointmap_type}"
    )

    output_folder = f"{args.save_root}/amodal_H_{args.num_heads}_L_{args.num_layers}_B_{args.batch_size}_{args.dino_model}_lr_{args.lr}_S_{args.seq_len}_eta_min_{args.eta_min}_keep_prob_{args.keep_prob}_train_steps_{train_steps_label}{strides_label}{corres_mode}_lw_{args.local_window}_num_workers_{args.num_workers}{animal_label}"
    
    if os.path.isdir(output_folder):
        output_folder = f"{output_folder}_RE_RUN"

    os.makedirs(output_folder, exist_ok=True)
    pbar = tqdm(dataloop(), desc="Training...", total=args.train_steps)
    print("Staring training...")
    for sample_idx, sample in enumerate(pbar):
        num_iters += 1
        canon = sample["canon"].float().cuda()                       # [B, H, W, 4, 3]
        canon_idx = sample["canon_idx"].long().cuda()                # [B, H, W, 4]
        occup_gt = sample["occup"].float().cuda()                    # [B, H, W, 4]
        imgs = sample["imgs"].permute(0,1,4,2,3).float().cuda()      # [B, 3, H, W]
        masks = sample["masks"].float().cuda()                       # [B, H, W]

        B, S, H, W, _, _ = canon.shape 

        # Get DINOv2 features
        with torch.no_grad():
            imgs = imgs / 255.0
            imgs = DINO_TRANSFORMS(imgs.view(B*S, 3, H, W))
            out = dino_model.forward_features(imgs)
            ft = out["x_norm_patchtokens"].view(B, S, num_patches, args.dino_dim)
         
        pts3d, conf, occup, desc = model(ft, imgs.view(B, S, 3, H, W))
        # desc -> [B, H, W, 4, 64]

        pts3d = pts3d.reshape(B, S, H, W, 4, 3)
        mask = masks.float().unsqueeze(-1).repeat(1,1,1,1,4)
 
        # InfoNCE loss for descriptor head 
        loss = info_nce_query_target(
            desc.view(B, S, H, W, 4, args.descriptor_dim),
            canon_idx.view(B, S, H, W, 4),
            occup_gt.view(B, S, H, W, 4),
            num_anchors=512,
            num_neg=32,
            local_window=args.local_window,
            temperature=0.07
        )
        loss.backward()

        if args.clip_grad:
            torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
        elif args.clip_grad_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optim.step()
        optim.zero_grad()

        if args.cosine_lr:
            scheduler.step()

        wandb_log_dict = {
            "loss": loss,
            "desc_loss": loss,
            "lr": optim.param_groups[0]["lr"]
        }
                
        if sample_idx % 500 == 0:
            print(f"{sample_idx=}, {loss=}")

        if (sample_idx + 1) < args.save_step and (sample_idx + 1) % 1000 == 0:
            save_model(model, args, str(sample_idx+1).zfill(6), output_folder)

        if (sample_idx + 1) % args.save_step == 0:
            save_model(model, args, str(sample_idx+1).zfill(6), output_folder)

        if (sample_idx + 1) % args.test_step == 0 or sample_idx == 0:
            tracking_acc_w_desc = test_model_tracking(
                test_loader,
                model,
                dino_model,
                args,
                use_desc=True
            )
            if args.wandb:
                for key, val in tracking_acc_w_desc.items():
                    wandb_log_dict[f"test_{key}_w_desc"] = val
               
        if args.wandb:
            wandb.log(wandb_log_dict, step=num_iters)

    print("Saving final checkpoint...")
    save_model(model, args, "FINAL", output_folder)
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("DualPM Transformer")
    parser.add_argument("--lr", default=0.0001, type=float)
    parser.add_argument("--batch_size", default=12, type=int)
    parser.add_argument("--data_root", default="/dualpm_dataset", type=str)
    parser.add_argument("--image_size", default=(518,518))
    parser.add_argument("--clip_grad", action="store_true")
    parser.add_argument("--clip_grad_norm", action="store_true")
    parser.add_argument("--dino_dim", default=1024, type=int)
    parser.add_argument("--dino_model", default="dinov2_vitl14")
    parser.add_argument("--num_heads", default=8, type=int)
    parser.add_argument("--num_layers", default=4, type=int)
    parser.add_argument("--conf_alpha", default=1.0, type=float)

    parser.add_argument("--save_root", default="/dualpm_single_transformer_w_varen_temporal_desc")
    parser.add_argument("--ckpt_path", default="/your/path/to/CEFFYL_wo_desc.pth") 
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--train_steps", default=5000, type=int)
    parser.add_argument("--save_step", default=1000, type=int)
    parser.add_argument("--test_step", default=1000, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eta_min", default=0.000005, type=float)

    parser.add_argument("--cosine_lr", action="store_true")

    parser.add_argument("--horse_dloc", default="/horse10_adam/horse10")
    parser.add_argument("--horse_mloc", default="/horse10_imgs_masks_NEW_centre_crop")

    parser.add_argument("--descriptor_dim", default=64, type=int)
    parser.add_argument("--seq_len", default=2, type=int)
    parser.add_argument("--num_memory_tokens", default=64, type=int)

    parser.add_argument("--vp_corres_mode", default="face")
    parser.add_argument("--frame_strides", type=int, nargs="+", default=[1, 2, 3, 4, 5]) # Every 5 frames currently, so [1,2,3]=[5,10,15]
    parser.add_argument("--keep_prob", default=0.1, type=float)
    parser.add_argument("--local_window", default=16, type=int)

    parser.add_argument("--num_workers", default=8, type=int)

    # Which CEFFYL model the descriptor head is for (--ckpt_path must be that stage-1 model): horse (VarenPoser,
    # --data_root), dog / cat (synthetic sequences + correspondences) or joint (all three)
    parser.add_argument("--animal", default="horse", choices=["horse", "dog", "cat", "joint"])
    parser.add_argument("--showground_root", default="/your/path/to/showground_DENSE", type=str)  # in-training test (dog / cat / joint)
    parser.add_argument("--dog_data_root", default="/your/path/to/dog_training/sequences_interp", type=str)
    parser.add_argument("--cat_data_root", default="/your/path/to/cat_training/sequences_interp", type=str)
    parser.add_argument("--dog_corres_root", default="/your/path/to/synth_corres/dog", type=str)
    parser.add_argument("--cat_corres_root", default="/your/path/to/synth_corres/cat", type=str)
    parser.add_argument("--pointmap_type", default="standardised", choices=["standardised", "original"])  # dog / cat / joint
    parser.add_argument("--skip_penetrating", action="store_true")  # dog / cat / joint: drop self-penetrating frames
    # joint only: samples per species (10k each, as the CEFFYL-joint descriptor head)
    parser.add_argument("--horse_limit_seqs", default=10000, type=int)
    parser.add_argument("--dog_limit_seqs", default=10000, type=int)
    parser.add_argument("--cat_limit_seqs", default=10000, type=int)

    args = parser.parse_args()

    train(args)

