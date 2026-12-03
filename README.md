# CEFFYL: Modelling Deformable Shape for Improved Point Tracking

## [Project Page](https://rhodriguerrier.github.io/CEFFYL) | [Paper](https://rhodriguerrier.github.io/CEFFYL) | [BibTeX](#citing-ceffyl)

This is the official implementation of CEFFYL which maps pixels from a query and target image to a shared amodal, canonical shape to faciliated long-term point tracking.
![Figure](./assets/ceffyl_main_dense_compressed.pdf)

Work in progress, more details coming soon.

## Environment

Our work was conducted on ARM architecture and used H100 GPUs. Create the following environment in order to run any train/eval code in this repo:

```
conda create -n ceffyl -c conda-forge python=3.10 pip -y && conda activate ceffyl
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install numpy==2.2.6 pillow==12.1.0 opencv-python-headless==5.0.0.93 \
            matplotlib==3.10.9 tqdm==4.67.1 einops==0.8.2 \
            imageio==2.37.2 wandb==0.23.1
```

## Data & Checkpoints

TODO - add details on where to download training data, benchmarks and checkpoints.

## Training

CEFFYL is trained using a single NVIDIA GH200 Grace Hopper Superchip (96 GB HBM3) on Isambard-AI and takes roughly 12 hours for the default horse model.

Stage 1: amodal, canonical training

```
# CEFFYL (horse, VarenPoser)
python train_CEFFYL.py --animal horse \
    --data_root /path/to/equine4d_dataset \
    --lr 5e-5 --batch_size 12 --train_steps 50000 --scheduler --clip_grad \
    --frame_strides 1 2 3 4 5 --num_workers 8 \
    --horse_dloc /path/to/horse10 --horse_mloc /path/to/horse10_imgs_masks_NEW_centre_10_crop \
    --save_root /path/to/checkpoints [--wandb]

# CEFFYL-dog / CEFFYL-cat (synthetic sequences, standardised canonical space)
python train_CEFFYL.py --animal dog \
    --dog_data_root /path/to/dog_training/sequences_interp \
    --pointmap_type standardised --skip_penetrating \
    --lr 5e-5 --batch_size 12 --train_steps 50000 --scheduler --clip_grad \
    --frame_strides 1 2 3 4 5 --num_workers 8 \
    --showground_root /path/to/showground_DENSE \
    --save_root /path/to/checkpoints [--wandb]
#   for the cat model: --animal cat --cat_data_root /path/to/cat_training/sequences_interp

# CEFFYL-joint (horse + dog + cat, 33,333 / 33,333 / 33,334 samples by default)
python train_CEFFYL.py --animal joint \
    --data_root /path/to/equine4d_dataset \
    --dog_data_root /path/to/dog_training/sequences_interp \
    --cat_data_root /path/to/cat_training/sequences_interp \
    --pointmap_type standardised --skip_penetrating \
    --lr 5e-5 --batch_size 12 --train_steps 50000 --scheduler --clip_grad \
    --frame_strides 1 2 3 4 5 --num_workers 8 \
    --showground_root /path/to/showground_DENSE \
    --save_root /path/to/checkpoints [--wandb]
```

Stage 2: Descriptor heads (base model frozen, only desc head trained)

```
# CEFFYL (horse)
python train_CEFFYL_desc_head.py --animal horse --ckpt_path /path/to/CEFFYL_horse.pth \
    --data_root /path/to/equine4d_dataset \
    --lr 1e-4 --batch_size 12 --train_steps 2000 --clip_grad_norm \
    --descriptor_dim 64 --vp_corres_mode face --frame_strides 1 2 3 4 5 --num_workers 8 \
    --horse_dloc /path/to/horse10 --horse_mloc /path/to/horse10_imgs_masks_NEW_centre_10_crop \
    --save_root /path/to/checkpoints [--wandb]

# CEFFYL-dog / CEFFYL-cat
python train_CEFFYL_desc_head.py --animal dog --ckpt_path /path/to/CEFFYL_dog.pth \
    --dog_data_root /path/to/dog_training/sequences_interp --dog_corres_root /path/to/synth_corres/dog \
    --pointmap_type standardised --skip_penetrating \
    --lr 1e-4 --batch_size 12 --train_steps 2000 --clip_grad_norm \
    --descriptor_dim 64 --vp_corres_mode face --frame_strides 1 2 3 4 5 --num_workers 8 \
    --showground_root /path/to/showground_DENSE \
    --save_root /path/to/checkpoints [--wandb]
#   for the cat model: --animal cat --ckpt_path /path/to/CEFFYL_cat.pth
#                      --cat_data_root /path/to/cat_training/sequences_interp --cat_corres_root /path/to/synth_corres/cat

# CEFFYL-joint (10k horse + 10k dog + 10k cat samples by default)
python train_CEFFYL_desc_head.py --animal joint --ckpt_path /path/to/CEFFYL_joint.pth \
    --data_root /path/to/equine4d_dataset \
    --dog_data_root /path/to/dog_training/sequences_interp --dog_corres_root /path/to/synth_corres/dog \
    --cat_data_root /path/to/cat_training/sequences_interp --cat_corres_root /path/to/synth_corres/cat \
    --pointmap_type standardised --skip_penetrating \
    --lr 1e-4 --batch_size 12 --train_steps 2000 --clip_grad_norm \
    --descriptor_dim 64 --vp_corres_mode face --frame_strides 1 2 3 4 5 --num_workers 8 \
    --showground_root /path/to/showground_DENSE \
    --save_root /path/to/checkpoints [--wandb]
```

## Evaluation

```
python point_track_eval_CEFFYL.py --ckpt_path /path/to/checkpoint.pth \
    --dname <horse10 | sg_horse | sg_dog | sg_cat | pferd> \
    --add_desc_head --desc_dim 64 --topk 25 --filter_w_occup \
    --horse_dloc /path/to/horse10 --horse_mloc /path/to/horse10_imgs_masks_NEW_centre_10_crop \
    --showground_root /path/to/showground_DENSE --pferd_root /path/to/pferd_eval_data/seqs_buffer_10
```

## Citing CEFFYL
```bibtex
@article{
  title={{CEFFYL}: Modelling Deformable Object Shape for Improved Point Tracking},
  author={Guerrier, Rhodri and Dar Khalil, Ahmad and Harley, Adam W. and Damen, Dima},
  journal={arXiv preprint},
  year={2026}
}
```
