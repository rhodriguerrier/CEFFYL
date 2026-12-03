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

## Checkpoints

Checkpoints for CEFFYL (default trained with VarenPoser horses), CEFFYL-dog, CEFFYL-cat and CEFFYL-joint can be found on [Hugging Face](https://huggingface.co/rhodriguerrier/CEFFYL).

## Training Datasets

### VarenPoser

The default CEFFYL model is trained on [VarenPoser](https://arxiv.org/abs/2603.10125) with amodal canonical pointmaps that we render from the VAREN fits. Due to the VarenPoser / VAREN / PFERD data licences we do not redistribute the pointmap data that we generate. Instead, it can be easily generated using `scripts/gen_varen_pointmaps_JOB_SPLIT_w_stride.py`. Instructions on generation are as follows:

1. **Download VarenPoser with intrinsics:** Go to the dataset's [drive folder](https://drive.google.com/drive/folders/1P6ZKnnl2FXhkeCkMQUyRE3MdF2DuBxFA?usp=drive_link), download the `videov4_tar_with_intrinsics.tar` and decompress in your `<data_root>`. This should create a folder called `videov4_tar`.
2. **Extract Shards:** Inside the new `videov4_tar` folder will be 1,171 shard tar folders. Extract each of these using:
```bash
cd <data_root>/videov4_tar
for f in shard_*.tar.gz; do
  n=$(basename $f .tar.gz); n=${n#shard_}; d=sample_$(printf %06d $((10#$n)))
  mkdir -p $d && tar xzf $f -C $d
done
```
3. **Download VAREN Model Files:** Go to [varen.is.tue.mpg.de](https://varen.is.tue.mpg.de/) and download `VAREN.pkl` and `varen.pth` in `<data_root>/varen_models/`.
4. **Install Extra Dependencies:** On top of the CEFFYL environment, download the following for the pointmap generation script:
```bash
pip install varen==1.1.3 trimesh==5.2.0 rtree==1.4.1
```
5. **Generate Pointmaps:** To follow the CEFFYL paper, generate every 5th frame with 4 amodal layers, 518 resolution and 10% of the mask pixels per frame. This reduces generation time. The work is split into 20 jobs of 58 sequences each (`--job_id 0 ... 19`) and the last 11 sequences are not used in training. This is so they can be run in parallel on HPC clusters to avoid a long generation time. The run command looks like:
```bash
python scripts/gen_varen_pointmaps_JOB_SPLIT_w_stride.py \
       --job_id [0...19] \
       --dataset_root <data_root>/videov4_tar \
       --varen_path <data_root>/varen_models \
       --save_root <data_root>
```
This will write `<data_root>/pointmaps_518_keep_prob_0.1/sample_XXXXXXXX/NNNNNN.npz` for sequences 0-1159 (1,160 sequences x 120 frames, ~123 GB). Each `.npz` holds `canon`, `posed`, `occup`, `face_idx` and `bary_map` ([518, 518, 4, ...]).

5. Train with `--data_root <data_root>` (see Training).

### Other Animals

TODO - Include information on synthetic dog and cat datasets.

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
