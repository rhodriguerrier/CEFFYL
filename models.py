import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dpt_head import DPTHead
from dpt_head_w_cnn import DPTHead as DPTHead_w_cnn
from dpt_head_w_cnn_DYNAMIC import DPTHead as DPTHead_w_cnn_DYNAMIC
from cnn_features import ResNetFPN
from vggt_layers.block import Block as VGGT_BLOCK
from vggt_layers.block_w_mask_attn import Block as VGGT_BLOCK_w_mask_attn
from vggt_layers.rope import RotaryPositionEmbedding2D, PositionGetter


RESNET_MEAN = [0.485, 0.456, 0.406]
RSENET_STD = [0.229, 0.224, 0.225]


class TemporalMemoryAdapter(nn.Module):
    def __init__(
        self,
        dim,
        num_frames,
        num_memory_tokens=32,
        num_heads=8,
        mlp_ratio=4,
    ):
        super().__init__()

        self.memory = nn.Parameter(
            torch.randn(num_memory_tokens, dim) * 0.02
        )
        # [Smax, 1, C]
        self.frame_embed = nn.Parameter(
            torch.randn(num_frames, 1, dim) * 0.02
        )

        self.patch_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)

        self.write_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.memory_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.read_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(),
            nn.Linear(mlp_ratio * dim, dim),
        )

        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        x: [B, S, P, C]
        """
        residual = x

        B, S, P, C = x.shape

        # --------------------------------------------------
        # 1. Add frame embeddings
        # frame_embed[:S] -> [S, 1, C]
        # broadcast to [B, S, P, C]
        # --------------------------------------------------
        x = x + self.frame_embed[:S].unsqueeze(0)

        # --------------------------------------------------
        # 2. Flatten patches across time per batch sample
        # [B, S, P, C] -> [B, S*P, C]
        # --------------------------------------------------
        patches = x.reshape(B, S * P, C)
        patches = self.patch_norm(patches)

        # --------------------------------------------------
        # 3. Batch-specific memory
        # [1, M, C] -> [B, M, C]
        # --------------------------------------------------
        memory = self.memory.unsqueeze(0).expand(B, -1, -1)

        # --------------------------------------------------
        # 4. Write
        # --------------------------------------------------
        mem_update, _ = self.write_attn(
            query=self.memory_norm(memory),
            key=patches,
            value=patches,
        )

        memory = memory + mem_update

        # --------------------------------------------------
        # 5. Memory self-attention
        # --------------------------------------------------
        mem_update, _ = self.memory_attn(
            self.memory_norm(memory),
            self.memory_norm(memory),
            self.memory_norm(memory),
        )

        memory = memory + mem_update

        # --------------------------------------------------
        # 6. Read
        # --------------------------------------------------
        patch_update, _ = self.read_attn(
            query=patches,
            key=self.memory_norm(memory),
            value=self.memory_norm(memory),
        )

        patches = patches + patch_update

        # --------------------------------------------------
        # 7. MLP
        # --------------------------------------------------
        patches = patches + self.mlp(
            self.final_norm(patches)
        )

        # --------------------------------------------------
        # 8. Restore shape
        # --------------------------------------------------
        patches = patches.reshape(B, S, P, C)

        return residual + patches


class SpatioTemporalNetwork(nn.Module):
    def __init__(
        self,
        H=518,
        W=518,
        embed_dim=1024,
        num_heads=8,
        num_layers=4,
        num_patches=1369, # [518,518] -> DINOv2 -> [37,37] = 1369
        pts_activation="linear",
        conf_activation="expp1",
        add_desc_head=False,
        desc_dim=64,
        num_temporal_frames=2,
        num_memory_tokens=64,
        duplicate_dpt_mode=None,
        turn_off_temporal=False
    ):
        super().__init__()
        self.H, self.W = H, W
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_patches = num_patches

        if self.num_layers == 2 and duplicate_dpt_mode == "balance":
            self.intermediate_layer_idx = np.array([0,0,1,1]).astype(int)
        elif self.num_layers == 2 and duplicate_dpt_mode == "deep_bias":
            self.intermediate_layer_idx = np.array([0,1,1,1]).astype(int)
        else:
            self.intermediate_layer_idx = np.linspace(0, self.num_layers-1, 4).astype(int)

        print(f"### {self.num_layers=}, {duplicate_dpt_mode=}, {self.intermediate_layer_idx=} ###")

        self.add_desc_head = add_desc_head
        self.desc_dim = desc_dim

        self.turn_off_temporal = turn_off_temporal
 
        # Single frame module
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.frame_blocks = nn.ModuleList([
            VGGT_BLOCK(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                init_values=0.01,
                qk_norm=True,
                rope=self.rope
            )
            for _ in range(num_layers)
        ])
        self.position_getter = PositionGetter()

        # Temporal modules
        if not self.turn_off_temporal:
            self.temporal_modules = nn.ModuleDict({
                str(layer_idx): TemporalMemoryAdapter(
                    dim=embed_dim,
                    num_frames=num_temporal_frames,
                    num_memory_tokens=num_memory_tokens
                )
                for layer_idx in self.intermediate_layer_idx
            })
        else:
            print(f"Removing temporal layers...")
 
        # Heads
        self.dpt_head = DPTHead(
            dim_in=embed_dim,
            output_dim=(5 * 4),
            intermediate_layer_idx=self.intermediate_layer_idx,
            multi_conf=4,
            predict_occ=True,
            activation=pts_activation
        )
 
        if self.add_desc_head:
            self.desc_head = DPTHead_w_cnn(
                dim_in=embed_dim,
                output_dim=(self.desc_dim * 4),
                intermediate_layer_idx=self.intermediate_layer_idx,
                multi_conf=0, # No confidence needed for this head
                predict_occ=False,
                activation="linear", # Activate outside of the head
            )

    def forward(self, x, imgs):
        # patch_mask -> [B, S, P] or None
        B, S, P, C = x.shape

        pos = self.position_getter(B*S, self.H//14, self.W//14, device=x.device)

        # Extract transformer features
        tokens_list = []
        for layer_idx in range(self.num_layers):
            # [B, S, P, C] -> [B*S, P, C]
            x = x.view(B * S, P, C)
            x = self.frame_blocks[layer_idx](x=x, pos=pos)

            # Return to [B, S, P, C]
            x = x.view(B, S, P, C)

            # If adding temporal module, then forward pass here
            if layer_idx in self.intermediate_layer_idx and not self.turn_off_temporal:
                temporal_kwargs = {"x": x}
                x = self.temporal_modules[str(layer_idx)](x)

            tokens_list.append(x)

        # Run canonical head
        pts3d, pts3d_conf, pts3d_occup = self.dpt_head(
            tokens_list,
            imgs,
            patch_start_idx=0
        )

        # Run descriptor head if needed
        desc = None
        if self.add_desc_head:
            desc, _, _ = self.desc_head(
                tokens_list,
                imgs,
                patch_start_idx=0
            ) # [B, S, H, W, A*descriptor_dim]
            desc = desc.view(B, S, self.H, self.W, 4, self.desc_dim)
            desc = F.normalize(desc, dim=-1)

        return pts3d, pts3d_conf, pts3d_occup, desc
