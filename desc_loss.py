import torch
import torch.nn.functional as F


# ============================================================
# QUERY ANCHOR SAMPLING
# ============================================================

@torch.no_grad()
def _sample_query_anchors(
    query_occ,
    num_anchors,
):
    """
    Sample occupied pixels from the QUERY frame.

    query_occ:
        [B, H, W, A]

    Returns:
        anchor_flat:
            [B, N]

        valid:
            [B, N]

    The flattened index uses the [H, W, A] layout:
        flat = (y * W + x) * A + a
    """

    B, H, W, A = query_occ.shape
    device = query_occ.device

    HW_A = H * W * A

    occ_flat = query_occ.reshape(B, HW_A)

    n = min(num_anchors, HW_A)

    # Random scores allow us to select random occupied pixels
    # without constructing a full randperm for every sample.
    scores = torch.rand(
        B,
        HW_A,
        device=device,
    )

    scores.masked_fill_(
        ~occ_flat,
        -1.0,
    )

    anchor_flat = torch.topk(
        scores,
        k=n,
        dim=1,
        largest=True,
        sorted=False,
    ).indices

    valid = occ_flat.gather(
        1,
        anchor_flat,
    )

    return anchor_flat, valid


# ============================================================
# FIND QUERY -> TARGET MATCHES
# ============================================================

@torch.no_grad()
def _find_target_matches(
    query_canon,
    target_canon,
    target_occ,
    query_anchor_flat,
):
    """
    For each query anchor, find an occupied TARGET pixel
    having the same canonical ID.

    query_canon:
        [B, H, W, A]

    target_canon:
        [B, H, W, A]

    target_occ:
        [B, H, W, A]

    query_anchor_flat:
        [B, N]

    Returns:
        target_flat:
            [B, N]

        valid:
            [B, N]
    """

    B, H, W, A = query_canon.shape
    device = query_canon.device

    HW_A = H * W * A
    N = query_anchor_flat.shape[1]

    query_canon_flat = query_canon.reshape(
        B,
        HW_A,
    )

    target_canon_flat = target_canon.reshape(
        B,
        HW_A,
    )

    target_occ_flat = target_occ.reshape(
        B,
        HW_A,
    )

    # Canonical ID for each query anchor.
    anchor_canon = query_canon_flat.gather(
        1,
        query_anchor_flat,
    )

    target_flat = torch.zeros(
        B,
        N,
        dtype=torch.long,
        device=device,
    )

    valid = torch.zeros(
        B,
        N,
        dtype=torch.bool,
        device=device,
    )

    # This loop is only over batch samples.
    #
    # It is intentionally NOT a loop over anchors.
    #
    # With batch size 6 or 12 this is cheap compared with the
    # original 2048-anchor Python loop.
    for b in range(B):

        occupied_idx = torch.where(
            target_occ_flat[b]
        )[0]

        if occupied_idx.numel() == 0:
            continue

        occupied_canon = target_canon_flat[
            b,
            occupied_idx,
        ]

        # Sort target occupied pixels by canonical ID.
        order = torch.argsort(
            occupied_canon
        )

        sorted_canon = occupied_canon[
            order
        ]

        sorted_idx = occupied_idx[
            order
        ]

        anchor_c = anchor_canon[b]

        # Find the range belonging to each query canonical ID.
        left = torch.searchsorted(
            sorted_canon,
            anchor_c,
            right=False,
        )

        right = torch.searchsorted(
            sorted_canon,
            anchor_c,
            right=True,
        )

        counts = right - left

        has_match = counts > 0

        if not has_match.any():
            continue

        # Randomly choose one target occurrence of the
        # matching canonical ID.
        random_offset = (
            torch.rand(
                N,
                device=device,
            )
            * counts.clamp_min(1)
        ).long()

        selected_pos = (
            left + random_offset
        )

        selected_pos = selected_pos.clamp(
            0,
            sorted_idx.numel() - 1,
        )

        target_flat[b] = sorted_idx[
            selected_pos
        ]

        valid[b] = has_match

    return target_flat, valid


# ============================================================
# LOCAL TARGET NEGATIVE SAMPLING
# ============================================================

@torch.no_grad()
def _sample_local_negatives(
    target_canon,
    target_occ,
    target_flat,
    anchor_canon,
    num_neg,
    local_window,
):
    """
    Sample NEGATIVES around the POSITIVE TARGET PIXEL.

    target_canon:
        [B, H, W, A]

    target_occ:
        [B, H, W, A]

    target_flat:
        [B, N]

        Flattened indices of the POSITIVE target pixels.

    anchor_canon:
        [B, N]

        Canonical ID of the query/positive.

    Returns:
        neg_flat:
            [B, N, K]

        neg_valid:
            [B, N, K]

    A valid negative must:

        1. Be inside the target image.
        2. Be occupied.
        3. Be in the local window around the POSITIVE TARGET.
        4. Have a different canonical ID from the query/positive.

    IMPORTANT:
        The local window is centred on target_flat, NOT on
        the original query pixel.
    """

    B, H, W, A = target_canon.shape
    device = target_canon.device

    N = target_flat.shape[1]

    HW_A = H * W * A

    # --------------------------------------------------------
    # Decode the POSITIVE TARGET coordinates.
    #
    # Flattening convention:
    #
    # flat = (y * W + x) * A + a
    # --------------------------------------------------------

    a = target_flat % A

    tmp = target_flat // A

    x = tmp % W
    y = tmp // W

    # --------------------------------------------------------
    # Create local spatial offsets.
    #
    # local_window=16 gives:
    #
    # 33 x 33 = 1089 spatial locations
    # --------------------------------------------------------

    offsets = torch.arange(
        -local_window,
        local_window + 1,
        device=device,
    )

    dy, dx = torch.meshgrid(
        offsets,
        offsets,
        indexing="ij",
    )

    dy = dy.reshape(-1)
    dx = dx.reshape(-1)

    num_xy = dy.numel()

    # --------------------------------------------------------
    # Construct candidate coordinates around the POSITIVE.
    #
    # Shape:
    #
    # [B, N, num_xy]
    # --------------------------------------------------------

    cand_y = (
        y.unsqueeze(-1)
        + dy.view(1, 1, num_xy)
    )

    cand_x = (
        x.unsqueeze(-1)
        + dx.view(1, 1, num_xy)
    )

    # Check image boundaries before clamping.
    inside_xy = (
        (cand_y >= 0)
        & (cand_y < H)
        & (cand_x >= 0)
        & (cand_x < W)
    )

    # Clamp so that subsequent tensor indexing is valid.
    cand_y = cand_y.clamp(
        0,
        H - 1,
    )

    cand_x = cand_x.clamp(
        0,
        W - 1,
    )

    # --------------------------------------------------------
    # Expand over anchor dimension A.
    #
    # [B,N,num_xy]
    #
    # ->
    #
    # [B,N,num_xy,A]
    # --------------------------------------------------------

    cand_y = cand_y.unsqueeze(-1).expand(
        B,
        N,
        num_xy,
        A,
    )

    cand_x = cand_x.unsqueeze(-1).expand(
        B,
        N,
        num_xy,
        A,
    )

    cand_a = torch.arange(
        A,
        device=device,
    ).view(
        1,
        1,
        1,
        A,
    ).expand(
        B,
        N,
        num_xy,
        A,
    )

    inside = inside_xy.unsqueeze(-1).expand(
        B,
        N,
        num_xy,
        A,
    )

    # --------------------------------------------------------
    # Convert [y,x,a] -> flattened [H,W,A] index.
    # --------------------------------------------------------

    cand_flat = (
        (cand_y * W + cand_x) * A
        + cand_a
    )

    num_candidates = num_xy * A

    cand_flat = cand_flat.reshape(
        B,
        N,
        num_candidates,
    )

    inside = inside.reshape(
        B,
        N,
        num_candidates,
    )

    # --------------------------------------------------------
    # Flatten target annotations.
    # --------------------------------------------------------

    target_canon_flat = target_canon.reshape(
        B,
        HW_A,
    )

    target_occ_flat = target_occ.reshape(
        B,
        HW_A,
    )

    # --------------------------------------------------------
    # Gather occupancy and canonical IDs for all candidates.
    # --------------------------------------------------------

    candidate_occ = torch.gather(
        target_occ_flat,
        1,
        cand_flat.reshape(
            B,
            -1,
        ),
    ).reshape(
        B,
        N,
        num_candidates,
    )

    candidate_canon = torch.gather(
        target_canon_flat,
        1,
        cand_flat.reshape(
            B,
            -1,
        ),
    ).reshape(
        B,
        N,
        num_candidates,
    )

    # --------------------------------------------------------
    # Valid negatives:
    #
    #   inside image
    #   occupied
    #   DIFFERENT canonical ID
    # --------------------------------------------------------

    valid = (
        inside
        & candidate_occ
        & (
            candidate_canon
            != anchor_canon.unsqueeze(-1)
        )
    )

    # --------------------------------------------------------
    # Randomly select K negatives.
    #
    # We use random scores + topk rather than randperm.
    # --------------------------------------------------------

    K = min(
        num_neg,
        num_candidates,
    )

    random_scores = torch.rand(
        B,
        N,
        num_candidates,
        device=device,
    )

    random_scores.masked_fill_(
        ~valid,
        -1.0,
    )

    values, indices = torch.topk(
        random_scores,
        k=K,
        dim=-1,
        largest=True,
        sorted=False,
    )

    neg_flat = torch.gather(
        cand_flat,
        -1,
        indices,
    )

    neg_valid = values >= 0.0

    return neg_flat, neg_valid


# ============================================================
# QUERY -> TARGET INFO NCE
# ============================================================

def info_nce_query_target(
    descriptors,
    canon_idx,
    occupancy,
    num_anchors=512,
    num_neg=32,
    local_window=16,
    temperature=0.07,
):
    """
    Query -> target descriptor InfoNCE.

    INPUTS
    ------

    descriptors:
        [B, 2, H, W, A, F]

        Frame 0 = query
        Frame 1 = target

        IMPORTANT:
        Descriptors are assumed to ALREADY be L2-normalised
        by the model.

        Therefore we DO NOT call F.normalize() here.

    canon_idx:
        [B, 2, H, W, A]

        Canonical identity at each pixel.

    occupancy:
        [B, 2, H, W, A]

        Whether each pixel/anchor location is occupied.


    LOSS
    ----

    For each sampled query pixel:

        query descriptor
              |
              | same canonical ID
              v
        target positive
              |
              | local +/- window
              v
        nearby target negatives

    InfoNCE is calculated independently for every query anchor.

    The positive is always logit 0.
    """

    B, S, H, W, A, Fdim = descriptors.shape

    assert S == 2, (
        f"Expected S=2 (query,target), got S={S}"
    )

    device = descriptors.device

    # --------------------------------------------------------
    # Split query and target.
    # --------------------------------------------------------

    query_desc = descriptors[:, 0]
    target_desc = descriptors[:, 1]

    query_canon = canon_idx[:, 0]
    target_canon = canon_idx[:, 1]

    query_occ = occupancy[:, 0].bool()
    target_occ = occupancy[:, 1].bool()

    # --------------------------------------------------------
    # Sample query anchors.
    # --------------------------------------------------------

    anchor_flat, anchor_valid = _sample_query_anchors(
        query_occ=query_occ,
        num_anchors=num_anchors,
    )

    N = anchor_flat.shape[1]

    # --------------------------------------------------------
    # Find matching target positives.
    # --------------------------------------------------------

    target_flat, match_valid = _find_target_matches(
        query_canon=query_canon,
        target_canon=target_canon,
        target_occ=target_occ,
        query_anchor_flat=anchor_flat,
    )

    valid_anchor = (
        anchor_valid
        & match_valid
    )

    if not valid_anchor.any():
        return descriptors.new_zeros(())

    # --------------------------------------------------------
    # Flatten descriptors.
    #
    # IMPORTANT:
    #
    # We do NOT normalize here.
    #
    # The model already outputs unit-length descriptors.
    # Therefore:
    #
    #       descriptor_a dot descriptor_b
    #
    # is already cosine similarity.
    # --------------------------------------------------------

    HW_A = H * W * A

    query_desc_flat = query_desc.reshape(
        B,
        HW_A,
        Fdim,
    )

    target_desc_flat = target_desc.reshape(
        B,
        HW_A,
        Fdim,
    )

    # --------------------------------------------------------
    # Gather query descriptors.
    # --------------------------------------------------------

    anchor_feats = torch.gather(
        query_desc_flat,
        1,
        anchor_flat.unsqueeze(-1).expand(
            -1,
            -1,
            Fdim,
        ),
    )

    # --------------------------------------------------------
    # Gather POSITIVE target descriptors.
    # --------------------------------------------------------

    positive_feats = torch.gather(
        target_desc_flat,
        1,
        target_flat.unsqueeze(-1).expand(
            -1,
            -1,
            Fdim,
        ),
    )

    # --------------------------------------------------------
    # Query canonical IDs.
    # --------------------------------------------------------

    query_canon_flat = query_canon.reshape(
        B,
        HW_A,
    )

    anchor_canon = torch.gather(
        query_canon_flat,
        1,
        anchor_flat,
    )

    # --------------------------------------------------------
    # Sample NEGATIVES around the POSITIVE TARGET.
    # --------------------------------------------------------

    neg_flat, neg_valid = _sample_local_negatives(
        target_canon=target_canon,
        target_occ=target_occ,
        target_flat=target_flat,
        anchor_canon=anchor_canon,
        num_neg=num_neg,
        local_window=local_window,
    )

    K = neg_flat.shape[-1]

    # --------------------------------------------------------
    # Gather NEGATIVE TARGET DESCRIPTORS.
    #
    # Shape:
    #
    # [B,N,K,F]
    #
    # These are descriptors from the TARGET FRAME around
    # the POSITIVE TARGET PIXEL.
    # --------------------------------------------------------

    negative_feats = torch.gather(
        target_desc_flat,
        1,
        neg_flat.reshape(
            B,
            -1,
        ).unsqueeze(-1).expand(
            -1,
            -1,
            Fdim,
        ),
    ).reshape(
        B,
        N,
        K,
        Fdim,
    )

    # --------------------------------------------------------
    # POSITIVE SIMILARITY
    #
    # Descriptors are already normalized, so this is cosine
    # similarity directly.
    # --------------------------------------------------------

    positive_logits = (
        anchor_feats
        * positive_feats
    ).sum(
        dim=-1,
        keepdim=True,
    )

    # --------------------------------------------------------
    # NEGATIVE SIMILARITIES
    #
    # [B,N,F]
    #     x
    # [B,N,K,F]
    #
    # -> [B,N,K]
    # --------------------------------------------------------

    negative_logits = (
        negative_feats
        * anchor_feats.unsqueeze(-2)
    ).sum(
        dim=-1,
    )

    # --------------------------------------------------------
    # Temperature scaling.
    # --------------------------------------------------------

    positive_logits = (
        positive_logits
        / temperature
    )

    negative_logits = (
        negative_logits
        / temperature
    )

    # --------------------------------------------------------
    # Mask invalid negative slots.
    #
    # Invalid slots are -inf so they contribute zero probability
    # to the softmax denominator.
    # --------------------------------------------------------

    negative_logits = negative_logits.masked_fill(
        ~neg_valid,
        float("-inf"),
    )

    # --------------------------------------------------------
    # [B,N,1+K]
    #
    # Index 0 is ALWAYS the positive.
    # Indices 1: are negatives.
    # --------------------------------------------------------

    logits = torch.cat(
        [
            positive_logits,
            negative_logits,
        ],
        dim=-1,
    )

    # --------------------------------------------------------
    # Per-anchor InfoNCE.
    #
    # Each query pixel has its OWN softmax:
    #
    #       positive vs its local target negatives
    #
    # We do NOT softmax across different query anchors.
    # --------------------------------------------------------

    log_prob = F.log_softmax(
        logits,
        dim=-1,
    )

    anchor_loss = -log_prob[..., 0]

    # --------------------------------------------------------
    # Only anchors with a valid target correspondence contribute.
    # --------------------------------------------------------

    anchor_loss = anchor_loss.masked_select(
        valid_anchor,
    )

    if anchor_loss.numel() == 0:
        return descriptors.new_zeros(())

    return anchor_loss.mean()
