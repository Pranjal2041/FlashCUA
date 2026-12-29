"""Draft vocab pruning, zero-sync greedy MTP verify, fast CoW copy, one-pass prefill, PLE checkpoints, and ngram index fast-path."""
from __future__ import annotations

from _patchlib import CopyFile, Edit, FilePatch, PatchItem

_MTP_HELPER_BLOCK = '''
# [FLASHCUA_DRAFT_VOCAB_PATCH_V1]
import os as _fcua_os
import torch.distributed as _fcua_dist
import torch.nn.functional as _fcua_F
from vllm.logger import init_logger as _fcua_init_logger

_fcua_logger = _fcua_init_logger(__name__)


def _fcua_exact_global_argmax_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Ascend NPU-safe NaN-aware argmax matching vLLM greedy_argmax semantics."""
    return logits.masked_fill(torch.isnan(logits), float("-inf")).argmax(dim=-1)


def _fcua_get_draft_vocab_spec(total_vocab: int) -> tuple[int, int]:
    draft_vocab = int(_fcua_os.environ.get("VLLM_DRAFT_VOCAB", "0") or "0")
    tail = int(_fcua_os.environ.get("VLLM_DRAFT_VOCAB_SPECIAL_TAIL", "384") or "384")
    if not (0 < draft_vocab and tail >= 0 and draft_vocab + tail < total_vocab):
        return 0, 0
    return draft_vocab, tail


def _fcua_is_unquantized_head(lm_head: Any) -> bool:
    """True only for plain BF16/FP16/FP32 weight-backed LM heads without bias."""
    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2:
        return False
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if getattr(lm_head, "bias", None) is not None:
        return False
    if hasattr(lm_head, "weight_packed") or hasattr(lm_head, "weight_scale"):
        return False
    qm = getattr(lm_head, "quant_method", None)
    qm_name = type(qm).__name__ if qm is not None else ""
    if qm_name and "Unquantized" not in qm_name:
        return False
    return True


def _fcua_local_row_to_global_id(lm_head: Any, tp_rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (local_indices, global_ids) for valid org+added vocab rows owned by `tp_rank`."""
    si = lm_head.shard_indices
    per_part = int(lm_head.num_embeddings_per_partition)
    org_start = int(si.org_vocab_start_index)
    org_end = int(si.org_vocab_end_index)
    org_n = max(0, org_end - org_start)
    add_start = int(si.added_vocab_start_index)
    add_end = int(si.added_vocab_end_index)
    add_n = max(0, add_end - add_start)
    org_pad = int(si.num_org_vocab_padding)

    # Mirror VocabParallelEmbeddingShardIndices layout on a single rank.
    dev = lm_head.weight.device
    local_parts = []
    global_parts = []
    if org_n > 0:
        local_parts.append(torch.arange(0, org_n, dtype=torch.int64, device=dev))
        global_parts.append(torch.arange(org_start, org_end, dtype=torch.int64, device=dev))
    if add_n > 0:
        add_local_start = org_n + org_pad
        local_parts.append(torch.arange(add_local_start, add_local_start + add_n, dtype=torch.int64, device=dev))
        global_parts.append(torch.arange(add_start, add_end, dtype=torch.int64, device=dev))
    if not local_parts:
        empty = torch.empty(0, dtype=torch.int64, device=dev)
        return empty, empty
    # Clamp strictly within actual tensor row count (guards dummy/small mocks).
    max_rows = min(per_part, int(lm_head.weight.shape[0]))
    lidx = torch.cat(local_parts)
    gids = torch.cat(global_parts)
    mask = lidx < max_rows
    return lidx[mask], gids[mask]


def _fcua_build_balanced_draft_shard(
    lm_head: Any,
    draft_vocab: int,
    tail: int,
    chunk_rows: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Build a load-balanced `[local_kept, H]` weight shard + global `local_ids` across TP ranks.

    On TP=4 with VLLM_DRAFT_VOCAB=98304 (+384 tail = 98688 rows), contiguous slicing
    leaves ALL 62080 rows on rank 0 (0% speedup!). Rebalancing puts 24672 rows on
    every rank (~2.52x smaller draft LM-head GEMM on all 4 Ascend dies).
    """
    from vllm.distributed.parallel_state import get_tp_group

    w = lm_head.weight.data
    dev = w.device
    hidden = int(w.shape[1])
    total_vocab = int(getattr(lm_head, "org_vocab_size", 0)) + int(getattr(lm_head, "num_added_embeddings", 0))
    if total_vocab <= 0:
        total_vocab = int(w.shape[0])

    tp_group = get_tp_group()
    tp_size = int(getattr(tp_group, "world_size", 1))
    tp_rank = int(getattr(tp_group, "rank_in_group", 0))

    keep_ids = torch.cat([
        torch.arange(0, draft_vocab, dtype=torch.int64, device=dev),
        torch.arange(total_vocab - tail, total_vocab, dtype=torch.int64, device=dev),
    ])
    total_kept = int(keep_ids.numel())

    if tp_size <= 1:
        local_w = w.index_select(0, keep_ids).contiguous()
        return local_w, keep_ids, 1

    # Balanced contiguous slice of `keep_ids` owned by this rank.
    per_rank_kept = (total_kept + tp_size - 1) // tp_size
    my_lo = tp_rank * per_rank_kept
    my_hi = min(total_kept, my_lo + per_rank_kept)
    my_ids = keep_ids[my_lo:my_hi].contiguous()
    local_w = torch.empty((int(my_ids.numel()), hidden), dtype=w.dtype, device=dev)

    # Map each global id in [0, total_vocab) -> position in `my_ids` (-1 if not owned here).
    gid_to_my_pos = torch.full((total_vocab,), -1, dtype=torch.int64, device=dev)
    if my_ids.numel() > 0:
        gid_to_my_pos[my_ids] = torch.arange(int(my_ids.numel()), dtype=torch.int64, device=dev)

    # Determine valid local/global ids owned by THIS rank in `lm_head.weight`.
    my_src_local, my_src_global = _fcua_local_row_to_global_id(lm_head, tp_rank)
    is_kept = (my_src_global < draft_vocab) | (my_src_global >= total_vocab - tail)
    my_src_local = my_src_local[is_kept]
    my_src_global = my_src_global[is_kept]

    # One-time startup gather over HCCL/Gloo in small chunks (~64 MB peak for 16K x 2048 BF16).
    proc_group = tp_group.device_group
    counts = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(tp_size)]
    local_count = torch.tensor([int(my_src_global.numel())], dtype=torch.int64, device=dev)
    _fcua_dist.all_gather(counts, local_count, group=proc_group)
    src_counts = [int(c.item()) for c in counts]

    filled = 0
    for src_rank in range(tp_size):
        n_src = src_counts[src_rank]
        if n_src == 0:
            continue
        for off in range(0, n_src, chunk_rows):
            cur = min(chunk_rows, n_src - off)
            if tp_rank == src_rank:
                buf_gids = my_src_global[off : off + cur].contiguous()
                buf_w = w.index_select(0, my_src_local[off : off + cur]).contiguous()
            else:
                buf_gids = torch.empty(cur, dtype=torch.int64, device=dev)
                buf_w = torch.empty((cur, hidden), dtype=w.dtype, device=dev)
            _fcua_dist.broadcast(buf_gids, src=tp_group.ranks[src_rank], group=proc_group)
            _fcua_dist.broadcast(buf_w, src=tp_group.ranks[src_rank], group=proc_group)
            dst_pos = gid_to_my_pos.index_select(0, buf_gids)
            hit = dst_pos >= 0
            if int(hit.sum().item()) > 0:
                local_w.index_copy_(0, dst_pos[hit], buf_w[hit])
                filled += int(hit.sum().item())

    if filled != int(my_ids.numel()):
        _fcua_logger.warning(
            "FlashCUA draft vocab pruning filled %d/%d rows on tp_rank=%d; falling back to full head.",
            filled,
            int(my_ids.numel()),
            tp_rank,
        )
        return None
    return local_w, my_ids, tp_size
# [/FLASHCUA_DRAFT_VOCAB_PATCH_V1]
'''
_MTP_METHODS_TARGET = """    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del multimodal_embeddings, is_multimodal
        return self.model.embed_input_ids(input_ids)"""
_MTP_METHODS_REPL = """    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del multimodal_embeddings, is_multimodal
        return self.model.embed_input_ids(input_ids)

    # [FLASHCUA_DRAFT_VOCAB_PATCH_V1]
    def set_draft_vocabulary(self, lm_head: Any, quantization: Any = None) -> None:
        del quantization
        self._fcua_draft_weight = None
        self._fcua_draft_ids = None
        self._fcua_draft_tp_size = 1
        if not _fcua_is_unquantized_head(lm_head):
            if int(_fcua_os.environ.get("VLLM_DRAFT_VOCAB", "0") or "0") > 0:
                _fcua_logger.info(
                    "FlashCUA draft vocab pruning skipped: target lm_head is quantized or has bias."
                )
            return
        total_vocab = int(getattr(lm_head, "org_vocab_size", 0)) + int(
            getattr(lm_head, "num_added_embeddings", 0)
        )
        if total_vocab <= 0:
            total_vocab = int(lm_head.weight.shape[0])
        draft_vocab, tail = _fcua_get_draft_vocab_spec(total_vocab)
        if draft_vocab <= 0:
            return
        try:
            res = _fcua_build_balanced_draft_shard(lm_head, draft_vocab, tail)
        except Exception as exc:
            _fcua_logger.warning(
                "FlashCUA draft vocab pruning init failed (%s); falling back to full head.", exc
            )
            return
        if res is None:
            return
        local_w, my_ids, tp_size = res
        self._fcua_draft_weight = local_w
        self._fcua_draft_ids = my_ids
        self._fcua_draft_tp_size = tp_size
        _fcua_logger.info(
            "FlashCUA draft vocab pruning active: keep=%d+%d/%d, local_rows=%d, tp=%d",
            draft_vocab,
            tail,
            total_vocab,
            int(local_w.shape[0]),
            tp_size,
        )

    @torch.no_grad()
    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w = getattr(self, "_fcua_draft_weight", None)
        ids = getattr(self, "_fcua_draft_ids", None)
        if w is None or ids is None:
            # Lazily attempt init if share_target_lm_head hook was skipped.
            if (
                not getattr(self, "_fcua_draft_init_tried", False)
                and getattr(self, "lm_head", None) is not None
                and int(_fcua_os.environ.get("VLLM_DRAFT_VOCAB", "0") or "0") > 0
            ):
                self._fcua_draft_init_tried = True
                self.set_draft_vocabulary(self.lm_head)
                w = getattr(self, "_fcua_draft_weight", None)
                ids = getattr(self, "_fcua_draft_ids", None)
        if w is None or ids is None:
            logits = self.compute_logits(hidden_states)
            return _fcua_exact_global_argmax_from_logits(logits)
        # Local pruned GEMM + exact global argmax reduction (zero CUDA calls).
        if hidden_states.shape[0] == 0:
            return torch.empty((0,), dtype=torch.int64, device=hidden_states.device)
        local_logits = _fcua_F.linear(hidden_states, w)
        local_logits = local_logits.masked_fill(torch.isnan(local_logits), float("-inf"))
        local_vals, local_pos = local_logits.max(dim=-1)
        local_tok = ids.index_select(0, local_pos)
        tp_size = int(getattr(self, "_fcua_draft_tp_size", 1))
        if tp_size <= 1:
            return local_tok
        from vllm.distributed.parallel_state import get_tp_group

        proc_group = get_tp_group().device_group
        n = int(local_tok.shape[0])
        all_vals = torch.empty((tp_size, n), dtype=torch.float32, device=hidden_states.device)
        all_toks = torch.empty((tp_size, n), dtype=torch.int64, device=hidden_states.device)
        _fcua_dist.all_gather_into_tensor(all_vals, local_vals.float().contiguous(), group=proc_group)
        _fcua_dist.all_gather_into_tensor(all_toks, local_tok.contiguous(), group=proc_group)
        # Lower rank holds lower global token ids -> tie-breaking matches exact global argmax.
        best_rank = all_vals.argmax(dim=0)
        return all_toks.gather(0, best_rank.unsqueeze(0)).squeeze(0)
    # [/FLASHCUA_DRAFT_VOCAB_PATCH_V1]"""
_RSU_HELPER_BLOCK = '''
# [FLASHCUA_GREEDY_VERIFY_PATCH_V1]
import os as _fcua_os
from vllm.logger import init_logger as _fcua_init_logger

_fcua_gv_logger = _fcua_init_logger(__name__)
_fcua_gv_stats = {"calls": 0, "mismatches": 0, "tokens": 0}


def exact_greedy_rejection_sample(
    target_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-sync greedy speculative verification (pure PyTorch, NPU-safe).

    Matches stock `rejection_sample` bit-for-bit when all requests have temp == 0.0,
    no draft_logits, no block/entropy verify, and no synthetic acceptance:
      - NaNs treated as -inf; ties resolve to first (lowest) token index.
      - Draft token == -1 never matches valid argmax >= 0.
      - `sampled[r, 0 : m+1] = target_argmax[lo : lo+m+1]` including bonus token
        when all K drafts match.
      - `num_sampled[r] = m + 1` (matches resample.py line 345).
    """
    num_reqs = int(cu_num_logits.shape[0]) - 1
    num_logits = int(target_logits.shape[0])
    max_len = num_speculative_steps + 1
    dev = target_logits.device
    if num_reqs <= 0 or num_logits <= 0:
        return (
            torch.zeros((max(0, num_reqs), max_len), dtype=torch.int64, device=dev),
            torch.zeros((max(0, num_reqs),), dtype=torch.int32, device=dev),
        )

    # Single ACLNN-backed NaN-safe argmax (avoids Triton-Ascend AutoBlockify bug
    # on max-with-index reductions and skips all sumexp/draft-stat allocations).
    safe_logits = target_logits.masked_fill(torch.isnan(target_logits), float("-inf"))
    target_argmax = safe_logits.argmax(dim=-1).to(torch.int64)

    if num_reqs == 1:
        # FlashCUA single-stream fast path: zero host sync, minimal op chain.
        sampled = torch.zeros((1, max_len), dtype=torch.int64, device=dev)
        L = min(num_logits, max_len)
        sampled[0, :L] = target_argmax[:L]
        if L > 1:
            matches = (target_argmax[: L - 1] == draft_sampled[1:L].to(torch.int64)).to(torch.int32)
            n_acc = torch.cumprod(matches, dim=0).sum(dtype=torch.int32)
            num_sampled = (n_acc + 1).reshape(1)
        else:
            num_sampled = torch.ones((1,), dtype=torch.int32, device=dev)
        return sampled, num_sampled

    # General batched zero-sync path for variable `cu_num_logits`.
    starts = cu_num_logits[:-1].to(torch.int64)
    lens = (cu_num_logits[1:] - cu_num_logits[:-1]).to(torch.int64)
    cols = torch.arange(max_len, dtype=torch.int64, device=dev).unsqueeze(0)
    valid_tok = cols < lens.unsqueeze(1)
    max_idx = num_logits - 1
    idx = (starts.unsqueeze(1) + cols).clamp(max=max_idx)
    t_tok = target_argmax[idx]
    next_idx = (starts.unsqueeze(1) + cols + 1).clamp(max=max_idx)
    draft_next = draft_sampled[next_idx].to(torch.int64)
    valid_cmp = (cols + 1) < lens.unsqueeze(1)
    matches = ((t_tok == draft_next) & valid_cmp).to(torch.int32)
    n_acc = torch.cumprod(matches, dim=1).sum(dim=1, dtype=torch.int32)
    num_sampled = n_acc + 1
    sampled = torch.where(valid_tok, t_tok, torch.zeros_like(t_tok))
    return sampled, num_sampled


def _fcua_check_greedy_parity(
    fast_sampled: torch.Tensor,
    fast_num_sampled: torch.Tensor,
    ref_sampled: torch.Tensor,
    ref_num_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
) -> None:
    """Compare fast-path tokens up to num_sampled against stock path."""
    num_reqs = int(fast_num_sampled.shape[0])
    bad = int((fast_num_sampled != ref_num_sampled).sum().item())
    toks = 0
    for r in range(num_reqs):
        n_ref = int(ref_num_sampled[r].item())
        n_fast = int(fast_num_sampled[r].item())
        n = min(n_ref, n_fast)
        toks += n_ref
        if n > 0:
            bad += int((fast_sampled[r, :n] != ref_sampled[r, :n]).sum().item())
    _fcua_gv_stats["calls"] += 1
    _fcua_gv_stats["mismatches"] += bad
    _fcua_gv_stats["tokens"] += toks
    if bad > 0 or _fcua_gv_stats["calls"] % 100 == 0:
        _fcua_gv_logger.info(
            "FlashCUA greedy verify check: calls=%d tokens=%d mismatches=%d",
            _fcua_gv_stats["calls"],
            _fcua_gv_stats["tokens"],
            _fcua_gv_stats["mismatches"],
        )
# [/FLASHCUA_GREEDY_VERIFY_PATCH_V1]
'''
_RSU_HOOK_TARGET = """    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
    has_draft_logits = draft_logits is not None"""
_RSU_HOOK_REPL = """    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
    has_draft_logits = draft_logits is not None

    # [FLASHCUA_GREEDY_VERIFY_PATCH_V1]
    _gv_mode = _fcua_os.environ.get("VLLM_GREEDY_VERIFY", "0")
    if (
        _gv_mode != "0"
        and getattr(rejection_sample, "_fcua_all_greedy_hint", False)
        and not has_draft_logits
        and not use_block_verification
        and not use_entropy_verify
        and synthetic_conditional_rates is None
    ):
        _fast_sampled, _fast_num = exact_greedy_rejection_sample(
            target_logits, draft_sampled, cu_num_logits, num_speculative_steps
        )
        if _gv_mode != "check":
            return _fast_sampled, _fast_num
        # Shadow-check mode falls through to stock kernels and compares.
        _fcua_pending_fast = (_fast_sampled, _fast_num)
    else:
        _fcua_pending_fast = None
    # [/FLASHCUA_GREEDY_VERIFY_PATCH_V1]"""
_RSU_RETURN_TARGET = '    return sampled, num_sampled'
_RSU_RETURN_REPL = """    # [FLASHCUA_GREEDY_VERIFY_PATCH_V1]
    if _fcua_pending_fast is not None:
        _fcua_check_greedy_parity(
            _fcua_pending_fast[0], _fcua_pending_fast[1], sampled, num_sampled, cu_num_logits
        )
    # [/FLASHCUA_GREEDY_VERIFY_PATCH_V1]
    return sampled, num_sampled"""
_RS_CALL_TARGET = """        sampled, num_sampled = rejection_sample(
            processed_logits,"""
_RS_CALL_REPL = """        # [FLASHCUA_GREEDY_VERIFY_PATCH_V1]
        # Zero-sync CPU eligibility check using idx_mapping_np.
        _fcua_all_greedy = bool(
            draft_logits is None
            and not self.use_block_verification
            and self.synthetic_conditional_rates is None
            and self.sampler.trace_replay_state is None
            and not np.any(self.sampler.needs_logits_processing[idx_mapping_np])
            and (self.sampler.sampling_states.temperature.np[idx_mapping_np] == 0).all()
        )
        _fcua_prev_hint = getattr(rejection_sample, "_fcua_all_greedy_hint", False)
        rejection_sample._fcua_all_greedy_hint = _fcua_all_greedy  # type: ignore[attr-defined]
        try:
            sampled, num_sampled = rejection_sample(
                processed_logits,"""
_RS_CALL_END_TARGET = """            **self._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            ),
        )"""
_RS_CALL_END_REPL = """                **self._watermarking_kwargs(
                    draft_sampled, expanded_idx_mapping, expanded_local_pos
                ),
            )
        finally:
            rejection_sample._fcua_all_greedy_hint = _fcua_prev_hint  # type: ignore[attr-defined]
        # [/FLASHCUA_GREEDY_VERIFY_PATCH_V1]"""
_OPP_START = '    # Pure PD prefill producer or standalone instance: suppress the EAGLE'
_OPP_END = """    finally:
        for name, value in original_drop_values.items():
            setattr(self, name, value)"""
_OPP_REPL = """    import os as _fcua_op_os  # FCUA_ONE_PASS_PREFILL_V3
    _fcua_op_mode = _fcua_op_os.environ.get("VLLM_ONE_PASS_PREFILL", "0").strip().lower()
    _fcua_op_log = _fcua_op_os.environ.get("VLLM_LOG_PREFILL_CHUNKS", "0") == "1"
    _fcua_op_orig_new = num_new_tokens
    _fcua_has_ckpt = bool(getattr(self, "mamba_has_prefill_checkpoint_blocks", False))
    _fcua_kpool = _get_sparse_index_kpool(self.vllm_config.model_config) is not None

    # Direct 1-pass A/B mode: skip block-aligned tail split when the budget
    # already covers the rest of the prompt.
    if (
        _fcua_op_mode == "direct"
        and (num_computed_tokens + num_new_tokens) >= request.num_prompt_tokens
    ):
        if _fcua_op_log and _fcua_op_orig_new > 8:
            print(
                f"[PREFILL_SPLIT] mode=direct kpool={_fcua_kpool} start={num_computed_tokens} "
                f"orig={_fcua_op_orig_new} out={num_new_tokens} prompt={request.num_prompt_tokens} "
                f"total={request.num_tokens} bs={self.block_size} has_ckpt={_fcua_has_ckpt}",
                flush=True,
            )
        return num_new_tokens

    # Smart 1-pass mode: keep `internal` checkpoint when valid (large keyframes),
    # otherwise bypass tail/block-boundary split on small turns (<= SMART_MAX_TOKENS)
    # so tiny Astra/warm-KV turns never pay 2-3 PIECEWISE forward passes.
    if (
        _fcua_op_mode == "smart"
        and (num_computed_tokens + num_new_tokens) >= request.num_prompt_tokens
    ):
        _fcua_smart_max = int(_fcua_op_os.environ.get("VLLM_ONE_PASS_SMART_MAX_TOKENS", "512"))
        _fcua_prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        _fcua_ckpt_valid = False
        if _fcua_has_ckpt:
            from vllm.v1.kv_cache_interface import (
                get_mamba_prefill_checkpoint_position as _fcua_get_ckpt_pos,
                is_mamba_prefill_checkpoint_valid as _fcua_is_ckpt_valid,
            )
            _fcua_ckpt_bs = (
                self.hash_block_size
                if getattr(self, "mamba_partial_cache_hit", False)
                else self.block_size
            )
            _fcua_drop = (
                bool(getattr(self, "use_eagle_block_drop", False))
                and not _skips_eagle_block_drop(kv_transfer_config)
            )
            _fcua_ckpt_pos = _fcua_get_ckpt_pos(
                _fcua_prefill_end,
                _fcua_ckpt_bs,
                drop_eagle_block=_fcua_drop,
                num_hash_lookahead_tokens=getattr(self, "num_hash_lookahead_tokens", 0),
            )
            _fcua_ckpt_valid = _fcua_is_ckpt_valid(
                query_start=num_computed_tokens,
                query_end=num_computed_tokens + num_new_tokens,
                checkpoint_position=_fcua_ckpt_pos,
                hash_block_size=self.hash_block_size,
                mamba_block_size=self.block_size,
                checkpoint_alignment=getattr(self, "mamba_prefill_checkpoint_alignment", None),
            )
        if not _fcua_ckpt_valid and num_new_tokens <= _fcua_smart_max:
            if _fcua_op_log and _fcua_op_orig_new > 8:
                print(
                    f"[PREFILL_SPLIT] mode=smart_direct kpool={_fcua_kpool} start={num_computed_tokens} "
                    f"orig={_fcua_op_orig_new} out={num_new_tokens} prompt={request.num_prompt_tokens} "
                    f"total={request.num_tokens} bs={self.block_size} has_ckpt={_fcua_has_ckpt}",
                    flush=True,
                )
            return num_new_tokens

    # Pure PD prefill producer or standalone instance: suppress the EAGLE
    # one-block backoff (see the docstring). The sparse index-kpool
    # early-return path below must observe it too (it previously ran under
    # a temporary bit clear from the outer producer wrapper).
    if _fcua_kpool and not (_fcua_op_mode in ("internal", "smart") and _fcua_has_ckpt):
        if num_computed_tokens < max(
            request.num_prompt_tokens,
            request.num_tokens - 1,
        ):
            block_size = self.block_size
            last_cache_position = request.num_tokens - request.num_tokens % block_size
            if self.use_eagle and not _skips_eagle_block_drop(kv_transfer_config):
                last_cache_position = max(last_cache_position - block_size, 0)
            scheduled_end = num_computed_tokens + num_new_tokens
            if scheduled_end < last_cache_position:
                chunked_tokens = num_new_tokens // block_size * block_size
                if chunked_tokens > 0:
                    num_new_tokens = chunked_tokens
            elif num_computed_tokens < last_cache_position < scheduled_end:
                num_new_tokens = last_cache_position - num_computed_tokens

            # AscendStore looks up complete, verified prompt pages for a
            # sparse-index hybrid. The speculative scheduler can stop one
            # page earlier, then skip over the pool's replay boundary. End
            # an ordinary prefill chunk there to materialize the actual
            # recurrent checkpoint before its scratch slot is relocated.
            if getattr(kv_transfer_config, "kv_role", None) == "kv_both" and _using_kv_store(self.vllm_config):
                replay_boundary = max(request.num_prompt_tokens - 1, 0) // block_size * block_size
                if num_computed_tokens < replay_boundary < num_computed_tokens + num_new_tokens:
                    num_new_tokens = replay_boundary - num_computed_tokens
        if _fcua_op_log and _fcua_op_orig_new > 8:
            print(
                f"[PREFILL_SPLIT] mode={_fcua_op_mode} kpool=True start={num_computed_tokens} "
                f"orig={_fcua_op_orig_new} out={num_new_tokens} prompt={request.num_prompt_tokens} "
                f"total={request.num_tokens} bs={self.block_size} has_ckpt={_fcua_has_ckpt}",
                flush=True,
            )
        return num_new_tokens

    if not _skips_eagle_block_drop(kv_transfer_config):
        _fcua_res = _original_mamba_block_aligned_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        if _fcua_op_log and _fcua_op_orig_new > 8:
            print(
                f"[PREFILL_SPLIT] mode={_fcua_op_mode} kpool={_fcua_kpool} skip_drop=False "
                f"start={num_computed_tokens} orig={_fcua_op_orig_new} out={_fcua_res} "
                f"prompt={request.num_prompt_tokens} total={request.num_tokens} "
                f"bs={self.block_size} has_ckpt={_fcua_has_ckpt}",
                flush=True,
            )
        return _fcua_res
    # vLLM 0.28.x and newer revisions use different names.  Some
    # transitional scheduler implementations expose both and different
    # wrapper layers consult different attributes, so clear every
    # attribute that exists and restore all of them after the call.
    drop_attrs = tuple(name for name in ("use_eagle", "use_eagle_block_drop") if hasattr(self, name))
    original_drop_values = {name: getattr(self, name) for name in drop_attrs}
    for name in drop_attrs:
        setattr(self, name, False)
    try:
        result = _original_mamba_block_aligned_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        # A resend must recompute its last input token for logits. When the
        # prompt ends exactly on a state-page boundary, its reusable state is
        # therefore one page earlier. Materialize that checkpoint before the
        # final chunk; retaining only the terminal state makes the first hot
        # replay miss every Mamba group. PD crops one token before scheduling,
        # so this also covers API prompts of k * block_size + 1 tokens.
        block_size = self.cache_config.block_size
        if (
            getattr(self.cache_config, "enable_prefix_caching", True)
            and self.hash_block_size == block_size
            and not getattr(self, "mamba_has_prefill_checkpoint_blocks", False)
            and request.num_prompt_tokens % block_size == 0
        ):
            start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
            replay_boundary = max(request.num_prompt_tokens - block_size, 0)
            if start < replay_boundary < start + result:
                result = replay_boundary - start
        if _fcua_op_log and _fcua_op_orig_new > 8:
            print(
                f"[PREFILL_SPLIT] mode={_fcua_op_mode} kpool={_fcua_kpool} skip_drop=True "
                f"start={num_computed_tokens} orig={_fcua_op_orig_new} out={result} "
                f"prompt={request.num_prompt_tokens} total={request.num_tokens} "
                f"bs={self.block_size} has_ckpt={_fcua_has_ckpt}",
                flush=True,
            )
        return result
    finally:
        for name, value in original_drop_values.items():
            setattr(self, name, value)"""


def _transform_mtp_draft_vocab(txt: str) -> str:
    anchor = "class AscendQwen4ExpMTP("
    assert "__all__ = " in txt and _MTP_METHODS_TARGET in txt and anchor in txt, "Unexpected mtp.py structure"
    txt = txt.replace(_MTP_METHODS_TARGET, _MTP_METHODS_REPL, 1)
    return txt.replace(anchor, _MTP_HELPER_BLOCK.lstrip() + "\n\n" + anchor, 1)


def _transform_rsu_greedy(txt: str) -> str:
    anchor = "def rejection_sample("
    assert anchor in txt and _RSU_HOOK_TARGET in txt and _RSU_RETURN_TARGET in txt, "Unexpected rejection_sampler_utils.py structure"
    txt = txt.replace(anchor, _RSU_HELPER_BLOCK.lstrip() + "\n\n" + anchor, 1)
    txt = txt.replace(_RSU_HOOK_TARGET, _RSU_HOOK_REPL, 1)
    idx = txt.rfind(_RSU_RETURN_TARGET)
    assert idx >= 0, "Final return not found"
    return txt[:idx] + _RSU_RETURN_REPL + txt[idx + len(_RSU_RETURN_TARGET):]


def _transform_rs_greedy(txt: str) -> str:
    assert _RS_CALL_TARGET in txt and _RS_CALL_END_TARGET in txt, "Unexpected rejection_sampler.py structure"
    start_idx = txt.index(_RS_CALL_TARGET)
    end_idx = txt.index(_RS_CALL_END_TARGET, start_idx)
    middle = txt[start_idx + len(_RS_CALL_TARGET):end_idx]
    indented = "\n".join(("    " + ln if ln else ln) for ln in middle.splitlines())
    if middle.endswith("\n"):
        indented += "\n"
    return txt[:start_idx] + _RS_CALL_REPL + indented + _RS_CALL_END_REPL + txt[end_idx + len(_RS_CALL_END_TARGET):]


def _transform_one_pass_prefill(txt: str) -> str:
    s_idx = txt.find(_OPP_START)
    assert s_idx != -1, "one_pass_prefill start anchor missing"
    e_idx = txt.find(_OPP_END, s_idx)
    assert e_idx != -1, "one_pass_prefill end anchor missing"
    return txt[:s_idx] + _OPP_REPL + txt[e_idx + len(_OPP_END):]

PATCHES: list[PatchItem] = [
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/mtp.py',
        name='draft_vocab',
        marker='# [FLASHCUA_DRAFT_VOCAB_PATCH_V1]',
        transform=_transform_mtp_draft_vocab,
    ),
    FilePatch(
        rel_path='vllm/v1/worker/gpu/spec_decode/eagle/utils.py',
        name='draft_vocab',
        marker='# [FLASHCUA_DRAFT_VOCAB_PATCH_V1]',
        edits=(
            Edit(
                target="""    if draft_lm_head is not None:
        del draft_model.lm_head
    draft_model.lm_head = head
    return head""",
                replacement="""    if draft_lm_head is not None:
        del draft_model.lm_head
    draft_model.lm_head = head
    # [FLASHCUA_DRAFT_VOCAB_PATCH_V1]
    if hasattr(draft_model, "set_draft_vocabulary"):
        draft_model.set_draft_vocabulary(target_lm_head, quantization)
    # [/FLASHCUA_DRAFT_VOCAB_PATCH_V1]
    return head""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py',
        name='greedy_verify',
        marker='# [FLASHCUA_GREEDY_VERIFY_PATCH_V1]',
        transform=_transform_rsu_greedy,
    ),
    FilePatch(
        rel_path='vllm/v1/worker/gpu/spec_decode/rejection_sampler.py',
        name='greedy_verify',
        marker='# [FLASHCUA_GREEDY_VERIFY_PATCH_V1]',
        transform=_transform_rs_greedy,
    ),
    FilePatch(
        rel_path='vllm_ascend/worker/utils.py',
        name='fast_cow_copy',
        marker='# [FLASHCUA_FAST_COW_COPY_V4]',
        edits=(
            Edit(
                name='helper',
                target='def copy_kv_cache_blocks_inplace(',
                replacement='''# [FLASHCUA_FAST_COW_COPY_V4]
import os as _fcua_cow_os
import time as _fcua_cow_time

try:
    from vllm.triton_utils import HAS_TRITON as _FCUA_COW_HAS_TRITON, tl as _fcua_cow_tl, triton as _fcua_cow_triton
except Exception:
    _FCUA_COW_HAS_TRITON = False
    _fcua_cow_tl = None
    _fcua_cow_triton = None

_FCUA_COW_LOGGED = False

if _FCUA_COW_HAS_TRITON:
    @_fcua_cow_triton.jit
    def _fcua_cow_copy_i64_kernel(
        buf_ptr,       # int64 flat view of storage
        src_offs_ptr,  # int64 [P] (in int64 elements)
        dst_offs_ptr,  # int64 [P] (in int64 elements)
        n_elems,       # int64 elements per copy
        BLOCK: _fcua_cow_tl.constexpr,
    ):
        pair_id = _fcua_cow_tl.program_id(0)
        tile_id = _fcua_cow_tl.program_id(1)
        src_off = _fcua_cow_tl.load(src_offs_ptr + pair_id).to(_fcua_cow_tl.int64)
        dst_off = _fcua_cow_tl.load(dst_offs_ptr + pair_id).to(_fcua_cow_tl.int64)
        offs = tile_id.to(_fcua_cow_tl.int64) * BLOCK + _fcua_cow_tl.arange(0, BLOCK).to(_fcua_cow_tl.int64)
        mask = offs < n_elems
        vals = _fcua_cow_tl.load(buf_ptr + src_off + offs, mask=mask)
        _fcua_cow_tl.store(buf_ptr + dst_off + offs, vals, mask=mask)


def _fcua_merge_same_delta(pairs: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge overlapping/adjacent (src, dst, nbytes) intervals that share the same dst-src delta."""
    by_delta: dict[int, list[tuple[int, int]]] = {}
    for s, d, n in pairs:
        if s == d or n <= 0:
            continue
        by_delta.setdefault(d - s, []).append((d, d + n))
    merged: list[tuple[int, int, int]] = []
    for delta, spans in by_delta.items():
        spans.sort()
        cur_s, cur_e = spans[0]
        for ds, de in spans[1:]:
            if ds <= cur_e:
                if de > cur_e:
                    cur_e = de
            else:
                merged.append((cur_s - delta, cur_s, cur_e - cur_s))
                cur_s, cur_e = ds, de
        merged.append((cur_s - delta, cur_s, cur_e - cur_s))
    return merged


def _fcua_find_overlap(pairs: list[tuple[int, int, int]]) -> tuple[str, tuple[int, int], tuple[int, int]] | None:
    """Return None iff no dst interval overlaps any src interval or another dst interval."""
    dsts = sorted((d, d + n) for _, d, n in pairs)
    for i in range(1, len(dsts)):
        if dsts[i][0] < dsts[i - 1][1]:
            return ("dst-dst", dsts[i - 1], dsts[i])
    srcs = sorted((s, s + n) for s, _, n in pairs)
    i = j = 0
    while i < len(srcs) and j < len(dsts):
        if srcs[i][1] <= dsts[j][0]:
            i += 1
        elif dsts[j][1] <= srcs[i][0]:
            j += 1
        else:
            return ("src-dst", srcs[i], dsts[j])
    return None


def _fcua_fast_cow_copy(
    cache_tensors: list[torch.Tensor],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
) -> None:
    global _FCUA_COW_LOGGED
    dbg = _fcua_cow_os.environ.get("VLLM_COW_SPLIT", "0") == "1"
    t0 = _fcua_cow_time.perf_counter() if dbg else 0.0
    device = cache_tensors[0].device
    use_triton = _FCUA_COW_HAS_TRITON and device.type == "npu"

    # Group contiguous per-block (or per-kernel-block!) segments by (storage_key, copy_nbytes).
    storage_map: dict[int, tuple[torch.UntypedStorage, dict[int, tuple[list[tuple[int, int, int]], list[torch.Tensor]]]]] = {}
    fallback_tensors: list[torch.Tensor] = []
    total_bytes = 0
    n_pairs_fused = 0
    n_launches = 0

    for tensor in cache_tensors:
        assert tensor.device == device
        assert tensor.shape[0] % num_blocks == 0
        t_view = tensor.view(torch.int8) if tensor.dtype == torch.float8_e4m3fn else tensor
        kernel_blocks_per_block = t_view.shape[0] // num_blocks
        blocks = torch.as_strided(
            t_view,
            size=(num_blocks, kernel_blocks_per_block, *t_view.shape[1:]),
            stride=(t_view.stride(0) * kernel_blocks_per_block, t_view.stride(0), *t_view.stride()[1:]),
            storage_offset=t_view.storage_offset(),
        )
        esz = int(t_view.element_size())
        b_stride_bytes = int(blocks.stride(0)) * esz
        kb_stride_bytes = int(blocks.stride(1)) * esz
        b_nbytes = int(blocks[0].numel()) * esz
        kb_nbytes = int(blocks[0, 0].numel()) * esz
        total_bytes += b_nbytes * len(kv_cache_block_copies)
        base_off_bytes = int(t_view.storage_offset()) * esz

        is_blk_contig = (
            use_triton
            and blocks[0].is_contiguous()
            and b_nbytes > 0
            and (b_nbytes & 7) == 0
            and (b_stride_bytes & 7) == 0
            and (base_off_bytes & 7) == 0
        )
        # QSA K/V views interleave K & V per kernel block (so blocks[0] isn't contiguous,
        # but each kernel block blocks[0, k] IS contiguous!). Fold kernel_blocks_per_block.
        is_kb_contig = (
            not is_blk_contig
            and use_triton
            and blocks[0, 0].is_contiguous()
            and kb_nbytes > 0
            and (kb_nbytes & 7) == 0
            and (b_stride_bytes & 7) == 0
            and (kb_stride_bytes & 7) == 0
            and (base_off_bytes & 7) == 0
        )
        if not is_blk_contig and not is_kb_contig:
            fallback_tensors.append(blocks)
            continue
        st = t_view.untyped_storage()
        st_ptr = st.data_ptr()
        entry = storage_map.get(st_ptr)
        if entry is None:
            entry = (st, {})
            storage_map[st_ptr] = entry
        if is_blk_contig:
            grp, b_list = entry[1].setdefault(b_nbytes, ([], []))
            b_list.append(blocks)
            for cp in kv_cache_block_copies:
                s_off = base_off_bytes + int(cp.src_block_id) * b_stride_bytes
                d_off = base_off_bytes + int(cp.dst_block_id) * b_stride_bytes
                grp.append((s_off, d_off, b_nbytes))
        else:
            grp, b_list = entry[1].setdefault(kb_nbytes, ([], []))
            b_list.append(blocks)
            for cp in kv_cache_block_copies:
                s_base = base_off_bytes + int(cp.src_block_id) * b_stride_bytes
                d_base = base_off_bytes + int(cp.dst_block_id) * b_stride_bytes
                for kb in range(kernel_blocks_per_block):
                    kb_off = kb * kb_stride_bytes
                    grp.append((s_base + kb_off, d_base + kb_off, kb_nbytes))

    # Execute coalesced storage launches (one Triton launch per (storage, copy_nbytes)).
    src_ids_all = [int(cp.src_block_id) for cp in kv_cache_block_copies]
    dst_ids_all = [int(cp.dst_block_id) for cp in kv_cache_block_copies]
    disjoint_ids = set(src_ids_all).isdisjoint(set(dst_ids_all))

    n_fallback_copied = len(fallback_tensors)
    for st, by_size in storage_map.values():
        raw_pairs: list[tuple[int, int, int]] = []
        for grp, _ in by_size.values():
            raw_pairs.extend(grp)
        merged_pairs = _fcua_merge_same_delta(raw_pairs)
        ov = _fcua_find_overlap(merged_pairs)
        if ov is not None:
            if dbg and not _FCUA_COW_LOGGED:
                print(f"  [COW_OV] st={st.data_ptr()&0xfffff:x} kind={ov[0]} a={ov[1]} b={ov[2]} n_buckets={len(by_size)}", flush=True)
            all_blks: list[torch.Tensor] = []
            for _, b_list in by_size.values():
                all_blks.extend(b_list)
            for blks in all_blks:
                if disjoint_ids and ov[0] != "src-dst":
                    for cp in kv_cache_block_copies:
                        blks[cp.dst_block_id].copy_(blks[cp.src_block_id])
                else:
                    src_stk = torch.stack([blks[cp.src_block_id] for cp in kv_cache_block_copies])
                    for idx, cp in enumerate(kv_cache_block_copies):
                        blks[cp.dst_block_id].copy_(src_stk[idx])
                n_fallback_copied += 1
            continue

        # Re-bucket merged disjoint pairs by exact copy_nbytes (drops subsumed alias copies!).
        merged_by_size: dict[int, list[tuple[int, int, int]]] = {}
        for p in merged_pairs:
            merged_by_size.setdefault(p[2], []).append(p)

        # Flat int64 view of the underlying storage (zero copy, aligned).
        n_i64_total = st.nbytes() // 8
        buf_i64 = torch.empty(0, dtype=torch.int64, device=device)
        buf_i64.set_(st, 0, (n_i64_total,))
        for copy_nbytes, grp in merged_by_size.items():
            n_i64 = copy_nbytes // 8
            src_offs = torch.tensor([p[0] // 8 for p in grp], dtype=torch.int64, device=device)
            dst_offs = torch.tensor([p[1] // 8 for p in grp], dtype=torch.int64, device=device)
            blk = 2048 if n_i64 >= 2048 else max(64, _fcua_cow_triton.next_power_of_2(n_i64))
            grid = (len(grp), _fcua_cow_triton.cdiv(n_i64, blk))
            _fcua_cow_copy_i64_kernel[grid](buf_i64, src_offs, dst_offs, n_i64, BLOCK=blk)
            n_pairs_fused += len(grp)
            n_launches += 1

    for blocks in fallback_tensors:
        if disjoint_ids:
            for cp in kv_cache_block_copies:
                blocks[cp.dst_block_id].copy_(blocks[cp.src_block_id])
        else:
            source_blocks = torch.stack([blocks[cp.src_block_id] for cp in kv_cache_block_copies])
            for index, cp in enumerate(kv_cache_block_copies):
                blocks[cp.dst_block_id].copy_(source_blocks[index])

    if dbg:
        dt = (_fcua_cow_time.perf_counter() - t0) * 1000.0
        print(
            f"[COW_SPLIT] n_t={len(cache_tensors)} n_st={len(storage_map)} "
            f"cow={len(kv_cache_block_copies)} mb={total_bytes/(1024*1024):.2f} "
            f"fused={n_pairs_fused} launches={n_launches} fb={n_fallback_copied} dt={dt:.2f}ms",
            flush=True,
        )
        if not _FCUA_COW_LOGGED:
            _FCUA_COW_LOGGED = True
            for ti, t in enumerate(cache_tensors[:12]):
                print(f"  [COW_T{ti}] shape={tuple(t.shape)} stride={tuple(t.stride())} dt={t.dtype} st={t.untyped_storage().data_ptr()&0xfffff:x}", flush=True)
# [/FLASHCUA_FAST_COW_COPY_V2]


def copy_kv_cache_blocks_inplace(''',
            ),
            Edit(
                name='loop',
                target="""    device = cache_tensors[0].device
    for tensor in cache_tensors:
        assert tensor.device == device
        assert tensor.shape[0] % num_blocks == 0
        # FP8 is storage here. NPU stack/index operators need byte views;
        # same-size bitcasts preserve the non-contiguous page geometry.
        if tensor.dtype == torch.float8_e4m3fn:
            tensor = tensor.view(torch.int8)
        kernel_blocks_per_block = tensor.shape[0] // num_blocks
        # Page-strided MLA views are non-contiguous, so a flat ``view`` would
        # either fail or materialize a copy. Split only dim 0 to preserve the
        # original strided storage while copying every kernel block in a page.
        blocks = torch.as_strided(
            tensor,
            size=(num_blocks, kernel_blocks_per_block, *tensor.shape[1:]),
            stride=(tensor.stride(0) * kernel_blocks_per_block, tensor.stride(0), *tensor.stride()[1:]),
            storage_offset=tensor.storage_offset(),
        )
        source_blocks = torch.stack([blocks[copy.src_block_id] for copy in kv_cache_block_copies])
        for index, copy in enumerate(kv_cache_block_copies):
            blocks[copy.dst_block_id].copy_(source_blocks[index])""",
                replacement="""    # [FLASHCUA_FAST_COW_COPY_V4]
    if _fcua_cow_os.environ.get("VLLM_FAST_COW_COPY", "0") == "1":
        _fcua_fast_cow_copy(cache_tensors, num_blocks, kv_cache_block_copies)
        return
    _fcua_cow_dbg = _fcua_cow_os.environ.get("VLLM_COW_SPLIT", "0") == "1"
    _fcua_cow_t0 = _fcua_cow_time.perf_counter() if _fcua_cow_dbg else 0.0
    _fcua_cow_mb = 0.0
    # [/FLASHCUA_FAST_COW_COPY_V2]
    device = cache_tensors[0].device
    for tensor in cache_tensors:
        assert tensor.device == device
        assert tensor.shape[0] % num_blocks == 0
        # FP8 is storage here. NPU stack/index operators need byte views;
        # same-size bitcasts preserve the non-contiguous page geometry.
        if tensor.dtype == torch.float8_e4m3fn:
            tensor = tensor.view(torch.int8)
        kernel_blocks_per_block = tensor.shape[0] // num_blocks
        # Page-strided MLA views are non-contiguous, so a flat ``view`` would
        # either fail or materialize a copy. Split only dim 0 to preserve the
        # original strided storage while copying every kernel block in a page.
        blocks = torch.as_strided(
            tensor,
            size=(num_blocks, kernel_blocks_per_block, *tensor.shape[1:]),
            stride=(tensor.stride(0) * kernel_blocks_per_block, tensor.stride(0), *tensor.stride()[1:]),
            storage_offset=tensor.storage_offset(),
        )
        if _fcua_cow_dbg:
            _fcua_cow_mb += (int(blocks[0].numel()) * int(tensor.element_size()) * len(kv_cache_block_copies)) / (1024 * 1024)
        source_blocks = torch.stack([blocks[copy.src_block_id] for copy in kv_cache_block_copies])
        for index, copy in enumerate(kv_cache_block_copies):
            blocks[copy.dst_block_id].copy_(source_blocks[index])
    if _fcua_cow_dbg:
        _fcua_cow_dt = (_fcua_cow_time.perf_counter() - _fcua_cow_t0) * 1000.0
        _fcua_cow_nst = len({t.untyped_storage().data_ptr() for t in cache_tensors})
        print(
            f"[COW_SPLIT] STOCK n_t={len(cache_tensors)} n_st={_fcua_cow_nst} "
            f"cow={len(kv_cache_block_copies)} mb={_fcua_cow_mb:.2f} dt={_fcua_cow_dt:.2f}ms",
            flush=True,
        )""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py',
        name='one_pass_prefill',
        marker='FCUA_ONE_PASS_PREFILL_V3',
        transform=_transform_one_pass_prefill,
    ),
    FilePatch(
        rel_path='vllm/models/qwen4_exp/amd/ple_layer.py',
        name='ple_internal_checkpoint',
        marker='FCUA_PLE_INTERNAL_CKPT_V3',
        expected_markers=2,
        edits=(
            Edit(
                name='spec',
                target="""    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hc_hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )""",
                replacement="""    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hc_hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )

    def _fcua_ple_ckpt_enabled(self) -> bool:  # FCUA_PLE_INTERNAL_CKPT_V3
        import os as _os
        if _os.environ.get("VLLM_PLE_INTERNAL_CHECKPOINTS", "0") != "1":
            return False
        if self.cache_config is None or self.cache_config.mamba_cache_mode != "align":
            return False
        try:
            from vllm_ascend.ascend_config import get_ascend_config
            return bool(get_ascend_config().gdn_internal_prefill_checkpoints)
        except Exception:
            return False

    def get_prefill_checkpoint_alignment(self) -> int | None:
        return 1 if self._fcua_ple_ckpt_enabled() else None

    def get_kv_cache_spec(self, vllm_config):
        import os as _os
        from dataclasses import replace as _dc_replace
        from vllm.model_executor.layers.mamba.abstract import (
            get_mamba_prefill_checkpoint_alignment,
            get_mamba_prefill_checkpoint_grid,
        )
        from vllm.v1.kv_cache_interface import MambaSpec as _MambaSpec
        spec = super().get_kv_cache_spec(vllm_config)
        self_align = self.get_prefill_checkpoint_alignment()
        all_align = (
            get_mamba_prefill_checkpoint_alignment(vllm_config)
            if self_align is not None
            else None
        )
        if (
            self_align is None
            or all_align is None
            or not isinstance(spec, _MambaSpec)
        ):
            self._fcua_ple_spec_info = (
                f"DISABLED(self_align={self_align},all_align={all_align},"
                f"is_mamba={isinstance(spec, _MambaSpec)})"
            )
            if _os.environ.get("VLLM_PLE_CKPT_DEBUG", "0") == "1":
                print(f"[PLE_SPEC] {self.prefix}: {self._fcua_ple_spec_info}", flush=True)
            return spec
        grid = get_mamba_prefill_checkpoint_grid(vllm_config)
        if grid is None or grid <= 0:
            self._fcua_ple_spec_info = f"DISABLED(grid={grid})"
            if _os.environ.get("VLLM_PLE_CKPT_DEBUG", "0") == "1":
                print(f"[PLE_SPEC] {self.prefix}: {self._fcua_ple_spec_info}", flush=True)
            return spec
        out = _dc_replace(
            spec,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=grid,
        )
        self._fcua_ple_spec_info = (
            f"ENABLED(blocks={out.num_prefill_checkpoint_blocks},"
            f"align={out.prefill_checkpoint_alignment},bs={out.block_size},"
            f"mode={out.mamba_cache_mode},slen={self.conv_state_len})"
        )
        if _os.environ.get("VLLM_PLE_CKPT_DEBUG", "0") == "1":
            print(f"[PLE_SPEC] {self.prefix}: {self._fcua_ple_spec_info}", flush=True)
        return out""",
            ),
            Edit(
                name='export',
                target="""            ple_conv(
                inputs=inputs_p,
                residual=residual_p,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices_p,
                outer_residual=outer_residual_p,
                mode="prefill",
                dilation=self.short_conv_dilation,
                query_start_loc=query_start_loc,
                has_initial_states=has_initial_states,
                token_indices=token_indices_p,
            )""",
                replacement="""            ple_conv(
                inputs=inputs_p,
                residual=residual_p,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices_p,
                outer_residual=outer_residual_p,
                mode="prefill",
                dilation=self.short_conv_dilation,
                query_start_loc=query_start_loc,
                has_initial_states=has_initial_states,
                token_indices=token_indices_p,
            )
            _fcua_ckpt = getattr(metadata, "checkpoint", None)  # FCUA_PLE_INTERNAL_CKPT_V3
            import os as _fcua_os
            _fcua_dbg = _fcua_os.environ.get("VLLM_PLE_CKPT_DEBUG", "0") == "1"
            if _fcua_dbg:
                _fcua_p_n = getattr(self, "_fcua_live_probe_n", 0)
                if _fcua_p_n < 8:
                    _fcua_qsl_list = query_start_loc.tolist()
                    # Skip common PIECEWISE capture token sizes so live prefills are logged.
                    _fcua_cap_sizes = (
                        32, 64, 128, 256, 512, 960, 1024, 1280,
                        2048, 2112, 2176, 2240, 2304, 2560, 3200, 4096,
                    )
                    if not (_fcua_qsl_list and _fcua_qsl_list[-1] in _fcua_cap_sizes and num_decodes == 0 and metadata.num_spec_decodes == 0):
                        self._fcua_live_probe_n = _fcua_p_n + 1
                        _fcua_cc = self.cache_config
                        print(
                            f"[PLE_LIVE_PROBE] #{self._fcua_live_probe_n} n={num_prefills} nd={num_decodes} "
                            f"ns={metadata.num_spec_decodes} ckpt_none={_fcua_ckpt is None} "
                            f"offs={getattr(_fcua_ckpt, 'offsets', None)} "
                            f"si={None if _fcua_ckpt is None else _fcua_ckpt.state_indices.tolist()} "
                            f"qsl={_fcua_qsl_list} slen={self.conv_state_len} cs={tuple(conv_state.shape)} "
                            f"en={self._fcua_ple_ckpt_enabled()} "
                            f"spec={getattr(self, '_fcua_ple_spec_info', 'UNSET')} "
                            f"cc=(mode={getattr(_fcua_cc, 'mamba_cache_mode', None)},"
                            f"bs={getattr(_fcua_cc, 'mamba_block_size', None)},"
                            f"hb={getattr(_fcua_cc, 'hash_block_size', None)},"
                            f"cha={getattr(_fcua_cc, 'cache_hit_alignment_tokens', None)})",
                            flush=True,
                        )
            if (
                _fcua_ckpt is not None
                and self.conv_state_len > 0
                and conv_state.shape[0] > 0
                and self._fcua_ple_ckpt_enabled()
            ):
                _fcua_exp = getattr(self, "_fcua_ple_exporter", None)
                if _fcua_exp is None:
                    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
                    _fcua_exp = MambaPrefillCheckpointExporter(state_len=self.conv_state_len)
                    self._fcua_ple_exporter = _fcua_exp
                _c_sub = _fcua_ckpt
                if _fcua_ckpt.checkpoint_offsets.numel() > num_prefills:
                    from dataclasses import replace as _dc_replace
                    _c_sub = _dc_replace(
                        _fcua_ckpt,
                        checkpoint_offsets=_fcua_ckpt.checkpoint_offsets[-num_prefills:],
                        state_indices=_fcua_ckpt.state_indices[-num_prefills:],
                        offsets=_fcua_ckpt.offsets[-num_prefills:] if _fcua_ckpt.offsets is not None else None,
                    )
                _fcua_has_any = (
                    any(o > 0 for o in _c_sub.offsets)
                    if _c_sub.offsets is not None
                    else True
                )
                if _fcua_has_any:
                    _fcua_exp.export(
                        _c_sub,
                        raw_qkv=inputs_p,
                        conv_state=conv_state[:, : self.conv_state_len, :].transpose(-1, -2),
                        cu_seqlens=query_start_loc,
                        token_indices=token_indices_p,
                    )
                    if _fcua_dbg:
                        _fcua_e_n = getattr(self, "_fcua_export_log_n", 0)
                        if _fcua_e_n < 16:
                            self._fcua_export_log_n = _fcua_e_n + 1
                            print(
                                f"[PLE_CKPT_EXPORT] #{self._fcua_export_log_n} n={num_prefills} "
                                f"slen={self.conv_state_len} offs={_c_sub.offsets} "
                                f"si={_c_sub.state_indices.tolist()} cs_shape={tuple(conv_state.shape)}",
                                flush=True,
                            )""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/model_state.py',
        name='fast_ngram_index',
        marker='FCUA_FAST_NGRAM_INDEX',
        edits=(
            Edit(
                target="""    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is None or getattr(input_batch, "is_dummy", False):
            return super()._prepare_ngram_context(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        context = self.ngram_context[: input_batch.num_reqs_after_padding]
        context.fill_(self.ngram_eos_token_id)
        if num_reqs:
            # Each local segment starts at its own position in the request.
            starts = input_batch.seq_lens[:num_reqs] - input_batch.query_start_loc[: num_reqs + 1].diff()
            indices = starts.long().unsqueeze(1) + self.ngram_context_offsets
            requests = input_batch.idx_mapping[:num_reqs].long().unsqueeze(1)
            history = req_states.all_token_ids.gpu[requests, indices.clamp_min(0)]
            context[:num_reqs].copy_(torch.where(indices >= 0, history, self.ngram_eos_token_id))
        return context""",
                replacement="""    def _prepare_ngram_context(self, input_batch, req_states):
        import os as _fcua_fni_os  # [FCUA_FAST_NGRAM_INDEX]
        _fcua_fni_on = _fcua_fni_os.environ.get("VLLM_FAST_NGRAM_INDEX", "0") == "1"
        if getattr(input_batch, "is_dummy", False):
            return super()._prepare_ngram_context(input_batch, req_states)
        if input_batch.pcp is None:
            if not _fcua_fni_on:
                return super()._prepare_ngram_context(input_batch, req_states)
            num_reqs = input_batch.num_reqs
            context = self.ngram_context
            context.fill_(self.ngram_eos_token_id)
            if num_reqs == 0:
                return context
            request_indices = input_batch.idx_mapping[:num_reqs].long()
            context_end = req_states.num_computed_tokens.gpu.index_select(0, request_indices).long()
            token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
            valid_tokens = token_indices >= 0
            token_indices = token_indices.clamp_min(0)
            rows = req_states.all_token_ids.gpu.index_select(0, request_indices)
            context_tokens = torch.gather(rows, 1, token_indices)
            context[:num_reqs].copy_(
                torch.where(
                    valid_tokens,
                    context_tokens,
                    context_tokens.new_full((), self.ngram_eos_token_id),
                )
            )
            return context
        num_reqs = input_batch.num_reqs
        context = self.ngram_context[: input_batch.num_reqs_after_padding]
        context.fill_(self.ngram_eos_token_id)
        if num_reqs:
            # Each local segment starts at its own position in the request.
            starts = input_batch.seq_lens[:num_reqs] - input_batch.query_start_loc[: num_reqs + 1].diff()
            indices = starts.long().unsqueeze(1) + self.ngram_context_offsets
            req_1d = input_batch.idx_mapping[:num_reqs].long()
            if _fcua_fni_on:
                rows = req_states.all_token_ids.gpu.index_select(0, req_1d)
                history = torch.gather(rows, 1, indices.clamp_min(0))
            else:
                history = req_states.all_token_ids.gpu[req_1d.unsqueeze(1), indices.clamp_min(0)]
            context[:num_reqs].copy_(torch.where(indices >= 0, history, self.ngram_eos_token_id))
        return context""",
            ),
        ),
    ),
]
