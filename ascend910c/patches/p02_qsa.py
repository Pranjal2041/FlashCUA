"""QSA metadata, MTP top-k skip, fast dispatch, zero-sync kv_len_cpu forwarding, and Triton prefill kernels."""
from __future__ import annotations

from _patchlib import CopyFile, Edit, FilePatch, PatchItem

PATCHES: list[PatchItem] = [
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/qsa.py',
        name='fast_qsa_meta',
        marker='# [FLASHCUA_FAST_QSA_META_PATCH_V1]',
        edits=(
            Edit(
                target='qsa_indexer.build_qsa_metadata = qsa_indexer._build_qsa_metadata_torch',
                replacement="""# [FLASHCUA_FAST_QSA_META_PATCH_V1]
import math as _fcua_qm_math
import os as _fcua_qm_os


def _fcua_install_fast_qsa_meta() -> None:
    if _fcua_qm_os.environ.get("VLLM_FAST_QSA_META", "0") != "1":
        qsa_indexer.build_qsa_metadata = qsa_indexer._build_qsa_metadata_torch
        return
    try:
        import triton as _tr
        import triton.language as _tl
    except Exception:
        qsa_indexer.build_qsa_metadata = qsa_indexer._build_qsa_metadata_torch
        return

    @_tr.jit(
        do_not_specialize=[
            "num_reqs",
            "num_mapped_tokens",
            "num_tokens",
            "max_num_work",
            "num_search_steps",
            "num_block_table_columns",
        ]
    )
    def _fcua_build_qsa_meta_kernel(
        query_start_loc_ptr,
        seq_lens_ptr,
        common_slot_mapping_ptr,
        block_table_ptr,
        token_to_req_ptr,
        logical_positions_ptr,
        visible_blocks_ptr,
        slot_mapping_ptr,
        k_work_metadata_ptr,
        block_table_stride_0: _tl.constexpr,
        block_table_stride_1: _tl.constexpr,
        num_reqs,
        num_mapped_tokens,
        num_tokens,
        max_num_work,
        num_search_steps,
        storage_block_size: _tl.constexpr,
        compress_ratio: _tl.constexpr,
        circular_buffer_size: _tl.constexpr,
        num_block_table_columns,
        HAS_WORK: _tl.constexpr,
        TOKEN_BLOCK_SIZE: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        token_idx = pid * TOKEN_BLOCK_SIZE + _tl.arange(0, TOKEN_BLOCK_SIZE)
        store_mask = token_idx < num_tokens
        mapped = token_idx < num_mapped_tokens
        search_tok = _tl.minimum(token_idx, _tl.maximum(num_mapped_tokens - 1, 0))
        req_idx = _tl.zeros((TOKEN_BLOCK_SIZE,), _tl.int32)
        for step in range(0, num_search_steps):
            cand = req_idx + (1 << (num_search_steps - step - 1))
            valid_cand = cand < num_reqs
            cand_start = _tl.load(
                query_start_loc_ptr + cand,
                mask=valid_cand,
                other=num_mapped_tokens + 1,
            )
            req_idx = _tl.where(valid_cand & (cand_start <= search_tok), cand, req_idx)

        q_start = _tl.load(query_start_loc_ptr + req_idx, mask=mapped, other=0)
        q_end = _tl.load(query_start_loc_ptr + req_idx + 1, mask=mapped, other=0)
        seq_len = _tl.load(seq_lens_ptr + req_idx, mask=mapped, other=0)
        log_pos = _tl.where(mapped, seq_len - (q_end - q_start) + token_idx - q_start, -1)

        _tl.store(token_to_req_ptr + token_idx, _tl.where(mapped, req_idx, 0), mask=store_mask)
        _tl.store(logical_positions_ptr + token_idx, log_pos, mask=store_mask)
        vis_blk = _tl.maximum(
            0,
            _tl.minimum((log_pos + 1) // compress_ratio, seq_len // compress_ratio),
        ).to(_tl.int32)
        _tl.store(visible_blocks_ptr + token_idx, vis_blk, mask=store_mask)

        if circular_buffer_size > 0:
            valid = (
                mapped
                & (log_pos >= 0)
                & (token_idx + circular_buffer_size >= q_end)
                & (num_block_table_columns > 0)
            )
            phys_blk = _tl.load(
                block_table_ptr + req_idx.to(_tl.int64) * block_table_stride_0,
                mask=valid,
                other=-1,
            ).to(_tl.int64)
            valid &= phys_blk > 0
            slot = phys_blk * circular_buffer_size + (log_pos % circular_buffer_size).to(_tl.int64)
            _tl.store(slot_mapping_ptr + token_idx, _tl.where(valid, slot, -1), mask=store_mask)
        elif compress_ratio != 1:
            comp_pos = _tl.maximum(log_pos, 0) // compress_ratio
            log_blk = comp_pos // storage_block_size
            valid = (
                mapped
                & (log_pos >= 0)
                & ((log_pos + 1) % compress_ratio == 0)
                & (log_blk < num_block_table_columns)
            )
            phys_blk = _tl.load(
                block_table_ptr + req_idx.to(_tl.int64) * block_table_stride_0 + log_blk.to(_tl.int64) * block_table_stride_1,
                mask=valid,
                other=-1,
            ).to(_tl.int64)
            valid &= phys_blk >= 0
            common_slot = _tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1)
            valid &= common_slot >= 0
            slot = phys_blk * storage_block_size + (comp_pos % storage_block_size).to(_tl.int64)
            _tl.store(slot_mapping_ptr + token_idx, _tl.where(valid, slot, -1), mask=store_mask)

        # Single-request fast path for k_work_metadata (100% of FlashCUA!).
        if HAS_WORK and pid == 0:
            q0 = _tl.load(query_start_loc_ptr)
            q1 = _tl.load(query_start_loc_ptr + 1)
            s0 = _tl.load(seq_lens_ptr)
            ql = q1 - q0
            cs = s0 - ql
            ng = s0 // compress_ratio - cs // compress_ratio
            total_w = _tl.where(ql > 0, _tl.maximum(ng, 1), 0)
            w_idx = _tl.arange(0, TOKEN_BLOCK_SIZE)
            for base in range(0, max_num_work, TOKEN_BLOCK_SIZE):
                w = base + w_idx
                in_b = w < max_num_work
                act = in_b & (w < total_w)
                _tl.store(k_work_metadata_ptr + w * 2, _tl.where(act, 0, -1), mask=in_b)
                _tl.store(k_work_metadata_ptr + w * 2 + 1, _tl.where(act, w, -1), mask=in_b)

    def _fcua_build_qsa_metadata_ascend(
        common_attn_metadata,
        token_to_req_buffer,
        logical_positions_buffer,
        visible_blocks_buffer,
        slot_mapping_buffer,
        *,
        storage_block_size: int,
        compress_ratio: int,
        circular_buffer_size: int = 0,
        k_work_metadata_buffer=None,
        request_capacity=None,
    ):
        num_tokens = int(common_attn_metadata.num_actual_tokens)
        num_reqs = int(common_attn_metadata.query_start_loc.shape[0]) - 1
        # Use Ascend Triton for all NPU calls (falls back to torch if >1 req AND k_work_metadata is needed).
        if (
            common_attn_metadata.seq_lens.device.type != "npu"
            or num_reqs <= 0
            or (k_work_metadata_buffer is not None and num_reqs > 1)
        ):
            return qsa_indexer._build_qsa_metadata_torch(
                common_attn_metadata,
                token_to_req_buffer,
                logical_positions_buffer,
                visible_blocks_buffer,
                slot_mapping_buffer,
                storage_block_size=storage_block_size,
                compress_ratio=compress_ratio,
                circular_buffer_size=circular_buffer_size,
                k_work_metadata_buffer=k_work_metadata_buffer,
                request_capacity=request_capacity,
            )

        num_mapped_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
        token_to_req = token_to_req_buffer[:num_tokens]
        logical_positions = logical_positions_buffer[:num_tokens]
        visible_blocks = visible_blocks_buffer[:num_tokens]
        slot_mapping = slot_mapping_buffer[:num_tokens]
        if num_tokens == 0 and k_work_metadata_buffer is None:
            return token_to_req, logical_positions, visible_blocks, slot_mapping

        block_table = common_attn_metadata.block_table_tensor
        num_search_steps = int(_fcua_qm_math.ceil(_fcua_qm_math.log2(max(num_reqs, 1))))
        has_work = k_work_metadata_buffer is not None
        max_num_work = int(k_work_metadata_buffer.shape[0]) if has_work else 0
        work_ptr = k_work_metadata_buffer if has_work else token_to_req_buffer
        tok_blk = 128
        grid_x = max((num_tokens + tok_blk - 1) // tok_blk, 1)
        _fcua_build_qsa_meta_kernel[(grid_x,)](
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            common_attn_metadata.slot_mapping,
            block_table,
            token_to_req,
            logical_positions,
            visible_blocks,
            slot_mapping,
            work_ptr,
            int(block_table.stride(0)),
            int(block_table.stride(1)),
            num_reqs,
            num_mapped_tokens,
            num_tokens,
            max_num_work,
            num_search_steps,
            int(storage_block_size),
            int(compress_ratio),
            int(circular_buffer_size),
            int(block_table.shape[1]),
            HAS_WORK=has_work,
            TOKEN_BLOCK_SIZE=tok_blk,
        )
        if circular_buffer_size == 0 and compress_ratio == 1:
            slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
        return token_to_req, logical_positions, visible_blocks, slot_mapping

    qsa_indexer.build_qsa_metadata = _fcua_build_qsa_metadata_ascend


_fcua_install_fast_qsa_meta()
# [/FLASHCUA_FAST_QSA_META_PATCH_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/worker/v2/attn_utils.py',
        name='fast_qsa_meta',
        marker='# [FLASHCUA_FAST_QSA_META_PATCH_V1]',
        edits=(
            Edit(
                target="""                if for_cudagraph_capture:
                    metadata = attn_metadata_builder.build_for_cudagraph_capture(
                        attn_group._with_kernel_block_table(variant_common),
                        **attn_metadata_extra_kwargs,
                    )
                else:
                    if isinstance(attn_metadata_builder, GDNAttentionMetadataBuilder):
                        attn_metadata_extra_kwargs["num_actual_reqs"] = num_actual_reqs
                    metadata = attn_group.build_metadata(
                        common_prefix_len=0,
                        common_attn_metadata=variant_common,
                        **attn_metadata_extra_kwargs,
                    )""",
                replacement="""                # [FLASHCUA_FAST_QSA_META_PATCH_V1]
                import os as _fcua_mp_os, time as _fcua_mp_time
                _fcua_mp_on = not for_cudagraph_capture and _fcua_mp_os.environ.get("VLLM_MPATTN_SPLIT", "0") == "1"
                _fcua_mp_t0 = _fcua_mp_time.perf_counter() if _fcua_mp_on else 0.0
                # [/FLASHCUA_FAST_QSA_META_PATCH_V1]
                if for_cudagraph_capture:
                    metadata = attn_metadata_builder.build_for_cudagraph_capture(
                        attn_group._with_kernel_block_table(variant_common),
                        **attn_metadata_extra_kwargs,
                    )
                else:
                    if isinstance(attn_metadata_builder, GDNAttentionMetadataBuilder):
                        attn_metadata_extra_kwargs["num_actual_reqs"] = num_actual_reqs
                    metadata = attn_group.build_metadata(
                        common_prefix_len=0,
                        common_attn_metadata=variant_common,
                        **attn_metadata_extra_kwargs,
                    )
                # [FLASHCUA_FAST_QSA_META_PATCH_V1]
                if _fcua_mp_on:
                    _fcua_mp_dt = (_fcua_mp_time.perf_counter() - _fcua_mp_t0) * 1000.0
                    if _fcua_mp_dt >= 0.3:
                        _fcua_mp_c = getattr(attn_metadata_builder, "_fcua_mp_c", 0) + 1
                        attn_metadata_builder._fcua_mp_c = _fcua_mp_c
                        if _fcua_mp_c <= 5 or _fcua_mp_c in (25, 100, 200):
                            print(f"[MPATTN_SPLIT] {type(attn_metadata_builder).__name__} #{_fcua_mp_c} nt={num_actual_tokens} fg={int(full_graph_mode)} dt={_fcua_mp_dt:.2f}ms", flush=True)
                # [/FLASHCUA_FAST_QSA_META_PATCH_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/v1/worker/gpu/spec_decode/mtp/speculator.py',
        name='mtp_skip_topk',
        marker='# [FLASHCUA_MTP_SKIP_TOPK_PATCH_V1]',
        edits=(
            Edit(
                target="""        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )""",
                replacement="""        # [FLASHCUA_MTP_SKIP_TOPK_PATCH_V1]
        import os as _fcua_mtps_os
        _fcua_force_share = _fcua_mtps_os.environ.get("VLLM_MTP_SKIP_TOPK", "0") == "1"
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and (
                _fcua_force_share
                or getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            )
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        # [/FLASHCUA_MTP_SKIP_TOPK_PATCH_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/qsa.py',
        name='qsa_fast_dispatch',
        marker='FCUA_QSA_FAST_DISPATCH',
        edits=(
            Edit(
                target="""        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output""",
                replacement="""        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return output
        import os as _fcua_qd_os  # FCUA_QSA_FAST_DISPATCH
        if not (_fcua_qd_os.environ.get("VLLM_QSA_SKIP_ZERO_OUT", "1") == "1" and int(getattr(layer, "head_dim", 128)) != 128):
            output.zero_()""",
            ),
            Edit(
                target="""        request_plan = getattr(main_metadata, "qsa_request_plan", None)
        if request_plan is None:
            return
        layer = self.vllm_config.compilation_config.static_forward_context.get(layer_names[0])
        if not hasattr(layer, "indexer"):
            return""",
                replacement="""        request_plan = getattr(main_metadata, "qsa_request_plan", None)
        if request_plan is None:
            return
        layer = self.vllm_config.compilation_config.static_forward_context.get(layer_names[0])
        if not hasattr(layer, "indexer"):
            return
        import os as _fcua_qd_os  # FCUA_QSA_FAST_DISPATCH
        if (
            _fcua_qd_os.environ.get("VLLM_QSA_SKIP_UNUSED_PLAN", "1") == "1"
            and _fcua_qd_os.environ.get("VLLM_QSA_HEAD256_PREFILL_MODE", "auto").lower() != "union"
            and int(getattr(layer, "head_dim", 128)) != 128
        ):
            main_metadata.qsa_request_plan = None
            return""",
            ),
            Edit(
                target="""        if any(phases.tolist()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )""",
                replacement="""        import os as _fcua_qd_os  # FCUA_QSA_FAST_DISPATCH
        _fcua_skip_plan = (
            _fcua_qd_os.environ.get("VLLM_QSA_SKIP_UNUSED_PLAN", "1") == "1"
            and _fcua_qd_os.environ.get("VLLM_QSA_HEAD256_PREFILL_MODE", "auto").lower() != "union"
            and int(getattr(self.kv_cache_spec, "head_dim", 128)) != 128
        )
        if not _fcua_skip_plan and any(phases.tolist()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/gbsa.py',
        name='qsa_nosync',
        marker='# [FLASHCUA_QSA_NOSYNC_V1]',
        edits=(
            Edit(
                target="""    prepared_metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    if query.shape[-1] != 128:
        from .qsa_head256_fallback import qsa_head256_attention
        return qsa_head256_attention(
            query, key_cache, value_cache, compact_indices,
            block_table, token_to_req, logical_positions, seq_lens, output,
        )""",
                replacement="""    prepared_metadata: torch.Tensor | None = None,
    kv_len_cpu: int | None = None,  # [FLASHCUA_QSA_NOSYNC_V1]
) -> torch.Tensor:
    if query.shape[-1] != 128:
        from .qsa_head256_fallback import qsa_head256_attention
        return qsa_head256_attention(
            query, key_cache, value_cache, compact_indices,
            block_table, token_to_req, logical_positions, seq_lens, output,
            kv_len_cpu=kv_len_cpu,
        )""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/qsa.py',
        name='qsa_nosync',
        marker='# [FLASHCUA_QSA_NOSYNC_V1]',
        edits=(
            Edit(
                target="""                prepared_metadata=getattr(
                    attn_metadata,
                    "qsa_gbsa_metadata",
                    None,
                ),
            )""",
                replacement="""                prepared_metadata=getattr(
                    attn_metadata,
                    "qsa_gbsa_metadata",
                    None,
                ),
                kv_len_cpu=getattr(attn_metadata, "_fcua_kv_len_cpu", None),  # [FLASHCUA_QSA_NOSYNC_V1]
            )""",
            ),
            Edit(
                target="""        if not _fcua_skip_plan and any(phases.tolist()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )
        return metadata""",
                replacement="""        if not _fcua_skip_plan and any(phases.tolist()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )
        # [FLASHCUA_QSA_NOSYNC_V1]
        if _fcua_qd_os.environ.get("VLLM_QSA_NOSYNC", "0") == "1":
            try:
                _bt = getattr(metadata, "block_table", None)
                if _bt is not None and int(_bt.shape[0]) == 1 and int(common_attn_metadata.num_reqs) == 1:
                    _ub = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
                    if _ub is not None and int(_ub.numel()) >= 1:
                        metadata._fcua_kv_len_cpu = int(_ub[0])
                    else:
                        metadata._fcua_kv_len_cpu = int(common_attn_metadata.max_seq_len)
                else:
                    metadata._fcua_kv_len_cpu = None
            except Exception:
                metadata._fcua_kv_len_cpu = None
        # [/FLASHCUA_QSA_NOSYNC_V1]
        return metadata""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/qwen4_exp/qsa.py',
        name='qsa_fast_prefill_kernels',
        marker='FCUA_QSA_FAST_PREFILL_KERNELS',
        edits=(
            Edit(
                target="""import torch
from vllm.triton_utils import HAS_TRITON, tl, triton""",
                replacement="""import os  # [FCUA_QSA_FAST_PREFILL_KERNELS]

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_FAST_PREFILL_KERNELS = os.environ.get("VLLM_QSA_FAST_PREFILL_KERNELS", "0") == "1"
_FAST_PACK_PIDS = max(1, int(os.environ.get("VLLM_QSA_PACK_PIDS", "96") or "96"))
_FAST_COMP_PIDS = max(1, int(os.environ.get("VLLM_QSA_COMP_PIDS", "96") or "96"))""",
            ),
            Edit(
                target="""@triton.jit
def _store_qsa_rows_kernel(""",
                replacement="""@triton.jit  # [FCUA_QSA_FAST_PREFILL_KERNELS]
def _pack_qsa_group_indices_fast_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    num_pids,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    if pid >= rows:
        return
    cols = tl.arange(0, BLOCK_C)
    col_valid = cols < BLOCK_TOPK
    tail_cols = tl.arange(0, TAIL_BLOCK)
    n_iters = (rows - 1 - pid) // num_pids + 1
    for step in tl.range(0, n_iters):
        row = pid + step * num_pids
        query_position = tl.load(query_positions_ptr + row)
        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        sequence_length = tl.load(
            sequence_lengths_ptr + safe_request * stride_sequence_lengths,
            mask=(request >= 0) & (request < num_requests),
            other=0,
        )
        qp1 = query_position + 1
        qp_grp = qp1 // COMPRESS_RATIO
        complete_groups = tl.minimum(
            tl.minimum(qp_grp, sequence_length // COMPRESS_RATIO),
            BLOCK_TOPK,
        )
        complete_groups = tl.maximum(complete_groups, 0).to(tl.int32)
        group = tl.load(
            block_indices_ptr + row * stride_blocks_row + cols * stride_blocks_column,
            mask=col_valid & (cols < complete_groups),
            other=-1,
        )
        tl.store(
            output_ptr + row * stride_output_row + cols * stride_output_column,
            group,
            mask=col_valid,
        )
        if COMPRESS_RATIO > 1:
            tail_start = qp_grp * COMPRESS_RATIO
            tail_count = tl.minimum(qp1 - tail_start, COMPRESS_RATIO - 1)
            valid_tail_count = tl.maximum(tl.minimum(tail_count, sequence_length - tail_start), 0).to(tl.int32)
            tail_vals = tl.where(
                tail_cols < valid_tail_count,
                tail_start.to(tl.int32) + tail_cols,
                -1,
            )
            tl.store(
                output_ptr + row * stride_output_row + (BLOCK_TOPK + tail_cols) * stride_output_column,
                tail_vals,
                mask=tail_cols < (COMPRESS_RATIO - 1),
            )


@triton.jit
def _store_qsa_rows_kernel(""",
            ),
            Edit(
                target='def pack_qsa_group_indices_npu(',
                replacement="""@triton.jit  # [FCUA_QSA_FAST_PREFILL_KERNELS]
def _compress_qsa_groups_fast_kernel(
    raw_keys_ptr,
    raw_positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    stride_raw_row,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    num_pids,
    norm_weight_ptr,
    rotary_cache_ptr,
    compressed_cache_ptr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    COMPRESSED_NUM_SLOTS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    if pid >= num_rows:
        return
    d_lo = tl.arange(0, 32)
    d_hi = d_lo + 32
    d_tail = tl.arange(0, 64) + 64
    w_lo = tl.load(norm_weight_ptr + d_lo).to(tl.float32) + 1.0
    w_hi = tl.load(norm_weight_ptr + d_hi).to(tl.float32) + 1.0
    w_tail = tl.load(norm_weight_ptr + d_tail).to(tl.float32) + 1.0
    h_mask = (d_lo % 3 == 1) & (d_lo < 3 * MROPE_SECTION_H)
    w_mask = (d_lo % 3 == 2) & (d_lo < 3 * MROPE_SECTION_W)
    zeros_32 = tl.zeros((32,), dtype=tl.bfloat16)
    zeros_64 = tl.zeros((64,), dtype=tl.bfloat16)

    n_iters = (num_rows - 1 - pid) // num_pids + 1
    for step in tl.range(0, n_iters):
        row = pid + step * num_pids
        compressed_slot = tl.load(compressed_slots_ptr + row)
        valid_slot = (compressed_slot >= 0) & (compressed_slot < COMPRESSED_NUM_SLOTS)
        if valid_slot:
            request = tl.load(token_to_req_ptr + row)
            end_position = tl.load(logical_positions_ptr + row)
            valid_request = (request >= 0) & (request < num_requests)
            safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
            query_row_start = tl.load(query_start_loc_ptr + safe_request, mask=valid_request, other=0)
            query_row_end = tl.load(query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0)
            valid_row = (
                valid_request
                & (row >= query_row_start)
                & (row < query_row_end)
                & (end_position >= 3)
            )
            slot = compressed_slot.to(tl.int64)
            dst_base = (
                compressed_cache_ptr
                + (slot // COMPRESSED_PAGE_SIZE) * COMPRESSED_STRIDE_BLOCK
                + (slot % COMPRESSED_PAGE_SIZE) * COMPRESSED_STRIDE_TOKEN
            )
            if not valid_row:
                tl.store(dst_base + d_lo, zeros_32)
                tl.store(dst_base + d_hi, zeros_32)
                tl.store(dst_base + d_tail, zeros_64)
            else:
                chunk_start_position = end_position - (row - query_row_start)
                first_position = end_position - 3
                raw_first_row = row - 3
                all_raw = (first_position >= chunk_start_position) & (raw_first_row >= query_row_start) & (row < query_row_end)
                if all_raw:
                    rb0 = raw_keys_ptr + raw_first_row.to(tl.int64) * stride_raw_row
                    rb1 = rb0 + stride_raw_row
                    rb2 = rb1 + stride_raw_row
                    rb3 = rb2 + stride_raw_row
                    a_lo = (
                        tl.load(rb0 + d_lo).to(tl.float32)
                        + tl.load(rb1 + d_lo).to(tl.float32)
                        + tl.load(rb2 + d_lo).to(tl.float32)
                        + tl.load(rb3 + d_lo).to(tl.float32)
                    )
                    a_hi = (
                        tl.load(rb0 + d_hi).to(tl.float32)
                        + tl.load(rb1 + d_hi).to(tl.float32)
                        + tl.load(rb2 + d_hi).to(tl.float32)
                        + tl.load(rb3 + d_hi).to(tl.float32)
                    )
                    a_tail = (
                        tl.load(rb0 + d_tail).to(tl.float32)
                        + tl.load(rb1 + d_tail).to(tl.float32)
                        + tl.load(rb2 + d_tail).to(tl.float32)
                        + tl.load(rb3 + d_tail).to(tl.float32)
                    )
                    if LOAD_ROPE_POSITIONS:
                        rp = raw_positions_ptr + raw_first_row.to(tl.int64) * stride_raw_positions_row
                        pt = tl.load(rp).to(tl.int64)
                        ph = tl.load(rp + stride_raw_positions_dim).to(tl.int64)
                        pw = tl.load(rp + 2 * stride_raw_positions_dim).to(tl.int64)
                    else:
                        pt = first_position.to(tl.int64)
                        ph = first_position.to(tl.int64)
                        pw = first_position.to(tl.int64)
                else:
                    cs_blk = tl.load(compressor_state_table_ptr + safe_request * stride_compressor_state_table_req)
                    valid_cs_blk = (cs_blk >= 0) & (cs_blk < num_compressor_state_blocks)
                    cs_base = (
                        compressor_state_cache_ptr
                        + tl.maximum(cs_blk, 0).to(tl.int64) * stride_compressor_state_block
                    )
                    a_lo = tl.zeros((32,), dtype=tl.float32)
                    a_hi = tl.zeros((32,), dtype=tl.float32)
                    a_tail = tl.zeros((64,), dtype=tl.float32)
                    for go in tl.static_range(0, 4):
                        pos_g = end_position - (3 - go)
                        use_raw = pos_g >= chunk_start_position
                        if use_raw:
                            rr = query_row_start + pos_g - chunk_start_position
                            rm = (rr >= query_row_start) & (rr < query_row_end) & (rr < num_rows)
                            if rm:
                                rbp = raw_keys_ptr + rr.to(tl.int64) * stride_raw_row
                                a_lo += tl.load(rbp + d_lo).to(tl.float32)
                                a_hi += tl.load(rbp + d_hi).to(tl.float32)
                                a_tail += tl.load(rbp + d_tail).to(tl.float32)
                        elif valid_cs_blk:
                            cbp = cs_base + (pos_g % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
                            a_lo += tl.load(cbp + d_lo).to(tl.float32)
                            a_hi += tl.load(cbp + d_hi).to(tl.float32)
                            a_tail += tl.load(cbp + d_tail).to(tl.float32)
                    if LOAD_ROPE_POSITIONS:
                        if first_position >= chunk_start_position:
                            rfm = (raw_first_row >= query_row_start) & (raw_first_row < query_row_end) & (raw_first_row < num_rows)
                            if rfm:
                                rp = raw_positions_ptr + raw_first_row.to(tl.int64) * stride_raw_positions_row
                                pt = tl.load(rp).to(tl.int64)
                                ph = tl.load(rp + stride_raw_positions_dim).to(tl.int64)
                                pw = tl.load(rp + 2 * stride_raw_positions_dim).to(tl.int64)
                            else:
                                pt = tl.zeros((), dtype=tl.int64)
                                ph = tl.zeros((), dtype=tl.int64)
                                pw = tl.zeros((), dtype=tl.int64)
                        elif valid_cs_blk:
                            rbp = (
                                rope_cache_ptr
                                + cs_blk.to(tl.int64) * stride_rope_block
                                + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
                            )
                            pt = tl.load(rbp).to(tl.int64)
                            ph = tl.load(rbp + stride_rope_dim).to(tl.int64)
                            pw = tl.load(rbp + 2 * stride_rope_dim).to(tl.int64)
                        else:
                            pt = tl.zeros((), dtype=tl.int64)
                            ph = tl.zeros((), dtype=tl.int64)
                            pw = tl.zeros((), dtype=tl.int64)
                    else:
                        pt = first_position.to(tl.int64)
                        ph = first_position.to(tl.int64)
                        pw = first_position.to(tl.int64)

                p_lo = (a_lo * 0.25).to(tl.bfloat16).to(tl.float32)
                p_hi = (a_hi * 0.25).to(tl.bfloat16).to(tl.float32)
                p_tail = (a_tail * 0.25).to(tl.bfloat16).to(tl.float32)
                var = (tl.sum(p_lo * p_lo, axis=0) + tl.sum(p_hi * p_hi, axis=0) + tl.sum(p_tail * p_tail, axis=0)) / 128.0
                rstd = tl.rsqrt(var + NORM_EPS)
                n_lo = (p_lo * rstd * w_lo).to(tl.bfloat16)
                n_hi = (p_hi * rstd * w_hi).to(tl.bfloat16)
                n_tail = (p_tail * rstd * w_tail).to(tl.bfloat16)

                pt = tl.minimum(tl.maximum(pt, 0), ROTARY_CACHE_ROWS - 1)
                ph = tl.minimum(tl.maximum(ph, 0), ROTARY_CACHE_ROWS - 1)
                pw = tl.minimum(tl.maximum(pw, 0), ROTARY_CACHE_ROWS - 1)
                if LOAD_ROPE_POSITIONS and ((pt != ph) | (pt != pw)):
                    rt = rotary_cache_ptr + pt.to(tl.int64) * ROTARY_CACHE_STRIDE
                    rh = rotary_cache_ptr + ph.to(tl.int64) * ROTARY_CACHE_STRIDE
                    rw = rotary_cache_ptr + pw.to(tl.int64) * ROTARY_CACHE_STRIDE
                    cos_t = tl.load(rt + d_lo).to(tl.float32)
                    cos_h = tl.load(rh + d_lo).to(tl.float32)
                    cos_w = tl.load(rw + d_lo).to(tl.float32)
                    sin_t = tl.load(rt + d_hi).to(tl.float32)
                    sin_h = tl.load(rh + d_hi).to(tl.float32)
                    sin_w = tl.load(rw + d_hi).to(tl.float32)
                    cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
                    sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
                else:
                    rt = rotary_cache_ptr + pt.to(tl.int64) * ROTARY_CACHE_STRIDE
                    cos = tl.load(rt + d_lo).to(tl.float32)
                    sin = tl.load(rt + d_hi).to(tl.float32)

                r_lo = ((n_lo * cos).to(tl.bfloat16) - (n_hi * sin).to(tl.bfloat16)).to(tl.bfloat16)
                r_hi = ((n_hi * cos).to(tl.bfloat16) + (n_lo * sin).to(tl.bfloat16)).to(tl.bfloat16)
                tl.store(dst_base + d_lo, r_lo)
                tl.store(dst_base + d_hi, r_hi)
                tl.store(dst_base + d_tail, n_tail)


def pack_qsa_group_indices_npu(""",
            ),
            Edit(
                target="""    _pack_qsa_group_indices_kernel[(block_indices.shape[0],)](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        sequence_lengths.stride(0),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        num_warps=1,
    )""",
                replacement="""    if _FAST_PREFILL_KERNELS:  # [FCUA_QSA_FAST_PREFILL_KERNELS]
        _n_pids = min(int(block_indices.shape[0]), _FAST_PACK_PIDS)
        _pack_qsa_group_indices_fast_kernel[(_n_pids,)](
            block_indices,
            query_positions,
            sequence_lengths,
            token_to_req,
            out,
            block_indices.stride(0),
            block_indices.stride(1),
            sequence_lengths.stride(0),
            out.stride(0),
            out.stride(1),
            block_indices.shape[0],
            sequence_lengths.shape[0],
            _n_pids,
            BLOCK_TOPK=block_topk,
            BLOCK_C=triton.next_power_of_2(block_topk),
            COMPRESS_RATIO=compress_ratio,
            TAIL_BLOCK=max(1, triton.next_power_of_2(max(1, compress_ratio - 1))),
            num_warps=4,
        )
        return out
    _pack_qsa_group_indices_kernel[(block_indices.shape[0],)](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        sequence_lengths.stride(0),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        num_warps=1,
    )""",
            ),
            Edit(
                target='    _compress_qsa_groups_kernel[(rows,)](',
                replacement="""    if (  # [FCUA_QSA_FAST_PREFILL_KERNELS]
        _FAST_PREFILL_KERNELS
        and fuse_norm_store
        and compress_ratio == 4
        and raw_keys.shape[2] == 128
        and raw_keys.stride(2) == 1
        and compressor_state_cache.stride(3) == 1
        and compressed_cache.stride(3) == 1
        and rotary_cache.stride(1) == 1
        and norm_weight.stride(0) == 1
    ):
        _c_pids = min(int(rows), _FAST_COMP_PIDS)
        _compress_qsa_groups_fast_kernel[(_c_pids,)](
            raw_keys,
            raw_positions,
            compressor_state_cache,
            rope_cache,
            compressor_state_block_table,
            token_to_req,
            query_start_loc,
            logical_positions,
            compressed_slots,
            raw_keys.stride(0),
            raw_positions.stride(0),
            raw_positions.stride(2),
            compressor_state_cache.stride(0),
            compressor_state_cache.stride(1),
            rope_cache.stride(0),
            rope_cache.stride(1),
            rope_cache.stride(3),
            compressor_state_block_table.stride(0),
            rows,
            compressor_state_cache.shape[0],
            num_requests,
            _c_pids,
            norm_weight,
            rotary_cache,
            compressed_cache,
            COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
            LOAD_ROPE_POSITIONS=load_rope_positions,
            ROTARY_CACHE_ROWS=rotary_cache.shape[0],
            ROTARY_CACHE_STRIDE=rotary_cache.stride(0),
            COMPRESSED_STRIDE_BLOCK=compressed_cache.stride(0),
            COMPRESSED_STRIDE_TOKEN=compressed_cache.stride(1),
            COMPRESSED_PAGE_SIZE=compressed_cache.shape[1],
            COMPRESSED_NUM_SLOTS=compressed_cache.shape[0] * compressed_cache.shape[1],
            NORM_EPS=norm_eps,
            MROPE_SECTION_H=_FUSED_MROPE_SECTIONS[1],
            MROPE_SECTION_W=_FUSED_MROPE_SECTIONS[2],
            num_warps=4,
        )
        return None
    _compress_qsa_groups_kernel[(rows,)](""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/linearnorm/qsa_rmsnorm_mrope.py',
        name='qsa_fast_prefill_kernels',
        marker='FCUA_QSA_FAST_PREFILL_KERNELS',
        edits=(
            Edit(
                target="""import torch
from vllm.triton_utils import tl, triton""",
                replacement="""import os  # [FCUA_QSA_FAST_PREFILL_KERNELS]

import torch
from vllm.triton_utils import tl, triton

_FAST_PREFILL_KERNELS = os.environ.get("VLLM_QSA_FAST_PREFILL_KERNELS", "0") == "1"
_FAST_NORM_PIDS = max(1, int(os.environ.get("VLLM_QSA_NORM_PIDS", "96") or "96"))""",
            ),
            Edit(
                target='def triton_qsa_rmsnorm_mrope(',
                replacement="""@triton.jit(do_not_specialize=["position_stride_axis", "position_stride_token", "cache_rows"])  # [FCUA_QSA_FAST_PREFILL_KERNELS]
def _qsa_rmsnorm_mrope_fast_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    output_ptr,
    input_stride_token,
    input_stride_head,
    weight_stride: tl.constexpr,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    output_stride_token,
    output_stride_head,
    num_tokens,
    num_pids,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= num_tokens:
        return
    offsets = tl.arange(0, BLOCK_DIM)[None, :]
    weight = tl.load(weight_ptr + offsets * weight_stride, mask=offsets < HEAD_DIM, other=0.0).to(tl.float32) + 1.0
    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    rotary_offsets = tl.arange(0, HALF_ROPE_DIM)
    if HAS_MROPE:
        h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < MROPE_SECTION_H * 3)
        w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < MROPE_SECTION_W * 3)
    h_base = tl.arange(0, BLOCK_HEADS)[:, None]

    n_iters = (num_tokens - 1 - pid) // num_pids + 1
    for step in tl.range(0, n_iters):
        token_id = pid + step * num_pids
        if GATHER_CACHE:
            if HAS_MROPE:
                pt = tl.load(positions_ptr + token_id * position_stride_token)
                ph = tl.load(positions_ptr + position_stride_axis + token_id * position_stride_token)
                pw = tl.load(positions_ptr + 2 * position_stride_axis + token_id * position_stride_token)
                pt = tl.minimum(tl.maximum(pt, 0), cache_rows - 1)
                ph = tl.minimum(tl.maximum(ph, 0), cache_rows - 1)
                pw = tl.minimum(tl.maximum(pw, 0), cache_rows - 1)
                if (pt == ph) & (pt == pw):
                    cr = cos_sin_ptr + pt.to(tl.int64) * cos_sin_stride_token
                    cos = tl.load(cr + rotary_offsets).to(tl.float32)
                    sin = tl.load(cr + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
                else:
                    rt = cos_sin_ptr + pt.to(tl.int64) * cos_sin_stride_token
                    rh = cos_sin_ptr + ph.to(tl.int64) * cos_sin_stride_token
                    rw = cos_sin_ptr + pw.to(tl.int64) * cos_sin_stride_token
                    cos_t = tl.load(rt + rotary_offsets).to(tl.float32)
                    cos_h = tl.load(rh + rotary_offsets).to(tl.float32)
                    cos_w = tl.load(rw + rotary_offsets).to(tl.float32)
                    sin_t = tl.load(rt + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
                    sin_h = tl.load(rh + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
                    sin_w = tl.load(rw + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
                    cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
                    sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
            else:
                pt = tl.load(positions_ptr + token_id * position_stride_token)
                pt = tl.minimum(tl.maximum(pt, 0), cache_rows - 1)
                cr = cos_sin_ptr + pt.to(tl.int64) * cos_sin_stride_token
                cos = tl.load(cr + rotary_offsets).to(tl.float32)
                sin = tl.load(cr + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        elif HAS_MROPE:
            cr = cos_sin_ptr + token_id * cos_sin_stride_token
            cos_t = tl.load(cr + rotary_offsets).to(tl.float32)
            cos_h = tl.load(cr + cos_sin_stride_axis + rotary_offsets).to(tl.float32)
            cos_w = tl.load(cr + 2 * cos_sin_stride_axis + rotary_offsets).to(tl.float32)
            sin_t = tl.load(cr + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
            sin_h = tl.load(cr + cos_sin_stride_axis + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
            sin_w = tl.load(cr + 2 * cos_sin_stride_axis + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
            cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
            sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
        else:
            cr = cos_sin_ptr + token_id * cos_sin_stride_token
            cos = tl.load(cr + rotary_offsets).to(tl.float32)
            sin = tl.load(cr + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)

        in_tok = input_ptr + token_id.to(tl.int64) * input_stride_token
        out_tok = output_ptr + token_id.to(tl.int64) * output_stride_token
        for h_start in tl.static_range(0, NUM_HEADS, BLOCK_HEADS):
            head_id = h_start + h_base
            mask = (offsets < HEAD_DIM) & (head_id < NUM_HEADS)
            safe_h = tl.minimum(head_id, NUM_HEADS - 1)
            values = tl.load(in_tok + safe_h * input_stride_head + offsets, mask=mask, other=0.0).to(tl.float32)
            variance = tl.sum(values * values, axis=1) / HEAD_DIM
            reciprocal_std = tl.rsqrt(variance + EPS)
            normalized = (values * reciprocal_std[:, None] * weight).to(tl.bfloat16)
            first = extract_slice(normalized, offsets=(0, 0), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
            second = extract_slice(normalized, offsets=(0, HALF_ROPE_DIM), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
            rotated_first = ((first * cos).to(tl.bfloat16) - (second * sin).to(tl.bfloat16)).to(tl.bfloat16)
            rotated_second = ((second * cos).to(tl.bfloat16) + (first * sin).to(tl.bfloat16)).to(tl.bfloat16)
            out_val = insert_slice(normalized, rotated_first, offsets=(0, 0), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
            out_val = insert_slice(
                out_val, rotated_second, offsets=(0, HALF_ROPE_DIM), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1)
            )
            tl.store(out_tok + safe_h * output_stride_head + offsets, out_val, mask=mask)


def triton_qsa_rmsnorm_mrope(""",
            ),
            Edit(
                target="""    # Amortize the position/cache reads while keeping each program's UB small.
    block_heads = min(4, triton.next_power_of_2(num_heads))""",
                replacement="""    # Amortize the position/cache reads while keeping each program's UB small.
    block_heads = min(4, triton.next_power_of_2(num_heads))
    if _FAST_PREFILL_KERNELS:  # [FCUA_QSA_FAST_PREFILL_KERNELS]
        _n_pids = min(int(num_tokens), _FAST_NORM_PIDS)
        _qsa_rmsnorm_mrope_fast_kernel[(_n_pids,)](
            tensor,
            weight,
            cos_sin,
            output,
            tensor.stride(0),
            tensor.stride(1),
            weight.stride(0),
            cos_sin_stride_axis,
            cos_sin.stride(-2),
            output.stride(0),
            output.stride(1),
            num_tokens,
            _n_pids,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            EPS=eps,
            MROPE_SECTION_H=mrope_section[1] if has_mrope else 0,
            MROPE_SECTION_W=mrope_section[2] if has_mrope else 0,
            ROPE_DIM=rope_dim,
            HAS_MROPE=has_mrope,
            BLOCK_DIM=triton.next_power_of_2(head_dim),
            BLOCK_HEADS=block_heads,
            positions_ptr=positions,
            position_stride_axis=positions.stride(0) if positions is not None and positions.ndim == 2 else 0,
            position_stride_token=positions.stride(-1) if positions is not None else 0,
            cache_rows=cos_sin.shape[0],
            GATHER_CACHE=positions is not None,
            num_warps=4,
            num_stages=1,
        )
        return output""",
            ),
        ),
    ),
]
