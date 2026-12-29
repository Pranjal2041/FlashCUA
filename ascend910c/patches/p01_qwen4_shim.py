"""Qwen4-Exp Ascend 910C shim registration, merged QSA head_dim=256 fallback, and prefix-cache granularity parity fix."""
from __future__ import annotations

from _patchlib import CopyFile, Edit, FilePatch, PatchItem

PATCHES: list[PatchItem] = [
    CopyFile(src_rel='qwen4_shim/patch_qwen4_config.py', dst_rel='vllm_ascend/patch/platform/patch_qwen4_config.py'),
    CopyFile(src_rel='qwen4_shim/patch_qwen4_parser.py', dst_rel='vllm_ascend/patch/platform/patch_qwen4_parser.py'),
    CopyFile(src_rel='qwen4_shim/patch_qwen4_renderer.py', dst_rel='vllm_ascend/patch/platform/patch_qwen4_renderer.py'),
    CopyFile(src_rel='qsa_head256_fallback.py', dst_rel='vllm_ascend/models/qwen4_exp/qsa_head256_fallback.py'),
    FilePatch(
        rel_path='vllm_ascend/patch/platform/__init__.py',
        name='qwen4_shim',
        marker='import vllm_ascend.patch.platform.patch_qwen4_config',
        edits=(
            Edit(
                target="""import vllm_ascend.patch.platform.patch_engram_config  # noqa
""",
                replacement="""import vllm_ascend.patch.platform.patch_engram_config  # noqa
import vllm_ascend.patch.platform.patch_qwen4_config  # noqa
""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/__init__.py',
        name='qwen4_shim',
        marker='"Qwen4MoeForConditionalGeneration"',
        edits=(
            Edit(
                target="""    ModelRegistry.register_model(
        "Qwen4ExpForConditionalGeneration",
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
    )
""",
                replacement="""    ModelRegistry.register_model(
        "Qwen4ExpForConditionalGeneration",
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Qwen4MoeForConditionalGeneration",
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
    )
""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/platform.py',
        name='qwen4_shim',
        marker='"Qwen4MoeForConditionalGeneration"',
        edits=(
            Edit(
                target="""        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    ):""",
                replacement="""        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ):""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/cpu_length_sync.py',
        name='qwen4_shim',
        marker='"Qwen4MoeForConditionalGeneration"',
        edits=(
            Edit(
                target='or runner.model_config.architecture not in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")',
                replacement='or runner.model_config.architecture not in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration")',
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/device_allocator/cumem.py',
        name='qwen4_shim',
        marker='except (ModuleNotFoundError, ImportError, OSError):',
        edits=(
            Edit(
                target="""except ModuleNotFoundError:
    # only cuda and rocm platforms support cumem allocator""",
                replacement="""except (ModuleNotFoundError, ImportError, OSError):
    # only cuda and rocm platforms support cumem allocator""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/model_executor/model_loader/default_loader.py',
        name='qwen4_shim',
        marker='.input_mix_weight_down_block_inject.weight.2',
        edits=(
            Edit(
                target="""            weights_not_loaded = weights_to_load - loaded_weights
""",
                replacement="""            weights_not_loaded = {
                w for w in (weights_to_load - loaded_weights)
                if not w.endswith(".input_mix_weight_down_block_inject.weight.2")
            }
""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/gbsa.py',
        name='qwen4_shim',
        marker='qsa_head256_fallback',
        edits=(
            Edit(
                target="""    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA GBSA requires 4-D K/V caches")""",
                replacement="""    if query.shape[-1] != 128:
        from .qsa_head256_fallback import qsa_head256_attention
        return qsa_head256_attention(
            query, key_cache, value_cache, compact_indices,
            block_table, token_to_req, logical_positions, seq_lens, output,
        )
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA GBSA requires 4-D K/V caches")""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/input_adapter.py',
        name='qwen4_shim',
        marker='qsa_head256_fallback',
        edits=(
            Edit(
                target="""        live_rows = int(main.num_actual_tokens)
        rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows""",
                replacement="""        if int(layer.head_dim) != 128:
            from .qsa_head256_fallback import warmup_head256_consts
            warmup_head256_consts(raw.logical_positions.device, int(layer.indexer.token_topk // layer.indexer.compress_ratio))
            main.qsa_gbsa_metadata = None
            return
        live_rows = int(main.num_actual_tokens)
        rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/gbsa_union.py',
        name='gbsa_union_fallback',
        marker='qsa_head256_fallback',
        optional=True,
        expected_markers=2,
        edits=(
            Edit(
                target='    # Lazy import isolates the optional vendor package from model discovery and',
                replacement="""    if query.shape[-1] != 128:
        from .qsa_head256_fallback import qsa_head256_attention
        return qsa_head256_attention(
            query, key_cache, value_cache, compact_indices,
            block_table, token_to_req, logical_positions, seq_lens, output,
        )
    # Lazy import isolates the optional vendor package from model discovery and""",
            ),
            Edit(
                target='''    """Run adjacent packed Prefill requests in one union GBSA launch."""
    from vllm_ascend.ops import gbsa as union_ops''',
                replacement='''    """Run adjacent packed Prefill requests in one union GBSA launch."""
    if query.shape[-1] != 128:
        from .qsa_head256_fallback import qsa_head256_attention
        return qsa_head256_attention(
            query, key_cache, value_cache, compact_indices,
            block_table, token_to_req, logical_positions, seq_lens, output,
        )
    from vllm_ascend.ops import gbsa as union_ops''',
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/worker/worker.py',
        name='worker_cache_granularity',
        marker='FCUA_WORKER_CACHE_GRANULARITY_V1',
        edits=(
            Edit(
                target='''    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate NPU KV cache with the specified kv_cache_config."""''',
                replacement='''    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate NPU KV cache with the specified kv_cache_config."""
        # FCUA_WORKER_CACHE_GRANULARITY_V1: mirror gpu_worker.py:898-901 so
        # MambaPrefillCheckpointBuilder sees resolved prefix-cache granularity
        # (fixes silent checkpoint=None on both GDN and PLE layers).
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        self.cache_config.hash_block_size = kv_cache_config.hash_block_size
        self.cache_config.cache_hit_alignment_tokens = (
            kv_cache_config.cache_hit_alignment_tokens
        )''',
            ),
        ),
    ),
]
