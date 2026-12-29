"""ARM64 CPU ingress (orjson/cv2), segmented tokenizer cache, DeepInfer GC/runtime flags, and manual core binding."""
from __future__ import annotations

from _patchlib import CopyFile, Edit, FilePatch, PatchItem

PATCHES: list[PatchItem] = [
    FilePatch(
        rel_path='vllm/entrypoints/openai/chat_completion/api_router.py',
        name='ingress_cpu',
        marker='# [FLASHCUA_INGRESS_CPU_PATCH_V1]',
        edits=(
            Edit(
                target='router = APIRouter()',
                replacement="""# [FLASHCUA_INGRESS_CPU_PATCH_V1]
import json as _fcua_json
import os as _fcua_os
from fastapi.routing import APIRoute as _FcuaAPIRoute

try:
    import orjson as _fcua_orjson
except ImportError:
    _fcua_orjson = None


class _FcuaOrjsonRequest(Request):
    async def json(self):
        if not hasattr(self, "_json"):
            body = await self.body()
            if _fcua_orjson is not None:
                try:
                    self._json = _fcua_orjson.loads(body)
                except ValueError:
                    self._json = _fcua_json.loads(body)
            else:
                self._json = _fcua_json.loads(body)
        return self._json


class _FcuaOrjsonRoute(_FcuaAPIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def _orjson_handler(request: Request):
            return await handler(_FcuaOrjsonRequest(request.scope, request.receive))

        return _orjson_handler


router = (
    APIRouter(route_class=_FcuaOrjsonRoute)
    if _fcua_os.environ.get("VLLM_ORJSON_ROUTE", "0") == "1" and _fcua_orjson is not None
    else APIRouter()
)
# [/FLASHCUA_INGRESS_CPU_PATCH_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/multimodal/media/image.py',
        name='ingress_cpu',
        marker='# [FLASHCUA_INGRESS_CPU_PATCH_V1]',
        edits=(
            Edit(
                target="""    def load_bytes(self, data: bytes) -> MediaWithBytes[Image.Image]:
        try:
            image = open_image(BytesIO(data))""",
                replacement=(
                    '# [FLASHCUA_INGRESS_CPU_PATCH_V1]\n'
                    '    def _fcua_try_cv2_decode(self, data: bytes) -> Image.Image | None:\n'
                    '        import os as _fcua_os\n'
                    '        if _fcua_os.environ.get("VLLM_CV2_IMAGE_DECODE", "0") != "1":\n'
                    '            return None\n'
                    '        # Only fast-path standard 8-bit RGB/grayscale JPEG or PNG without alpha; others use Pillow.\n'
                    '        is_jpeg = data.startswith(b"\\xff\\xd8\\xff")\n'
                    '        is_png = data.startswith(b"\\x89PNG\\r\\n\\x1a\\n")\n'
                    '        if not (is_jpeg or is_png):\n'
                    '            return None\n'
                    '        if is_png and (len(data) <= 25 or data[24] != 8 or data[25] not in (0, 2)):\n'
                    '            return None\n'
                    '        try:\n'
                    '            import cv2\n'
                    '            import numpy as np\n'
                    '        except ImportError:\n'
                    '            return None\n'
                    '        buf = np.frombuffer(data, dtype=np.uint8)\n'
                    '        arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)\n'
                    '        # Note: cv2.imdecode handles 8-bit RGB/Gray JPEG and non-alpha PNG cleanly.\n'
                    '        if arr is None:\n'
                    '            return None\n'
                    '        h, w = int(arr.shape[0]), int(arr.shape[1])\n'
                    '        max_pixels = envs.VLLM_MAX_IMAGE_PIXELS\n'
                    '        if max_pixels > 0 and w * h > max_pixels:\n'
                    '            raise ValueError(\n'
                    '                f"Image dimensions {w}x{h} ({w * h} pixels) exceed "\n'
                    '                f"the maximum of {max_pixels} pixels."\n'
                    '            )\n'
                    '        if self.decoded_budget is not None:\n'
                    '            self.decoded_budget.charge(w * h * 4)\n'
                    '        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)\n'
                    '        return Image.fromarray(rgb, mode="RGB")\n'
                    '\n'
                    '    def load_bytes(self, data: bytes) -> MediaWithBytes[Image.Image]:\n'
                    '        try:\n'
                    '            _cv2_img = self._fcua_try_cv2_decode(data)\n'
                    '            if _cv2_img is not None:\n'
                    '                converted = self._convert_image_mode(_cv2_img)\n'
                    '                io_config = None\n'
                    '                if converted is not _cv2_img:\n'
                    '                    io_config = {\n'
                    '                        "image_mode": self.image_mode,\n'
                    '                        "rgba_background_color": self.rgba_background_color,\n'
                    '                    }\n'
                    '                return MediaWithBytes(converted, data, io_config)\n'
                    '            image = open_image(BytesIO(data))\n'
                    '# [/FLASHCUA_INGRESS_CPU_PATCH_V1]'
                ),
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/renderers/base.py',
        name='fast_seg_tokenize',
        marker='FCUA_FAST_SEG_TOK_V2',
        reject_markers=('FCUA_FAST_SEG_TOK_V1',),
        edits=(
            Edit(
                target="""        encoding = tokenizer(prompt["prompt"], **kwargs)
        return self._build_tokens_prompt(
            encoding["input_ids"],
            prompt,
            offset_mapping=encoding["offset_mapping"] if want_offsets else None,
        )""",
                replacement="""        import os as _fcua_st_os  # FCUA_FAST_SEG_TOK_V2
        _fcua_st_ids = None
        _fcua_st_text = prompt["prompt"]
        _fcua_st_ml = kwargs.get("max_length")
        if (
            not want_offsets
            and _fcua_st_os.environ.get("VLLM_FAST_SEG_TOK", "0") == "1"
            and "<|image_pad|>" in _fcua_st_text
            and not kwargs.get("padding")
            and kwargs.get("return_tensors") is None
            and ((not kwargs.get("truncation")) or isinstance(_fcua_st_ml, int))
        ):
            _fcua_st_add_sp = kwargs.get("add_special_tokens", True)
            _fcua_st_meta = getattr(self, "_fcua_seg_tok_meta", None)
            if _fcua_st_meta is None or _fcua_st_meta[0] is not tokenizer:
                try:
                    _fcua_st_sp_ok = tokenizer.encode("", add_special_tokens=True) == []
                    _fcua_st_img_ids = tokenizer.encode("<|image_pad|>", add_special_tokens=False)
                    _fcua_st_img_id = _fcua_st_img_ids[0] if len(_fcua_st_img_ids) == 1 else None
                    # Verify special-token boundary invariance via single probe.
                    _fcua_st_probe = "a<|image_pad|>b"
                    if _fcua_st_img_id is not None:
                        _fcua_st_exact = (
                            tokenizer.encode(_fcua_st_probe, add_special_tokens=False)
                            == (
                                tokenizer.encode("a", add_special_tokens=False)
                                + [_fcua_st_img_id]
                                + tokenizer.encode("b", add_special_tokens=False)
                            )
                        )
                    else:
                        _fcua_st_exact = False
                except Exception:
                    _fcua_st_sp_ok, _fcua_st_img_id, _fcua_st_exact = False, None, False
                from collections import OrderedDict as _fcua_OD
                _fcua_st_meta = (tokenizer, _fcua_st_sp_ok, _fcua_st_img_id, _fcua_st_exact, _fcua_OD())
                self._fcua_seg_tok_meta = _fcua_st_meta
            _, _fcua_st_sp_ok, _fcua_st_img_id, _fcua_st_exact, _fcua_st_cache = _fcua_st_meta
            if _fcua_st_exact and _fcua_st_img_id is not None and ((not _fcua_st_add_sp) or _fcua_st_sp_ok):
                _fcua_parts = _fcua_st_text.split("<|image_pad|>")
                _fcua_out: list[int] = []
                _fcua_n = len(_fcua_parts)
                _fcua_ok = True
                for _fcua_i, _fcua_seg in enumerate(_fcua_parts):
                    if _fcua_seg:
                        _fcua_hit = _fcua_st_cache.get(_fcua_seg)
                        if _fcua_hit is None:
                            try:
                                _fcua_hit = tokenizer.encode(_fcua_seg, add_special_tokens=False)
                            except Exception:
                                _fcua_ok = False
                                break
                            if len(_fcua_seg) <= 16384:
                                _fcua_st_cache[_fcua_seg] = _fcua_hit
                                if len(_fcua_st_cache) > 4096:
                                    _fcua_st_cache.popitem(last=False)
                        else:
                            _fcua_st_cache.move_to_end(_fcua_seg)
                        _fcua_out.extend(_fcua_hit)
                    if _fcua_i + 1 < _fcua_n:
                        _fcua_out.append(_fcua_st_img_id)
                if _fcua_ok and (_fcua_st_ml is None or len(_fcua_out) <= _fcua_st_ml):
                    _fcua_st_ids = _fcua_out
        if _fcua_st_ids is not None:
            return self._build_tokens_prompt(_fcua_st_ids, prompt, offset_mapping=None)
        encoding = tokenizer(_fcua_st_text, **kwargs)
        return self._build_tokens_prompt(
            encoding["input_ids"],
            prompt,
            offset_mapping=encoding["offset_mapping"] if want_offsets else None,
        )""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/worker/worker.py',
        name='deepinfer_runtime',
        marker='# [FLASHCUA_DEEPINFER_RUNTIME_PATCH_V1]',
        edits=(
            Edit(
                target="""        if not self.model_config.enforce_eager:
            npugraph_memory_bytes = self.model_runner.capture_model()""",
                replacement="""        if not self.model_config.enforce_eager:
            npugraph_memory_bytes = self.model_runner.capture_model()

        # [FLASHCUA_DEEPINFER_RUNTIME_PATCH_V1]
        import gc as _fcua_gc
        import os as _fcua_di_os

        if _fcua_di_os.environ.get("VLLM_DEEPINFER_NPU_FLAGS", "0") == "1":
            try:
                if hasattr(torch.npu, "set_compile_mode"):
                    torch.npu.set_compile_mode(jit_compile=False)
                if hasattr(torch.npu, "config") and hasattr(torch.npu.config, "allow_internal_format"):
                    torch.npu.config.allow_internal_format = True
                logger.info("DeepInfer NPU flags applied: jit_compile=False, allow_internal_format=True")
            except Exception as _exc:
                logger.warning("DeepInfer NPU flags skipped: %s", _exc)

        if _fcua_di_os.environ.get("VLLM_DEEPINFER_GC_FREEZE", "0") == "1":
            _fcua_gc.collect()
            _fcua_gc.freeze()
            _fcua_gc.disable()
            logger.info("DeepInfer GC freeze applied: gc.collect() + freeze() + disable()")

        _fcua_sg = _fcua_di_os.environ.get("VLLM_DEEPINFER_SYNC_GUARD", "0").lower()
        if _fcua_sg in ("warn", "error", "1", "2"):
            _mode = "warn" if _fcua_sg in ("warn", "1") else "error"
            try:
                torch.npu.set_sync_debug_mode(_mode)
                logger.info("DeepInfer sync guard enabled: mode=%s", _mode)
            except Exception as _exc:
                logger.warning("DeepInfer sync guard skipped: %s", _exc)
        # [/FLASHCUA_DEEPINFER_RUNTIME_PATCH_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/worker/worker.py',
        name='manual_cpu_bind',
        marker='# [FLASHCUA_MANUAL_CPU_BIND_V3]',
        edits=(
            Edit(
                target="""        if get_ascend_config().enable_cpu_binding:
            engram_config = getattr(self.vllm_config, "engram_config", None)
            try:
                bind_cpus(
                    self.local_rank,
                    npu_id=current_platform.device_id_to_physical_device_id(self.local_rank),
                    migrate_memory=not (engram_config is not None and engram_config.cpu_offload),
                )
            except Exception as e:
                logger.warning("Bind cpus failed in rank%s: %s Skip binding cpu.", self.local_rank, e)""",
                replacement="""        # [FLASHCUA_MANUAL_CPU_BIND_V3]
        import os as _fcua_cb_os
        if _fcua_cb_os.environ.get("VLLM_MANUAL_CPU_BIND", "0") == "1":
            try:
                _allowed = sorted(_fcua_cb_os.sched_getaffinity(0))
                _ws = max(1, int(self.vllm_config.parallel_config.tensor_parallel_size))
                _rk = int(self.local_rank)
                # Group by SMT thread_siblings_list so TP ranks never share a physical core.
                _groups = {}
                for _c in _allowed:
                    _sib_p = f"/sys/devices/system/cpu/cpu{_c}/topology/thread_siblings_list"
                    try:
                        with open(_sib_p, "r", encoding="utf-8") as _f:
                            _key = _f.read().strip()
                    except OSError:
                        _key = str(_c)
                    _groups.setdefault(_key, []).append(_c)
                _cores = [sorted(_v) for _v in sorted(_groups.values(), key=lambda _xs: _xs[0])]
                _chunk = max(1, len(_cores) // _ws)
                _lo = _rk * _chunk
                _hi = (_lo + _chunk) if _rk < _ws - 1 else len(_cores)
                _my_cpus = [_c for _grp in _cores[_lo:_hi] for _c in _grp]
                if _my_cpus:
                    # Pin ALL threads in this worker process (main + ACL/HCCL/OMP/release), not just tid=0.
                    _pinned = 0
                    try:
                        _tids = [int(_t) for _t in _fcua_cb_os.listdir("/proc/self/task")]
                    except OSError:
                        _tids = [0]
                    for _tid in _tids:
                        try:
                            _fcua_cb_os.sched_setaffinity(_tid, _my_cpus)
                            _pinned += 1
                        except OSError:
                            pass
                    _tn = _fcua_cb_os.environ.get("VLLM_TORCH_NUM_THREADS", "")
                    if _tn:
                        import torch as _fcua_cb_torch
                        _fcua_cb_torch.set_num_threads(max(1, int(_tn)))
                    print(
                        f"[MANUAL_CPU_BIND] rank={_rk}/{_ws} cpus={_my_cpus[0]}-{_my_cpus[-1]} "
                        f"(n={len(_my_cpus)}, phys={_hi-_lo}, threads_pinned={_pinned}/{len(_tids)}, "
                        f"torch_nt={_tn or 'default'})",
                        flush=True,
                    )
            except Exception as _e:
                logger.warning("Manual CPU bind failed in rank%s: %s", self.local_rank, _e)
        elif get_ascend_config().enable_cpu_binding:
            engram_config = getattr(self.vllm_config, "engram_config", None)
            try:
                bind_cpus(
                    self.local_rank,
                    npu_id=current_platform.device_id_to_physical_device_id(self.local_rank),
                    migrate_memory=not (engram_config is not None and engram_config.cpu_offload),
                )
            except Exception as e:
                logger.warning("Bind cpus failed in rank%s: %s Skip binding cpu.", self.local_rank, e)
        # [/FLASHCUA_MANUAL_CPU_BIND_V3]""",
            ),
        ),
    ),
]
