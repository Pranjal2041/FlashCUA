"""Frame delta media cache, identity-resize bypass, ViT affine Triton patchify, fast PIL CHW processor, and image-only HF bypass."""
from __future__ import annotations

from _patchlib import CopyFile, Edit, FilePatch, PatchItem

_FD_HELPER_BLOCK = '''
# [FLASHCUA_FRAME_DELTA_PATCH_V1]
import os as _fcua_fd_os
import struct as _fcua_fd_struct
import threading as _fcua_fd_threading
import zlib as _fcua_fd_zlib
from collections import OrderedDict as _FcuaOrderedDict

RAW_RGB_MEDIA_TYPE = "image/x-raw-rgb"
_FCUA_DELTA_MAGIC = b"RTD1"
_FCUA_RAW_FRAMES_MAX = int(_fcua_fd_os.environ.get("VLLM_RAW_FRAME_STORE", "8") or "8")
_FCUA_RAW_FRAMES: _FcuaOrderedDict[str, tuple[int, int, bytes]] = _FcuaOrderedDict()
_FCUA_RAW_FRAMES_LOCK = _fcua_fd_threading.Lock()


def _fcua_store_raw_frame(key: str, w: int, h: int, raw: bytes) -> None:
    if _FCUA_RAW_FRAMES_MAX <= 0:
        return
    with _FCUA_RAW_FRAMES_LOCK:
        _FCUA_RAW_FRAMES.pop(key, None)
        _FCUA_RAW_FRAMES[key] = (w, h, raw)
        while len(_FCUA_RAW_FRAMES) > _FCUA_RAW_FRAMES_MAX:
            _FCUA_RAW_FRAMES.popitem(last=False)


def _fcua_apply_frame_delta(base_key: str, w: int, h: int, payload: bytes) -> bytes:
    """Reconstruct exact RGB frame by applying an RTD1 tile delta onto `base_key`."""
    with _FCUA_RAW_FRAMES_LOCK:
        base = _FCUA_RAW_FRAMES.get(base_key)
    if base is None:
        raise ValueError(
            f"Unknown base frame {base_key!r} for delta frame; send a key frame."
        )
    if base[0] != w or base[1] != h:
        raise ValueError("A delta frame must match its base frame dimensions.")
    if len(payload) < 12 or payload[:4] != _FCUA_DELTA_MAGIC:
        raise ValueError("Malformed RTD1 delta frame.")
    tile, flags, n = _fcua_fd_struct.unpack_from("<HHI", payload, 4)
    if tile <= 0 or w % tile or h % tile:
        raise ValueError("Delta frame tile size must divide width and height.")
    th, tw = h // tile, w // tile
    nmap = (th * tw + 7) // 8
    mask = np.unpackbits(
        np.frombuffer(payload, np.uint8, nmap, 12), bitorder="little"
    )[: th * tw].astype(bool)
    data = memoryview(payload)[12 + nmap :]
    if flags & 1:
        data = _fcua_fd_zlib.decompressobj().decompress(data, n * tile * tile * 3 + 1)
    if int(mask.sum()) != n or len(data) != n * tile * tile * 3:
        raise ValueError("Malformed RTD1 delta frame payload length.")
    out = bytearray(base[2])
    if n:
        frame = np.frombuffer(out, np.uint8)
        tiles = frame.reshape(th, tile, tw, tile, 3).swapaxes(1, 2)
        tiles[mask.reshape(th, tw)] = np.frombuffer(data, np.uint8).reshape(
            n, tile, tile, 3
        )
    return bytes(out)
# [/FLASHCUA_FRAME_DELTA_PATCH_V1]
'''
_FD_LOAD_TARGET = """    def load_base64(self, media_type: str, data: str) -> MediaWithBytes[Image.Image]:
        return self.load_bytes(pybase64.b64decode(data, validate=True))"""
_FD_LOAD_REPL = """    # [FLASHCUA_FRAME_DELTA_PATCH_V1]
    def _fcua_load_raw_rgb(self, media_type: str, data: str) -> MediaWithBytes[Image.Image]:
        params = dict(
            part.strip().split("=", 1)
            for part in media_type.split(";")[1:]
            if "=" in part
        )
        try:
            w, h = int(params["width"]), int(params["height"])
        except (KeyError, ValueError):
            raise ValueError(
                f"{RAW_RGB_MEDIA_TYPE} needs integer 'width' and 'height' parameters."
            ) from None
        if w <= 0 or h <= 0:
            raise ValueError("Raw image width and height must be positive.")
        max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
        if max_pixels > 0 and w * h > max_pixels:
            raise ValueError(
                f"Image dimensions {w}x{h} ({w * h} pixels) exceed "
                f"the maximum of {max_pixels} pixels."
            )
        if self.decoded_budget is not None:
            self.decoded_budget.charge(w * h * 4)
        raw = pybase64.b64decode(data, validate=True)
        if "base" in params:
            raw = _fcua_apply_frame_delta(params["base"], w, h, raw)
        elif params.get("enc") == "zlib":
            raw = _fcua_fd_zlib.decompressobj().decompress(raw, w * h * 3 + 1)
        elif "enc" in params:
            raise ValueError(f"Unknown raw frame encoding {params['enc']!r}.")
        if len(raw) != w * h * 3:
            raise ValueError(
                f"Raw RGB payload is {len(raw)} bytes; expected {w}x{h}x3 = {w * h * 3}."
            )
        if "key" in params:
            _fcua_store_raw_frame(params["key"], w, h, raw)
        image = Image.frombytes("RGB", (w, h), raw)
        converted = self._convert_image_mode(image)
        io_config: dict = {"raw_rgb": [w, h]}
        if converted is not image:
            io_config["image_mode"] = self.image_mode
            io_config["rgba_background_color"] = self.rgba_background_color
        return MediaWithBytes(converted, raw, io_config)

    def load_base64(self, media_type: str, data: str) -> MediaWithBytes[Image.Image]:
        if media_type.startswith(RAW_RGB_MEDIA_TYPE):
            return self._fcua_load_raw_rgb(media_type, data)
        return self.load_bytes(pybase64.b64decode(data, validate=True))
    # [/FLASHCUA_FRAME_DELTA_PATCH_V1]"""


def _transform_frame_delta_image(txt: str) -> str:
    anchor = "class ImageMediaIO("
    assert anchor in txt and _FD_LOAD_TARGET in txt, "Unexpected image.py structure"
    txt = txt.replace(anchor, _FD_HELPER_BLOCK.lstrip() + "\n\n" + anchor, 1)
    return txt.replace(_FD_LOAD_TARGET, _FD_LOAD_REPL, 1)

PATCHES: list[PatchItem] = [
    FilePatch(
        rel_path='vllm/multimodal/media/connector.py',
        name='frame_delta',
        marker='# [FLASHCUA_FRAME_DELTA_PATCH_V1]',
        edits=(
            Edit(
                target="""        media_type = media_type.partition(";")[0]
        return media_io.load_base64(media_type, data)""",
                replacement="""        # [FLASHCUA_FRAME_DELTA_PATCH_V1]
        base_type = media_type.partition(";")[0]
        if base_type == "image/x-raw-rgb":
            # Preserve width/height/key/base/enc parameters for raw & RTD1 delta frames.
            return media_io.load_base64(media_type, data)
        return media_io.load_base64(base_type, data)
        # [/FLASHCUA_FRAME_DELTA_PATCH_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/multimodal/media/image.py',
        name='frame_delta',
        marker='# [FLASHCUA_FRAME_DELTA_PATCH_V1]',
        transform=_transform_frame_delta_image,
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen3_5_vl.py',
        name='fast_mm_preprocess',
        marker='# [FLASHCUA_FAST_MM_PREPROC_V1]',
        edits=(
            Edit(
                target="""            # bicubic + antialias reproduces HF/PIL resize (cosine sim
            # 0.999996); clamp+round replicate the original uint8
            # quantization.
            img = F.interpolate(img, size=[gh * ps, gw * ps], mode="bicubic", align_corners=False, antialias=True)
            img = img.clamp(0, 255).round().squeeze(0)""",
                replacement="""            # [FLASHCUA_FAST_MM_PREPROC_V1]
            # Exact identity fast-path: skip FP32 antialias bicubic + clamp + round
            # when input is already at exact target patch grid (h == gh*ps, w == gw*ps).
            import os as _fcua_mm_os
            if (
                _fcua_mm_os.environ.get("VLLM_SKIP_IDENTITY_RESIZE", "1") == "1"
                and h == gh * ps
                and w == gw * ps
            ):
                img = img.squeeze(0)
            else:
                img = F.interpolate(img, size=[gh * ps, gw * ps], mode="bicubic", align_corners=False, antialias=True)
                img = img.clamp(0, 255).round().squeeze(0)
            # [/FLASHCUA_FAST_MM_PREPROC_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen3_5_vl.py',
        name='fast_vit_preproc',
        marker='# [FLASHCUA_FAST_VIT_PREPROC_V1]',
        edits=(
            Edit(
                name='helper',
                target='class _AscendVLPreprocessMixin:',
                replacement='''# [FLASHCUA_FAST_VIT_PREPROC_V1]
_FCUA_VIT_LUT_CACHE: dict[tuple, torch.Tensor] = {}


def _fcua_get_norm_lut(input_norm, visual_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Precompute exact 256-entry LUT matching FusedMMInputNorm.forward_native bit-for-bit."""
    w = input_norm.weight
    b = input_norm.bias
    key = (w.data_ptr(), b.data_ptr(), tuple(w.shape), visual_dtype, device)
    lut = _FCUA_VIT_LUT_CACHE.get(key)
    if lut is None:
        w_f = w.detach().to(device=device, dtype=torch.float32).reshape(-1, 1)
        b_f = b.detach().to(device=device, dtype=torch.float32).reshape(-1, 1)
        vals = torch.arange(256, dtype=torch.float32, device=device).unsqueeze(0)
        lut = (vals * w_f + b_f).to(visual_dtype).contiguous()
        _FCUA_VIT_LUT_CACHE[key] = lut
    return lut


try:
    from vllm.triton_utils import HAS_TRITON as _FCUA_VIT_HAS_TRITON, tl as _fcua_tl, triton as _fcua_triton
except Exception:
    _FCUA_VIT_HAS_TRITON = False
    _fcua_tl = None
    _fcua_triton = None

if _FCUA_VIT_HAS_TRITON:
    @_fcua_triton.jit
    def _fcua_u8_lut_patchify_kernel(
        src_ptr,       # uint8 [C, H, W]
        lut_ptr,       # visual_dtype [C, 256]
        dst_ptr,       # visual_dtype [gh*gw, C*tps*ps*ps]
        H,
        W,
        GW,
        C: _fcua_tl.constexpr,
        PS: _fcua_tl.constexpr,
        TPS: _fcua_tl.constexpr,
        MS: _fcua_tl.constexpr,
        BLOCK_HW: _fcua_tl.constexpr,
    ):
        # One program per spatial patch (gh_idx, gw_idx).
        # Output HF layout matches:
        #   reshape(C, gh//ms, ms, ps, gw//ms, ms, ps)
        #   .permute(1, 4, 2, 5, 0, 3, 6)
        #   .unsqueeze(5).expand(..., TPS, ...)
        #   .reshape(gh*gw, C*TPS*PS*PS)
        pid = _fcua_tl.program_id(0)
        mw = GW // MS
        tmp = pid
        mw_pos = tmp % MS
        tmp = tmp // MS
        mh_pos = tmp % MS
        tmp = tmp // MS
        bw = tmp % mw
        bh = tmp // mw
        ph = bh * MS + mh_pos
        pw = bw * MS + mw_pos
        y0 = ph * PS
        x0 = pw * PS

        offs = _fcua_tl.arange(0, BLOCK_HW)
        valid = offs < (PS * PS)
        dy = offs // PS
        dx = offs % PS
        src_hw = (y0 + dy) * W + (x0 + dx)
        plane = H * W
        patch_cols = C * TPS * PS * PS
        dst_base = pid * patch_cols
        for c in _fcua_tl.static_range(C):
            u8 = _fcua_tl.load(src_ptr + c * plane + src_hw, mask=valid, other=0).to(_fcua_tl.int32)
            val = _fcua_tl.load(lut_ptr + c * 256 + u8, mask=valid)
            for t in _fcua_tl.static_range(TPS):
                _fcua_tl.store(dst_ptr + dst_base + (c * TPS + t) * (PS * PS) + offs, val, mask=valid)


def _fcua_fast_patchify_and_norm(mixin, image_input, grid_thw):
    """Exact fused uint8 -> normalized visual_dtype patches; returns None if ineligible."""
    import os as _os
    if _os.environ.get("VLLM_FAST_VIT_PREPROC", "1") != "1":
        return None
    norm = mixin.input_norm
    if not (hasattr(norm, "weight") and hasattr(norm, "bias")):
        return None
    hw_list = image_input["image_hw"].tolist()
    grid_list = grid_thw.tolist()
    c, ps, tps, ms = mixin._c, mixin._ps, mixin._tps, mixin._ms
    if c != 3 or len(hw_list) != len(grid_list) or not hw_list:
        return None
    for (h, w), (gt, gh, gw) in zip(hw_list, grid_list):
        if gt != 1 or h != gh * ps or w != gw * ps or (gh % ms) or (gw % ms):
            return None
    dev = mixin.visual.device
    vtype = mixin.visual.dtype
    lut = _fcua_get_norm_lut(norm, vtype, dev)
    raw = image_input["pixel_values"]
    if raw.dtype != torch.uint8:
        return None
    raw_dev = raw.to(dev, non_blocking=True).contiguous()
    sizes = [c * h * w for h, w in hw_list]
    chunks = raw_dev.split(sizes)
    use_triton = _FCUA_VIT_HAS_TRITON and dev.type == "npu" and (ps * ps) <= 1024
    out_parts = []
    for chunk, (h, w), (_, gh, gw) in zip(chunks, hw_list, grid_list):
        n_patches = gh * gw
        if use_triton:
            dst = torch.empty((n_patches, c * tps * ps * ps), dtype=vtype, device=dev)
            _fcua_u8_lut_patchify_kernel[(n_patches,)](
                chunk,
                lut,
                dst,
                h,
                w,
                gw,
                C=c,
                PS=ps,
                TPS=tps,
                MS=ms,
                BLOCK_HW=_fcua_triton.next_power_of_2(ps * ps),
                num_warps=2,
            )
            out_parts.append(dst)
        else:
            # Exact PyTorch LUT BEFORE temporal replication (zero FP32 tensor traffic!).
            img_u8 = chunk.view(c, h * w).to(torch.long)
            img_n = torch.stack(
                [lut[ci].index_select(0, img_u8[ci]) for ci in range(c)], dim=0
            ).view(c, h, w)
            x = img_n.reshape(c, gh // ms, ms, ps, gw // ms, ms, ps)
            x = x.permute(1, 4, 2, 5, 0, 3, 6)
            x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, tps, -1, -1)
            out_parts.append(x.reshape(n_patches, c * tps * ps * ps).contiguous())
    return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)
# [/FLASHCUA_FAST_VIT_PREPROC_V1]


class _AscendVLPreprocessMixin:''',
            ),
            Edit(
                name='sel',
                target="""            patches = self._resize_and_patchify(image_input, image_input["image_grid_thw"])
            pixel_values = self.input_norm(patches, self.visual.dtype)""",
                replacement="""            # [FLASHCUA_FAST_VIT_PREPROC_V1]
            pixel_values = _fcua_fast_patchify_and_norm(self, image_input, image_input["image_grid_thw"])
            if pixel_values is None:
                patches = self._resize_and_patchify(image_input, image_input["image_grid_thw"])
                pixel_values = self.input_norm(patches, self.visual.dtype)
            # [/FLASHCUA_FAST_VIT_PREPROC_V1]""",
            ),
            Edit(
                name='proc',
                target="""            patches = self._resize_and_patchify(image_input, grid_thw)
            pixel_values = self.input_norm(patches, self.visual.dtype)""",
                replacement="""            # [FLASHCUA_FAST_VIT_PREPROC_V1]
            pixel_values = _fcua_fast_patchify_and_norm(self, image_input, grid_thw)
            if pixel_values is None:
                patches = self._resize_and_patchify(image_input, grid_thw)
                pixel_values = self.input_norm(patches, self.visual.dtype)
            # [/FLASHCUA_FAST_VIT_PREPROC_V1]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/worker/encoder_acl_graph.py',
        name='fast_vit_preproc',
        marker='# [FLASHCUA_FAST_VIT_PREPROC_V1]',
        edits=(
            Edit(
                target="""        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs,
            self.max_batch_size,
            graph_meta.max_frames_per_batch,
            path,
        )
        buffer_items = graph_meta.input_buffers.items()

        for key, buf in buffer_items:
            src = replay.values.get(key)
            if src is None:
                continue
            if src.ndim == 0:
                buf.copy_(src)
            else:
                padding_logic = self.config.padding_logics.get(key, self._copy_padded_buffer)
                padding_logic(buf, src)

        cu_seqlens = graph_meta.input_buffers.get("cu_seqlens")
        cu_seqlens_cpu = None if cu_seqlens is None else cu_seqlens.cpu()

        update_stream = self.update_stream
        if update_stream is None:
            update_stream = torch.npu.Stream()
            self.update_stream = update_stream

        # Input buffers are populated on the current stream. The side stream
        # that updates FIA graph tasks must not race those copies (or an earlier
        # replay) before the graph is launched.
        update_stream.wait_stream(torch.npu.current_stream())
        graph_meta.graph.replay()

        with set_encoder_forward_context(
            token_budget,
            False,
            path=path,
            axis_keys=axis_keys,
            cu_seqlens_cpu=cu_seqlens_cpu,
        ):
            update_encoder_graph_params(update_stream, token_budget, path=path, axis_keys=axis_keys)""",
                replacement="""        # [FLASHCUA_FAST_VIT_PREPROC_V1]
        import os as _fcua_enc_os, time as _fcua_enc_time
        _fcua_emb_dbg = _fcua_enc_os.environ.get("VLLM_EMB_SPLIT", "0") == "1"
        _fcua_et0 = _fcua_enc_time.perf_counter() if _fcua_emb_dbg else 0.0
        # [/FLASHCUA_FAST_VIT_PREPROC_V1]
        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs,
            self.max_batch_size,
            graph_meta.max_frames_per_batch,
            path,
        )
        _fcua_et1 = _fcua_enc_time.perf_counter() if _fcua_emb_dbg else 0.0
        buffer_items = graph_meta.input_buffers.items()

        for key, buf in buffer_items:
            src = replay.values.get(key)
            if src is None:
                continue
            if src.ndim == 0:
                buf.copy_(src)
            else:
                padding_logic = self.config.padding_logics.get(key, self._copy_padded_buffer)
                padding_logic(buf, src)

        _fcua_et2 = _fcua_enc_time.perf_counter() if _fcua_emb_dbg else 0.0
        cu_seqlens = graph_meta.input_buffers.get("cu_seqlens")
        # [FLASHCUA_FAST_VIT_PREPROC_V1]
        cu_seqlens_cpu = None
        if cu_seqlens is not None:
            _skip_cu = _fcua_enc_os.environ.get("VLLM_SKIP_ENC_CU_SYNC", "1") == "1"
            _pad_fn = self.config.padding_logics.get("cu_seqlens")
            _is_fi = _pad_fn is not None and "flashinfer" in getattr(_pad_fn, "__name__", "").lower()
            _grid_key = "image_grid_thw" if "image_grid_thw" in mm_kwargs else ("video_grid_thw" if "video_grid_thw" in mm_kwargs else None)
            if _skip_cu and not _is_fi and _grid_key is not None:
                _gl = self.model._get_grid_thw_by_modality(mm_kwargs)
                _cu_list = [0]
                _acc = 0
                for _t, _h, _w in _gl:
                    _pf = int(_h) * int(_w)
                    for _ in range(int(_t)):
                        _acc += _pf
                        _cu_list.append(_acc)
                _target_n = int(cu_seqlens.shape[0])
                if len(_cu_list) <= _target_n:
                    if len(_cu_list) < _target_n:
                        _cu_list.extend([_acc] * (_target_n - len(_cu_list)))
                    cu_seqlens_cpu = torch.tensor(_cu_list, dtype=cu_seqlens.dtype, device="cpu")
            if cu_seqlens_cpu is None:
                cu_seqlens_cpu = cu_seqlens.cpu()
        _fcua_et3 = _fcua_enc_time.perf_counter() if _fcua_emb_dbg else 0.0
        # [/FLASHCUA_FAST_VIT_PREPROC_V1]

        update_stream = self.update_stream
        if update_stream is None:
            update_stream = torch.npu.Stream()
            self.update_stream = update_stream

        # Input buffers are populated on the current stream. The side stream
        # that updates FIA graph tasks must not race those copies (or an earlier
        # replay) before the graph is launched.
        update_stream.wait_stream(torch.npu.current_stream())
        graph_meta.graph.replay()
        _fcua_et4 = _fcua_enc_time.perf_counter() if _fcua_emb_dbg else 0.0

        with set_encoder_forward_context(
            token_budget,
            False,
            path=path,
            axis_keys=axis_keys,
            cu_seqlens_cpu=cu_seqlens_cpu,
        ):
            update_encoder_graph_params(update_stream, token_budget, path=path, axis_keys=axis_keys)
        if _fcua_emb_dbg:
            _fcua_et5 = _fcua_enc_time.perf_counter()
            print(
                f"[EMB_SPLIT] budget={token_budget} items={num_items} "
                f"rbuf={(_fcua_et1-_fcua_et0)*1000:.2f} copy={(_fcua_et2-_fcua_et1)*1000:.2f} "
                f"cu={(_fcua_et3-_fcua_et2)*1000:.2f} replay={(_fcua_et4-_fcua_et3)*1000:.2f} "
                f"upd={(_fcua_et5-_fcua_et4)*1000:.2f} hits={self.graph_hits+num_items} misses={self.graph_misses}",
                flush=True,
            )""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen3_5_vl.py',
        name='fast_vit_patchify_affine',
        marker='FCUA_FAST_VIT_PATCHIFY_AFFINE',
        expected_markers=3,
        edits=(
            Edit(
                target='_FCUA_VIT_LUT_CACHE: dict[tuple, torch.Tensor] = {}',
                replacement="""_FCUA_VIT_LUT_CACHE: dict[tuple, torch.Tensor] = {}
_FCUA_VIT_AFFINE_CACHE: dict[tuple, tuple[float, float, float, float, float, float]] = {}  # [FCUA_FAST_VIT_PATCHIFY_AFFINE]


def _fcua_get_norm_affine(input_norm, device: torch.device) -> tuple[float, float, float, float, float, float] | None:
    w = input_norm.weight
    b = input_norm.bias
    key = (w.data_ptr(), b.data_ptr(), tuple(w.shape), device)
    aff = _FCUA_VIT_AFFINE_CACHE.get(key)
    if aff is None:
        wf = w.detach().to(device='cpu', dtype=torch.float32).reshape(-1)
        bf = b.detach().to(device='cpu', dtype=torch.float32).reshape(-1)
        if int(wf.numel()) != 3 or int(bf.numel()) != 3:
            return None
        aff = (float(wf[0]), float(wf[1]), float(wf[2]), float(bf[0]), float(bf[1]), float(bf[2]))
        _FCUA_VIT_AFFINE_CACHE[key] = aff
    return aff""",
            ),
            Edit(
                target='def _fcua_fast_patchify_and_norm(',
                replacement="""if _FCUA_VIT_HAS_TRITON:  # [FCUA_FAST_VIT_PATCHIFY_AFFINE]
    @_fcua_triton.jit
    def _fcua_u8_affine_patchify_kernel(
        src_ptr,
        dst_ptr,
        H,
        W,
        GW,
        n_patches,
        num_pids,
        w0, w1, w2,
        b0, b1, b2,
        PS: _fcua_tl.constexpr,
        TPS: _fcua_tl.constexpr,
        MS: _fcua_tl.constexpr,
        BLOCK_HW: _fcua_tl.constexpr,
    ):
        pid0 = _fcua_tl.program_id(0)
        mw = GW // MS
        plane = H * W
        ps2 = PS * PS
        patch_cols = 3 * TPS * ps2
        offs = _fcua_tl.arange(0, BLOCK_HW)
        valid = offs < ps2
        dy = offs // PS
        dx = offs % PS
        n_iters = _fcua_tl.where(pid0 < n_patches, (n_patches - 1 - pid0) // num_pids + 1, 0)
        out_dtype = dst_ptr.dtype.element_ty
        for step in _fcua_tl.range(0, n_iters):
            pid = pid0 + step * num_pids
            tmp = pid
            mw_pos = tmp % MS
            tmp = tmp // MS
            mh_pos = tmp % MS
            tmp = tmp // MS
            bw = tmp % mw
            bh = tmp // mw
            y0 = (bh * MS + mh_pos) * PS
            x0 = (bw * MS + mw_pos) * PS
            src_hw = (y0 + dy) * W + (x0 + dx)
            dst_base = pid.to(_fcua_tl.int64) * patch_cols
            u0 = _fcua_tl.load(src_ptr + src_hw, mask=valid, other=0).to(_fcua_tl.float32)
            v0 = (u0 * w0 + b0).to(out_dtype)
            u1 = _fcua_tl.load(src_ptr + plane + src_hw, mask=valid, other=0).to(_fcua_tl.float32)
            v1 = (u1 * w1 + b1).to(out_dtype)
            u2 = _fcua_tl.load(src_ptr + 2 * plane + src_hw, mask=valid, other=0).to(_fcua_tl.float32)
            v2 = (u2 * w2 + b2).to(out_dtype)
            for t in _fcua_tl.static_range(TPS):
                _fcua_tl.store(dst_ptr + dst_base + t * ps2 + offs, v0, mask=valid)
                _fcua_tl.store(dst_ptr + dst_base + (TPS + t) * ps2 + offs, v1, mask=valid)
                _fcua_tl.store(dst_ptr + dst_base + (2 * TPS + t) * ps2 + offs, v2, mask=valid)


def _fcua_fast_patchify_and_norm(""",
            ),
            Edit(
                target="""        if use_triton:
            dst = torch.empty((n_patches, c * tps * ps * ps), dtype=vtype, device=dev)""",
                replacement="""        if use_triton:
            dst = torch.empty((n_patches, c * tps * ps * ps), dtype=vtype, device=dev)
            if _os.environ.get("VLLM_FAST_VIT_PATCHIFY_AFFINE", "0") == "1":  # [FCUA_FAST_VIT_PATCHIFY_AFFINE]
                _aff = _fcua_get_norm_affine(norm, dev)
                if _aff is not None:
                    _a_pids = min(int(n_patches), max(1, int(_os.environ.get("VLLM_FAST_VIT_PATCHIFY_AFFINE_PIDS", "96") or "96")))
                    _fcua_u8_affine_patchify_kernel[(_a_pids,)](
                        chunk, dst, h, w, gw, n_patches, _a_pids,
                        _aff[0], _aff[1], _aff[2], _aff[3], _aff[4], _aff[5],
                        PS=ps, TPS=tps, MS=ms,
                        BLOCK_HW=_fcua_triton.next_power_of_2(ps * ps),
                        num_warps=4,
                    )
                    out_parts.append(dst)
                    continue""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/multimodal/parse.py',
        name='fast_mm_proc',
        marker='FCUA_FAST_MM_PROC_V1',
        edits=(
            Edit(
                target="""        data_items = [
            convert_image_mode(normalize_image(item), "RGB")
            if isinstance(item, PILImage.Image)
            else item
            for item in data_items
        ]""",
                replacement="""        import os as _fcua_pm_os  # FCUA_FAST_MM_PROC_V1
        if _fcua_pm_os.environ.get("VLLM_FAST_PIL_MM", "0") == "1":
            data_items = [
                item
                if (
                    isinstance(item, PILImage.Image)
                    and item.mode == "RGB"
                    and "exif" not in item.info
                    and "transparency" not in item.info
                )
                else (
                    convert_image_mode(normalize_image(item), "RGB")
                    if isinstance(item, PILImage.Image)
                    else item
                )
                for item in data_items
            ]
        else:
            data_items = [
                convert_image_mode(normalize_image(item), "RGB")
                if isinstance(item, PILImage.Image)
                else item
                for item in data_items
            ]""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/multimodal/processing/processor.py',
        name='fast_mm_proc',
        marker='FCUA_FAST_MM_PROC_V1',
        edits=(
            Edit(
                name='cache',
                target="""        with timing_ctx.record("get_mm_hashes"):
            mm_hashes = self._get_mm_hashes(inputs)

        with timing_ctx.record("get_cache_missing_items"):
            mm_is_cached, mm_missing_data_items = self._get_cache_missing_items(
                cache=cache,
                mm_data_items=inputs.mm_data_items,
                mm_hashes=mm_hashes,
            )

        missing_processor_kwargs = self._get_cache_missing_processor_kwargs(
            inputs, mm_is_cached
        )

        # NOTE: The prompt does not correspond to `mm_missing_data_items`,
        # so we can't apply prompt updates until the new multimodal
        # items are combined with the cached multimodal items
        with timing_ctx.record("apply_hf_processor"):
            mm_missing_processed_data = self._apply_hf_processor_main(
                mm_items=mm_missing_data_items,
                hf_kwargs=missing_processor_kwargs,
            )

        mm_missing_kwargs = MultiModalKwargsItems.from_hf_inputs(
            mm_missing_processed_data,
            self._get_mm_fields_config(
                mm_missing_processed_data, missing_processor_kwargs
            ),
        )

        mm_missing_prompt_updates = self._get_mm_prompt_updates(
            mm_missing_data_items,
            missing_processor_kwargs,
            mm_missing_kwargs,
        )

        with timing_ctx.record("merge_mm_kwargs"):
            try:
                mm_kwargs, mm_prompt_updates = self._merge_mm_kwargs(
                    cache,
                    mm_hashes=mm_hashes,
                    mm_is_cached=mm_is_cached,
                    mm_missing_kwargs=mm_missing_kwargs,
                    mm_missing_prompt_updates=mm_missing_prompt_updates,
                )
            finally:
                cache.release_sender_touches()""",
                replacement="""        import os as _fcua_mp_os, time as _fcua_mp_time  # FCUA_FAST_MM_PROC_V1
        _fcua_mp_on = _fcua_mp_os.environ.get("VLLM_MM_PROC_TIMER", "0") == "1"
        _fcua_mp_t0 = _fcua_mp_time.perf_counter() if _fcua_mp_on else 0.0
        with timing_ctx.record("get_mm_hashes"):
            mm_hashes = self._get_mm_hashes(inputs)
        _fcua_mp_t1 = _fcua_mp_time.perf_counter() if _fcua_mp_on else 0.0

        with timing_ctx.record("get_cache_missing_items"):
            mm_is_cached, mm_missing_data_items = self._get_cache_missing_items(
                cache=cache,
                mm_data_items=inputs.mm_data_items,
                mm_hashes=mm_hashes,
            )
        _fcua_mp_t2 = _fcua_mp_time.perf_counter() if _fcua_mp_on else 0.0

        missing_processor_kwargs = self._get_cache_missing_processor_kwargs(
            inputs, mm_is_cached
        )

        # NOTE: The prompt does not correspond to `mm_missing_data_items`,
        # so we can't apply prompt updates until the new multimodal
        # items are combined with the cached multimodal items
        with timing_ctx.record("apply_hf_processor"):
            mm_missing_processed_data = self._apply_hf_processor_main(
                mm_items=mm_missing_data_items,
                hf_kwargs=missing_processor_kwargs,
            )
        _fcua_mp_t3 = _fcua_mp_time.perf_counter() if _fcua_mp_on else 0.0

        mm_missing_kwargs = MultiModalKwargsItems.from_hf_inputs(
            mm_missing_processed_data,
            self._get_mm_fields_config(
                mm_missing_processed_data, missing_processor_kwargs
            ),
        )
        _fcua_mp_t4 = _fcua_mp_time.perf_counter() if _fcua_mp_on else 0.0

        mm_missing_prompt_updates = self._get_mm_prompt_updates(
            mm_missing_data_items,
            missing_processor_kwargs,
            mm_missing_kwargs,
        )
        _fcua_mp_t5 = _fcua_mp_time.perf_counter() if _fcua_mp_on else 0.0

        with timing_ctx.record("merge_mm_kwargs"):
            try:
                mm_kwargs, mm_prompt_updates = self._merge_mm_kwargs(
                    cache,
                    mm_hashes=mm_hashes,
                    mm_is_cached=mm_is_cached,
                    mm_missing_kwargs=mm_missing_kwargs,
                    mm_missing_prompt_updates=mm_missing_prompt_updates,
                )
            finally:
                cache.release_sender_touches()
        if _fcua_mp_on:
            _fcua_mp_t6 = _fcua_mp_time.perf_counter()
            _fcua_mp_nimg = len(mm_is_cached.get("image", ()))
            _fcua_mp_nmiss = sum(1 for x in mm_is_cached.get("image", ()) if not x)
            self._fcua_mp_last = (
                f"n_img={_fcua_mp_nimg} n_miss={_fcua_mp_nmiss} "
                f"hash={(_fcua_mp_t1-_fcua_mp_t0)*1000:.2f} "
                f"miss={(_fcua_mp_t2-_fcua_mp_t1)*1000:.2f} "
                f"hf={(_fcua_mp_t3-_fcua_mp_t2)*1000:.2f} "
                f"kw={(_fcua_mp_t4-_fcua_mp_t3)*1000:.2f} "
                f"pupd={(_fcua_mp_t5-_fcua_mp_t4)*1000:.2f} "
                f"merge={(_fcua_mp_t6-_fcua_mp_t5)*1000:.2f}"
            )""",
            ),
            Edit(
                name='apply',
                target="""        mm_res = self._cached_apply_hf_processor(inputs, timing_ctx)

        with timing_ctx.record("apply_prompt_updates"):
            prompt_ids, mm_placeholders = self._maybe_apply_prompt_updates(
                mm_items=inputs.mm_data_items,
                mm_res=mm_res,
            )""",
                replacement="""        import os as _fcua_mpa_os, time as _fcua_mpa_time  # FCUA_FAST_MM_PROC_V1
        _fcua_mpa_on = _fcua_mpa_os.environ.get("VLLM_MM_PROC_TIMER", "0") == "1"
        _fcua_mpa_t0 = _fcua_mpa_time.perf_counter() if _fcua_mpa_on else 0.0
        mm_res = self._cached_apply_hf_processor(inputs, timing_ctx)
        _fcua_mpa_t1 = _fcua_mpa_time.perf_counter() if _fcua_mpa_on else 0.0

        with timing_ctx.record("apply_prompt_updates"):
            prompt_ids, mm_placeholders = self._maybe_apply_prompt_updates(
                mm_items=inputs.mm_data_items,
                mm_res=mm_res,
            )
        if _fcua_mpa_on:
            _fcua_mpa_t2 = _fcua_mpa_time.perf_counter()
            _fcua_mpa_last = getattr(self, "_fcua_mp_last", "")
            print(
                f"[MM_PROC_TIMER] {_fcua_mpa_last} "
                f"apply={(_fcua_mpa_t2-_fcua_mpa_t1)*1000:.2f} "
                f"tot={(_fcua_mpa_t2-_fcua_mpa_t0)*1000:.2f} "
                f"pt={len(prompt_ids)}",
                flush=True,
            )""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/models/qwen3_5_vl.py',
        name='fast_mm_proc',
        marker='FCUA_FAST_MM_PROC_V1',
        edits=(
            Edit(
                target='''class AscendQwen2VLImageProcessor(Qwen2VLImageProcessor):
    """Emit flat raw uint8 + original (H, W) + target grid; skip everything else.

    Falls back to the stock CPU pipeline whenever the effective settings are
    not what the device pipeline implements (see the class docstring above).
    """

    def _preprocess(''',
                replacement='''class AscendQwen2VLImageProcessor(Qwen2VLImageProcessor):
    """Emit flat raw uint8 + original (H, W) + target grid; skip everything else.

    Falls back to the stock CPU pipeline whenever the effective settings are
    not what the device pipeline implements (see the class docstring above).
    """

    def process_image(  # FCUA_FAST_MM_PROC_V1
        self,
        image,
        do_convert_rgb=None,
        input_data_format=None,
        device=None,
        **kwargs,
    ):
        import os as _fcua_pi_os
        if (
            _fcua_pi_os.environ.get("VLLM_FAST_PIL_CHW", "0") == "1"
            and input_data_format is None
        ):
            import numpy as _fcua_pi_np
            _fcua_out = None
            if (
                torch.is_tensor(image)
                and image.ndim == 3
                and image.dtype == torch.uint8
                and image.shape[0] == 3
                and image.is_contiguous()
            ):
                _fcua_out = image
            elif (
                isinstance(image, _fcua_pi_np.ndarray)
                and image.ndim == 3
                and image.dtype == _fcua_pi_np.uint8
                and image.shape[2] == 3
            ):
                _fcua_out = torch.from_numpy(_fcua_pi_np.ascontiguousarray(image.transpose(2, 0, 1)))
            elif isinstance(image, Image.Image) and image.mode == "RGB":
                _fcua_arr = _fcua_pi_np.asarray(image)
                if _fcua_arr.ndim == 3 and _fcua_arr.dtype == _fcua_pi_np.uint8 and _fcua_arr.shape[2] == 3:
                    _fcua_out = torch.from_numpy(_fcua_pi_np.ascontiguousarray(_fcua_arr.transpose(2, 0, 1)))
            if _fcua_out is not None:
                if device is not None:
                    _fcua_out = _fcua_out.to(device)
                return _fcua_out
        return super().process_image(
            image,
            do_convert_rgb=do_convert_rgb,
            input_data_format=input_data_format,
            device=device,
            **kwargs,
        )

    def _preprocess(''',
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm/model_executor/models/qwen3_vl.py',
        name='fast_hf_imgonly',
        marker='FCUA_FAST_IMG_ONLY_HF_V1',
        edits=(
            Edit(
                target="""        processed_data = self.info.ctx.call_hf_processor(
            self.info.get_hf_processor(**non_video_mm_kwargs),
            hf_data,
            non_video_mm_kwargs,
        )""",
                replacement="""        import os as _fcua_io_os  # FCUA_FAST_IMG_ONLY_HF_V1
        if (
            not video_input_ids_lst
            and "images" in hf_data
            and set(hf_data.keys()) <= {"images", "text"}
            and _fcua_io_os.environ.get("VLLM_FAST_IMG_ONLY_HF", "0") == "1"
        ):
            _fcua_io_hf = self.info.get_hf_processor(**non_video_mm_kwargs)
            _fcua_io_ip = _fcua_io_hf.image_processor
            _fcua_io_merged = self.info.ctx.get_merged_mm_kwargs(non_video_mm_kwargs)
            _fcua_io_kw = dict(_fcua_io_merged.get("images_kwargs") or {})
            _fcua_io_valid = getattr(_fcua_io_ip, "_valid_kwargs_names", ())
            for _fcua_k, _fcua_v in _fcua_io_merged.items():
                if _fcua_k in _fcua_io_valid:
                    _fcua_io_kw.setdefault(_fcua_k, _fcua_v)
            _fcua_io_kw.setdefault("return_tensors", "pt")
            _fcua_io_out = _fcua_io_ip(images=hf_data["images"], **_fcua_io_kw)
            if isinstance(_fcua_io_out, BatchFeature):
                processed_data = BatchFeature(
                    self.info.ctx._postprocess_output(_fcua_io_out.data)
                )
            else:
                processed_data = _fcua_io_out
        else:
            processed_data = self.info.ctx.call_hf_processor(
                self.info.get_hf_processor(**non_video_mm_kwargs),
                hf_data,
                non_video_mm_kwargs,
            )""",
            ),
        ),
    ),
]
