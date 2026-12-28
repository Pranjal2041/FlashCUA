// Included in Qwen4Exp's executor. During compaction the thumbnails are
// independent images of identical shape. The existing segmented ViT can
// process them in a single pass, streaming the weights at most once. Each image
// still has its own positions, attention segment, cache entry and scatter.
std::uint64_t encode_screenshots(std::span<const MediaItem> batch, void* into, DeviceSpan backing) {
    const auto encode = [&](const MediaItem& item, void* dst,
                            std::span<const std::span<const std::uint8_t>> pictures,
                            bool reference_ops = false) {
        if (!vision_context) return encode_streamed(item, dst, pictures, reference_ops);
        Tensor output = qwen3_5::execution::VisionContext::bind_output(
            backing, vision_plan, item.control->merged_count);
        vision_context->encode({item.patches, item.control, pictures, reference_ops},
                               output, backing, vision_plan);
        CUDA_CHECK(cudaMemcpyAsync(dst, output.data, output.bytes(),
                                   cudaMemcpyDeviceToDevice, ranks[0].stream));
        return std::uint64_t{0};
    };
    const char* check = std::getenv("NINFER_FLASHCUA_VERIFY_BATCH");
    const bool verify = check && std::string_view(check) == "1";
    if (batch.size() == 1 && (!verify || batch.front().screenshot.empty())) {
        return encode(batch.front(), into, batch.front().pictures());
    }
    const auto& first = *batch.front().control;
    qwen3_5::VisionItemControl group;
    group.modality = first.modality;
    group.grid = first.grid;
    group.grid.temporal = group.segment_count = static_cast<std::int32_t>(batch.size());
    group.segment_length = first.segment_length;
    group.patch_count = first.patch_count * batch.size();
    group.merged_count = first.merged_count * batch.size();
    group.position_ids.resize(group.patch_count * 2);
    group.position_table_indices.reserve(group.patch_count * 4);
    group.position_table_weights.reserve(group.patch_count * 4);
    std::vector<std::span<const std::uint8_t>> pictures;
    pictures.reserve(batch.size());
    for (const auto& item : batch) {
        const auto& c = *item.control;
        if (c.position_ids.size() != first.patch_count * 2 ||
            c.position_table_indices.size() != first.patch_count * 4 ||
            c.position_table_weights.size() != first.patch_count * 4) {
            throw std::invalid_argument("invalid screenshot positions");
        }
        // The rotary positions are two planes, all Y followed by all X.
        for (unsigned axis = 0; axis < 2; ++axis) {
            std::copy_n(c.position_ids.data() + axis * first.patch_count, first.patch_count,
                        group.position_ids.data() + axis * group.patch_count +
                            pictures.size() * first.patch_count);
        }
        group.position_table_indices.insert(group.position_table_indices.end(),
            c.position_table_indices.begin(), c.position_table_indices.end());
        group.position_table_weights.insert(group.position_table_weights.end(),
            c.position_table_weights.begin(), c.position_table_weights.end());
        pictures.push_back(item.screenshot);
    }
    const auto bytes = encode(MediaItem{.patches = {}, .control = &group}, into, pictures);
    // Keep the temporary position tables alive until all uploads complete.
    if (vision_context) CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
    // Optional integration check on the actual model, outside timed runs.
    if (verify) {
        const std::size_t stride = first.merged_count * config.hidden_size;
        std::vector<std::uint16_t> together(batch.size() * stride), separate(together.size());
        CUDA_CHECK(cudaMemcpy(together.data(), into, together.size() * 2, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < batch.size(); ++i) {
            encode(batch[i], static_cast<std::uint16_t*>(into) + i * stride, batch[i].pictures(), true);
        }
        CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
        CUDA_CHECK(cudaMemcpy(separate.data(), into, separate.size() * 2, cudaMemcpyDeviceToHost));
        if (together != separate) {
            throw std::logic_error("screenshot batch differs from individual encodings");
        }
        std::fprintf(stderr, "Verified %zu screenshots (%zu BF16 values)\n", batch.size(), together.size());
    }
    return bytes;
}

// The engine calls this on its only sequence, between turns. The thumbnail
// uses the same key, control and kernels as a miss in set_media. Never write
// the sequence's RoPE positions, scatter map, text or recurrent state.
void cache_screenshot(const MediaItem& image, runtime::VisionEmbeddingCache* cache) {
    if (!cache || !vision_context || !live_compact || ranks.size() != 1 ||
        image.screenshot.empty() || !image.control ||
        image.control->merged_count > options.vision_max_merged_tokens ||
        image.key.elements() != image.control->merged_count * std::size_t(config.hidden_size) ||
        cache->lookup(image.key)) return;
    RankBinding bind(device, 0);
    (void)cache->capture(image.key, [&](std::span<std::uint16_t> output) {
        DeviceSpan backing{vision_backing.p, vision_backing.bytes};
        std::optional<DeviceArena::Scope> scope;
        if (!vision_backing.p) {
            auto& arena = *ranks[0].workspace;
            scope.emplace(arena.scope());
            backing = arena.alloc_bytes(vision_plan.capacity_bytes);
        }
        encode_screenshots({&image, 1}, vision_embeddings.p, backing);
        CUDA_CHECK(cudaMemcpyAsync(output.data(), vision_embeddings.p, output.size_bytes(),
                                   cudaMemcpyDeviceToHost, ranks[0].stream));
        CUDA_CHECK(ninfer::wait_for_stream(ranks[0].stream));
    });
}
