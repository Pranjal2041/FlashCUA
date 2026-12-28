// Included in the Qwen processor so the normal and serialized routes share the
// patch layout, normalization, position calculation and Vision embedding cache.
namespace {

void read_screenshot(const SerializedImage& image, PreparedMediaPayload& payload, bool packed,
                     const PreparationControl& control) {
    const auto bytes = static_cast<std::size_t>(image.width) * image.height * 3;
    const auto name = "Local\\" + image.mapping;
    HANDLE mapping = OpenFileMappingA(FILE_MAP_READ, FALSE, name.c_str());
    if (!mapping) { throw std::invalid_argument("cannot open screenshot mapping"); }
    // Request an exact range. Windows rejects a view past the mapping's end.
    const void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, image.offset + bytes);
    CloseHandle(mapping);
    if (!view) { throw std::invalid_argument("cannot map screenshot pixels"); }
    const std::shared_ptr<const void> hold(view, UnmapViewOfFile);
    const auto* begin = static_cast<const std::uint8_t*>(view) + image.offset;
    if (payload.patch_elements != bytes * kTemporal) {
        throw std::logic_error("invalid screenshot allocation");
    }
    if (packed) {
        // A new section for each immutable picture, retained under the
        // existing cache budget. Legacy callers can reuse their buffers
        // after the headers arrive and still need an owned snapshot.
        if (image.immutable) {
            payload.screenshot = std::shared_ptr<const std::uint8_t>(hold, begin);
        } else {
            auto copy = std::make_shared_for_overwrite<std::uint8_t[]>(bytes);
            std::copy_n(begin, bytes, copy.get());
            payload.screenshot = std::shared_ptr<const std::uint8_t>(copy, copy.get());
        }
    } else {
        write_image_patches({image.width, image.height, std::vector<std::uint8_t>(begin, begin + bytes)},
                            payload, control);
    }
}

} // namespace

ProcessedInput Processor::process_serialized(const SerializedPrompt& prompt,
                                            const PreparationControl& control,
                                            std::size_t maximum_prompt_tokens,
                                            bool packed_screenshots,
                                            SerializedTextCache& text_cache) const {
    ProcessedInput out;
    auto& stats = out.stats;
    std::vector<EncodedChat::MediaTokenRun> runs;
    std::vector<const SerializedImage*> images;
    auto room_for = [&](std::size_t n) {
        if (n > maximum_prompt_tokens - out.input_ids.size()) {
            throw ProcessorError(ProcessorErrorKind::ContextLengthExceeded,
                                 "serialized prompt exceeds max_context");
        }
    };

    const auto started = Clock::now();
    // A marked prefix is a segment in the caller's prompt. Segment zero is empty.
    out.message_boundaries.emplace_back(0);
    for (const auto& part : prompt.parts) {
        check_preparation_control(control);
        if (const auto* text = std::get_if<std::string>(&part)) {
            // Each string in this protocol is an independent tokenizer call.
            // Reuse complete matches only. A hit still consumes context, and
            // the model's normal token and media prefix checks still run.
            const bool remember = packed_screenshots && text->size() <= 16384;
            if (remember) {
                std::lock_guard lock(text_cache.mutex);
                if (auto found = text_cache.entries.find(*text); found != text_cache.entries.end()) {
                    const auto& tokens = found->second;
                    room_for(tokens.size());
                    out.input_ids.insert(out.input_ids.end(), tokens.begin(), tokens.end());
                    continue;
                }
            }
            const auto tokens = tokenizer_.encode(*text, {
                .max_tokens = maximum_prompt_tokens - out.input_ids.size() + 1});
            room_for(tokens.size());
            out.input_ids.insert(out.input_ids.end(), tokens.begin(), tokens.end());
            const auto bytes = text->size() + tokens.size() * sizeof(int);
            if (remember && bytes <= 32768) {
                std::lock_guard lock(text_cache.mutex);
                if (text_cache.entries.size() >= 512 || text_cache.bytes + bytes > 128 * 1024) {
                    text_cache.entries.clear();
                    text_cache.bytes = 0;
                }
                if (text_cache.entries.try_emplace(*text, tokens).second) text_cache.bytes += bytes;
            }
        } else if (const auto* tokens = std::get_if<std::vector<int>>(&part)) {
            room_for(tokens->size());
            for (int token : *tokens) {
                if (!tokenizer_.is_valid_token(token)) {
                    throw std::invalid_argument("serialized token outside vocabulary");
                }
                out.input_ids.push_back(token);
            }
        } else if (const auto* image = std::get_if<SerializedImage>(&part)) {
            const auto area = static_cast<std::size_t>(image->width) * image->height;
            if (area < options_.image_min_pixels || area > options_.image_max_pixels) {
                throw std::invalid_argument("screenshot outside Vision resolution limits");
            }
            const auto count = area / (kFactor * kFactor);
            room_for(count);
            runs.push_back({{out.input_ids.size(), count}, Modality::Image, images.size()});
            out.input_ids.insert(out.input_ids.end(), count, media_token_id(tokenizer_, kImagePad));
            images.push_back(image);
            VisionItem item;
            item.grid = {1, image->height / kPatch, image->width / kPatch};
            item.content_digest = sha256("flashcua-rgb:" + std::to_string(image->width) + "x" +
                                         std::to_string(image->height) + ":" + image->id);
            item.patch_begin = stats.raw_patches;
            item.patch_count = area / (kPatch * kPatch);
            PreprocessStats single;
            add_budget(single, item, options_);
            enforce_media_item_resource_limits(single);
            add_budget(stats, item, options_);
            enforce_media_resource_limits(stats, options_);
            out.vision_items.push_back(std::move(item));
            if (!image->mapping.empty()) { stats.media_bytes += area * 3; }
        } else {
            out.message_boundaries.emplace_back(static_cast<std::uint32_t>(out.input_ids.size()));
            out.cache_boundaries.emplace_back(out.message_boundaries.back());
        }
    }
    if (out.input_ids.empty()) { throw std::invalid_argument("empty serialized prompt"); }
    stats.prompt_tokens = out.input_ids.size();
    stats.media_items = images.size();
    stats.patch_bytes = prompt.patch_bytes;
    out.starts_in_reasoning = prompt.reasoning;
    assign_positions(out, runs);
    const auto media_start = Clock::now();
    stats.tokenize_seconds = std::chrono::duration<double>(media_start - started).count();
    if (images.empty()) { return out; }

    auto permit = media_cache_->acquire_request(control, stats.patch_bytes);
    MediaCacheRequestStats cache_stats;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto& item = out.vision_items[i];
        const MediaCacheKey key{.digest = item.content_digest, .modality = Modality::Image};
        // Normally only the newest image needs work. An id-only cache miss throws
        // MissingScreenshot, which the HTTP service returns as a retryable 409.
        auto pending = media_cache_->begin_prepare(key, control, [&, i] {
            if (images[i]->mapping.empty()) {
                throw MissingScreenshot("pixels needed for image " + images[i]->id);
            }
            auto payload = media_cache_->allocate_payload(item.patch_count * kPatchFeatures, control,
                                                          packed_screenshots);
            read_screenshot(*images[i], *payload, packed_screenshots, control);
            return PreparedMedia{item, std::move(payload)};
        });
        PreparedMedia result;
        try {
            result = media_cache_->await(pending, control, cache_stats);
        } catch (...) {
            // The builder borrows this frame and the request's cancellation view.
            // Drain it on cancellation before releasing the permit and mapping.
            MediaCacheRequestStats unused;
            try { (void)media_cache_->await(pending, {}, unused); } catch (...) {}
            throw;
        }
        out.media_payloads.push_back(std::move(result.payload));
    }
    stats.media_cache_hits = cache_stats.hits;
    stats.media_cache_misses = cache_stats.misses;
    stats.media_singleflight_waits = cache_stats.singleflight_waits;
    stats.built_patch_bytes = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes = cache_stats.reused_patch_bytes;
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    stats.media_preprocess_seconds = std::chrono::duration<double>(Clock::now() - media_start).count();
    return out;
}
