// Included in openai_chat_request.cpp. Keep raw prompts off the normal chat route.
std::shared_ptr<const SerializedPrompt> read_serialized(const Json& body, const RequestLimits& limits) {
    if (!body.contains("prompt") || !body.at("prompt").is_array() || body.at("prompt").empty()) {
        bad_request("prompt must be a non-empty array", "prompt");
    }
    const Json& parts = body.at("prompt");
    if (parts.size() > 65536) { bad_request("too many prompt parts", "prompt"); }
    auto prompt = std::make_shared<SerializedPrompt>();
    prompt->reasoning = get_bool(body, "starts_in_reasoning", false);
    const auto count = [](const Json& obj, const char* key, std::size_t max) {
        if (!obj.contains(key) || !obj.at(key).is_number_unsigned() ||
            obj.at(key).get<std::uint64_t>() > max) {
            bad_request(std::string("invalid ") + key, "prompt");
        }
        return obj.at(key).get<std::size_t>();
    };
    const auto string_field = [](const Json& obj, const char* key) {
        if (!obj.contains(key) || !obj.at(key).is_string()) {
            bad_request(std::string("missing or invalid ") + key, "prompt");
        }
        return obj.at(key).get<std::string>();
    };

    constexpr std::size_t max_pixels = 32768U * 32U * 32U;
    std::size_t pixels = 0, ids = 0;
    for (const auto& part : parts) {
        if (part.is_string()) {
            prompt->parts.emplace_back(part.get<std::string>());
        } else if (part.is_array()) {
            ids += part.size();
            if (ids > static_cast<std::size_t>(limits.max_context)) {
                bad_request("too many tokens", "prompt");
            }
            std::vector<int> tokens;
            tokens.reserve(part.size());
            for (const auto& token : part) {
                if (!token.is_number_unsigned() || token.get<std::uint64_t>() > INT_MAX) {
                    bad_request("invalid token id", "prompt");
                }
                tokens.push_back(token.get<int>());
            }
            prompt->parts.emplace_back(std::move(tokens));
        } else if (part.is_object() && string_field(part, "type") == "cache_boundary") {
            if (++prompt->markers > 4) { bad_request("too many cache boundaries", "prompt"); }
            prompt->parts.emplace_back(SerializedPrompt::Boundary{});
        } else if (part.is_object() && string_field(part, "type") == "image") {
            SerializedImage image{};
            image.id = string_field(part, "id");
            image.width = static_cast<int>(count(part, "width", 16384));
            image.height = static_cast<int>(count(part, "height", 16384));
            if (image.id.empty() || image.id.size() > 128 || !image.width || !image.height ||
                image.width % 32 || image.height % 32) {
                bad_request("image needs an id and sides that are positive multiples of 32", "prompt");
            }
            const std::size_t area = static_cast<std::size_t>(image.width) * image.height;
            pixels += area;
            if (++prompt->images > 512 || pixels > max_pixels) {
                bad_request("too many image tokens", "prompt");
            }
            if (part.contains("pixels") && !part.at("pixels").is_null()) {
                const auto& source = part.at("pixels");
                image.mapping = string_field(source, "shared_memory");
                // Only names our client creates in this Windows login session, never paths.
                constexpr std::string_view prefix = "ninfer-flashcua-";
                if (!image.mapping.starts_with(prefix) || image.mapping.size() != prefix.size() + 32 ||
                    image.mapping.find_first_not_of("0123456789abcdef", prefix.size()) != std::string::npos) {
                    bad_request("invalid screenshot mapping name", "prompt");
                }
                image.offset = count(source, "offset", (max_pixels - area) * 3);
                image.immutable = get_bool(source, "immutable", false);
                if (image.immutable && image.offset != 0) {
                    bad_request("an immutable screenshot needs its own section", "prompt");
                }
            }
            prompt->parts.emplace_back(std::move(image));
        } else {
            bad_request("expected text, token ids, image or cache_boundary", "prompt");
        }
    }
    // Each RGB patch holds two temporal copies in BF16.
    prompt->patch_bytes = pixels * 3 * 2 * sizeof(std::uint16_t);
    prompt->preencode = get_bool(body, "preencode", false);
    if (prompt->preencode &&
        (prompt->images != 1 || prompt->parts.size() != 1 || get_bool(body, "stream", false) ||
         body.contains("structured_outputs") || prompt->reasoning)) {
        bad_request("preencode takes a single image without generation options", "prompt");
    }
    return prompt;
}

OpenAIChatRequest parse_serialized_chat_request(const RequestJson& body, const RequestLimits& limits) {
    require_object(body, "request body must be a JSON object");
    validate_standard_output_controls(body);
    validate_compatibility_hints(body);
    if (!body.contains("model") || !body.at("model").is_string() || body.at("model").empty()) {
        bad_request("model is required", "model");
    }
    if (body.contains("messages") || body.contains("tools") || body.contains("response_format")) {
        bad_request("use prompt and structured_outputs for serialized chat", "prompt");
    }
    OpenAIChatRequest output;
    output.model = body.at("model").get<std::string>();
    auto& request = output.generation;
    request.serialized = read_serialized(body, limits);
    request.enable_thinking = request.serialized->reasoning;
    request.thinking_budget = parse_thinking_budget_field(body);
    parse_stop(body, request);
    parse_sampling(body, request);
    parse_stream_options(body, output);
    parse_response_observations(body, output);
    parse_output_limit(body, limits, output);
    parse_constrained_decoding_extensions(body, request);
    return output;
}
