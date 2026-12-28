// FlashCUA's local /v1/chat/serialized contract. The caller owns the mapping until
// preparation finishes. If immutable, the caller also promises never to
// overwrite the section. NInfer can then keep a read-only view for its cache.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace ninfer {

struct SerializedImage {
    std::string id;
    int width, height;
    std::string mapping;
    std::size_t offset = 0;
    bool immutable = false;
};

struct SerializedPrompt {
    struct Boundary {};
    using Part = std::variant<std::string, std::vector<int>, SerializedImage, Boundary>;
    std::vector<Part> parts;
    bool reasoning = false;
    bool preencode = false;
    std::size_t images = 0;
    std::size_t markers = 0;
    std::size_t patch_bytes = 0;
};

// A 409 lets the Live backend republish any images evicted since its previous turn.
struct MissingScreenshot final : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace ninfer
