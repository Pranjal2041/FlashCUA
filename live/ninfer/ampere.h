#pragma once

#include <cstdlib>

namespace ninfer::ops {

// Read once before graph capture. Set NINFER_FLASHCUA_AMPERE=0 before
// launching the service to compare the original kernels in the same build.
inline bool flashcua_ampere() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_FLASHCUA_AMPERE");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

} // namespace ninfer::ops
