// Only change the image that goes to Live. Screen sharing, ordinary screen
// captures and the physical monitor all show the same controls to the user.
//
// Desktop Duplication cannot exclude a particular window. Ask the Windows
// magnifier for the unobstructed pixels in the part covered by Live's UI.
// Replace that rectangle in the capture texture before the normal shader runs.
// A single capture thread owns the control and its synchronous callback.
#pragma once
#include <magnification.h>
#include <iterator>

namespace {
struct WindowFilter {
    HWND panel = nullptr, host = nullptr, magnifier = nullptr;
    DWORD thread = 0;
    RECT monitor{}, previous{}, current{}, patch{};
    HWND windows[32]{};
    int count = 0;
    bool initialized = false, overflow = false;
    HRESULT result = E_FAIL;
    ID3D11DeviceContext* context = nullptr;
    ID3D11Texture2D* texture = nullptr;
    HDC gdi = nullptr;
    int outWidth = 0, outHeight = 0;

    ~WindowFilter() {
        if (host) DestroyWindow(host);
        if (initialized) MagUninitialize();
    }

    static HRESULT error() {
        const DWORD code = GetLastError();
        return code ? HRESULT_FROM_WIN32(code) : E_FAIL;
    }

    static WindowFilter*& receiving() {
        static thread_local WindowFilter* filter = nullptr;
        return filter;
    }

    HRESULT init(HWND bar, RECT area) {
        panel = bar;
        thread = GetWindowThreadProcessId(panel, nullptr);
        if (!thread || IsRectEmpty(&area)) return E_INVALIDARG;
        monitor = area;
        initialized = MagInitialize() != FALSE;
        if (!initialized) return error();
        // Hidden host. No change to the user's magnification, focus or desktop.
        host = CreateWindowExW(WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT,
            L"Static", L"", WS_POPUP, area.left, area.top, 1, 1, nullptr, nullptr, nullptr, nullptr);
        if (!host) return error();
        magnifier = CreateWindowExW(0, WC_MAGNIFIERW, L"", WS_CHILD | WS_VISIBLE,
            0, 0, 1, 1, host, nullptr, nullptr, nullptr);
        if (!magnifier || !MagSetImageScalingCallback(magnifier, pixels)) return error();
        return S_OK;
    }

    static BOOL CALLBACK collect(HWND window, LPARAM data) {
        auto& f = *reinterpret_cast<WindowFilter*>(data);
        RECT bounds, overlap;
        if (!IsWindowVisible(window) || IsIconic(window) || !GetWindowRect(window, &bounds) ||
            !IntersectRect(&overlap, &bounds, &f.monitor)) return TRUE;
        if (f.count >= static_cast<int>(std::size(f.windows))) {
            f.overflow = true;
            return FALSE;
        }
        f.windows[f.count++] = window;
        UnionRect(&f.current, &f.current, &overlap);
        return TRUE;
    }

    HRESULT refresh() {
        if (GetWindowThreadProcessId(panel, nullptr) != thread) return E_HANDLE;
        // Reserve the first entry for the magnifier host. The other entries
        // are the visible bar, annotations and popups on its own UI thread.
        count = 1;
        windows[0] = host;
        current = {};
        overflow = false;
        EnumThreadWindows(thread, collect, reinterpret_cast<LPARAM>(this));
        if (overflow) return E_BOUNDS;
        // The desktop can be one presentation behind a resize or a move.
        const bool needed = UnionRect(&patch, &current, &previous) != FALSE;
        previous = current;
        if (!needed) return S_OK;

        const int w = patch.right - patch.left, h = patch.bottom - patch.top;
        const UINT flags = SWP_NOMOVE | SWP_NOACTIVATE | SWP_NOZORDER;
        if (!SetWindowPos(host, nullptr, 0, 0, w, h, flags) ||
            !SetWindowPos(magnifier, nullptr, 0, 0, w, h, flags) ||
            !MagSetWindowFilterList(magnifier, MW_FILTERMODE_EXCLUDE, count, windows))
            return error();
        result = E_FAIL;
        receiving() = this;
        BOOL ok = MagSetWindowSource(magnifier, patch);
        receiving() = nullptr;
        return ok ? result : error();
    }

    static BOOL CALLBACK pixels(HWND, void* src, MAGIMAGEHEADER info, void*, MAGIMAGEHEADER,
                                RECT, RECT, HRGN) {
        auto* f = receiving();
        if (!f || !src) return FALSE;
        const int w = f->patch.right - f->patch.left, h = f->patch.bottom - f->patch.top;
        if (info.width != static_cast<UINT>(w) || info.height != static_cast<UINT>(h) ||
            info.stride != 4 * info.width ||
            info.cbSize < info.offset + static_cast<size_t>(info.stride) * info.height)
            return FALSE;
        const auto* data = static_cast<const unsigned char*>(src) + info.offset;
        const int x = f->patch.left - f->monitor.left, y = f->patch.top - f->monitor.top;
        if (f->texture) {
            D3D11_BOX dest{UINT(x), UINT(y), 0, UINT(x + w), UINT(y + h), 1};
            f->context->UpdateSubresource(f->texture, 0, &dest, data, info.stride, 0);
        } else {
            const int W = f->monitor.right - f->monitor.left, H = f->monitor.bottom - f->monitor.top;
            int left = x * f->outWidth / W, top = y * f->outHeight / H;
            int right = ((x + w) * f->outWidth + W - 1) / W;
            int bottom = ((y + h) * f->outHeight + H - 1) / H;
            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = w;
            bmi.bmiHeader.biHeight = -h;
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            if (StretchDIBits(f->gdi, left, top, right - left, bottom - top, 0, 0, w, h,
                              data, &bmi, DIB_RGB_COLORS, SRCCOPY) <= 0) return FALSE;
        }
        f->result = S_OK;
        return TRUE;
    }
};
} // namespace

extern "C" __declspec(dllexport) HRESULT filter_open(HWND panel, int x, int y, int w, int h, WindowFilter** out) {
    if (!out) return E_INVALIDARG;
    *out = nullptr;
    std::unique_ptr<WindowFilter> f(new (std::nothrow) WindowFilter());
    if (!f) return E_OUTOFMEMORY;
    TRY(f->init(panel, {x, y, x + w, y + h}));
    *out = f.release();
    return S_OK;
}

extern "C" __declspec(dllexport) HRESULT filter_gdi(WindowFilter* f, HDC dc, int width, int height) {
    if (!f || !dc) return E_INVALIDARG;
    f->gdi = dc;
    f->outWidth = width;
    f->outHeight = height;
    return f->refresh();
}

extern "C" __declspec(dllexport) void filter_close(WindowFilter* f) {
    delete f;
}
