// Per-session window exclusion in Windows.Graphics.Capture. A frame pool
// belongs to one active task. The desktop can present many times between
// model turns, so retain only the most recent complete frame.
#pragma once
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <winrt/Windows.UI.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace {
namespace wgc = winrt::Windows::Graphics::Capture;
using winrt::Windows::UI::WindowId;

// The Windows 11 26100 SDK predates these additions to UniversalApiContract
// v19. Query the published WinRT interfaces at runtime. Older Windows builds
// continue to use Desktop Duplication and the magnifier.
struct __declspec(uuid("BB91F61B-218A-587D-8580-2701A74C0525")) DisplaySession : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE SetWindowExclusionList(void* ids, UINT64* iteration) = 0;
};
struct __declspec(uuid("71616DC8-FEA5-5741-A3D8-591ACC39A9EE")) CaptureFrame3 : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_ConfigurationIteration(UINT64* iteration) = 0;
};

// Allocate a fresh empty pool during startup. Creating a capture session
// costs several milliseconds. Only an active task calls StartCapture.
struct CapturePool {
    wgc::Direct3D11CaptureFramePool pool{nullptr};
    wgc::GraphicsCaptureSession session{nullptr};
    winrt::com_ptr<DisplaySession> display;
    winrt::Windows::Graphics::SizeInt32 size{};
    HWND panel = nullptr;
    DWORD thread = 0;
    std::vector<WindowId> excluded;
    UINT64 iteration = 0;
    bool fresh = true;

    ~CapturePool() {
        // Callbacks own only the mailbox and can finish safely during close.
        try { if (session) session.Close(); } catch (...) {}
        try { if (pool) pool.Close(); } catch (...) {}
    }

    static BOOL CALLBACK collect(HWND hwnd, LPARAM param) {
        auto& ids = *reinterpret_cast<std::vector<WindowId>*>(param);
        // Include Live's pre-created annotation HWND even before its first
        // Show(). Windows may assign the context menu a new HWND each time.
        if (ids.size() == ids.capacity()) return FALSE;
        ids.push_back({reinterpret_cast<UINT64>(hwnd)});
        return TRUE;
    }

    void exclude() {
        if (!panel) return;
        if (GetWindowThreadProcessId(panel, nullptr) != thread) winrt::throw_hresult(E_HANDLE);
        std::vector<WindowId> ids;
        ids.reserve(64);
        if (!EnumThreadWindows(thread, collect, reinterpret_cast<LPARAM>(&ids)))
            winrt::throw_hresult(E_BOUNDS);
        const auto less = [](auto a, auto b) { return a.Value < b.Value; };
        std::sort(ids.begin(), ids.end(), less);
        if (ids == excluded) return;
        // Register all initial HWNDs, including the hidden annotation window.
        // Focusing the text box creates invisible input-service windows
        // and can destroy the tooltip that was visible during warmup.
        // Neither requires a new configuration. Recheck on every frame
        // and refresh the list as soon as a new surface becomes visible.
        if (!excluded.empty() && std::none_of(ids.begin(), ids.end(), [&](WindowId id) {
                return !std::binary_search(excluded.begin(), excluded.end(), id, less) &&
                       IsWindowVisible(reinterpret_cast<HWND>(id.Value));
            })) return;
        auto list = winrt::single_threaded_vector<WindowId>(std::vector<WindowId>(ids))
            .as<winrt::Windows::Foundation::Collections::IIterable<WindowId>>();
        winrt::check_hresult(display->SetWindowExclusionList(winrt::get_abi(list), &iteration));
        excluded = std::move(ids);
        fresh = true;
    }
};

struct GraphicsSource {
    struct Apartment {
        HRESULT hr = RoInitialize(RO_INIT_MULTITHREADED);
        ~Apartment() { if (SUCCEEDED(hr)) RoUninitialize(); }
        void check() const {
            if (hr != RPC_E_CHANGED_MODE) winrt::check_hresult(hr);
        }
    } apartment;
    wgc::GraphicsCaptureItem item{nullptr};
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice device{nullptr};
    double period = 1.0 / 60;
    std::unique_ptr<CapturePool> spare;

    void reserve(HWND bar) {
        const auto size = item.Size();
        if (spare && spare->size == size && spare->panel == bar) {
            spare->exclude();
            return;
        }
        using namespace winrt::Windows::Graphics::DirectX;
        auto next = std::make_unique<CapturePool>();
        next->size = size;
        next->pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(
            device, DirectXPixelFormat::B8G8R8A8UIntNormalized, 3, size);
        next->session = next->pool.CreateCaptureSession(item);
        next->session.IsCursorCaptureEnabled(false);
        // Publish consecutive refreshes without the default 16 ms minimum
        // dropping a frame that arrives just early.
        if (auto cadence = next->session.try_as<wgc::IGraphicsCaptureSession5>()) {
            cadence.MinUpdateInterval(std::chrono::milliseconds(1));
        }
        if (bar) {
            next->panel = bar;
            next->thread = GetWindowThreadProcessId(bar, nullptr);
            if (!next->thread) winrt::throw_hresult(E_HANDLE);
            next->display = next->session.as<DisplaySession>();
            next->exclude();
        }
        spare = std::move(next);
    }

    void prepare(ID3D11Device* gpu, const DXGI_OUTPUT_DESC& output) {
        apartment.check();
        DEVMODEW mode{};
        mode.dmSize = sizeof(mode);
        if (EnumDisplaySettingsW(output.DeviceName, ENUM_CURRENT_SETTINGS, &mode) &&
            mode.dmDisplayFrequency > 1) period = 1.0 / mode.dmDisplayFrequency;
        auto factory = winrt::get_activation_factory<wgc::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
        winrt::check_hresult(factory->CreateForMonitor(output.Monitor, winrt::guid_of<wgc::GraphicsCaptureItem>(),
                                                     winrt::put_abi(item)));
        winrt::com_ptr<IDXGIDevice> dxgi;
        winrt::check_hresult(gpu->QueryInterface(IID_PPV_ARGS(dxgi.put())));
        winrt::com_ptr<IInspectable> projected;
        winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dxgi.get(), projected.put()));
        device = projected.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();
    }
};

struct GraphicsCapture {
    using Frame = wgc::Direct3D11CaptureFrame;
    using Clock = std::chrono::steady_clock;
    struct Latest {
        std::mutex mutex;
        std::condition_variable changed;
        HRESULT status = S_OK;
        Frame frame{nullptr};
        LARGE_INTEGER arrived{}, previous{};

        void fail(HRESULT hr) {
            std::lock_guard lock(mutex);
            status = hr;
            changed.notify_one();
        }

        void arrive(const wgc::Direct3D11CaptureFramePool& pool) noexcept {
            try {
                std::lock_guard lock(mutex);
                if (auto next = pool.TryGetNextFrame()) {
                    if (frame) frame.Close();
                    frame = std::move(next);
                    previous = arrived;
                    QueryPerformanceCounter(&arrived);
                    changed.notify_one();
                }
            } catch (...) { fail(winrt::to_hresult()); }
        }
    };

    GraphicsSource::Apartment apartment;
    std::shared_ptr<Latest> latest = std::make_shared<Latest>();
    wgc::GraphicsCaptureItem::Closed_revoker closed;
    std::unique_ptr<CapturePool> active;
    double period = 0;

    HRESULT start(GraphicsSource& source, HWND bar) noexcept try {
        apartment.check();
        const auto& item = source.item;
        period = source.period;
        source.reserve(bar);
        active = std::move(source.spare);
        closed = item.Closed(winrt::auto_revoke, [box = latest](auto&&, auto&&) { box->fail(DXGI_ERROR_ACCESS_LOST); });
        active->pool.FrameArrived([box = latest](auto&& sender, auto&&) { box->arrive(sender); });
        active->session.StartCapture();
        return S_OK;
    } catch (...) { return winrt::to_hresult(); }

    // A desktop may present an unrelated animation while the clicked
    // window is still painting. Use damage only as a freshness hint.
    // The texture itself always contains the entire desktop.
    static bool repainted(const Frame& frame, int x, int y, bool unknown) {
        auto detail = frame.try_as<wgc::IDirect3D11CaptureFrame2>();
        if (!detail) return unknown;
        const auto dirty = detail.DirtyRegions();
        if (!dirty || !dirty.Size() || dirty.Size() > 64) return unknown;
        for (const auto& rect : dirty) {
            // Even with cursor capture off, WGC reports damage for the old
            // and new mouse cursor. Its top left can be the exact hit point.
            if (x == rect.X && y == rect.Y) continue;
            if (x >= rect.X && y >= rect.Y && x - rect.X < rect.Width && y - rect.Y < rect.Height)
                return true;
        }
        return false;
    }

    HRESULT take(Frame& frame, ID3D11Texture2D** texture, double after, double contact,
                 int x, int y, DWORD timeout, double* waited) noexcept try {
        active->exclude();
        auto& fresh = active->fresh;
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        const auto minimum = static_cast<INT64>(after * frequency.QuadPart);
        const auto pressed = static_cast<INT64>(contact * frequency.QuadPart);
        const auto next_tick = static_cast<INT64>((std::max(after, contact) + period) * frequency.QuadPart);
        auto end = Clock::now() + std::chrono::milliseconds(fresh ? 500 : timeout);
        bool extended = fresh;
        bool moving = false;
        for (;;) {
            INT64 arrived;
            {
                std::unique_lock lock(latest->mutex);
                // A new frame may already have arrived between the action
                // and this read. Don't lose evidence of earlier animation.
                const auto before = latest->arrived.QuadPart < minimum
                    ? latest->arrived.QuadPart : latest->previous.QuadPart;
                if (x >= 0 && y >= 0 && before < minimum &&
                    minimum - before < 3 * period * frequency.QuadPart)
                    moving = true;
                if (!latest->frame && SUCCEEDED(latest->status)) {
                    if (!fresh && !timeout) return S_FALSE;
                    const auto start = Clock::now();
                    bool ready = latest->changed.wait_until(lock, end, [&] {
                        return latest->frame || FAILED(latest->status);
                    });
                    *waited += std::chrono::duration<double>(Clock::now() - start).count();
                    if (!ready) return fresh ? DXGI_ERROR_WAIT_TIMEOUT : S_FALSE;
                }
                // Coalesce in-flight presentations through the first refresh
                // after input. On a moving desktop, prefer a repaint at the
                // tap. Keep the newest frame even if only a different area
                // changed, e.g. a button opened a dialog elsewhere.
                const auto ready = [&] {
                    if (FAILED(latest->status)) return true;
                    if (latest->arrived.QuadPart >= next_tick)
                        return !moving || repainted(latest->frame, x, y, true);
                    // A quiet desktop can acknowledge the tap sooner.
                    return !moving && x >= 0 && y >= 0 && latest->arrived.QuadPart >= pressed &&
                           repainted(latest->frame, x, y, false);
                };
                if (after && latest->frame && latest->arrived.QuadPart >= minimum && !ready()) {
                    LARGE_INTEGER now;
                    QueryPerformanceCounter(&now);
                    const auto remaining = double(next_tick - now.QuadPart) / frequency.QuadPart + period;
                    const auto start = Clock::now();
                    const auto limit = start + std::chrono::duration_cast<Clock::duration>(
                        std::chrono::duration<double>(remaining));
                    // During animation the next few frames can all belong
                    // to another window. Use the same deadline as for a
                    // static desktop. A matching repaint wakes us directly.
                    latest->changed.wait_until(lock, moving ? end : std::min(end, limit), ready);
                    *waited += std::chrono::duration<double>(Clock::now() - start).count();
                }
                if (FAILED(latest->status)) return latest->status;
                frame = std::move(latest->frame);
                arrived = latest->arrived.QuadPart;
            }
            UINT64 version = 0;
            if (active->display) {
                // A menu or tooltip can appear while waiting for a paint.
                active->exclude();
                if (fresh && !extended) {
                    end = Clock::now() + std::chrono::milliseconds(500);
                    extended = true;
                }
                winrt::check_hresult(frame.as<CaptureFrame3>()->get_ConfigurationIteration(&version));
            }
            // Buffers already queued when the exclusion list changed may
            // still show the bar. Never deliver one to the model.
            // SystemRelativeTime can refer to a future scan-out. Fence on
            // the actual callback instead, on Python's perf_counter clock.
            if (version >= active->iteration && arrived >= minimum) break;
            frame.Close();
            frame = nullptr;
            if (Clock::now() >= end) return fresh ? DXGI_ERROR_WAIT_TIMEOUT : S_FALSE;
        }
        if (frame.ContentSize() != active->size) return DXGI_ERROR_ACCESS_LOST;
        using ::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess;
        auto access = frame.Surface().as<IDirect3DDxgiInterfaceAccess>();
        winrt::check_hresult(access->GetInterface(IID_PPV_ARGS(texture)));
        fresh = false;
        return S_OK;
    } catch (...) { return winrt::to_hresult(); }
};
} // namespace
