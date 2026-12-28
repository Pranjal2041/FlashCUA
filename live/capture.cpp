// D3D11 screen capture for live/win32desk.py. One instance per capture thread.
// Build the shader ahead of time with the fxc included in the Windows SDK.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>
#include <cstring>
#include <memory>
#include <new>
#include "capture_shader.h"
#include "graphics_capture.h"

using Microsoft::WRL::ComPtr;
#define TRY(call) do { HRESULT hr_ = (call); if (FAILED(hr_)) return hr_; } while (0)
#include "window_filter.h"

namespace {
struct Dimensions {
    UINT width, height, out_width, out_height;
};

struct Capture {
    ComPtr<IDXGIOutputDuplication> display;
    ComPtr<ID3D11Device> gpu;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11Texture2D> input;
    ComPtr<ID3D11ShaderResourceView> source;
    ComPtr<ID3D11Buffer> rgb, cpu, shape;
    ComPtr<ID3D11UnorderedAccessView> target;
    ComPtr<ID3D11ComputeShader> shader;
    D3D11_BOX box{};
    Dimensions size{};
    std::unique_ptr<GraphicsSource> output_source;
    UINT bytes = 0;
    bool held = false;
    bool first = true;
    std::unique_ptr<GraphicsCapture> stream;

    ~Capture() {
        stream.reset();
        if (held) display->ReleaseFrame();
        if (ctx) ctx->ClearState();
    }

    // A monitor can be on a different GPU from CUDA. Match physical coordinates
    // and create the D3D11 device on the adapter that owns this output.
    HRESULT select_output(int x, int y, bool use_wgc) {
        ComPtr<IDXGIFactory1> factory;
        TRY(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> adapter;
            TRY(factory->EnumAdapters1(i, &adapter));
            for (UINT j = 0;; ++j) {
                ComPtr<IDXGIOutput> output;
                HRESULT result = adapter->EnumOutputs(j, &output);
                if (result == DXGI_ERROR_NOT_FOUND) break;
                TRY(result);
                DXGI_OUTPUT_DESC desc{};
                TRY(output->GetDesc(&desc));
                RECT r = desc.DesktopCoordinates;
                if (!desc.AttachedToDesktop || x < r.left || y < r.top ||
                    x + static_cast<long long>(size.width) > r.right ||
                    y + static_cast<long long>(size.height) > r.bottom) continue;
                if (desc.Rotation != DXGI_MODE_ROTATION_IDENTITY) return DXGI_ERROR_UNSUPPORTED;
                box.left = x - r.left;
                box.top = y - r.top;
                box.right = box.left + size.width;
                box.bottom = box.top + size.height;
                box.back = 1;
                D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
                TRY(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT, &level, 1, D3D11_SDK_VERSION,
                    &gpu, nullptr, &ctx));
                if (use_wgc) {
                    output_source = std::make_unique<GraphicsSource>();
                    output_source->prepare(gpu.Get(), desc);
                    return S_OK;  // Prepare resources without starting a capture.
                }
                ComPtr<IDXGIOutput1> current;
                TRY(output.As(&current));
                return current->DuplicateOutput(gpu.Get(), &display);
            }
        }
    }

    HRESULT create_input() {
        D3D11_TEXTURE2D_DESC tex{};
        tex.Width = size.width;
        tex.Height = size.height;
        tex.MipLevels = tex.ArraySize = tex.SampleDesc.Count = 1;
        tex.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        tex.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        TRY(gpu->CreateTexture2D(&tex, nullptr, &input));
        return gpu->CreateShaderResourceView(input.Get(), nullptr, &source);
    }

    HRESULT init(int x, int y, const Dimensions& dims, bool use_wgc = false) {
        size = dims;
        for (UINT n : {size.width, size.height, size.out_width, size.out_height}) {
            if (n == 0 || n > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) return E_INVALIDARG;
        }
        if (size.out_width % 32 || size.out_height % 32) return E_INVALIDARG;
        bytes = size.out_width * size.out_height * 3;
        TRY(select_output(x, y, use_wgc));
        if (!use_wgc) TRY(create_input());

        D3D11_BUFFER_DESC buf{};
        buf.ByteWidth = bytes;
        buf.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        TRY(gpu->CreateBuffer(&buf, nullptr, &rgb));
        D3D11_UNORDERED_ACCESS_VIEW_DESC output{};
        output.Format = DXGI_FORMAT_R32_UINT;
        output.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        output.Buffer.NumElements = bytes / sizeof(UINT);
        TRY(gpu->CreateUnorderedAccessView(rgb.Get(), &output, &target));
        buf.BindFlags = 0;
        buf.Usage = D3D11_USAGE_STAGING;
        buf.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        TRY(gpu->CreateBuffer(&buf, nullptr, &cpu));

        D3D11_BUFFER_DESC args{};
        args.ByteWidth = sizeof(size);
        args.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        args.Usage = D3D11_USAGE_IMMUTABLE;
        D3D11_SUBRESOURCE_DATA data{&size, 0, 0};
        TRY(gpu->CreateBuffer(&args, &data, &shape));
        TRY(gpu->CreateComputeShader(capture_shader, sizeof(capture_shader), nullptr, &shader));
        ctx->CSSetShader(shader.Get(), nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, shape.GetAddressOf());
        ctx->CSSetUnorderedAccessViews(0, 1, target.GetAddressOf(), nullptr);
        return S_OK;
    }

    HRESULT read(void* pixels, size_t length, WindowFilter* filter = nullptr) {
        if (!pixels || bytes != length) return E_INVALIDARG;
        // Release just before reacquisition so DXGI can coalesce updates.
        if (held) {
            held = false;
            TRY(display->ReleaseFrame());
        }
        ComPtr<IDXGIResource> frame;
        const ULONGLONG deadline = GetTickCount64() + 300;
        for (;;) {
            DXGI_OUTDUPL_FRAME_INFO info{};
            HRESULT result = display->AcquireNextFrame(first ? 300 : 0, &info, &frame);
            if (!first && result == DXGI_ERROR_WAIT_TIMEOUT) return S_FALSE;
            TRY(result);
            held = true;
            if (info.LastPresentTime.QuadPart) break;
            // Cursor-only updates sometimes arrive before the very first
            // desktop frame. That texture does not yet contain screen pixels.
            if (!first) return S_FALSE;
            frame.Reset();
            held = false;
            TRY(display->ReleaseFrame());
            if (GetTickCount64() >= deadline) return DXGI_ERROR_WAIT_TIMEOUT;
        }
        ComPtr<ID3D11Texture2D> desktop;
        TRY(frame.As(&desktop));
        return scale(desktop.Get(), pixels, filter);
    }

    HRESULT scale(ID3D11Texture2D* desktop, void* pixels, WindowFilter* filter) {
        D3D11_TEXTURE2D_DESC desc{};
        desktop->GetDesc(&desc);
        if (desc.Width < box.right || desc.Height < box.bottom || desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM)
            return DXGI_ERROR_UNSUPPORTED;
        // The usual full-display WGC texture can be read directly. A crop
        // or magnifier overlay still needs our private texture.
        ComPtr<ID3D11ShaderResourceView> direct;
        if (stream && !box.left && !box.top && (desc.BindFlags & D3D11_BIND_SHADER_RESOURCE)) {
            gpu->CreateShaderResourceView(desktop, nullptr, &direct);
        }
        if (!direct) {
            if (!source) TRY(create_input());
            ctx->CopySubresourceRegion(input.Get(), 0, 0, 0, 0, desktop, 0, &box);
        }
        if (filter) {
            filter->context = ctx.Get();
            filter->texture = input.Get();
            HRESULT hr = filter->refresh();
            filter->context = nullptr;
            filter->texture = nullptr;
            TRY(hr);
        }
        TRY(dispatch(direct ? direct.Get() : source.Get(), pixels));
        first = false;
        return S_OK;
    }

    HRESULT dispatch(ID3D11ShaderResourceView* view, void* pixels) {
        ctx->CSSetShaderResources(0, 1, &view);
        ctx->Dispatch(size.out_width / 32, size.out_height / 8, 1);
        ID3D11ShaderResourceView* none = nullptr;
        ctx->CSSetShaderResources(0, 1, &none);
        ctx->CopyResource(cpu.Get(), rgb.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        TRY(ctx->Map(cpu.Get(), 0, D3D11_MAP_READ, 0, &mapped));
        std::memcpy(pixels, mapped.pData, bytes);
        ctx->Unmap(cpu.Get(), 0);
        return S_OK;
    }

    // Populate the real staging buffer and pay first-use driver costs
    // during local startup, before StartCapture. Texture.Load returns
    // zero outside this single black pixel, so no desktop image is needed.
    HRESULT warm(void* pixels) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = desc.Height = desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.Usage = D3D11_USAGE_IMMUTABLE;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        const UINT black = 0;
        D3D11_SUBRESOURCE_DATA data{&black, sizeof(black), 0};
        ComPtr<ID3D11Texture2D> texture;
        ComPtr<ID3D11ShaderResourceView> view;
        TRY(gpu->CreateTexture2D(&desc, &data, &texture));
        TRY(gpu->CreateShaderResourceView(texture.Get(), nullptr, &view));
        return dispatch(view.Get(), pixels);
    }
};
} // namespace

extern "C" __declspec(dllexport) HRESULT capture_stream_prepare(
    int x, int y, UINT w, UINT h, UINT ow, UINT oh, HWND panel, Capture** out) try {
    if (!out) return E_INVALIDARG;
    *out = nullptr;
    auto instance = std::make_unique<Capture>();
    TRY(instance->init(x, y, {w, h, ow, oh}, true));
    instance->output_source->reserve(panel);
    *out = instance.release();
    return S_OK;
} catch (...) { return winrt::to_hresult(); }

extern "C" __declspec(dllexport) HRESULT capture_stream_warm(Capture* self, void* pixels, size_t length) {
    if (!self || self->stream || !self->output_source || !pixels || self->bytes != length) return E_INVALIDARG;
    return self->warm(pixels);
}

extern "C" __declspec(dllexport) HRESULT capture_stream_start(Capture* self, HWND panel) try {
    if (!self || self->stream || !self->output_source) return E_INVALIDARG;
    auto stream = std::make_unique<GraphicsCapture>();
    TRY(stream->start(*self->output_source, panel));
    self->stream = std::move(stream);
    return S_OK;
} catch (...) { return winrt::to_hresult(); }

extern "C" __declspec(dllexport) void capture_stream_stop(Capture* self, BOOL reuse) {
    if (!self || !self->stream) return;
    HWND panel = self->stream->active->panel;
    self->stream.reset();  // release every active buffer before reserving an empty pool
    if (reuse) {
        try { self->output_source->reserve(panel); } catch (...) {} // retry on demand
    }
}

extern "C" __declspec(dllexport) HRESULT capture_stream_read(
    Capture* self, void* pixels, size_t length, double after, double contact,
    int x, int y, DWORD timeout, double* waited) try {
    if (!self || !self->stream || !pixels || self->bytes != length || !waited) return E_INVALIDARG;
    GraphicsCapture::Frame frame{nullptr};
    ComPtr<ID3D11Texture2D> desktop;
    auto hr = self->stream->take(frame, &desktop, after, contact, x, y, timeout, waited);
    if (hr != S_OK) return hr;
    hr = self->scale(desktop.Get(), pixels, nullptr);
    desktop.Reset();
    frame.Close();
    return hr;
} catch (...) { return winrt::to_hresult(); }

extern "C" __declspec(dllexport) HRESULT capture_open(int x, int y, UINT w, UINT h,
                                                       UINT ow, UINT oh, Capture** out) {
    if (!out) return E_INVALIDARG;
    *out = nullptr;
    std::unique_ptr<Capture> instance(new (std::nothrow) Capture());
    if (!instance) return E_OUTOFMEMORY;
    TRY(instance->init(x, y, {w, h, ow, oh}));
    *out = instance.release();
    return S_OK;
}

extern "C" __declspec(dllexport) HRESULT capture_read(Capture* self, void* pixels, size_t length) {
    return self ? self->read(pixels, length) : E_INVALIDARG;
}

extern "C" __declspec(dllexport) HRESULT capture_read_filtered(Capture* self, void* pixels,
                                                            size_t length, WindowFilter* filter) {
    return self && filter ? self->read(pixels, length, filter) : E_INVALIDARG;
}

extern "C" __declspec(dllexport) void capture_close(Capture* self) {
    delete self;
}
