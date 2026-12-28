// Single, unmodified foreground taps. A native pen goes through Windows hit
// testing, including for applications that consume promoted mouse messages.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

extern "C" __declspec(dllexport) HSYNTHETICPOINTERDEVICE pen_open() {
    return CreateSyntheticPointerDevice(PT_PEN, 1, POINTER_FEEDBACK_NONE);
}

extern "C" __declspec(dllexport) void pen_close(HSYNTHETICPOINTERDEVICE device) {
    if (device) DestroySyntheticPointerDevice(device);
}

extern "C" __declspec(dllexport) HRESULT pen_tap(HSYNTHETICPOINTERDEVICE device, LONG x, LONG y) {
    if (!device) return E_INVALIDARG;
    POINTER_TYPE_INFO info{};
    info.type = PT_PEN;
    auto& pointer = info.penInfo.pointerInfo;
    pointer.pointerType = PT_PEN;
    pointer.ptPixelLocation = {x, y};
    pointer.pointerFlags = POINTER_FLAG_DOWN | POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT;
    if (!InjectSyntheticPointerInput(device, &info, 1)) {
        // Nothing was pressed. Unsupported desktops can use SendInput.
        return GetLastError() == ERROR_ACCESS_DENIED ? E_ACCESSDENIED : S_FALSE;
    }
    pointer.pointerFlags = POINTER_FLAG_UP;
    // Windows may require distinct timestamps. Never replay a down event,
    // even if the user stops during the press or delivery of the up fails.
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (InjectSyntheticPointerInput(device, &info, 1)) return S_OK;
        const auto error = GetLastError();
        if (error != ERROR_NOT_READY) return error ? HRESULT_FROM_WIN32(error) : E_FAIL;
        Sleep(1);
    }
    return HRESULT_FROM_WIN32(ERROR_NOT_READY);
}
