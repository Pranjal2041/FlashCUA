// Only active during a Live task. RegisterHotKey would also swallow the
// model's own Escape presses, which need to reach the foreground application.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace {
thread_local ULONG_PTR model_escape;
thread_local bool stopped;

LRESULT CALLBACK escape_only(int code, WPARAM message, LPARAM data) {
    if (code == HC_ACTION) {
        const auto& key = *reinterpret_cast<const KBDLLHOOKSTRUCT*>(data);
        if (key.vkCode == VK_ESCAPE &&
            !((key.flags & LLKHF_INJECTED) && key.dwExtraInfo == model_escape)) {
            if (message == WM_KEYDOWN || message == WM_SYSKEYDOWN) stopped = true;
            return 1;
        }
    }
    return CallNextHookEx(nullptr, code, message, data);
}
} // namespace

// Pump on a dedicated thread. Only a stop signal or a Windows error crosses
// the DLL boundary. The callback never queues or stores keyboard events.
extern "C" __declspec(dllexport) HRESULT wait_for_escape(HANDLE ready, HANDLE closed, ULONG_PTR tag) {
    model_escape = tag;
    stopped = false;
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&escape_only), &module))
        return HRESULT_FROM_WIN32(GetLastError());
    HHOOK hook = SetWindowsHookExW(WH_KEYBOARD_LL, escape_only, module, 0);
    if (!hook) return HRESULT_FROM_WIN32(GetLastError());
    SetEvent(ready);
    HRESULT result = S_OK;
    while (!stopped) {
        DWORD wake = MsgWaitForMultipleObjects(1, &closed, FALSE, INFINITE, QS_ALLINPUT);
        if (wake == WAIT_OBJECT_0) break;
        if (wake == WAIT_FAILED) {
            result = HRESULT_FROM_WIN32(GetLastError());
            break;
        }
        MSG msg;
        // PeekMessage dispatches the nonqueued low-level keyboard callback.
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {}
    }
    UnhookWindowsHookEx(hook);
    return stopped ? S_FALSE : result;
}
