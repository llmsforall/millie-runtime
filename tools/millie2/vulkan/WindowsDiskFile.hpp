#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#include <system_error>

namespace millie_vk {
class WindowsDiskFile {
    HANDLE file_ = INVALID_HANDLE_VALUE;
    void *arena_ = nullptr;
    size_t bytes_ = 0;

    [[noreturn]] static void fail(const char *operation) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
    }
public:
    WindowsDiskFile() = default;
    WindowsDiskFile(const WindowsDiskFile&) = delete;
    ~WindowsDiskFile() {
        if (arena_) VirtualFree(arena_, 0, MEM_RELEASE);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }
    void open(const std::string &path, size_t bytes, uint64_t &size, void *&arena) {
        const auto wide = std::filesystem::u8path(path);
        file_ = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) fail("Open model for direct I/O");
        LARGE_INTEGER length;
        if (GetFileType(file_) != FILE_TYPE_DISK)
            throw std::runtime_error("Model storage must be a disk file");
        if (!GetFileSizeEx(file_, &length)) fail("Read model size");
        size = static_cast<uint64_t>(length.QuadPart);
        bytes_ = bytes;
        arena_ = VirtualAlloc(nullptr, bytes_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!arena_) fail("Allocate disk cache");
        arena = arena_;
    }
    size_t read(uint64_t offset, void *destination, DWORD bytes) const {
        OVERLAPPED request{};
        request.Offset = static_cast<DWORD>(offset);
        request.OffsetHigh = static_cast<DWORD>(offset >> 32);
        request.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!request.hEvent) fail("Create model read event");
        DWORD received = 0;
        BOOL ok = ReadFile(file_, destination, bytes, &received, &request);
        if (!ok && GetLastError() == ERROR_IO_PENDING)
            ok = GetOverlappedResult(file_, &request, &received, TRUE);
        const DWORD error = ok ? ERROR_SUCCESS : GetLastError();
        CloseHandle(request.hEvent);
        if (error != ERROR_SUCCESS)
            throw std::system_error(static_cast<int>(error), std::system_category(), "Direct model read");
        return received;
    }
    void discard() {
        if (!VirtualAlloc(arena_, bytes_, MEM_RESET, PAGE_READWRITE)) fail("Discard disk cache");
    }
};
}
