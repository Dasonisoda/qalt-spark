#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <errno.h>
#include <fstream>
#include <sstream>
#include <locale>
#include <codecvt>
#endif

namespace qalt_os {

inline std::string wstr_to_utf8(const wchar_t* ws) {
    if (!ws || !*ws) return {};
#ifdef _WIN32
    int len = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return {};
    std::string out(size_t(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), len, nullptr, nullptr);
    return out;
#else
    std::string out;
    for (const wchar_t* p = ws; *p; ++p) {
        uint32_t cp = static_cast<uint32_t>(*p);
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
#endif
}

inline std::wstring utf8_to_wstr(const char* s) {
    if (!s || !*s) return {};
#ifdef _WIN32
    int len = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (len <= 1) return {};
    std::wstring out(size_t(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), len);
    return out;
#else
    std::wstring out;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s);
    while (*p) {
        uint32_t cp = 0;
        if (*p < 0x80) { cp = *p++; }
        else if ((*p & 0xE0) == 0xC0 && p[1]) { cp = ((*p & 0x1F) << 6) | (p[1] & 0x3F); p += 2; }
        else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) { cp = ((*p & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F); p += 3; }
        else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) { cp = ((*p & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F); p += 4; }
        else { cp = *p++; }
        out.push_back(static_cast<wchar_t>(cp));
    }
    return out;
#endif
}

inline bool env_has(const char* name) {
#ifdef _WIN32
    return GetEnvironmentVariableA(name, nullptr, 0) != 0;
#else
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
#endif
}

inline std::string env_str(const char* name) {
#ifdef _WIN32
    DWORD n = GetEnvironmentVariableA(name, nullptr, 0);
    if (n <= 1) return {};
    std::string out(size_t(n - 1), '\0');
    DWORD got = GetEnvironmentVariableA(name, out.data(), n);
    if (got != n - 1) return {};
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

inline std::wstring env_wstr(const char* name) {
#ifdef _WIN32
    auto wname = utf8_to_wstr(name);
    DWORD n = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
    if (n <= 1) return {};
    std::wstring out(size_t(n - 1), L'\0');
    DWORD got = GetEnvironmentVariableW(wname.c_str(), out.data(), n);
    if (got != n - 1) return {};
    return out;
#else
    auto s = env_str(name);
    return utf8_to_wstr(s.c_str());
#endif
}

inline void* aligned_alloc_bytes(size_t align, size_t bytes) {
    if (bytes == 0) bytes = align;
#ifdef _WIN32
    (void)align;
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, align, bytes) != 0) return nullptr;
    return ptr;
#endif
}

inline void aligned_free_bytes(void* ptr) {
    if (!ptr) return;
#ifdef _WIN32
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    std::free(ptr);
#endif
}

// On Linux unified-memory systems (e.g. NVIDIA DGX Spark / GB10),
// MemAvailable from /proc/meminfo reflects reclaimable page cache properly.
inline uint64_t host_mem_available_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return st.ullAvailPhys;
    return 0;
#else
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            uint64_t kb = 0;
            if (iss >> kb) return kb * 1024ULL;
        }
    }
    return 0;
#endif
}

inline uint64_t host_mem_total_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return st.ullTotalPhys;
    return 0;
#else
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::istringstream iss(line.substr(9));
            uint64_t kb = 0;
            if (iss >> kb) return kb * 1024ULL;
        }
    }
    return 0;
#endif
}

} // namespace qalt_os
