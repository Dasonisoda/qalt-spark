// Keep the CUDA process image native while CPython handles its normal CLI and site setup.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using std::wstring;

namespace {
constexpr DWORD capacity = 32768;

wstring parent(const wstring& path) {
    return path.substr(0, path.find_last_of(L"\\/"));
}

wstring env(const wchar_t* name) {
    DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
    if (!size) return {};
    std::vector<wchar_t> value(size);
    GetEnvironmentVariableW(name, value.data(), size);
    return value.data();
}

bool exists(const wstring& path) {
    return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES;
}

wstring find_venv(const wstring& root) {
    const auto requested = env(L"QALT_VENV");
    if (!requested.empty() && exists(requested + L"\\pyvenv.cfg")) {
        wchar_t full[capacity];
        DWORD n = GetFullPathNameW(requested.c_str(), capacity, full, nullptr);
        if (n && n < capacity) return full;
    }
    const auto local = root + L"\\.venv";
    const auto eagle = root + L"\\eagle\\.venv";
    if (exists(local + L"\\Lib\\site-packages\\numpy")) return local;
    if (exists(eagle + L"\\pyvenv.cfg")) return eagle;
    if (exists(local + L"\\pyvenv.cfg")) return local;
    return {};
}

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

wstring read_home(const wstring& venv) {
    std::ifstream cfg((venv + L"\\pyvenv.cfg").c_str());
    std::string line;
    while (std::getline(cfg, line)) {
        if (line.compare(0, 3, "\xef\xbb\xbf") == 0) line.erase(0, 3);
        const auto eq = line.find('=');
        if (eq == std::string::npos || trim(line.substr(0, eq)) != "home") continue;
        const auto value = trim(line.substr(eq + 1));
        wchar_t home[capacity];
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.c_str(), -1, home, capacity))
            return home;
    }
    return {};
}

wstring find_runtime(const wstring& home) {
    WIN32_FIND_DATAW file;
    HANDLE search = FindFirstFileW((home + L"\\python3*.dll").c_str(), &file);
    if (search == INVALID_HANDLE_VALUE) return {};
    wstring result;
    do {
        // Accept only python3N.dll or python3NN.dll, never the python3.dll ABI stub.
        const wstring name = file.cFileName;
        if ((file.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            (name.size() != 12 && name.size() != 13)) continue;
        if (!_wcsnicmp(name.c_str(), L"python3", 7) &&
            name.find_first_not_of(L"0123456789", 7) == name.size() - 4 &&
            !_wcsicmp(name.c_str() + name.size() - 4, L".dll")) {
            result = home + L"\\" + name;
            break;
        }
    } while (FindNextFileW(search, &file));
    FindClose(search);
    return result;
}

int fail(const wchar_t* message, const wstring& detail = {}) {
    fwprintf(stderr, L"QALT: %ls %ls\n", message, detail.c_str());
    return 1;
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    wchar_t path[capacity];
    DWORD n = GetModuleFileNameW(nullptr, path, capacity);
    if (!n || n >= capacity) return fail(L"Cannot locate QALT.exe");
    const auto dir = parent(path);
    const auto root = exists(dir + L"\\src\\server.py") ? dir : parent(dir);
    auto venv = find_venv(root);
    wstring home;
    if (venv.empty()) {
        n = SearchPathW(env(L"PATH").c_str(), L"python.exe", nullptr, capacity, path, nullptr);
        if (!n || n >= capacity) return fail(L"Set QALT_VENV or add Python to PATH.");
        home = parent(path);
        // PATH may itself point at an activated venv's Scripts directory.
        if (exists(parent(home) + L"\\pyvenv.cfg")) venv = parent(home);
    }
    if (!venv.empty()) {
        home = read_home(venv);
        if (home.empty()) return fail(L"Missing home in", venv + L"\\pyvenv.cfg");
        if (!SetEnvironmentVariableW(L"VIRTUAL_ENV", venv.c_str()))
            return fail(L"Cannot set VIRTUAL_ENV");
    }

    const auto dll = find_runtime(home);
    if (dll.empty()) return fail(L"No versioned Python DLL in", home);
    const auto scripts = venv.empty() ? home : venv + L"\\Scripts";
    wstring python = scripts + L"\\python.exe";
    wstring search = home + L";" + env(L"PATH");
    if (!venv.empty()) search = scripts + L";" + search;
    // On Windows CPython also consults the process image for path initialization.
    // Use the same interpreter hint as the standard venv redirector.
    if (!SetEnvironmentVariableW(L"PATH", search.c_str()) ||
        !SetEnvironmentVariableW(L"__PYVENV_LAUNCHER__", python.c_str()) ||
        (!GetEnvironmentVariableW(L"PYTHONUTF8", nullptr, 0) &&
         !SetEnvironmentVariableW(L"PYTHONUTF8", L"1")))
        return fail(L"Cannot configure Python environment");

    HMODULE runtime = LoadLibraryExW(dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!runtime) return fail(L"Cannot load", dll);
    using PyMain = int (__cdecl *)(int, wchar_t**);
    auto py_main = reinterpret_cast<PyMain>(GetProcAddress(runtime, "Py_Main"));
    if (!py_main) return fail(L"Missing Py_Main in", dll);

    std::vector<wchar_t*> args(argv, argv + argc + 1);
    args[0] = &python[0];
    return py_main(argc, args.data());
}
