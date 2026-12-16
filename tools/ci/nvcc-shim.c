// Copyright (c) 2026 The Gravel Engine contributors
// SPDX-License-Identifier: MIT
//
// Stands in for nvcc.exe in the Windows builds on GitHub, where build.rs can only start a program that is an .exe:
// runs tools/ci/nvcc-cache.sh through Git Bash with the real nvcc and the arguments it was given, and returns its exit
// code (docs/spec/ci-cache.md). The real nvcc is the first line of the file beside this program with the same name and
// `.target` in place of `.exe`; Git Bash and the script come from GRAVEL_NVCC_CACHE_BASH and GRAVEL_NVCC_CACHE_SCRIPT.
// Built by the workflow with `cl /nologo /W4 /WX /O2 nvcc-shim.c`.
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

// The longest path or command line this shim handles, in UTF-16 units.
#define LIMIT 32768

// Returns the rest of the command line after the program's name, which ends at the first blank outside quotes (the
// rule of CommandLineToArgvW for the first argument, which knows no escapes).
static const wchar_t *arguments(const wchar_t *line) {
    int quoted = 0;
    for (; *line != L'\0'; line++) {
        if (*line == L'"') {
            quoted = !quoted;
            continue;
        }

        if (!quoted && (*line == L' ' || *line == L'\t')) {
            break;
        }
    }

    return line;
}

// Reads the first line of the `.target` file beside this program into `real`.
static int target(wchar_t *real) {
    static wchar_t path[LIMIT];
    DWORD length = GetModuleFileNameW(NULL, path, LIMIT);
    if (length < 5 || length >= LIMIT - 8 || _wcsicmp(path + length - 4, L".exe") != 0) {
        return 0;
    }

    wcscpy_s(path + length - 4, LIMIT - length + 4, L".target");
    FILE *file = NULL;
    if (_wfopen_s(&file, path, L"rb") != 0 || file == NULL) {
        return 0;
    }

    static char bytes[LIMIT];
    size_t read = fread(bytes, 1, sizeof bytes - 1, file);
    fclose(file);
    bytes[read] = '\0';
    bytes[strcspn(bytes, "\r\n")] = '\0';
    return MultiByteToWideChar(CP_UTF8, 0, bytes, -1, real, LIMIT) > 1;
}

int wmain(void) {
    static wchar_t real[LIMIT];
    static wchar_t bash[LIMIT];
    static wchar_t script[LIMIT];
    DWORD found = GetEnvironmentVariableW(L"GRAVEL_NVCC_CACHE_BASH", bash, LIMIT);
    int named = found > 0 && found < LIMIT;
    found = GetEnvironmentVariableW(L"GRAVEL_NVCC_CACHE_SCRIPT", script, LIMIT);
    named = named && found > 0 && found < LIMIT;
    if (!named || !target(real)) {
        fwprintf(stderr, L"nvcc-shim: GRAVEL_NVCC_CACHE_BASH, GRAVEL_NVCC_CACHE_SCRIPT or the .target file is missing\n");
        return 2;
    }

    static wchar_t line[LIMIT];
    int written = swprintf(line, LIMIT, L"\"%ls\" \"%ls\" \"%ls\"%ls", bash, script, real, arguments(GetCommandLineW()));
    if (written < 0) {
        fwprintf(stderr, L"nvcc-shim: the command line is too long\n");
        return 2;
    }

    // Git Bash would otherwise turn arguments that look like POSIX paths into Windows paths for nvcc.
    SetEnvironmentVariableW(L"MSYS_NO_PATHCONV", L"1");
    SetEnvironmentVariableW(L"MSYS2_ARG_CONV_EXCL", L"*");
    STARTUPINFOW startup;
    ZeroMemory(&startup, sizeof startup);
    startup.cb = sizeof startup;
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION process;
    if (!CreateProcessW(NULL, line, NULL, NULL, TRUE, 0, NULL, NULL, &startup, &process)) {
        fwprintf(stderr, L"nvcc-shim: cannot start %ls (error %lu)\n", bash, GetLastError());
        return 2;
    }

    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 2;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return (int)code;
}
