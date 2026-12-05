/* Egaroucid Project: FlipSight operator input. GPL-3.0-or-later. */
#pragma once
#include <atomic>
#include <cerrno>
#include <future>
#include <string_view>
#include "flipsight_log.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <poll.h>
#include <unistd.h>
#endif

namespace flipsight {
class DisconnectInput {
    Event log;
    std::mutex request_mutex;
    std::atomic_bool requested{false};
    std::jthread file_reader, stdin_reader;
#ifdef _WIN32
    HANDLE read_thread = nullptr;
#endif

    void request(const char* source) {
        std::lock_guard lock(request_mutex);
        if (requested) return;
        log("disconnect_requested", {{"source", source}}, false);
        requested = true;
    }

    void read_commands(std::stop_token stop) {
#ifdef _WIN32
        HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
        if (!input || input == INVALID_HANDLE_VALUE) return;
#endif
        std::string line;
        bool too_long = false;
        while (!stop.stop_requested() && !requested) {
            char buffer[256];
#ifdef _WIN32
            DWORD count = 0;
            if (!ReadFile(input, buffer, sizeof(buffer), &count, nullptr) || !count) return;
#else
            pollfd input{STDIN_FILENO, POLLIN, 0};
            int ready = poll(&input, 1, 100);
            if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
            if (ready < 0 || !(input.revents & POLLIN)) return;
            auto count = read(STDIN_FILENO, buffer, sizeof(buffer));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) return;
#endif
            for (char c : std::string_view(buffer, count)) {
                if (c == '\n') {
                    auto first = line.find_first_not_of(" \t\r");
                    if (!too_long && first != std::string::npos &&
                            std::string_view(line).substr(first, line.find_last_not_of(" \t\r") - first + 1) == "fsdisconnect") {
                        if (!stop.stop_requested()) request("stdin");
                        return;
                    }
                    line.clear();
                    too_long = false;
                } else if (line.size() < 128) {
                    line += c;
                } else {
                    too_long = true;
                }
            }
        }
    }

public:
    DisconnectInput(const std::filesystem::path& request_file, const Event& logger) : log(logger) {
        file_reader = std::jthread([this, request_file](std::stop_token stop) {
            while (!stop.stop_requested() && !requested) {
                std::error_code error;
                if (std::filesystem::is_regular_file(std::filesystem::symlink_status(request_file, error)) &&
                        std::filesystem::remove(request_file, error)) {
                    request("file");
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
#ifdef _WIN32
        // Use a real Windows thread handle even if the C++ library uses a different native handle type.
        std::promise<HANDLE> handle;
        auto ready = handle.get_future();
        stdin_reader = std::jthread([this, handle = std::move(handle)](std::stop_token stop) mutable {
            HANDLE thread = nullptr;
            DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &thread, 0, FALSE, DUPLICATE_SAME_ACCESS);
            handle.set_value(thread);
            if (thread) read_commands(stop);
        });
        read_thread = ready.get();
#else
        stdin_reader = std::jthread([this](std::stop_token stop) { read_commands(stop); });
#endif
    }
    const std::atomic_bool& flag() const { return requested; }

    ~DisconnectInput() {
        file_reader.request_stop();
        stdin_reader.request_stop();
#ifdef _WIN32
        if (read_thread) {
            // Retry cancellation if the reader was between the stop check and ReadFile.
            do { CancelSynchronousIo(read_thread); }
            while (WaitForSingleObject(read_thread, 10) == WAIT_TIMEOUT);
            CloseHandle(read_thread);
        }
#endif
    }
};
} // namespace flipsight
