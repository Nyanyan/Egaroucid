/*
    Egaroucid Project
    @file log_buffer.hpp
    @license GPL-3.0-or-later
*/

#pragma once
#include <mutex>
#include <ostream>
#include <streambuf>
#include <string>

// No put area: both single characters and block writes go through the same lock.
class Gui_log_buffer final : public std::streambuf {
    std::mutex mutex;
    std::string partial;
    std::string latest;
    bool updated = false;
    std::ostream& stream;
    std::streambuf* original;

    std::streamsize xsputn(const char* data, std::streamsize count) override {
        std::lock_guard lock(mutex);
        for (std::streamsize i = 0; i < count; ++i) {
            if (data[i] == '\n') {
                latest.swap(partial);
                partial.clear();
                updated = true;
            } else if (partial.size() < 8192) {
                partial.push_back(data[i]);
            }
        }
        return count;
    }

    int_type overflow(int_type c) override {
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            const char ch = traits_type::to_char_type(c);
            xsputn(&ch, 1);
        }
        return traits_type::not_eof(c);
    }

public:
    explicit Gui_log_buffer(std::ostream& output) : stream(output), original(output.rdbuf(this)) {}

    ~Gui_log_buffer() override {
        stream.rdbuf(original);
    }

    bool take_line(std::string& line) {
        std::lock_guard lock(mutex);
        if (!updated) return false;
        line.swap(latest);
        updated = false;
        return true;
    }
};
