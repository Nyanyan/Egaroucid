// SPDX-License-Identifier: GPL-3.0-or-later
#include <atomic>
#include <cassert>
#include <sstream>
#include <thread>
#include <vector>
#include "../../gui/function/log_buffer.hpp"

int main() {
    std::stringbuf original;
    std::ostream stream(&original);
    {
        Gui_log_buffer log(stream);
        std::string line;
        stream << "old\nlast\npar";
        assert(log.take_line(line) && line == "last");
        assert(!log.take_line(line));
        stream << "tial" << std::endl;
        assert(log.take_line(line) && line == "partial");

        std::atomic<int> remaining{4};
        std::vector<std::thread> writers;
        for (int i = 0; i < 4; ++i) {
            writers.emplace_back([&, i] {
                const std::string message = std::string(128, 'a' + i) + '\n';
                for (int n = 0; n < 10000; ++n) log.sputn(message.data(), message.size());
                --remaining;
            });
        }
        do {
            if (log.take_line(line)) {
                assert(line.size() == 128 && line.find_first_not_of(line.front()) == std::string::npos);
            }
        } while (remaining != 0);
        for (auto& writer : writers) writer.join();
        stream << "done\n";
        assert(log.take_line(line) && line == "done");
    }
    assert(stream.rdbuf() == &original);
    stream << "restored";
    assert(original.str() == "restored");
}
