/*
    Egaroucid Project

    @file evaluate_cpu_dispatch.hpp
        CPU selection for x86 pattern evaluation
    @date 2026
    @license GPL-3.0-or-later
*/

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(_WIN32) || defined(__linux__)
#include <thread>
#ifdef _MSC_VER
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#ifdef _WIN32
#pragma push_macro("NOMINMAX")
#pragma push_macro("NOGDI")
#pragma push_macro("WIN32_LEAN_AND_MEAN")
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI // Avoid introducing Win32 RoundRect before the Siv3D headers are used.
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN // Leave the choice of Winsock version to the console headers.
#endif
#include <windows.h>
#pragma pop_macro("WIN32_LEAN_AND_MEAN")
#pragma pop_macro("NOGDI")
#pragma pop_macro("NOMINMAX")
#else
#include <sched.h>
#endif
#endif

namespace pattern_eval_cpu {

constexpr unsigned max_cpus = 64;
constexpr unsigned intel_atom = 0x20;
constexpr unsigned intel_core = 0x40;

struct Dispatch {
    uint64_t efficient_mask = 0;
    std::array<uint32_t, max_cpus> high_efficient_ids{};
    unsigned high_count = 0;
    unsigned efficient_count = 0;
    const char *status = "unsupported OS";

    bool uses_packed64(uint32_t id) const {
        if (id < 64) return (efficient_mask >> id) & 1;
        for (unsigned i = 0; i < high_count; ++i) {
            if (high_efficient_ids[i] == id) return true;
        }
        return false;
    }
};

inline bool supports_auto(const char *vendor, unsigned max_leaf, uint32_t leaf7_ecx, uint32_t leaf7_edx) {
    return std::string_view(vendor) == "GenuineIntel" && max_leaf >= 0x1a &&
           (leaf7_ecx & (1U << 22)) && (leaf7_edx & (1U << 15)); // RDPID and Hybrid
}

using CpuList = std::array<unsigned, max_cpus>;

template<class Pin, class Read>
inline Dispatch scan(const CpuList &cpus, unsigned count, unsigned groups, Pin pin, Read read) {
    if (groups != 1 || count == 0 || count > max_cpus) return {.status = "unsupported CPU affinity"};
    Dispatch result{.status = "Intel hybrid"};
    std::array<uint32_t, max_cpus> ids;
    for (unsigned i = 0; i < count; ++i) {
        if (!pin(cpus[i])) return {.status = "CPU affinity probe failed"};
        uint32_t id;
        const unsigned type = read(id);
        if (type != intel_atom && type != intel_core) return {.status = "unknown CPU core type"};
        for (unsigned j = 0; j < i; ++j) {
            if (ids[j] == id) return {.status = "duplicate RDPID"};
        }
        ids[i] = id;
        if (type == intel_atom) {
            ++result.efficient_count;
            if (id < 64) result.efficient_mask |= uint64_t{1} << id;
            else result.high_efficient_ids[result.high_count++] = id;
        }
    }
    return result;
}

#if defined(_WIN32) || defined(__linux__)
inline std::array<uint32_t, 4> cpuid(uint32_t leaf) {
#ifdef _MSC_VER
    int r[4];
    __cpuidex(r, int(leaf), 0);
    return {uint32_t(r[0]), uint32_t(r[1]), uint32_t(r[2]), uint32_t(r[3])};
#else
    std::array<uint32_t, 4> r;
    __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]);
    return r;
#endif
}

inline bool cpu_supports_auto() {
    const auto basic = cpuid(0);
    if (basic[0] < 0x1a) return false;
    const uint32_t vendor_words[3] = {basic[1], basic[3], basic[2]};
    char vendor[13]{};
    std::memcpy(vendor, vendor_words, sizeof(vendor_words));
    const auto features = cpuid(7);
    return supports_auto(vendor, basic[0], features[2], features[3]);
}

inline uint32_t read_rdpid() {
#ifdef _MSC_VER
    return _rdpid_u32();
#else
    uint32_t id;
    // RDPID EAX, also accepted with a pre-RDPID target such as -march=haswell.
    asm volatile(".byte 0xf3, 0x0f, 0xc7, 0xf8" : "=a"(id));
    return id;
#endif
}

inline unsigned identify(uint32_t &id) {
    if (!cpu_supports_auto()) return 0;
    const unsigned type = cpuid(0x1a)[0] >> 24;
    id = read_rdpid();
    return type;
}

// Run all affinity changes on a short-lived thread so any failure leaves the
// startup thread's affinity intact. The thread inherits the Linux CPU mask.
inline Dispatch probe_affinity() {
    CpuList cpus;
    unsigned count = 0;
#ifdef _WIN32
    const unsigned groups = GetActiveProcessorGroupCount();
    DWORD_PTR process, system;
    if (groups != 1 || !GetProcessAffinityMask(GetCurrentProcess(), &process, &system) || !process)
        return {.status = "unsupported CPU affinity"};
    for (unsigned cpu = 0; cpu < 8 * sizeof(process); ++cpu) {
        if (process & (DWORD_PTR{1} << cpu)) cpus[count++] = cpu;
    }
    const auto pin = [](unsigned cpu) {
        return SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu) &&
               GetCurrentProcessorNumber() == cpu;
    };
#else
    constexpr unsigned groups = 1;
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 || CPU_COUNT(&allowed) > max_cpus)
        return {.status = "unsupported CPU affinity"};
    for (unsigned cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &allowed)) cpus[count++] = cpu;
    }
    const auto pin = [](unsigned cpu) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu, &mask);
        return sched_setaffinity(0, sizeof(mask), &mask) == 0 && sched_getcpu() == int(cpu);
    };
#endif
    return scan(cpus, count, groups, pin, identify);
}
#endif

inline Dispatch detect() {
#if defined(_WIN32) || defined(__linux__)
    if (!cpu_supports_auto()) return {.status = "no Intel hybrid RDPID support"};
    Dispatch result;
    try {
        std::thread probe([&result] { result = probe_affinity(); });
        probe.join();
    } catch (...) {
        return {.status = "CPU probe thread unavailable"};
    }
    return result;
#else
    return {};
#endif
}

inline constinit std::atomic<const Dispatch *> active_dispatch{nullptr};

inline const Dispatch &initialize() {
    // Probing creates a thread, so defer it until engine initialization.
    // DLL initialization on Windows runs with the loader lock held.
    static const Dispatch dispatch = detect();
    active_dispatch.store(dispatch.efficient_count ? &dispatch : nullptr, std::memory_order_release);
    return dispatch;
}

inline bool use_packed64() {
#if defined(_WIN32) || defined(__linux__)
    const Dispatch *dispatch = active_dispatch.load(std::memory_order_acquire);
    return dispatch && dispatch->uses_packed64(read_rdpid());
#else
    return false;
#endif
}

} // namespace pattern_eval_cpu
