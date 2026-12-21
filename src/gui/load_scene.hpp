/*
    Egaroucid Project

    @file load.hpp
        Loading scene
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <atomic>
#include <iostream>
#include <future>
#include "./../engine/engine_all.hpp"
#include "function/function_all.hpp"

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/mach.h>

struct MacMemoryStatusEx {
    uint64_t totalPhysicalMemory;
    uint64_t freeMemory;
    uint64_t usedMemory;
    uint64_t activeMemory;
    uint64_t inactiveMemory;
    uint64_t wiredMemory;

    MacMemoryStatusEx() {
        totalPhysicalMemory = 0;
        freeMemory = 0;
        usedMemory = 0;
        activeMemory = 0;
        inactiveMemory = 0;
        wiredMemory = 0;
    }

    void updateMemoryStatus() {
        size_t length = sizeof(totalPhysicalMemory);
        sysctlbyname("hw.memsize", &totalPhysicalMemory, &length, nullptr, 0);
        
        mach_msg_type_number_t count = HOST_VM_INFO_COUNT;
        vm_statistics64_data_t vm_stat;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO, (host_info64_t)&vm_stat, &count) == KERN_SUCCESS) {
            freeMemory = vm_stat.free_count * vm_page_size;
            activeMemory = vm_stat.active_count * vm_page_size;
            inactiveMemory = vm_stat.inactive_count * vm_page_size;
            wiredMemory = vm_stat.wire_count * vm_page_size;
            usedMemory = (activeMemory + inactiveMemory + wiredMemory);
        }
    }
};
#elif defined(_WIN32)
#include <windows.h>
#include <shlwapi.h>
#else // Linux
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/sysinfo.h>

struct LinuxMemoryStatusEx {
    uint64_t totalPhysicalMemory;
    uint64_t freeMemory;
    uint64_t usedMemory;
    uint64_t buffersMemory;
    uint64_t cachedMemory;

    LinuxMemoryStatusEx() {
        totalPhysicalMemory = 0;
        freeMemory = 0;
        usedMemory = 0;
        buffersMemory = 0;
        cachedMemory = 0;
    }

    bool updateMemoryStatus() {
        totalPhysicalMemory = 0;
        freeMemory = 0;
        usedMemory = 0;
        buffersMemory = 0;
        cachedMemory = 0;

        bool has_total = false;
        bool has_free = false;
        bool has_available = false;
        uint64_t available_memory = 0;

        std::ifstream meminfo("/proc/meminfo");
        if (meminfo) {
            std::string line;
            while (std::getline(meminfo, line)) {
                std::istringstream iss(line);
                std::string key;
                std::string unit;
                uint64_t value_kb = 0;
                if (!(iss >> key >> value_kb >> unit) || unit != "kB") {
                    continue;
                }
                const uint64_t value_bytes = value_kb * 1024ULL;
                if (key == "MemTotal:") {
                    totalPhysicalMemory = value_bytes;
                    has_total = true;
                } else if (key == "MemFree:") {
                    freeMemory = value_bytes;
                    has_free = true;
                } else if (key == "MemAvailable:") {
                    available_memory = value_bytes;
                    has_available = true;
                } else if (key == "Buffers:") {
                    buffersMemory = value_bytes;
                } else if (key == "Cached:") {
                    cachedMemory = value_bytes;
                }
            }
            if (has_total && (has_free || has_available)) {
                if (has_available) {
                    freeMemory = available_memory;
                }
                if (totalPhysicalMemory > freeMemory) {
                    usedMemory = totalPhysicalMemory - freeMemory;
                }
                return true;
            }
        }

        struct sysinfo info {};
        if (sysinfo(&info) == 0) {
            const uint64_t mem_unit = static_cast<uint64_t>(info.mem_unit);
            totalPhysicalMemory = static_cast<uint64_t>(info.totalram) * mem_unit;
            freeMemory = static_cast<uint64_t>(info.freeram) * mem_unit;
            if (totalPhysicalMemory > freeMemory) {
                usedMemory = totalPhysicalMemory - freeMemory;
            }
            return (totalPhysicalMemory > 0);
        }

        return false;
    }
};
#endif


void init_shortcut_keys(const Directories* directories) {
    String file = U"{}shortcut_key.json"_fmt(Unicode::Widen(directories->appdata_dir));
    shortcut_keys.init(file, directories);
}

void init_shortcut_buttons(const Directories* directories) {
    String file = U"{}shortcut_button.json"_fmt(Unicode::Widen(directories->appdata_dir));
    shortcut_buttons.init(file);
}

void init_mouse_additional_buttons(const Directories* directories) {
    String file = U"{}mouse_additional_button.json"_fmt(Unicode::Widen(directories->appdata_dir));
    mouse_additional_buttons.init(file);
}

int check_update(const Directories* directories, String *new_version) {
    const FilePath version_save_path = U"{}version.txt"_fmt(Unicode::Widen(directories->appdata_dir));
    AsyncHTTPTask task = SimpleHTTP::SaveAsync(VERSION_URL, version_save_path);
    uint64_t strt = tim();
    while (tim() - strt < 1000) { // timeout 1000 ms
        if (task.isReady()) {
            if (task.getResponse().isOK()) {
                TextReader reader(version_save_path);
                if (reader) {
                    reader.readLine(*new_version);
                    if (EGAROUCID_NUM_VERSION != *new_version) { // new version found
                        return UPDATE_CHECK_UPDATE_FOUND;
                    } else {
                        return UPDATE_CHECK_ALREADY_UPDATED; // already latest
                    }
                }
            }
        }
    }
    if (task.getStatus() != HTTPAsyncStatus::Succeeded) { // cancel task
        task.cancel();
    }
    return UPDATE_CHECK_FAILED; // update check failed
}

// Siv3D creates mipmaps on the same graphics context used for drawing glyphs.
// Finish creating textures on the scene thread before starting the worker.
int init_gui_textures(Resources* resources) {
    // texture
    std::cerr << "loading textures (2)" << std::endl;
    Texture checkbox(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/checked.png"), TextureDesc::Mipped);
    Texture unchecked(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/unchecked.png"), TextureDesc::Mipped);
    Texture laser_pointer(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/laser_pointer.png"), TextureDesc::Mipped);
    Texture cross(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/cross.png"), TextureDesc::Mipped);
    Texture flip_horizontal(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/flip_horizontal.png"), TextureDesc::Mipped);
    Texture flip_vertical(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/flip_vertical.png"), TextureDesc::Mipped);
    Texture rotate_cw(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/rotate_cw.png"), TextureDesc::Mipped);
    Texture rotate_ccw(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/rotate_ccw.png"), TextureDesc::Mipped);
    Texture rotate_180_tex(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/rotate_180.png"), TextureDesc::Mipped);
    Texture mirror_white_line(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/mirror_white_line.png"), TextureDesc::Mipped);
    Texture mirror_black_line(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/mirror_black_line.png"), TextureDesc::Mipped);
    Texture check(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/check.png"), TextureDesc::Mipped);
    Texture folder(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/folder.png"), TextureDesc::Mipped);
    Texture arrow_left(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/arrow_left.png"), TextureDesc::Mipped);
    Texture pencil(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/img/pencil.png"), TextureDesc::Mipped);
    if (checkbox.isEmpty() || unchecked.isEmpty() || laser_pointer.isEmpty() || cross.isEmpty() ||
        flip_horizontal.isEmpty() || flip_vertical.isEmpty() || rotate_cw.isEmpty() || rotate_ccw.isEmpty() ||
        rotate_180_tex.isEmpty() || mirror_white_line.isEmpty() || mirror_black_line.isEmpty() ||
        check.isEmpty() || folder.isEmpty() || arrow_left.isEmpty() || pencil.isEmpty()
    ) {
        return ERR_LOAD_TEXTURE_NOT_LOADED;
    }
    resources->checkbox = checkbox;
    resources->unchecked = unchecked;
    resources->laser_pointer = laser_pointer;
    resources->cross = cross;
    resources->flip_horizontal = flip_horizontal;
    resources->flip_vertical = flip_vertical;
    resources->rotate_cw = rotate_cw;
    resources->rotate_ccw = rotate_ccw;
    resources->rotate_180 = rotate_180_tex;
    resources->mirror_white_line = mirror_white_line;
    resources->mirror_black_line = mirror_black_line;
    resources->check = check;
    resources->folder = folder;
    resources->arrow_left = arrow_left;
    resources->pencil = pencil;

    // language image
    std::cerr << "loading language images" << std::endl;
    std::vector<Texture> lang_img;
    for (int i = 0; i < (int)resources->language_names.size(); ++i) {
        Texture limg(Unicode::Widen(EXE_DIRECTORY_PATH + "resources/languages/" + resources->language_names[i] + ".png"), TextureDesc::Mipped);
        if (limg.isEmpty()) {
            return ERR_LOAD_TEXTURE_NOT_LOADED;
        }
        lang_img.emplace_back(limg);
    }
    resources->lang_img = lang_img;
    return ERR_OK;
}

int init_resources_load(const Settings* settings, const std::atomic_bool* stop_loading) {
    if (*stop_loading) {
        return ERR_LOAD_TERMINATED;
    }

    // opening
    std::cerr << "loading openings" << std::endl;
    if (!opening_init(settings->lang_name)) {
        std::cerr << "opening file not found. use alternative opening file" << std::endl;
        if (!opening_init(DEFAULT_OPENING_LANG_NAME)) {
            std::cerr << "opening file not found" << std::endl;
            return ERR_LOAD_OPENING_NOT_LOADED;
        }
    }

    if (*stop_loading) {
        return ERR_LOAD_TERMINATED;
    }

    // license
    std::cerr << "loading license" << std::endl;
    TextReader reader{Unicode::Widen(EXE_DIRECTORY_PATH + "LICENSE")};
    if (not reader) {
        return ERR_LOAD_LICENSE_FILE_NOT_LOADED;
    }
    String copyright = Unicode::Widen("(C) " + (std::string)EGAROUCID_DATE + " " + (std::string)EGAROUCID_AUTHOR);
    String license = reader.readAll();
    LicenseManager::AddLicense({
        .title = U"Egaroucid",
        .copyright = copyright,
        .text = license
    });

    return ERR_OK;
}

int init_search_engine(Settings* settings, const Directories* directories) {
#if USE_PATTERN_EVAL_AUTO
    pattern_eval_cpu::initialize();
#endif
    thread_pool.resize(settings->n_threads - 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::cerr << "there are " << thread_pool.size() << " additional threads" << std::endl;
    bit_init();
    mobility_init();
    flip_init();
    last_flip_init();
    endsearch_init();
#if USE_MPC_PRE_CALCULATION
    mpc_init();
#endif
    move_ordering_init();
    bool has_memory_info = true;
#if defined(_WIN32)
    MEMORYSTATUSEX msex = { sizeof(MEMORYSTATUSEX) };
    GlobalMemoryStatusEx( &msex );
    double free_mb = (double)msex.ullAvailPhys / 1024 / 1024;
#elif defined(__APPLE__)
    MacMemoryStatusEx msex;
    msex.updateMemoryStatus();
    double free_mb = static_cast<double>(msex.freeMemory) / 1024 / 1024;
#else // Linux
    LinuxMemoryStatusEx msex;
    has_memory_info = msex.updateMemoryStatus();
    double free_mb = static_cast<double>(msex.freeMemory) / 1024 / 1024;
#endif
    double size_mb = (double)sizeof(Hash_node) / 1024 / 1024 * hash_sizes[MAX_HASH_LEVEL];
    if (has_memory_info) {
        std::cerr << "memory " << free_mb << " " << size_mb << std::endl;
        while (free_mb <= size_mb && MAX_HASH_LEVEL > 26) {
            --MAX_HASH_LEVEL;
            size_mb = (double)sizeof(Hash_node) / 1024 / 1024 * hash_sizes[MAX_HASH_LEVEL];
        }
    } else {
        std::cerr << "memory info unavailable on Linux. skip hash-level auto clamp" << std::endl;
    }
    settings->hash_level = std::min(settings->hash_level, MAX_HASH_LEVEL);
    std::cerr << "max hash level " << MAX_HASH_LEVEL << std::endl;
#if USE_CHANGEABLE_HASH_LEVEL
    if (!hash_resize(DEFAULT_HASH_LEVEL, settings->hash_level, true)) {
        std::cerr << "hash resize failed. use default setting" << std::endl;
        settings->hash_level = DEFAULT_HASH_LEVEL;
    }
#else
    hash_tt_init(true);
#endif
    stability_init();
    if (!evaluate_init(directories->eval_file, directories->eval_mo_end_file, true)) {
        return ERR_LOAD_EVAL_FILE_NOT_IMPORTED;
    }
    return ERR_OK;
}

int init_ai(Settings* settings, const Directories* directories, const std::atomic_bool* stop_loading) {
    const int code = init_search_engine(settings, directories);
    if (code != ERR_OK) return code;
    if (*stop_loading) return ERR_LOAD_TERMINATED;
    xot_init(EXE_DIRECTORY_PATH + "resources/xot", true);
#ifndef NO_BOOK
    if (!book_init(settings->book_file, true, stop_loading)) {
        return ERR_LOAD_BOOK_FILE_NOT_IMPORTED;
    }
    std::string ext = get_extension(settings->book_file);
    if (ext == "egbk") {
        settings->book_file += "2"; // force book version 3
        book.save_egbk3(settings->book_file, settings->book_file + ".bak");
    } else if (ext == "egbk2") {
        settings->book_file[settings->book_file.size() - 1] = '3'; // force book version 3
        book.save_egbk3(settings->book_file, settings->book_file + ".bak");
    }
#endif
    return ERR_OK;
}

String get_forced_openings_folder_state_path(const std::string& forced_openings_dir, const std::string& relative_path) {
    String base = Unicode::Widen(forced_openings_dir) + U"/";
    if (!relative_path.empty()) {
        base += Unicode::Widen(relative_path);
        if (base.size() && base.back() != U'/') {
            base += U"/";
        }
    }
    return base + U"folder_state.json";
}

bool load_forced_openings_folder_enabled_state(const std::string& forced_openings_dir, const std::string& relative_path) {
    if (relative_path.empty()) {
        return true;
    }
    String config_path = get_forced_openings_folder_state_path(forced_openings_dir, relative_path);
    if (!FileSystem::Exists(config_path)) {
        return true;
    }
    TextReader reader(config_path);
    if (!reader) {
        return true;
    }
    String line;
    if (!reader.readLine(line)) {
        return true;
    }
    line = line.trimmed();
    if (line == U"0") {
        return false;
    }
    return ParseOr<bool>(line, true);
}

double load_forced_openings_folder_weight(const std::string& forced_openings_dir, const std::string& relative_path) {
    if (relative_path.empty()) {
        return 1.0;
    }
    String config_path = get_forced_openings_folder_state_path(forced_openings_dir, relative_path);
    if (!FileSystem::Exists(config_path)) {
        return 1.0;
    }
    TextReader reader(config_path);
    if (!reader) {
        return 1.0;
    }
    String line1, line2;
    if (!reader.readLine(line1)) {
        return 1.0;
    }
    if (!reader.readLine(line2)) {
        return 1.0;
    }
    return ParseOr<double>(line2.trimmed(), 1.0);
}

bool is_forced_openings_folder_effectively_enabled(const std::string& forced_openings_dir, const std::string& relative_path) {
    if (relative_path.empty()) {
        return true;
    }
    std::string path_check;
    for (size_t i = 0; i < relative_path.size(); ++i) {
        path_check += relative_path[i];
        if (relative_path[i] == '/' || i == relative_path.size() - 1) {
            std::string check_path = path_check;
            if (!check_path.empty() && check_path.back() == '/') {
                check_path.pop_back();
            }
            if (!load_forced_openings_folder_enabled_state(forced_openings_dir, check_path)) {
                return false;
            }
        }
    }
    return true;
}

double calculate_forced_openings_cumulative_folder_weight(const std::string& forced_openings_dir, const std::string& relative_path) {
    if (relative_path.empty()) {
        return 1.0;
    }
    double cumulative_weight = 1.0;
    std::string current_parent;
    std::string path_check;
    for (size_t i = 0; i < relative_path.size(); ++i) {
        path_check += relative_path[i];
        if (relative_path[i] == '/' || i == relative_path.size() - 1) {
            std::string check_path = path_check;
            if (!check_path.empty() && check_path.back() == '/') {
                check_path.pop_back();
            }
            double folder_weight = load_forced_openings_folder_weight(forced_openings_dir, check_path);
            double siblings_weight_sum = 0.0;
            std::vector<String> siblings = enumerate_subdirectories_generic(forced_openings_dir, current_parent);
            for (const auto& sibling : siblings) {
                std::string sibling_path = current_parent;
                if (!sibling_path.empty()) {
                    sibling_path += "/";
                }
                sibling_path += sibling.narrow();
                siblings_weight_sum += load_forced_openings_folder_weight(forced_openings_dir, sibling_path);
            }
            if (siblings_weight_sum > 0.0) {
                cumulative_weight *= (folder_weight / siblings_weight_sum);
            }
            if (relative_path[i] == '/') {
                current_parent = check_path;
            }
        }
    }
    return cumulative_weight;
}

void load_openings_recursive_from_summary(
    Forced_openings* forced_openings,
    const std::string& forced_openings_dir,
    const std::string& folder_path
) {
    if (!is_forced_openings_folder_effectively_enabled(forced_openings_dir, folder_path)) {
        return;
    }
    double cumulative_folder_weight = calculate_forced_openings_cumulative_folder_weight(forced_openings_dir, folder_path);

    String base = Unicode::Widen(forced_openings_dir) + U"/";
    if (!folder_path.empty()) {
        base += Unicode::Widen(folder_path) + U"/";
    }
    const CSV csv{ base + U"summary.csv" };
    if (csv) {
        for (size_t row = 0; row < csv.rows(); ++row) {
            if (csv[row].size() >= 2) {
                String transcript = csv[row][0];
                double opening_weight = ParseOr<double>(csv[row][1], 1.0);
                bool enabled = (csv[row].size() >= 3) ? ParseOr<bool>(csv[row][2], true) : true;
                if (enabled) {
                    double final_weight = opening_weight * cumulative_folder_weight;
                    forced_openings->openings.emplace_back(std::make_pair(transcript.narrow(), final_weight));
                }
            }
        }
    }

    std::vector<String> folders = enumerate_subdirectories_generic(forced_openings_dir, folder_path);
    for (const auto& folder : folders) {
        std::string next_path = folder_path;
        if (!next_path.empty()) {
            next_path += "/";
        }
        next_path += folder.narrow();
        load_openings_recursive_from_summary(forced_openings, forced_openings_dir, next_path);
    }
}

bool has_hierarchical_forced_opening_files(const std::string& forced_openings_dir) {
    String base = Unicode::Widen(forced_openings_dir) + U"/";
    if (FileSystem::Exists(base + U"summary.csv")) {
        return true;
    }

    std::vector<std::string> stack{ "" };
    while (!stack.empty()) {
        std::string folder_path = stack.back();
        stack.pop_back();

        String folder_base = Unicode::Widen(forced_openings_dir) + U"/";
        if (!folder_path.empty()) {
            folder_base += Unicode::Widen(folder_path) + U"/";
        }
        if (FileSystem::Exists(folder_base + U"summary.csv") || FileSystem::Exists(folder_base + U"folder_state.json")) {
            return true;
        }

        std::vector<String> subfolders = enumerate_subdirectories_generic(forced_openings_dir, folder_path);
        for (const auto& subfolder : subfolders) {
            std::string next_path = folder_path;
            if (!next_path.empty()) {
                next_path += "/";
            }
            next_path += subfolder.narrow();
            stack.emplace_back(next_path);
        }
    }
    return false;
}

void load_openings_from_legacy_csv_files(Forced_openings* forced_openings, const std::string& forced_openings_dir) {
    String base_dir = Unicode::Widen(forced_openings_dir);
    String settings_path = base_dir + U"/settings.txt";

    std::unordered_map<String, bool> enabled_map;
    if (FileSystem::Exists(settings_path)) {
        TextReader reader(settings_path);
        if (reader) {
            String line;
            while (reader.readLine(line)) {
                auto parts = line.split(U'\t');
                if (parts.size() >= 2) {
                    String filename = parts[0];
                    bool enabled = ParseOr<bool>(parts[1], true);
                    enabled_map[filename] = enabled;
                }
            }
        }
    }

    Array<FilePath> list = FileSystem::DirectoryContents(base_dir);
    std::vector<String> csv_filenames;
    for (const auto& path : list) {
        if (FileSystem::IsFile(path) && path.ends_with(U".csv")) {
            String filename = FileSystem::FileName(path);
            csv_filenames.emplace_back(filename);
        }
    }
    std::sort(csv_filenames.begin(), csv_filenames.end());

    for (const auto& filename : csv_filenames) {
        bool enabled = enabled_map.count(filename) ? enabled_map[filename] : true;
        if (enabled) {
            String csv_path = base_dir + U"/" + filename;
            const CSV csv{ csv_path };
            if (csv) {
                for (size_t row = 0; row < csv.rows(); ++row) {
                    if (csv[row].size() >= 2) {
                        String transcript = csv[row][0];
                        double weight = ParseOr<double>(csv[row][1], 1.0);
                        forced_openings->openings.emplace_back(std::make_pair(transcript.narrow(), weight));
                    }
                }
            }
        }
    }
}

// Helper function to load openings from forced_openings directory
void load_openings_from_csv_files(Forced_openings* forced_openings, const std::string& forced_openings_dir) {
    if (has_hierarchical_forced_opening_files(forced_openings_dir)) {
        load_openings_recursive_from_summary(forced_openings, forced_openings_dir, "");
    } else {
        load_openings_from_legacy_csv_files(forced_openings, forced_openings_dir);
    }
}

int load_app(Directories* directories, Resources* resources, Settings* settings, Forced_openings *forced_openings, Menu_elements *menu_elements, std::atomic_bool* update_found, const std::atomic_bool* stop_loading) {
    // auto update check
    if (settings->auto_update_check) {
        String new_version;
        if (check_update(directories, &new_version) == UPDATE_CHECK_UPDATE_FOUND) {
            *update_found = true;
        }
    }
    // resources
    int code = init_resources_load(settings, stop_loading);
    if (code == ERR_OK) { // when resources initialized
        if (*stop_loading) return ERR_LOAD_TERMINATED;
        // shortcut keys
        init_shortcut_keys(directories);
        // shortcut buttons
        init_shortcut_buttons(directories);
        // mouse additional buttons
        init_mouse_additional_buttons(directories);
        // settings -> menu elements
        menu_elements->init(settings, resources);
        // AI
        if (*stop_loading) return ERR_LOAD_TERMINATED;
        code = init_ai(settings, directories, stop_loading);
        if (*stop_loading) return ERR_LOAD_TERMINATED;
        // forced openings for AI
        std::string forced_openings_dir = directories->document_dir + "/forced_openings";
        String forced_openings_dir_wide = Unicode::Widen(forced_openings_dir);
        
        // Create forced_openings directory if it doesn't exist
        if (!FileSystem::Exists(forced_openings_dir_wide)) {
            FileSystem::CreateDirectories(forced_openings_dir_wide);
        }
        
        // Migrate from old forced_openings.txt in appdata to default.csv in document directory
        std::string old_forced_openings_file = directories->appdata_dir + "/forced_openings.txt";
        String old_file_wide = Unicode::Widen(old_forced_openings_file);
        String new_csv_path = forced_openings_dir_wide + U"/summary.csv";
        
        if (FileSystem::Exists(old_file_wide)) {
            // Migrate old format to new CSV format (summary.csv) in document directory
            std::ifstream ifs(old_forced_openings_file);
            if (ifs) {
                CSV csv;
                // Load existing CSV if it exists (append mode)
                if (FileSystem::Exists(new_csv_path)) {
                    csv = CSV(new_csv_path);
                }
                
                std::string line;
                while (std::getline(ifs, line)) {
                    std::istringstream iss(line);
                    std::string transcript, weight_str;
                    iss >> transcript >> weight_str;
                    double weight;
                    try {
                        weight = stoi(weight_str);
                        if (is_valid_transcript(transcript)) {
                            csv.write(Unicode::Widen(transcript));
                            csv.write(Format(weight));
                            csv.write(Format(true));
                            csv.newLine();
                        }
                    } catch (const std::exception& e) {
                        // Skip invalid lines
                    }
                }
                csv.save(new_csv_path);
                ifs.close();
            }
            // Delete old file after migration
            FileSystem::Remove(old_file_wide);
            std::cerr << "Migrated forced_openings.txt from appdata to summary.csv in document directory" << std::endl;
        }
        
        // Load openings from CSV files
        forced_openings->openings.clear();
        load_openings_from_csv_files(forced_openings, forced_openings_dir);
        forced_openings->init();
    }
    return code;
}

class Load : public App::Scene {
private:
    bool load_failed;
    int load_code;
    String tips;
    std::atomic_bool update_found{false};
    Button skip_button;
    Button update_button;
#ifndef NO_BOOK
    Button book_ignore_button;
#endif
    std::atomic_bool stop_loading{false};
    std::future<int> load_future;

    void cancel_loading() {
        stop_loading = true;
        if (load_future.valid()) {
            load_future.get();
        }
    }

public:
    Load(const InitData& init) : IScene{ init } {
        // set_scene_ime_enabled(false); // important for enabling IME after loading
        skip_button.init(GO_BACK_BUTTON_BACK_SX, GO_BACK_BUTTON_SY, GO_BACK_BUTTON_WIDTH, GO_BACK_BUTTON_HEIGHT, GO_BACK_BUTTON_RADIUS, language.get("help", "skip"), 25, getData().fonts.font, getData().colors.white, getData().colors.black);
        update_button.init(GO_BACK_BUTTON_GO_SX, GO_BACK_BUTTON_SY, GO_BACK_BUTTON_WIDTH, GO_BACK_BUTTON_HEIGHT, GO_BACK_BUTTON_RADIUS, language.get("help", "download"), 25, getData().fonts.font, getData().colors.white, getData().colors.black);
#ifndef NO_BOOK
        book_ignore_button.init(BACK_BUTTON_SX, BACK_BUTTON_SY, BACK_BUTTON_WIDTH, BACK_BUTTON_HEIGHT, BACK_BUTTON_RADIUS, language.get("loading", "launch"), 25, getData().fonts.font, getData().colors.white, getData().colors.black);
#endif
        tips = language.get_random("tips", "tips");
        load_code = init_gui_textures(&getData().resources);
        load_failed = load_code != ERR_OK;
        if (!load_failed) {
            load_future = std::async(std::launch::async, load_app, &getData().directories, &getData().resources, &getData().settings, &getData().forced_openings, &getData().menu_elements, &update_found, &stop_loading);
        }
    }

    void update() override {
        if (System::GetUserActions() & UserAction::CloseButtonClicked) {
            cancel_loading();
            changeScene(U"Close", SCENE_FADE_TIME);
            return;
        }
        Scene::SetBackground(getData().colors.green);
        if (update_found) {
            const int icon_width = (LEFT_RIGHT - LEFT_LEFT) / 2;
            getData().resources.icon.scaled((double)icon_width / getData().resources.icon.width()).draw(X_CENTER - icon_width / 2, 20);
            getData().resources.logo.scaled((double)icon_width / getData().resources.logo.width()).draw(X_CENTER - icon_width / 2, 20 + icon_width);
            int sy = 20 + icon_width + 50;
            getData().fonts.font(language.get("help", "new_version_available")).draw(25, Arg::topCenter(X_CENTER, sy), getData().colors.white);
            sy += 35;
            getData().fonts.font(language.get("help", "download?")).draw(25, Arg::topCenter(X_CENTER, sy), getData().colors.white);
            skip_button.draw();
            update_button.draw();
            if (skip_button.clicked() || KeyEscape.down()) {
                update_found = false;
            }
            if (update_button.clicked() || KeyEnter.down()) {
                if (language.get("lang_name") == U"日本語") {
                    System::LaunchBrowser(U"https://www.egaroucid.nyanyan.dev/ja/download/");
                } else {
                    System::LaunchBrowser(U"https://www.egaroucid.nyanyan.dev/en/download/");
                }
                cancel_loading();
                changeScene(U"Close", SCENE_FADE_TIME);
                return;
            }
        } else {
            const int icon_width = (LEFT_RIGHT - LEFT_LEFT);
            getData().resources.icon.scaled((double)icon_width / getData().resources.icon.width()).draw(LEFT_LEFT, Y_CENTER - icon_width / 2);
            getData().resources.logo.scaled((double)icon_width * 0.8 / getData().resources.logo.width()).draw(RIGHT_LEFT, Y_CENTER - 40);
            if (load_future.valid()) {
                if (load_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                    load_code = load_future.get();
                    if (load_code == ERR_OK) {
                        std::cerr << "loaded" << std::endl;
                        getData().window_state.loading = false;
                        // changeScene(U"Main_scene", SCENE_FADE_TIME);
                        changeScene(U"Main_scene", 0);
                    } else {
                        load_failed = true;
                    }
                }
            }
            if (load_failed) {
#ifndef NO_BOOK
                if (load_code == ERR_LOAD_BOOK_FILE_NOT_IMPORTED) {
                    getData().fonts.font(language.get("loading", "book_failed")).draw(20, RIGHT_LEFT, Y_CENTER + 50, getData().colors.white);
                    book_ignore_button.draw();
                    if (book_ignore_button.clicked()) {
                        std::cerr << "loaded" << std::endl;
                        getData().window_state.loading = false;
                        // changeScene(U"Main_scene", SCENE_FADE_TIME);
                        changeScene(U"Main_scene", 0);
                    }
                } else
#endif
                {
                    String err_str = language.get("loading", "load_failed") + U"\nERROR CODE: " + Format(load_code);
                    getData().fonts.font(err_str).draw(20, RIGHT_LEFT, Y_CENTER + 50, getData().colors.white);
                    if (System::GetUserActions() & UserAction::CloseButtonClicked) {
                        System::Exit();
                    }
                }
            } else {
                getData().fonts.font(language.get("loading", "loading")).draw(50, RIGHT_LEFT, Y_CENTER + 40, getData().colors.white);
                getData().fonts.font(language.get("tips", "do_you_know")).draw(20, RIGHT_LEFT, Y_CENTER + 110, getData().colors.white);
                getData().fonts.font(tips).draw(15, RIGHT_LEFT, Y_CENTER + 140, getData().colors.white);
            }
        }
    }

    void draw() const override {

    }
};
