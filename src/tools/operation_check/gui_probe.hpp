/*
    Issue #652: opt-in checks inside the real GUI runtime.
    Included after gui_all.hpp. No OS input injection or private user data.
*/
#pragma once
#include <set>
#include <stdexcept>
#include <type_traits>
#include "../diagnostics/endgame_prediction_oracle.hpp"

namespace operation_check {

// Desktop tests drive the normal OS controls. This observer only records state;
// it never changes scenes, settings, game history, or input events.
inline bool desktop_observation_enabled = false;
inline String observed_scene;
inline String observed_status;
inline int observed_list_size = -1;
inline int observed_ready_details = -1;

#if SIV3D_PLATFORM(WINDOWS)
struct Mouse_message {
    ULONGLONG ticks;
    UINT message;
    int x, y;
    WPARAM flags;
};
inline std::mutex mouse_message_mutex;
inline std::vector<Mouse_message> mouse_messages;
inline void observe_mouse_message(HWND, UINT message, WPARAM flags, LPARAM position) {
    if (message != WM_LBUTTONDOWN && message != WM_LBUTTONUP &&
        !(message == WM_MOUSEMOVE && (flags & MK_LBUTTON))) return;
    std::lock_guard<std::mutex> lock(mouse_message_mutex);
    if (mouse_messages.size() < 4096) mouse_messages.push_back({GetTickCount64(), message,
        static_cast<short>(LOWORD(position)), static_cast<short>(HIWORD(position)), flags});
}

inline void write_mouse_trace(int frame) {
    std::vector<Mouse_message> messages;
    {
        std::lock_guard<std::mutex> lock(mouse_message_mutex);
        messages.swap(mouse_messages);
    }
    if (messages.empty() && !MouseL.down() && !MouseL.pressed() && !MouseL.up()) return;
    std::ofstream stream("desktop-mouse.tsv", std::ios::app);
    for (const auto& message : messages) {
        stream << "message\t" << frame << '\t' << message.ticks << '\t' << observed_scene.narrow()
            << '\t' << message.message << '\t' << message.x << '\t' << message.y << '\t' << message.flags << '\n';
    }
    const auto cursor = Cursor::Pos();
    stream << "frame\t" << frame << '\t' << GetTickCount64() << '\t' << observed_scene.narrow()
        << '\t' << cursor.x << '\t' << cursor.y << '\t' << MouseL.down() << '\t' << MouseL.pressed() << '\t' << MouseL.up() << '\n';
}
#endif

template<class SceneType>
class Observed_scene : public SceneType {
    String scene_name;
public:
    Observed_scene(const App::Scene::InitData& init) : SceneType(init), scene_name(init.state) {
        observed_scene = init.state;
        observed_status.clear();
        observed_list_size = observed_ready_details = -1;
    }
    void update() override {
        SceneType::update();
        if (observed_scene != scene_name) return;
#ifndef NO_BOOK
        if constexpr (std::is_same_v<SceneType, Import_book>) {
            observed_status = (this->book_deleting || this->book_importing || this->book_restoring) ? U"running" :
                this->done ? (this->failed ? U"failed" : U"done") : U"ready";
        } else if constexpr (std::is_same_v<SceneType, Merge_book>) {
            observed_status = this->imported ? (this->failed ? U"failed" : U"done") : this->importing ? U"running" : U"ready";
        } else if constexpr (std::is_same_v<SceneType, Enhance_book> || std::is_same_v<SceneType, Store_book> ||
            std::is_same_v<SceneType, Fix_book> || std::is_same_v<SceneType, Fix_book_edax> ||
            std::is_same_v<SceneType, Reduce_book> || std::is_same_v<SceneType, Leaf_recalculate_book> ||
            std::is_same_v<SceneType, N_lines_recalculate_book>) {
            observed_status = this->before_start ? U"ready" : this->done ? U"done" : U"running";
        } else
#endif
        if constexpr (std::is_same_v<SceneType, Update_check>) {
            observed_status = this->update_status == UPDATE_CHECK_NONE ? U"running" :
                this->update_status == UPDATE_CHECK_ALREADY_UPDATED ? U"already-latest" :
                this->update_status == UPDATE_CHECK_UPDATE_FOUND ? U"update-found" : U"failed";
        } else if constexpr (std::is_same_v<SceneType, Import_othello_quest>) {
            observed_status = this->list_loading ? U"loading-list" : this->status_message;
            observed_list_size = static_cast<int>(this->games.size());
            observed_ready_details = 0;
            for (const auto& game : this->games) {
                if (game.detail_state == SceneType::Detail_state::Ready) ++observed_ready_details;
            }
        }
    }
};

class Observed_app : public App {
public:
    template<class SceneType>
    Observed_app& add(const String& name) {
        if (desktop_observation_enabled) App::add<Observed_scene<SceneType>>(name);
        else App::add<SceneType>(name);
        return *this;
    }
};

inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

#if SIV3D_PLATFORM(WINDOWS)
inline void check_image_file_clipboard(const String& path, bool expect_png) {
    Array<FilePath> copied;
    require(Clipboard::GetFilePaths(copied) && copied.size() == 1 &&
        FileSystem::FullPath(copied.front()) == FileSystem::FullPath(path), "Clipboard file path differs");
    const UINT png_format = RegisterClipboardFormatW(L"PNG");
    for (const UINT format : {static_cast<UINT>(CF_DIBV5), static_cast<UINT>(CF_DIB),
        static_cast<UINT>(CF_BITMAP), png_format}) {
        require((IsClipboardFormatAvailable(format) != FALSE) == expect_png, "Unexpected clipboard image formats");
    }
    require(!IsClipboardFormatAvailable(RegisterClipboardFormatW(L"image/svg+xml")), "Unexpected clipboard SVG data");
    require(OpenClipboard(static_cast<HWND>(Platform::Windows::Window::GetHWND())), "Could not read clipboard");
    struct Clipboard_close { ~Clipboard_close() { CloseClipboard(); } } close;
    // Check the raw Windows path before Siv3D normalizes its separators. Firefox
    // rejects CF_HDROP paths containing '/', even when PNG data is also present.
    const HDROP files = static_cast<HDROP>(GetClipboardData(CF_HDROP));
    require(files && DragQueryFileW(files, 0xFFFFFFFF, nullptr, 0) == 1, "Clipboard must contain one file");
    const UINT path_length = DragQueryFileW(files, 0, nullptr, 0);
    std::wstring native_path(path_length + 1, L'\0');
    require(DragQueryFileW(files, 0, native_path.data(), path_length + 1) == path_length,
        "Could not read raw clipboard file path");
    native_path.resize(path_length);
    require(native_path.find(L'/') == std::wstring::npos,
        "Clipboard file path contains forward slashes rejected by Firefox");
    require(native_path == FileSystem::NativePath(path), "Clipboard file path is not Windows-native");
    const HANDLE effect = GetClipboardData(RegisterClipboardFormatW(L"Preferred DropEffect"));
    const auto* value = effect ? static_cast<const DWORD*>(GlobalLock(effect)) : nullptr;
    const bool copy_effect = value && *value == DROPEFFECT_COPY;
    if (value) GlobalUnlock(effect);
    require(copy_effect, "Clipboard must copy, rather than move, the saved file");
    if (!expect_png) return;

    const Blob saved{path};
    const HANDLE png = GetClipboardData(png_format);
    const void* png_data = png ? GlobalLock(png) : nullptr;
    const bool png_matches = png_data && GlobalSize(png) >= saved.size() &&
        std::memcmp(png_data, saved.data(), saved.size()) == 0;
    if (png_data) GlobalUnlock(png);
    require(png_matches, "Clipboard PNG differs from the saved file");

    const Image image{path};
    require(!image.isEmpty(), "Saved clipboard PNG cannot be decoded");
    const HANDLE dib = GetClipboardData(CF_DIBV5);
    const auto* dib_data = dib ? static_cast<const unsigned char*>(GlobalLock(dib)) : nullptr;
    Blob bitmap;
    if (dib_data) {
        bitmap = Blob{dib_data, GlobalSize(dib)};
        GlobalUnlock(dib);
    }
    require(bitmap.size() >= sizeof(BITMAPV5HEADER) + image.size_bytes(), "Clipboard bitmap is truncated");
    BITMAPV5HEADER header;
    std::memcpy(&header, bitmap.data(), sizeof(header));
    require(header.bV5Size == sizeof(header) && header.bV5Width == image.width() &&
        header.bV5Height == -image.height() && header.bV5BitCount == 32 && header.bV5Planes == 1 &&
        header.bV5Compression == BI_BITFIELDS && header.bV5SizeImage == image.size_bytes() &&
        header.bV5RedMask == 0x00FF0000 && header.bV5GreenMask == 0x0000FF00 &&
        header.bV5BlueMask == 0x000000FF && header.bV5AlphaMask == 0xFF000000,
        "Clipboard bitmap header differs from the saved image");
    const auto* pixels = reinterpret_cast<const unsigned char*>(bitmap.data()) + sizeof(header);
    for (const Color& expected : image.asArray()) {
        const unsigned int alpha = expected.a;
        require(pixels[0] == (expected.b * alpha + 127) / 255 &&
            pixels[1] == (expected.g * alpha + 127) / 255 &&
            pixels[2] == (expected.r * alpha + 127) / 255 && pixels[3] == alpha,
            "Clipboard bitmap pixels/alpha differ from the saved image");
        pixels += 4;
    }
}
#endif

class Gui_probe {
    bool enabled = false;
    bool started = false;
    bool closing = false;
    bool capturing = false;
    int frames = 0;
    size_t scene_index = 0;
    String case_name;
    String token;
    JSON result;
    int desktop_frames = 0;
    const Array<String> scenes = {U"Main_scene", U"Import_text", U"Edit_board",
        U"Game_information_scene", U"Export_game", U"Board_image",
        U"Opening_setting", U"Shortcut_key_setting", U"Game_library"};

    void write_result(bool passed, const String& error = U"") {
        result[U"protocol"] = 1;
        result[U"case"] = case_name;
        result[U"token"] = token;
        result[U"version"] = EGAROUCID_VERSION;
        result[U"portable"] = GUI_PORTABLE_MODE;
        result[U"passed"] = passed;
        result[U"error"] = error;
        require(result.save(U"native-result.json"), "Could not save native result");
    }

    void finish(App& manager, bool passed, const String& error = U"") {
        write_result(passed, error);
        closing = true;
        // Use the normal shutdown path, including settings/profile/shortcut saves.
        require(manager.changeScene(U"Close", 0), "Could not enter Close scene");
    }

    static std::vector<History_elem> sample_history() {
        History_elem initial;
        bool failed = false;
        auto history = import_transcript_processing({initial}, initial, "f5d6c3d3", &failed);
        require(!failed && history.size() == 5, "Valid transcript import failed");
        return history;
    }

    bool is_prediction_case() const {
        return case_name == U"endgame-prediction" || case_name == U"endgame-prediction-hints" ||
            case_name == U"endgame-prediction-centered" || case_name == U"endgame-prediction-book" ||
            case_name == U"endgame-prediction-exhausted";
    }

    void check_case(Common_resources& data) {
        require(!data.resources.icon.isEmpty() && !data.resources.logo.isEmpty(), "Textures not loaded");
        require(!data.fonts.font.isEmpty(), "Font not loaded");
        require(data.history_elem.board.n_discs() == 4, "Initial board has wrong disc count");
        require(pop_count_ull(data.history_elem.board.get_legal()) == 4, "Initial legal moves differ");
        require(data.graph_resources.nodes[0].size() == 1, "Initial graph missing");
        result[U"language"] = Unicode::Widen(data.settings.lang_name);

        if (case_name == U"startup") {
            std::array<bool, N_SELECTIVITY_LEVEL> used{}, displayed{};
            for (int level = 1; level <= MAX_LEVEL; ++level) {
                for (int ply = 0; ply < 60; ++ply) {
                    bool mid;
                    int depth;
                    uint_fast8_t mpc;
                    get_level(level, ply, &mid, &depth, &mpc);
                    used[mpc] = true;
                    require(get_level_use_mpc(level, ply) == (mpc != MPC_100_LEVEL), "MPC usage differs from level");
                }
            }
            for (const auto &entry : graph_selectivities) {
                displayed[entry.mpc_level] = true;
            }
            require(displayed == used && displayed[MPC_100_LEVEL], "Graph legend differs from fixed levels");
            return;
        } else if (case_name == U"scenes") {
            return;
        } else if (is_prediction_case()) {
            bool failed = false;
            auto& history = data.graph_resources.nodes[0];
            const bool late = case_name == U"endgame-prediction-exhausted";
            const bool centered = case_name == U"endgame-prediction-centered";
            const bool book_labels = case_name == U"endgame-prediction-book";
            // Use prefixes with predictions crossing the corresponding labels.
            const int ply = late ? 50 : centered ? 40 : case_name == U"endgame-prediction-hints" ? 41 : 29;
            std::string transcript = "e6f4f3d6c4e7f5g3h3c5c6b5g4b7f7g2e8f8c7b4h1c8c3h4e3g5h6d7a4g7a7b2b6e2d3h2d1a6a1e1b8a5d8c2h5a8c1f2g8d2";
            transcript.resize(2 * ply);
            history = import_transcript_processing(history, data.history_elem, transcript, &failed);
            require(!failed && history.back().player == (ply % 2 ? WHITE : BLACK), "Invalid prediction fixture");
            data.history_elem = history.back();
            data.graph_resources.n_discs = data.history_elem.board.n_discs();
            data.menu_elements.show_endgame_prediction = true;
            data.menu_elements.show_last_move = true;
            data.menu_elements.show_legal = true;
            data.menu_elements.use_disc_hint = case_name == U"endgame-prediction-hints" || centered || book_labels;
            data.menu_elements.hint_colorize = centered || book_labels;
            data.menu_elements.show_hint_level = !centered;
            data.menu_elements.show_play_ordering = centered;
            data.menu_elements.play_ordering_transcript_format = false;
            data.menu_elements.show_opening_on_cell = false;
#ifndef NO_BOOK
            if (book_labels) {
                data.menu_elements.use_book = true;
                data.menu_elements.show_book_accuracy = true;
                data.menu_elements.use_umigame_value = true;
                data.menu_elements.umigame_value_depth = 60;
                // Equal-valued continuations give multi-digit umigame counts on both marker colors.
                auto add_lines = [&](auto& self, Board board, int depth, int score) -> void {
                    Book_elem entry;
                    entry.value = static_cast<int8_t>(score);
                    entry.level = 30;
                    entry.n_lines = 1234;
                    book.reg(board, entry);
                    if (!depth) return;
                    uint64_t moves = board.get_legal();
                    for (auto bit = first_bit(&moves); moves; bit = next_bit(&moves)) {
                        Flip flip;
                        calc_flip(&flip, &board, bit);
                        self(self, board.move_copy(&flip), depth - 1, -score);
                    }
                };
                Board root = data.history_elem.board;
                book.change(root, 2, 30);
                for (int bit : {COORD_B6, COORD_H5}) {
                    Flip flip;
                    calc_flip(&flip, &root, static_cast<uint_fast8_t>(bit));
                    add_lines(add_lines, root.move_copy(&flip), 4, -2);
                }
            }
#endif
        } else if (case_name == U"stable-discs" || case_name == U"stable-discs-rules") {
            // Reference fixtures from test_display_stability.cpp: an endgame
            // with flips back to the original color, and a seven-move rule proof.
            data.history_elem.board = case_name == U"stable-discs-rules" ?
                Board{0x0040000010800001ULL, 0x20081c0004139404ULL} :
                Board{0x7f0305474d7b7908ULL, 0x80fcfab8928486e7ULL};
            data.graph_resources.nodes[0] = {data.history_elem};
            data.menu_elements.show_stable_discs = true;
            data.menu_elements.show_last_move = false;
            data.menu_elements.show_last_flipped_discs = false;
            data.menu_elements.show_play_ordering = false;
        } else if (case_name == U"settings-defaults" || case_name == U"settings-invalid") {
            const auto& settings = data.settings;
            require(settings.board_image_mark == (case_name == U"settings-invalid" ? BOARD_IMAGE_MARK_MAX : 0), "Mark default/clamp differs");
            require(settings.board_image_coordinate == 0 && settings.board_image_color == 0, "Coordinate/color default differs");
            require(settings.board_image_outer_frame_color == (case_name == U"settings-invalid" ? 1 : 0), "Frame default/clamp differs");
            require(settings.board_image_format == (case_name == U"settings-invalid" ? BOARD_IMAGE_FORMAT_PDF : BOARD_IMAGE_FORMAT_PNG),
                "Image format default/clamp differs");
        } else if (case_name == U"settings-restored") {
            require(data.menu_elements.show_endgame_prediction, "Restart lost endgame prediction setting");
            require(data.settings.board_image_mark == BOARD_IMAGE_FLIP && data.settings.board_image_coordinate == 1 &&
                data.settings.board_image_color == 1 && data.settings.board_image_outer_frame_color == 1 &&
                data.settings.board_image_format == BOARD_IMAGE_FORMAT_PDF,
                "Restart did not restore editor settings");
            require(!data.menu_elements.show_legal && data.menu_elements.timer_time_limit_min == 7,
                "Restart did not restore display settings");
        } else if (case_name == U"settings") {
            require(!data.menu_elements.show_endgame_prediction, "Prediction should default to off");
            data.menu_elements.show_endgame_prediction = true;
            data.settings.board_image_mark = BOARD_IMAGE_FLIP;
            data.settings.board_image_coordinate = 1;
            data.settings.board_image_color = 1;
            data.settings.board_image_outer_frame_color = 1;
            data.settings.board_image_format = BOARD_IMAGE_FORMAT_PDF;
            data.menu_elements.show_legal = false;
            data.menu_elements.timer_time_limit_min = 7;
            save_app_data(data.menu_elements, &data.settings, data.directories,
                data.user_settings, data.book_information, data.window_state);
            Settings loaded;
            init_settings(&data.directories, &data.resources, &loaded);
            require(loaded.board_image_mark == BOARD_IMAGE_FLIP && loaded.board_image_coordinate == 1 &&
                loaded.board_image_color == 1 && loaded.board_image_outer_frame_color == 1 &&
                loaded.board_image_format == BOARD_IMAGE_FORMAT_PDF, "Board image settings roundtrip differs");
            require(!loaded.show_legal && loaded.timer_time_limit_min == 7, "Display settings roundtrip differs");
        } else if (case_name == U"transcript") {
            auto history = sample_history();
            Graph_resources graph;
            graph.nodes[0] = history;
            require(get_transcript(graph, history.back()) == "f5d6c3d3", "Transcript export differs");
            bool failed = false;
            auto imported = import_any_format_processing("f5d6c3d3", {History_elem{}}, History_elem{}, &failed);
            require(!failed && imported.history.back().board == history.back().board, "Automatic format detection differs");
            Game_information info{};
            info.black_player_name = U"Alpha";
            info.memo = U"継続テスト";
            auto continuation = import_any_format_processing("e3", history, history.back(), &failed);
            require(!failed && continuation.format == TEXT_INPUT_FORMAT_TRANSCRIPT_FROM_THIS_POSITION, "Expected continuation");
            apply_text_import(graph, info, std::move(continuation));
            require(graph.nodes[0].size() == 6 && info.black_player_name == U"Alpha" && info.memo == U"継続テスト",
                "Continuation discarded game information");
            const auto main_end = graph.nodes[0].back().board;
            const auto alternative = import_transcript_processing(history, history.back(), "c6", &failed);
            require(!failed, "Invalid branch fixture");
            graph.branch = GRAPH_MODE_INSPECT;
            graph.nodes[1] = {alternative.back()};
            auto branch = import_any_format_processing("b2", graph.nodes[1], alternative.back(), &failed);
            require(!failed, "Branch continuation failed");
            apply_text_import(graph, info, std::move(branch));
            require(graph.branch == GRAPH_MODE_INSPECT && graph.nodes[1].size() == 2 &&
                graph.nodes[0].size() == 6 && graph.nodes[0].back().board == main_end &&
                graph.nodes[0].front().board.n_discs() == 4, "Branch import replaced the main line");
            auto ggf = import_any_format_processing("(;GM[Othello]PB[Alpha One]PW[Beta Two]TY[8]"
                "BO[8 ---------------------------OX------XO--------------------------- X]B[F5]W[D6]B[C3]W[D3];)", &failed);
            require(!failed && ggf.format == TEXT_INPUT_FORMAT_GGF, "GGF import failed");
            apply_text_import(graph, info, std::move(ggf));
            require(graph.branch == 0 && graph.nodes[0].size() == 5 && info.memo.isEmpty() &&
                info.black_player_name == U"Alpha One" && info.white_player_name == U"Beta Two",
                "GGF text import lost player names or retained previous metadata");
            import_transcript_processing({History_elem{}}, History_elem{}, "a1", &failed);
            require(failed, "Illegal transcript accepted");
            const std::string board_text = history.back().board.to_str(history.back().player);
            auto board = import_board_processing(board_text, &failed);
            require(!failed && board.first == history.back().board && board.second == history.back().player, "Board text roundtrip differs");
            result[U"board"] = Unicode::Widen(board_text);
        } else if (case_name == U"profiles") {
            AI_profile_values ai_values = to_ai_profile_values(data.menu_elements);
            ai_values.level = 3;
            ai_values.n_threads = 2;
            ai_values.max_loss_by_move[10] = 4;
            const String name = U"operation check 日本語 中文 한글";
            require(save_ai_profile_values(U"ai-test.json", ai_values, name), "AI profile save failed");
            AI_profile_values loaded_ai;
            String loaded_name;
            require(load_ai_profile_values(U"ai-test.json", &loaded_ai, &loaded_name), "AI profile load failed");
            require(equals_ai_profile_values(ai_values, loaded_ai) && loaded_name == name, "AI profile roundtrip differs");
            Display_profile_values display = to_display_profile_values(data.menu_elements);
            display.show_endgame_prediction = true;
            display.show_timer = true;
            display.timer_time_limit_min = 7;
            display.show_legal = false;
            require(save_display_profile_values(U"display-test.json", display, name), "Display profile save failed");
            Display_profile_values loaded_display;
            require(load_display_profile_values(U"display-test.json", &loaded_display, &loaded_name), "Display profile load failed");
            require(equals_display_profile_values(display, loaded_display) && loaded_name == name, "Display profile roundtrip differs");
        } else if (case_name == U"game-files") {
            auto history = sample_history();
            const String folder = U"./document/games/";
            const String date = U"2000_01_02_03_04_05";
            const String memo = U"memo, comma\n日本語と中文";
            game_save_helper::save_game_to_file(folder, date, U"Black 日本語", U"White 中文", memo, history, U"2000-01-02");
            Opening test_opening;
            require(load_game_from_json(data, test_opening, folder + date + U".json", date, ""), "Saved game load failed");
            require(data.graph_resources.nodes[0].size() == history.size(), "Saved game history size differs");
            require(data.graph_resources.nodes[0].back().board == history.back().board, "Saved game board differs");
            require(data.game_information.memo == memo && data.game_information.black_player_name == U"Black 日本語", "Game metadata differs");
            require(FileSystem::Exists(folder + U"summary.csv"), "Game CSV summary missing");
            result[U"board"] = Unicode::Widen(history.back().board.to_str(history.back().player));
        } else if (case_name == U"annotations") {
            auto history = sample_history();
            auto key = [](const History_elem& node) { return Board_image_position{node.board.player, node.board.opponent, node.player}; };
            Graph_resources graph;
            graph.nodes[0] = history;
            Board_image_edit edit;
            edit.marks[0] = BOARD_IMAGE_FLIP;
            edit.values[1] = 12;
            Board_image_arrow_input arrow;
            require(!arrow.click(0, &edit) && arrow.click(63, &edit), "Two-click arrow failed");
            require(!arrow.click(0, &edit) && !arrow.click(63, &edit), "Duplicate arrow accepted");
            graph.board_image_edits.save(key(history[0]), edit);
            graph.prune_board_image_edits();
            const auto restored = graph.board_image_edits.load(key(history[0]));
            require(restored.marks[0] == BOARD_IMAGE_FLIP && restored.values[1] == 12 && restored.arrows.size() == 1, "Annotation restore differs");
            require(graph.board_image_edits.load(key(history[1])).arrows.empty(), "Annotations leaked to another board");
            graph.nodes[0].erase(graph.nodes[0].begin());
            graph.prune_board_image_edits();
            require(graph.board_image_edits.positions.empty(), "Removed position kept its annotations");
            graph.board_image_edits.save(key(history[0]), edit);
            graph.init();
            require(graph.board_image_edits.positions.empty(), "New progression kept annotations");
            edit.clear();
            require(edit.arrows.empty() && !edit.values[1] && edit.marks[0] == BOARD_IMAGE_NOMARK, "Clear left annotations behind");
            require(board_image_cell_at(1, 1, 50) == board_image_cell_at(49, 49, 50) &&
                board_image_cell_at(50, 0, 50) == 1 && board_image_cell_at(400, 0, 50) == -1, "Grid snapping differs");
        } else if (case_name == U"board-image-vector") {
            // Vector export with the GUI's fonts and the product save function.
            const auto history = sample_history();
            const History_elem& position = history.back(); // f5d6c3d3
            Board_image_edit edit;
            const int marks[] = {BOARD_IMAGE_BRECT, BOARD_IMAGE_WRECT, BOARD_IMAGE_ORECT, BOARD_IMAGE_BSTAR, BOARD_IMAGE_WSTAR,
                BOARD_IMAGE_OSTAR, BOARD_IMAGE_BCIRCLE, BOARD_IMAGE_WCIRCLE, BOARD_IMAGE_OCIRCLE, BOARD_IMAGE_FLIP};
            for (int i = 0; i < 10; ++i) {
                edit.marks[i] = marks[i]; // empty cells a1-h1, a2, b2
            }
            edit.marks[18] = BOARD_IMAGE_OSTAR; // c3: black disc
            edit.marks[19] = BOARD_IMAGE_FLIP;  // d3: white disc
            edit.marks[26] = BOARD_IMAGE_VALUE; // c4
            edit.values[26] = -12;
            edit.marks[34] = BOARD_IMAGE_VALUE; // c5: value still being calculated
            edit.arrows.push_back({45, 47});    // f6 -> h6
            edit.arrows.push_back({56, 7});     // a8 -> h1
            // Glyph outlines must be laid out in the same text box as DrawableText::drawAt().
            const Font& font = data.fonts.font_bold;
            for (const String text : {U"-12", U"8", U"h", U"..."}) {
                const Board_image_text_outline outline = board_image_text_outline(font, text);
                require(!outline.glyphs.empty() && outline.base_size == font.fontSize(), "Glyph outlines missing");
                double advance = 0.0;
                for (const auto& glyph : outline.glyphs) {
                    require(!glyph.rings.empty() && glyph.x_advance > 0.0, "Empty glyph outline");
                    advance += glyph.x_advance;
                }
                const double scale = BOARD_IMAGE_VALUE_FONT_SIZE / outline.base_size;
                const RectF region = font(text).regionAt(BOARD_IMAGE_VALUE_FONT_SIZE, Vec2{100, 100});
                require(std::abs(region.w - advance * scale) < 0.01 && std::abs(region.h - outline.line_height * scale) < 0.01,
                    "Text box differs from Siv3D");
            }
            int saved = 0;
            for (const int format : {BOARD_IMAGE_FORMAT_SVG, BOARD_IMAGE_FORMAT_EPS, BOARD_IMAGE_FORMAT_PDF}) {
                for (const bool include_coordinate : {true, false}) {
                    for (const bool monochrome : {false, true}) {
                        Board_image_vector_options options;
                        options.include_coordinate = include_coordinate;
                        options.monochrome = monochrome;
                        options.dark_outer_frame = !include_coordinate;
                        const std::string name = std::string("vector_") + (include_coordinate ? "coord" : "nocoord") +
                            (monochrome ? "_mono" : "_color");
                        // The clipboard copy (take_board_image_vector) is left to the desktop checks.
                        const Vector_image image = create_board_image_vector(position, edit, options, data.fonts, data.colors, name);
                        const String path = save_board_image_vector("./document/screenshots/", name, format, image);
                        require(!path.isEmpty() && FileSystem::IsFile(path), "Vector board image was not saved");
                        const Blob bytes{path};
                        require(!bytes.empty(), "Saved vector file is empty");
                        const std::string content{reinterpret_cast<const char*>(bytes.data()), bytes.size()};
                        const std::string size = include_coordinate ? "447" : "420";
                        if (format == BOARD_IMAGE_FORMAT_SVG) {
                            require(content.starts_with("<?xml") && content.find("viewBox=\"0 0 " + size + " " + size + "\"") != std::string::npos,
                                "SVG header differs");
                            require((content.find("<g id=\"coordinates\">") != std::string::npos) == include_coordinate, "SVG coordinates differ");
                        } else if (format == BOARD_IMAGE_FORMAT_EPS) {
                            require(content.starts_with("%!PS-Adobe-3.0 EPSF-3.0\n") &&
                                content.find("%%BoundingBox: 0 0 " + size + " " + size + "\n") != std::string::npos, "EPS header differs");
                            require(content.ends_with("%%EOF\n"), "EPS trailer missing");
                        } else {
                            require(content.starts_with("%PDF-1.4\n") &&
                                content.find("/MediaBox [0 0 " + size + " " + size + "]") != std::string::npos, "PDF header differs");
                            require(content.ends_with("%%EOF\n"), "PDF trailer missing");
                        }
                        ++saved;
                    }
                }
            }
            result[U"vector_files"] = saved;
        } else if (case_name == U"board-image-clipboard") {
#if SIV3D_PLATFORM(WINDOWS)
            const String folder = U"./document/screenshots/日本語 フォルダ/";
            require(FileSystem::CreateDirectories(folder), "Could not create clipboard test directory");
            Image png{8, 5, Color{36, 153, 114, 0}};
            png[0][1] = Color{210, 85, 31, 255};
            png[2][3] = Color{36, 153, 114, 128};
            png[4][7] = Color{17, 43, 209, 255};
            const String png_path = folder + U"盤面 画像.png";
            require(png.save(png_path), "Could not save clipboard PNG");
            const auto history = sample_history();
            Board_image_edit edit;
            Board_image_vector_options options;
            const Vector_image image = create_board_image_vector(history.back(), edit, options, data.fonts, data.colors, "clipboard");
            Array<String> paths{png_path};
            for (const int format : {BOARD_IMAGE_FORMAT_SVG, BOARD_IMAGE_FORMAT_EPS, BOARD_IMAGE_FORMAT_PDF}) {
                const String path = save_board_image_vector(folder.narrow(), "clipboard", format, image);
                require(!path.isEmpty(), "Could not save clipboard vector file");
                paths.push_back(path);
            }
            for (const String& path : paths) {
                const bool is_png = path == png_path;
                require(set_file_to_clipboard(path, is_png ? &png : nullptr), "Could not copy saved image file");
                check_image_file_clipboard(path, is_png);
            }
            Clipboard::SetText(U"clipboard unchanged");
            require(!set_file_to_clipboard(folder + U"missing.png"), "Missing file was copied");
            require(!set_file_to_clipboard(folder + U"missing.png", &png), "Missing PNG was copied");
            const Image empty;
            require(!set_file_to_clipboard(png_path, &empty), "Empty PNG image was copied");
            // An existing file used as a directory forces a write failure without permission changes.
            take_board_image_vector(png_path.narrow() + "/", "cannot-save", BOARD_IMAGE_FORMAT_PDF,
                history.back(), edit, options, data.fonts, data.colors);
            String text;
            require(Clipboard::GetText(text) && text == U"clipboard unchanged", "Failed save changed the clipboard");
            result[U"clipboard_files"] = paths.size();
#else
            throw std::runtime_error("File clipboard checks require Windows");
#endif
        } else if (case_name == U"forced-openings") {
            Forced_openings openings;
            openings.openings.emplace_back("f5d6c3d3", 1);
            openings.init();
            for (const auto& node : sample_history()) {
                if (node.board.n_discs() == 8) break;
                const int policy = openings.get_one(node.board);
                require(0 <= policy && policy < 64 && (node.board.get_legal() & (1ULL << policy)), "Forced opening returned illegal/undefined move");
            }
        } else if (case_name == U"search") {
            const auto search = ai(data.history_elem.board, 1, false, 0, false, false);
            require(0 <= search.policy && search.policy < 64 &&
                (data.history_elem.board.get_legal() & (1ULL << search.policy)), "GUI AI returned illegal move");
            result[U"move"] = Unicode::Widen(idx_to_coord(search.policy));
        } else {
            throw std::runtime_error("Unknown GUI operation-check case");
        }
    }

    void capture_scene(App& manager) {
        const bool stable_discs_case = case_name == U"stable-discs" || case_name == U"stable-discs-rules";
        const bool prediction_case = is_prediction_case();
        if (++frames < (stable_discs_case || prediction_case ? 30 : 8)) return;
        if (!capturing) {
            ScreenCapture::RequestCurrentFrame();
            capturing = true;
            return;
        }
        if (!ScreenCapture::HasNewFrame()) return;
        const Image& frame = ScreenCapture::GetFrame();
        require(!frame.isEmpty() && frame.width() >= 600 && frame.height() >= 400, "Missing/undersized rendered frame");
        std::set<uint32_t> colors;
        for (int y = 0; y < frame.height(); y += 3) {
            for (int x = 0; x < frame.width(); x += 3) {
                const auto pixel = frame[y][x];
                colors.insert((pixel.r << 16) | (pixel.g << 8) | pixel.b);
            }
        }
        require(colors.size() >= 8, "Rendered frame is blank or nearly uniform");
        const String name = case_name == U"scenes" ? scenes[scene_index] : U"Main_scene";
        require(frame.save(U"frame-" + name + U".png"), "Could not save rendered frame");
#if SIV3D_PLATFORM(WINDOWS)
        if (case_name == U"board-image-clipboard") {
            const std::string folder = "./document/screenshots/";
            const double scale = manager.get()->window_state.window_scale;
            for (const int mode : {0, 1, 2}) {
                const String suffix = U"_clipboard-capture-" + Format(mode) + U".png";
                const std::string transcript = "clipboard-capture-" + std::to_string(mode);
                if (mode == 0) take_screen_shot(scale, folder, transcript);
                else take_board_image_screen_shot(scale, folder, transcript, mode == 1);
                Array<FilePath> copied;
                require(Clipboard::GetFilePaths(copied) && copied.size() == 1 && copied.front().ends_with(suffix),
                    "PNG capture did not copy its saved file");
                check_image_file_clipboard(copied.front(), true);
                const Image saved{copied.front()};
                require(saved.size() == (mode == 2 ? Size{420, 420} : Size{447, 447}), "Wrong capture dimensions");
                if (mode == 2) require(saved[0][0].a == 0, "Board image lost its transparent corner");
            }
            Clipboard::SetText(U"clipboard unchanged");
            const std::string invalid_folder = folder + "日本語 フォルダ/盤面 画像.png/";
            take_screen_shot(scale, invalid_folder, "cannot-save");
            take_board_image_screen_shot(scale, invalid_folder, "cannot-save", false);
            String text;
            require(Clipboard::GetText(text) && text == U"clipboard unchanged", "Failed PNG save changed the clipboard");
            result[U"png_capture_paths"] = 3;
        }
#endif
        if (prediction_case) {
            const auto& data = *manager.get();
            const auto& position = data.history_elem;
            const auto expected = endgame_prediction::calculate(position.board, position.player, false);
            endgame_prediction::Result oracle;
            prediction_oracle::enumerate_games(position.board, position.player, 4, 0, oracle);
            require(expected.exhausted && oracle.samples > 0 && expected.samples == oracle.samples &&
                expected.black == oracle.black && expected.white == oracle.white,
                "Ten-move predictions differ from independent enumeration at the 4/8 loss limits");
            result[U"prediction_samples"] = expected.samples;
            const auto legal = position.board.get_legal();
            const double scale = data.window_state.window_scale;
            require(position.policy >= 0 && legal && (case_name == U"endgame-prediction-centered" ||
                expected.predicted_color(position.policy) != VACANT),
                "Missing prediction on the last move or legal moves");
            Board board = position.board;
            int discs[HW2];
            board.translate_to_arr(discs, position.player);
            // Check glyph interiors separately from the original text outside the circle.
            auto has_ink = [&](int bit, int left, int right, int top, int bottom, auto matches) {
                const int x = BOARD_SX + (HW2_M1 - bit) % HW * BOARD_CELL_SIZE + BOARD_CELL_SIZE / 2;
                const int y = BOARD_SY + (HW2_M1 - bit) / HW * BOARD_CELL_SIZE + BOARD_CELL_SIZE / 2;
                for (int dy = top; dy < bottom; ++dy) {
                    for (int dx = left; dx < right; ++dx) {
                        if ((dx + .5) * (dx + .5) + (dy + .5) * (dy + .5) > 13 * 13) continue;
                        if (matches(frame[static_cast<int>((y + dy) * scale)][static_cast<int>((x + dx) * scale)])) return true;
                    }
                }
                return false;
            };
            const auto dark_cyan = [](Color p) { return p.r < 75 && p.g > 105 && p.g < p.b && p.b < 200; };
            if (case_name == U"endgame-prediction-hints") {
                require(has_ink(COORD_H5, -13, 0, -13, -4, dark_cyan), "Best score lost its cyan tint on white");
            } else if (case_name == U"endgame-prediction-centered") {
                require(has_ink(COORD_H2, -10, 10, -8, 8, [](Color p) { return p == Color(92); }) &&
                    has_ink(COORD_A1, -10, 10, -8, 8, [](Color p) { return p == Color(196); }), "Missing gray move numbers");
                require(expected.predicted_color(COORD_A8) == BLACK && expected.predicted_color(COORD_H5) == WHITE &&
                    has_ink(COORD_A8, -10, 10, -8, 8, [](Color p) { return p.r > 180 && p.g > 150 && p.b < 100; }) &&
                    has_ink(COORD_H5, -10, 10, -8, 8, [](Color p) { return p.g > p.b && p.b > p.r && p.r < 60; }),
                    "Missing colored score on a prediction circle");
            } else if (case_name == U"endgame-prediction-book") {
                const auto light_cyan = [](Color p) { return p.r < 120 && p.g > 145 && p.b > p.g; };
                require(has_ink(COORD_H5, -13, 0, -4, 7, dark_cyan) && has_ink(COORD_B6, -13, 0, -4, 7, light_cyan),
                    "Missing book line counts on prediction circles");
                require(has_ink(COORD_H5, -7, 7, 10, 14, dark_cyan) && has_ink(COORD_B6, -7, 7, 10, 14, light_cyan),
                    "Missing book accuracy on prediction circles");
                require(has_ink(COORD_B6, 7, 14, -4, 7, [](Color p) { return p.r == p.g && p.r > 90; }) &&
                    has_ink(COORD_H5, 7, 14, -4, 7, [](Color p) { return p.r == p.g && p.r < 185; }),
                    "Missing umigame counts on prediction circles");
            }
            int visible = 0;
            for (int cell = 0; cell < HW2; ++cell) {
                const int bit = HW2_M1 - cell;
                const int x = BOARD_SX + cell % HW * BOARD_CELL_SIZE + BOARD_CELL_SIZE / 2;
                const int y = BOARD_SY + cell / HW * BOARD_CELL_SIZE + BOARD_CELL_SIZE / 2;
                const auto pixel = [&](int dx) {
                    return frame[static_cast<int>(y * scale)][static_cast<int>((x + dx) * scale)];
                };
                const int color = expected.predicted_color(bit);
                if (color != VACANT) ++visible;
                // Centered scores and book labels can cover the sampling points below.
                if (case_name == U"endgame-prediction-centered" || case_name == U"endgame-prediction-book") continue;
                const Color base = discs[cell] == BLACK ? data.colors.black :
                    discs[cell] == WHITE ? data.colors.white : data.colors.green;
                const Color face = color == BLACK ? data.colors.black : color == WHITE ? data.colors.white : base;
                require(pixel(10) == face && pixel(15) == base, "Incorrect prediction or background");
                if (color != VACANT) {
                    require(pixel(13) != base, "Missing prediction rim or incorrect radius");
                }
                if (bit == position.policy) {
                    require(pixel(0) == data.colors.red, "Prediction covered last move");
                } else if ((legal & (1ULL << bit)) && !data.menu_elements.use_disc_hint) {
                    require(pixel(0) == data.colors.cyan, "Prediction covered legal move");
                } else {
                    require(pixel(0) == face, "Unexpected square center");
                    if (legal & (1ULL << bit)) {
                        bool has_value = false;
                        for (int dy = -22; dy < -14; ++dy) {
                            for (int dx = -22; dx < -4; ++dx) {
                                const auto p = frame[static_cast<int>((y + dy) * scale)][static_cast<int>((x + dx) * scale)];
                                has_value |= p.g > 200 && p.b > 200;
                            }
                        }
                        require(has_value, "Missing evaluation at the top left");
                        bool has_level = false;
                        for (int dy = -4; dy < 10; ++dy) {
                            for (int dx = -22; dx < -15; ++dx) {
                                const auto p = frame[static_cast<int>((y + dy) * scale)][static_cast<int>((x + dx) * scale)];
                                has_level |= p.g > 200 && p.b > 200;
                            }
                        }
                        require(has_level, "Missing level directly below the evaluation");
                    }
                }
            }
            require(visible > 0 && visible < HW2, "Fixture must exercise the 70% threshold");
            result[U"visible_predictions"] = visible;
        }
        if (stable_discs_case) {
            const auto& data = *manager.get();
            uint64_t displayed = 0;
            const double scale = data.window_state.window_scale;
            for (int cell = 0; cell < HW2; ++cell) {
                const int x = static_cast<int>((BOARD_SX + cell % HW * BOARD_CELL_SIZE + BOARD_CELL_SIZE / 2) * scale);
                const int y = static_cast<int>((BOARD_SY + cell / HW * BOARD_CELL_SIZE + BOARD_CELL_SIZE / 2) * scale);
                const auto pixel = frame[y][x];
                const auto mark = data.colors.burlywood;
                if (pixel.r == mark.r && pixel.g == mark.g && pixel.b == mark.b) {
                    displayed |= 1ULL << (HW2_M1 - cell);
                }
            }
            const uint64_t expected = case_name == U"stable-discs-rules" ? 0x20081c0004030405ULL : 0xffdbd7cfcfafc7e7ULL;
            require(displayed == expected, "Rendered stable discs differ from the reference proof");
        }
        if (case_name == U"scenes" && ++scene_index < scenes.size()) {
            require(manager.changeScene(scenes[scene_index], 0), "Scene transition failed");
            frames = 0;
            capturing = false;
        } else {
            finish(manager, true);
        }
    }

    void observe_desktop(const Common_resources& data) {
        ++desktop_frames;
#if SIV3D_PLATFORM(WINDOWS)
        write_mouse_trace(desktop_frames);
#endif
        if (desktop_frames % 6 != 0 && observed_scene != U"Close") return;
        JSON state;
        state[U"marker"] = U"egaroucid-desktop-check-v1";
        state[U"token"] = token;
        state[U"frame"] = desktop_frames;
        state[U"scene"] = observed_scene;
        state[U"operation_status"] = observed_status;
        state[U"list_size"] = observed_list_size;
        state[U"ready_details"] = observed_ready_details;
        state[U"loading"] = data.window_state.loading;
        state[U"focused"] = Window::GetState().focused;
        if (data.window_state.loading) {
            state.save(U"desktop-state.json");
            return; // The asynchronous loader still owns settings/resources.
        }
        state[U"ime_enabled_for_scene"] = gui_scene_ime::desired_enabled;
        state[U"ime_composition"] = TextInput::GetEditingText();
        state[U"board"] = Unicode::Widen(data.history_elem.board.to_str(data.history_elem.player));
        state[U"discs"] = data.history_elem.board.n_discs();
        state[U"history_size"] = data.graph_resources.nodes[0].size();
        state[U"branch"] = data.graph_resources.branch;
        state[U"black_name"] = data.game_information.black_player_name;
        state[U"white_name"] = data.game_information.white_player_name;
        state[U"memo"] = data.game_information.memo;
        state[U"annotations"] = data.graph_resources.board_image_edits.positions.size();
        state[U"book_changed"] = data.book_information.changed;
        state[U"board_image_mark"] = data.settings.board_image_mark;
        state[U"board_image_color"] = data.settings.board_image_color;
        state[U"board_image_coordinate"] = data.settings.board_image_coordinate;
        state[U"show_legal"] = data.menu_elements.show_legal;
        state[U"level"] = data.menu_elements.level;
        state[U"ai_black"] = data.menu_elements.ai_put_black;
        state[U"ai_white"] = data.menu_elements.ai_put_white;
        state[U"calculation_enabled"] = global_searching;
        state[U"version"] = EGAROUCID_VERSION;
        state.save(U"desktop-state.json");
    }

public:
    bool prepare() {
        const auto& args = System::GetCommandLineArgs();
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i] != U"--operation-check") continue;
            enabled = true;
            if (i + 1 == args.size()) return false;
            const String folder = FileSystem::FullPath(args[i + 1]);
            const JSON request = JSON::Load(folder + U"/request.json");
            if (request[U"marker"].getOr<String>(U"") != U"egaroucid-operation-check-v1") return false;
            if (!FileSystem::ChangeCurrentDirectory(folder)) return false;
            case_name = request[U"case"].getOr<String>(U"");
            token = request[U"token"].getOr<String>(U"");
            // Reject installed builds before they can access Documents/LocalAppData.
            if (!GUI_PORTABLE_MODE) {
                write_result(false, U"Use a GUI Portable build for isolated operation checks");
                return false;
            }
            desktop_observation_enabled = (case_name == U"desktop");
#if SIV3D_PLATFORM(WINDOWS)
            if (desktop_observation_enabled) {
                std::lock_guard<std::mutex> lock(windows_shortcut_message_state_mutex());
                windows_shortcut_message_state().diagnostic_observer = &observe_mouse_message;
            }
#endif
            JSON settings = JSON::Load(U"appdata/setting.json");
            settings[AUTO_UPDATE_CHECK_SETTING_KEY] = false;
            require(settings.save(U"appdata/setting.json"), "Could not prepare isolated settings");
            log(U"Waiting for normal GUI loading");
            return true;
        }
        return true; // No flag: no test files, scene changes, or settings changes.
    }

    void update(App& manager) {
        if (!enabled || closing) return;
        auto& data = *manager.get();
        if (desktop_observation_enabled) {
            observe_desktop(data);
            return;
        }
        if (!started && (data.window_state.loading || data.graph_resources.nodes[0].empty())) return;
        try {
            if (!started) {
                started = true;
                log(U"Running case: " + case_name);
                data.graph_resources.need_init = false;
                check_case(data);
                if (case_name != U"scenes" && case_name != U"startup" &&
                    case_name != U"stable-discs" && case_name != U"stable-discs-rules" &&
                    !is_prediction_case() &&
                    case_name != U"board-image-clipboard") {
                    finish(manager, true);
                    return;
                }
            }
            capture_scene(manager);
        } catch (const std::exception& error) {
            finish(manager, false, Unicode::FromUTF8(error.what()));
        }
    }

    void log(const String& line) const {
        if (!enabled || line.isEmpty()) return;
        std::ofstream stream("native.log", std::ios::app);
        stream << line.toUTF8() << '\n';
    }
};
}
