/*
    Egaroucid Project

    @file close.hpp
        Closing scene
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <iostream>
#include <future>
#include "./../engine/engine_all.hpp"
#include "function/function_all.hpp"

void save_modified_ai_profile_if_needed(Menu_elements menu_elements, Settings* settings, Directories directories) {
    if (!is_ai_profile_modified(directories, *settings, menu_elements)) {
        return;
    }

    const AI_profile_values values = to_ai_profile_values(menu_elements);
    String base_profile_name = Unicode::FromUTF8(settings->ai_profile_name);
    if (base_profile_name.isEmpty()) {
        base_profile_name = U"default";
    }
    if (menu_elements.auto_save_ai_profile_overwrite) {
        ensure_ai_settings_dir(directories);
        String profile_file = Unicode::Widen(settings->ai_profile_file);
        if (profile_file.isEmpty()) {
            profile_file = U"default.json";
        }
        const String profile_path = get_ai_settings_file_path(directories, profile_file);
        if (save_ai_profile_values(profile_path, values, base_profile_name)) {
            settings->ai_profile_file = profile_file.narrow();
            settings->ai_profile_name = base_profile_name.toUTF8();
        }
        return;
    }

    const String memo_name = base_profile_name + U" " + DateTime::Now().format(U"yyyy-MM-dd");
    const String profile_path = generate_unique_ai_profile_filepath(directories);
    if (save_ai_profile_values(profile_path, values, memo_name)) {
        settings->ai_profile_file = FileSystem::FileName(profile_path).narrow();
        settings->ai_profile_name = memo_name.toUTF8();
    }
}

void save_modified_display_profile_if_needed(Menu_elements menu_elements, Settings* settings, Directories directories) {
    if (!is_display_profile_modified(directories, *settings, menu_elements)) {
        return;
    }

    const Display_profile_values values = to_display_profile_values(menu_elements);
    String base_profile_name = Unicode::FromUTF8(settings->display_profile_name);
    if (base_profile_name.isEmpty()) {
        base_profile_name = U"default";
    }
    if (menu_elements.auto_save_display_profile_overwrite) {
        ensure_display_settings_dir(directories);
        String profile_file = Unicode::Widen(settings->display_profile_file);
        if (profile_file.isEmpty()) {
            profile_file = U"default.json";
        }
        const String profile_path = get_display_settings_file_path(directories, profile_file);
        if (save_display_profile_values(profile_path, values, base_profile_name)) {
            settings->display_profile_file = profile_file.narrow();
            settings->display_profile_name = base_profile_name.toUTF8();
        }
        return;
    }

    const String memo_name = base_profile_name + U" " + DateTime::Now().format(U"yyyy-MM-dd");
    const String profile_path = generate_unique_display_profile_filepath(directories);
    if (save_display_profile_values(profile_path, values, memo_name)) {
        settings->display_profile_file = FileSystem::FileName(profile_path).narrow();
        settings->display_profile_name = memo_name.toUTF8();
    }
}

void save_settings(Menu_elements menu_elements, Settings settings, Directories directories, User_settings user_settings, Window_state window_state) {
    JSON setting_json;
    setting_json[AUTO_UPDATE_CHECK_SETTING_KEY] = menu_elements.auto_update_check;
    setting_json[U"lang_name"] = Unicode::Widen(settings.lang_name);
    setting_json[U"book_file"] = Unicode::Widen(settings.book_file);
    setting_json[U"use_disc_hint"] = menu_elements.use_disc_hint;
    setting_json[U"use_umigame_value"] = menu_elements.use_umigame_value;
    setting_json[U"n_disc_hint"] = menu_elements.n_disc_hint;
    setting_json[U"show_legal"] = menu_elements.show_legal;
    setting_json[U"show_graph"] = menu_elements.show_graph;
    setting_json[U"show_opening_on_cell"] = menu_elements.show_opening_on_cell;
    setting_json[U"show_log"] = menu_elements.show_log;
    setting_json[U"book_learn_depth"] = menu_elements.book_learn_depth;
    setting_json[U"book_learn_error_per_move"] = menu_elements.book_learn_error_per_move;
    setting_json[U"show_stable_discs"] = menu_elements.show_stable_discs;
    setting_json[U"show_endgame_prediction"] = menu_elements.show_endgame_prediction;
    setting_json[U"show_to_be_flipped_discs"] = menu_elements.show_to_be_flipped_discs;
    setting_json[U"show_last_flipped_discs"] = menu_elements.show_last_flipped_discs;
    setting_json[U"change_book_by_right_click"] = menu_elements.change_book_by_right_click;
    setting_json[U"show_last_move"] = menu_elements.show_last_move;
    setting_json[U"show_next_move"] = menu_elements.show_next_move;
    //setting_json[U"book_acc_level"] = menu_elements.book_acc_level;
    setting_json[U"book_learn_error_sum"] = menu_elements.book_learn_error_sum;
    setting_json[U"show_next_move_change_view"] = menu_elements.show_next_move_change_view;
    setting_json[U"change_color_type"] = menu_elements.change_color_type;
    setting_json[U"show_play_ordering"] = menu_elements.show_play_ordering;
    setting_json[U"generate_random_board_moves"] = menu_elements.generate_random_board_moves;
    setting_json[U"show_book_accuracy"] = menu_elements.show_book_accuracy;
    setting_json[U"use_book_learn_depth"] = menu_elements.use_book_learn_depth;
    setting_json[U"use_book_learn_error_per_move"] = menu_elements.use_book_learn_error_per_move;
    setting_json[U"use_book_learn_error_sum"] = menu_elements.use_book_learn_error_sum;
    setting_json[U"umigame_value_depth"] = menu_elements.umigame_value_depth;
    setting_json[U"umigame_value_score_slider_version"] = UMIGAME_VALUE_SCORE_SLIDER_VERSION;
    setting_json[U"umigame_value_score_min"] = menu_elements.umigame_value_score_min;
    setting_json[U"umigame_value_score_max"] = menu_elements.umigame_value_score_max;
    setting_json[U"umigame_value_integration_error"] = menu_elements.umigame_value_integration_error;
    setting_json[U"show_graph_value"] = menu_elements.show_graph_value;
    setting_json[U"show_graph_sum_of_loss"] = menu_elements.show_graph_sum_of_loss;
    setting_json[U"show_random_board_graph"] = menu_elements.show_random_board_graph;
    setting_json[U"book_learn_error_leaf"] = menu_elements.book_learn_error_leaf;
    setting_json[U"use_book_learn_error_leaf"] = menu_elements.use_book_learn_error_leaf;
    setting_json[U"show_opening_name"] = menu_elements.show_opening_name;
    setting_json[U"show_principal_variation"] = menu_elements.show_principal_variation;
    setting_json[U"show_timer"] = menu_elements.show_timer;
    setting_json[U"timer_time_limit_min"] = std::clamp(menu_elements.timer_time_limit_min, TIMER_TIME_LIMIT_MIN, TIMER_TIME_LIMIT_MAX);
    setting_json[U"show_laser_pointer"] = menu_elements.show_laser_pointer;
    setting_json[U"show_ai_focus"] = menu_elements.show_ai_focus;
    setting_json[U"pv_length"] = menu_elements.pv_length;
    setting_json[U"screenshot_saving_dir"] = Unicode::Widen(user_settings.screenshot_saving_dir);
    setting_json[U"board_image_mark"] = settings.board_image_mark;
    setting_json[U"board_image_coordinate"] = settings.board_image_coordinate;
    setting_json[U"board_image_color"] = settings.board_image_color;
    setting_json[U"board_image_outer_frame_color"] = settings.board_image_outer_frame_color;
    setting_json[U"board_image_format"] = settings.board_image_format;
    setting_json[U"input_game_last_subfolder"] = Unicode::Widen(user_settings.input_game_last_subfolder);
    setting_json[U"opening_setting_last_subfolder"] = Unicode::Widen(user_settings.opening_setting_last_subfolder);
    setting_json[U"othello_quest_username"] = Unicode::Widen(user_settings.othello_quest_username);
    setting_json[U"othello_quest_mode"] = user_settings.othello_quest_mode;
    setting_json[U"enable_recycle_bin"] = menu_elements.enable_recycle_bin;
    setting_json[U"window_scale"] = std::clamp(window_state.window_scale, WINDOW_SCALE_MIN, WINDOW_SCALE_MAX);
    if (window_state.has_window_pos) {
        setting_json[U"window_pos_x"] = window_state.window_pos_x;
        setting_json[U"window_pos_y"] = window_state.window_pos_y;
    }
    setting_json[U"show_value_when_ai_calculating"] = menu_elements.show_value_when_ai_calculating;
    setting_json[U"generate_random_board_score_range_min"] = menu_elements.generate_random_board_score_range_min;
    setting_json[U"generate_random_board_score_range_max"] = menu_elements.generate_random_board_score_range_max;
    setting_json[U"show_hint_level"] = menu_elements.show_hint_level;
    setting_json[U"show_endgame_error"] = menu_elements.show_endgame_error;
    setting_json[U"show_endgame_error_40_to_60"] = menu_elements.show_endgame_error_40_to_60;
    setting_json[U"show_endgame_error_41_to_60"] = menu_elements.show_endgame_error_41_to_60;
    setting_json[U"hint_colorize"] = menu_elements.hint_colorize;
    setting_json[U"play_ordering_board_format"] = menu_elements.play_ordering_board_format;
    setting_json[U"play_ordering_transcript_format"] = menu_elements.play_ordering_transcript_format;
    setting_json[U"auto_save_ai_profile_mode"] = menu_elements.auto_save_ai_profile_overwrite ? PROFILE_AUTO_SAVE_MODE_OVERWRITE : PROFILE_AUTO_SAVE_MODE_NEW;
    setting_json[U"ai_profile_file"] = Unicode::Widen(settings.ai_profile_file);
    setting_json[U"ai_profile_name"] = Unicode::FromUTF8(settings.ai_profile_name);
    setting_json[U"auto_save_display_profile_mode"] = menu_elements.auto_save_display_profile_overwrite ? PROFILE_AUTO_SAVE_MODE_OVERWRITE : PROFILE_AUTO_SAVE_MODE_NEW;
    setting_json[U"display_profile_file"] = Unicode::Widen(settings.display_profile_file);
    setting_json[U"display_profile_name"] = Unicode::FromUTF8(settings.display_profile_name);
    setting_json.save(U"{}setting.json"_fmt(Unicode::Widen(directories.appdata_dir)));
}

void save_app_data(Menu_elements menu_elements, Settings* settings, Directories directories, User_settings user_settings, Book_information book_information, Window_state window_state) {
    if (!window_state.loading) {
        save_modified_ai_profile_if_needed(menu_elements, settings, directories);
        save_modified_display_profile_if_needed(menu_elements, settings, directories);
        save_settings(menu_elements, *settings, directories, user_settings, window_state);
        String shortcut_key_file = U"{}shortcut_key.json"_fmt(Unicode::Widen(directories.appdata_dir));
        shortcut_keys.save_settings(shortcut_key_file);
        String shortcut_button_file = U"{}shortcut_button.json"_fmt(Unicode::Widen(directories.appdata_dir));
        shortcut_buttons.save_settings(shortcut_button_file);
        String mouse_additional_button_file = U"{}mouse_additional_button.json"_fmt(Unicode::Widen(directories.appdata_dir));
        mouse_additional_buttons.save_settings(mouse_additional_button_file);
        // Note: forced_openings are now saved via the opening_setting scene to the folder structure
        // No need to save here as the folder structure is already saved when OK is clicked
    }
#ifndef NO_BOOK
    if (book_information.changed) {
        book.save_egbk3(settings->book_file, settings->book_file + ".bak");
    }
#endif
}

void close_app(Menu_elements menu_elements, Settings settings, Directories directories, User_settings user_settings, Book_information book_information, Forced_openings forced_openings, Window_state window_state) {
    save_app_data(menu_elements, &settings, directories, user_settings, book_information, window_state);
}

void update_current_window_position(Window_state* window_state) {
    const Point window_pos = Window::GetPos();
    window_state->window_pos_x = window_pos.x;
    window_state->window_pos_y = window_pos.y;
    window_state->has_window_pos = true;
}

class Close : public App::Scene {
private:
    std::future<void> close_future;

public:
    Close(const InitData& init) : IScene{ init } {
        set_scene_ime_enabled(false);
        update_current_window_position(&getData().window_state);
        close_future = std::async(std::launch::async, close_app, getData().menu_elements, getData().settings, getData().directories, getData().user_settings, getData().book_information, getData().forced_openings, getData().window_state);
    }

    void update() override {
        Scene::SetBackground(getData().colors.green);
        const int icon_width = (LEFT_RIGHT - LEFT_LEFT);
        getData().resources.icon.scaled((double)icon_width / getData().resources.icon.width()).draw(LEFT_LEFT, Y_CENTER - icon_width / 2);
        getData().resources.logo.scaled((double)icon_width * 0.8 / getData().resources.logo.width()).draw(RIGHT_LEFT, Y_CENTER - 40);
        if (close_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            close_future.get();
            System::Exit();
        }
        getData().fonts.font(language.get("closing")).draw(50, RIGHT_LEFT, Y_CENTER + 40, getData().colors.white);
    }

    void draw() const override {

    }
};
