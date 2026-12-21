/*
    Egaroucid Project
    @file flipsight_protocol.hpp
        FlipSight bot API state and scheduling rules (issue #667)
    @license GPL-3.0-or-later
*/
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "lib/json.hpp"

namespace flipsight {
using Json = nlohmann::json;
using Millis = int64_t;

inline Millis now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool active(const Json& item) {
    const auto status = item.value("status", std::string());
    return status == "active" || status == "running" || status == "playing";
}

inline Millis integer(const Json& value) {
    if (!value.is_number_integer()) throw std::runtime_error("Invalid FlipSight integer");
    if (value.is_number_unsigned() && value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<Millis>::max()))
        throw std::runtime_error("FlipSight integer out of range");
    return value.get<Millis>();
}

inline Millis clock_ms(const Json& value) {
    if (value.is_number_integer()) return integer(value);
    if (!value.is_number_float()) throw std::runtime_error("Invalid FlipSight clock");
    double number = value.get<double>();
    if (!std::isfinite(number) || number >= static_cast<double>(std::numeric_limits<Millis>::max()) ||
            number < static_cast<double>(std::numeric_limits<Millis>::min())) throw std::runtime_error("Invalid FlipSight clock");
    return static_cast<Millis>(std::floor(number));
}

// The reason of the stream's closing line as short plain text for the log ("?" when missing or odd).
inline std::string closing_reason(const Json& value) {
    std::string result;
    if (value.is_string()) {
        for (unsigned char c : value.get<std::string>().substr(0, 40))
            if (std::isalnum(c) || c == '_' || c == '-' || c == '.') result += static_cast<char>(c);
    }
    return result.empty() ? "?" : result;
}

inline bool same_id(const Json& a, const Json& b) {
    if (a.is_null() || b.is_null()) return false;
    return (a.is_string() ? a.get<std::string>() : a.dump()) ==
        (b.is_string() ? b.get<std::string>() : b.dump());
}

using History = std::vector<std::pair<int, int>>;

inline std::optional<History> parse_history(const Json& source) {
    if (!source.is_array() || source.size() > 120) return {};
    History moves;
    for (const auto& item : source) {
        if (!item.is_object() || !item.contains("color") || !item.contains("move") ||
                !item["color"].is_number_integer() || !item["move"].is_number_integer()) return {};
        auto color = integer(item["color"]), move = integer(item["move"]);
        if ((color != 1 && color != 2) || move < -1 || move >= 64) return {};
        moves.emplace_back(color, move);
    }
    return moves;
}

struct Leg {
    Millis match_id = 0, revision = -1;
    int index = 0, turn = 0, color = 0;
    uint64_t black = 0, white = 0, legal = 0;
    // deadline: when the move must be on the server (the clock, and before the bot's first move of the match also
    // the server's 30-second first-move limit). clock_deadline: when the clock alone runs out; the time allocation
    // uses it, so the first-move limit stops the search but does not shrink the game clock.
    Millis deadline = 0, clock_deadline = 0;
    // Empty squares of the leg's start position (current empties + placed moves in the history); 0 when unknown.
    int start_empties = 0;
    bool running = false, published = true;
    Json round = nullptr, room = nullptr;
    History history;
    std::optional<History> opening;
    std::string initial_board;

    bool ours() const { return running && published && turn == color; }
    bool same_position(const Leg& other) const {
        return black == other.black && white == other.white && turn == other.turn;
    }
    bool same_turn(const Leg& other) const {
        return match_id == other.match_id && index == other.index && revision == other.revision &&
            round == other.round && room == other.room && same_position(other) && color == other.color;
    }
    // value: the search value in discs from the mover's side, sent as "eval" (FlipSight API, 2026-11-21) with real
    // moves in bot matches. Passes and games against people send only the move, as the official connector does.
    Json move_request(int engine_policy, std::optional<int> value = std::nullopt) const {
        Json result = {{"action", "agent_move"}, {"match_id", match_id}, {"leg", index},
            {"revision", revision}, {"move", engine_policy == 64 ? -1 : 63 - engine_policy}};
        if (match_id < 0) {
            result["round_no"] = round;
            result["room_created_at"] = room;
        } else if (value && engine_policy != 64) {
            result["eval"] = std::clamp(*value, -64, 64);
        }
        return result;
    }
};

inline bool supported(const Json& match) {
    auto state = match.value("state", Json::object());
    if (!state.is_object()) state = Json::object();
    return state.value("game_mode", match.value("game_mode", std::string("std"))) == "std" &&
        state.value("board_size", 8) == 8 &&
        (!state.contains("blocked_squares") || state["blocked_squares"].empty());
}

inline int black_participant(const Json& leg, int index) {
    const auto value = leg.value("black_participant", Json());
    return value == 0 ? 0 : value == 1 ? 1 : index;
}

inline uint64_t captured_discs(uint64_t own, uint64_t enemy, int square) {
    if ((own | enemy) & (1ULL << (63 - square))) return 0;
    uint64_t flips = 0;
    for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
        if (!dr && !dc) continue;
        int row = square / 8 + dr, col = square % 8 + dc;
        uint64_t captured = 0;
        while (row >= 0 && row < 8 && col >= 0 && col < 8 &&
                (enemy & (1ULL << (63 - row * 8 - col)))) {
            captured |= 1ULL << (63 - row * 8 - col);
            row += dr; col += dc;
        }
        if (row >= 0 && row < 8 && col >= 0 && col < 8 && (own & (1ULL << (63 - row * 8 - col))))
            flips |= captured;
    }
    return flips;
}

inline uint64_t legal_moves(uint64_t black, uint64_t white, int turn) {
    uint64_t own = turn == 1 ? black : white, enemy = turn == 1 ? white : black, legal = 0;
    for (int square = 0; square < 64; ++square)
        if (captured_discs(own, enemy, square)) legal |= 1ULL << (63 - square);
    return legal;
}

inline std::array<uint64_t, 2> read_board(const Json& cells) {
    if (!cells.is_array() || cells.size() != 64) throw std::runtime_error("Invalid FlipSight board");
    std::array<uint64_t, 2> discs{};
    for (int square = 0; square < 64; ++square) {
        auto cell = integer(cells[square]);
        if (cell < 0 || cell > 2) throw std::runtime_error("Invalid FlipSight cell");
        if (cell) discs[cell - 1] |= 1ULL << (63 - square);
    }
    return discs;
}

inline int move_square(const Json& value) {
    if (!value.is_string()) throw std::runtime_error("Invalid move coordinate");
    const auto& move = value.get_ref<const std::string&>();
    if (move == "pass") return -1;
    if (move.size() != 2 || move[0] < 'a' || move[0] > 'h' || move[1] < '1' || move[1] > '8')
        throw std::runtime_error("Invalid move coordinate");
    return (move[1] - '1') * 8 + move[0] - 'a';
}

// Replay against a copy so a malformed batch cannot leave a partial position in the controller.
// An empty result means every coordinate in the event already appears in the leg's history.
inline std::optional<Json> apply_move_event(const Json& source, int leg_index, const Json& event) {
    if (!active(source)) throw std::runtime_error("Move event for a leg that is not in play");
    const auto history = parse_history(source.at("history"));
    if (!history) throw std::runtime_error("Invalid leg history");
    auto [black, white] = read_board(source.at("board"));
    auto turn = integer(source.at("turn"));
    const auto index = integer(event.at("index"));
    const auto revision = integer(event.at("revision"));
    const auto known_revision = integer(source.at("revision"));
    const auto event_turn = integer(event.at("turn"));
    if (turn < 1 || turn > 2 || event_turn < 1 || event_turn > 2)
        throw std::runtime_error("Invalid move event or leg turn");
    if (known_revision < 0 || revision < known_revision) throw std::runtime_error("Move event revision went backwards");
    if (index < 0 || index > 120) throw std::runtime_error("Invalid move event index");
    if (static_cast<size_t>(index) > history->size()) throw std::runtime_error("Gap in move history");
    const auto& moves = event.at("moves");
    if (!moves.is_array() || moves.empty() || moves.size() > 120 - static_cast<size_t>(index))
        throw std::runtime_error("Invalid move event moves");
    const auto& clocks = event.at("clocks_ms");
    const auto& started = event.at("turn_started_ms");
    constexpr Millis clock_limit = std::numeric_limits<Millis>::max() / 2;
    if (!clocks.is_array() || clocks.size() != 2 ||
            (!started.is_null() && (integer(started) < 0 || integer(started) > clock_limit)))
        throw std::runtime_error("Invalid move event clocks");
    for (const auto& value : clocks) {
        const auto ms = clock_ms(value);
        if (ms < -clock_limit || ms > clock_limit) throw std::runtime_error("Invalid move event clocks");
    }
    size_t overlap = std::min(moves.size(), history->size() - static_cast<size_t>(index));
    for (size_t i = 0; i < overlap; ++i)
        if (move_square(moves[i]) != history->at(static_cast<size_t>(index) + i).second)
            throw std::runtime_error("Move event disagrees with known history");
    if (overlap == moves.size()) return {};

    Json next = source;
    auto& next_history = next.at("history");
    int black_player = black_participant(source, leg_index);
    auto placed = next.find("placed");
    const bool track_placements = placed != next.end() && placed->is_object() &&
        placed->value("1", Json()).is_number_integer() && placed->value("2", Json()).is_number_integer();
    for (size_t i = overlap; i < moves.size(); ++i) {
        int square = move_square(moves[i]);
        if (square == -1) {
            if (legal_moves(black, white, static_cast<int>(turn)))
                throw std::runtime_error("Pass with legal moves available");
        } else {
            auto& own = turn == 1 ? black : white;
            auto& enemy = turn == 1 ? white : black;
            uint64_t flips = captured_discs(own, enemy, square);
            if (!flips) throw std::runtime_error("Illegal move on the known board");
            own |= flips | (1ULL << (63 - square));
            enemy &= ~flips;
            if (track_placements) {
                auto& count = placed->at(turn == 1 ? "1" : "2");
                if (auto value = count.get_ptr<Json::number_unsigned_t*>()) {
                    if (*value < std::numeric_limits<Json::number_unsigned_t>::max()) ++*value;
                } else if (auto value = count.get<Millis>(); value < std::numeric_limits<Millis>::max()) {
                    count = value + 1;
                } else {
                    count = static_cast<Json::number_unsigned_t>(value) + 1;
                }
            }
        }
        next_history.push_back({{"color", turn}, {"participant", turn == 1 ? black_player : 1 - black_player}, {"move", square}});
        turn = 3 - turn;
    }
    if (turn != event_turn) throw std::runtime_error("Move event turn disagrees with replay");

    uint64_t legal = legal_moves(black, white, static_cast<int>(turn));
    auto& cells = next.at("board");
    next["legal_moves"] = Json::array();
    for (int square = 0; square < 64; ++square) {
        auto bit = 1ULL << (63 - square);
        cells[square] = black & bit ? 1 : white & bit ? 2 : 0;
        if (legal & bit) next["legal_moves"].push_back(square);
    }
    next["discs"] = {std::popcount(black), std::popcount(white)};
    next["turn"] = turn;
    next["revision"] = revision;
    next["clocks_ms"] = clocks;
    next["turn_started_ms"] = started;
    return next;
}

// observed_at is the HTTP request start, a conservative lower bound on server_now_ms.
inline std::vector<Leg> parse_match(const Json& match, const Json& bot_id,
        Millis server_now, Millis observed_at) {
    std::vector<Leg> result;
    if (!active(match) || !supported(match)) return result;
    int participant = same_id(match.value("bot_a", Json()), bot_id) ? 0 :
        same_id(match.value("bot_b", Json()), bot_id) ? 1 : -1;
    if (participant < 0) return result;
    const auto& state = match.at("state");
    if (state.value("version", 0) != 1) throw std::runtime_error("Unsupported FlipSight state version");
    if (!active(state)) return result;
    const auto& legs = state.at("legs");
    if (!legs.is_array() || legs.empty() || legs.size() > 2)
        throw std::runtime_error("Invalid FlipSight legs");
    const auto opening = parse_history(state.value("opening_history", Json()));
    bool played = false, history_known = true;
    for (const auto& leg : legs) {
        history_known = history_known && leg.contains("history");
        for (const auto& move : leg.value("history", Json::array())) {
            if (move.contains("auto") && move["auto"] == true) continue;
            if (move.contains("participant") && move["participant"].is_number_integer() &&
                    integer(move["participant"]) == participant && move.contains("move") &&
                    move["move"].is_number_integer() && integer(move["move"]) >= 0) played = true;
        }
    }
    for (size_t i = 0; i < legs.size(); ++i) {
        const auto& source = legs[i];
        // Finished legs may have null turns/clocks. They must not stop the other leg.
        if (!active(source)) continue;
        Leg leg;
        leg.match_id = integer(match.at("id"));
        if (!leg.match_id) throw std::runtime_error("Invalid FlipSight match id");
        leg.index = static_cast<int>(i);
        leg.opening = opening;
        leg.revision = integer(source.at("revision"));
        if (leg.revision < 0) throw std::runtime_error("Invalid FlipSight revision");
        leg.round = match.value("round_no", Json());
        leg.room = match.value("room_created_at", Json());
        leg.running = active(source);
        // v2 snapshots carry authoritative boards; revisions need not equal history length.
        leg.published = true;
        leg.turn = static_cast<int>(integer(source.at("turn")));
        leg.color = participant == black_participant(source, leg.index) ? 1 : 2;
        if (leg.turn != 1 && leg.turn != 2) {
            if (leg.running) throw std::runtime_error("Invalid FlipSight turn");
            continue;
        }
        const auto& cells = source.at("board");
        auto discs = read_board(cells);
        leg.black = discs[0]; leg.white = discs[1];
        if (source.contains("legal_moves")) {
            if (!source["legal_moves"].is_array()) throw std::runtime_error("Invalid FlipSight legal moves");
            for (const auto& move : source["legal_moves"]) {
                auto square = integer(move);
                if (square < 0 || square >= 64 || cells[static_cast<size_t>(square)] != 0)
                    throw std::runtime_error("Invalid FlipSight legal square");
                leg.legal |= 1ULL << (63 - square);
            }
        } else {
            leg.legal = legal_moves(leg.black, leg.white, leg.turn);
        }
        if (leg.published && leg.running && leg.legal != legal_moves(leg.black, leg.white, leg.turn))
            throw std::runtime_error("FlipSight legal moves disagree with standard Othello");
        const auto& clocks = source.at("clocks_ms");
        if (!clocks.is_array() || clocks.size() != 2) throw std::runtime_error("Invalid FlipSight clocks");
        Millis remaining = clock_ms(clocks[leg.color - 1]);
        if (leg.turn == leg.color && source.contains("turn_started_ms") && !source["turn_started_ms"].is_null())
            remaining -= std::max<Millis>(0, server_now - integer(source["turn_started_ms"]));
        leg.clock_deadline = observed_at + std::max<Millis>(0, remaining);
        leg.deadline = leg.clock_deadline;
        if (leg.match_id > 0 && history_known && !played && state.contains("started_ms"))
            leg.deadline = std::min(leg.deadline, observed_at + integer(state["started_ms"]) + 30000 - server_now);
        int placed = 0;
        for (const auto& move : source.value("history", Json::array())) {
            leg.history.emplace_back(move.at("color").get<int>(), move.at("move").get<int>());
            if (leg.history.back().second >= 0) ++placed;
        }
        if (source.contains("history")) {
            leg.start_empties = 64 - std::popcount(leg.black | leg.white) + placed;
            if (leg.history.empty()) {
                for (const auto& cell : cells) leg.initial_board += "-XO"[cell.get<int>()];
                leg.initial_board += leg.turn == 1 ? " X" : " O";
            }
        }
        result.push_back(leg);
    }
    return result;
}

inline bool same_line(const std::vector<Leg>& legs) {
    if (legs.size() < 2) return true;
    const auto& a = legs[0];
    const auto& b = legs[1];
    if (!std::equal(a.history.begin(), a.history.begin() + std::min(a.history.size(), b.history.size()), b.history.begin()))
        return false;
    if (a.history.size() == b.history.size()) return a.same_position(b);
    return true;
}

// Counts include each search's calling thread; the pool receives counts minus one.
inline std::array<int, 2> thread_plan(int total, bool shared, const std::array<bool, 2>& thinking,
        const std::array<bool, 2>& pondering) {
    std::array<int, 2> result{0, 0};
    for (int i = 0; i < 2; ++i) if (thinking[i] || pondering[i]) result[i] = 1;
    if (shared) {
        int selected = thinking[0] ? 0 : thinking[1] ? 1 : pondering[0] ? 0 : pondering[1] ? 1 : -1;
        result = {0, 0};
        if (selected >= 0) result[selected] = total;
    } else if (result[0] && result[1]) {
        result[0] = std::max(1, total / 2);
        result[1] = std::max(1, total - result[0]);
    } else {
        for (auto& count : result) if (count) count = total;
    }
    return result;
}

inline Millis search_budget(Millis remaining) {
    return std::max<Millis>(1, remaining - std::min<Millis>(5000, remaining / 2));
}

inline Millis send_at(int level, Millis started, Millis deadline, int empties, Millis transport_ms) {
    Millis turns_left = std::max(1, (empties + 1) / 2);
    Millis required = turns_left * (1000 + transport_ms) + 1000;
    return level >= 0 && level <= 10 && deadline - started > required ? started + 1000 : started;
}
} // namespace flipsight
