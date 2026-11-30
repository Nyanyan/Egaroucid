// Offline protocol checks for issue #667. No account or network is used.
#include <iostream>
#include "../../console/flipsight_http.hpp"
using namespace flipsight;

void require(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}
template<class F> void rejects(F test) {
    bool rejected = false;
    try { test(); } catch (const std::exception&) { rejected = true; }
    require(rejected, "invalid input accepted");
}
Json fixture() {
    std::vector<int> cells(64, 0);
    cells[27] = cells[36] = 2; cells[28] = cells[35] = 1;
    Json leg = {{"board", cells}, {"turn", 1}, {"revision", 0}, {"status", "active"},
        {"clocks_ms", {60000, 60000}}, {"turn_started_ms", 10000}, {"history", Json::array()},
        {"legal_moves", {19, 26, 37, 44}}};
    return {{"id", 123}, {"bot_a", 1}, {"bot_b", 2}, {"status", "running"},
        {"state", {{"version", 1}, {"status", "active"}, {"started_ms", 10000}, {"legs", {leg, leg}}}}};
}
void check_move_batch() {
    auto leg = fixture()["state"]["legs"][0];
    std::vector<int> board(64, 1);
    board[1] = board[57] = 2;
    board[2] = board[58] = 0;
    leg["board"] = board;
    leg["history"] = Json::array();
    leg["revision"] = 7;
    leg["placed"] = Json::parse(R"({"1":31,"2":27})");
    leg["black_participant"] = 1;
    leg["discs"] = {60, 2};
    leg["unrelated"] = "preserved";
    Json event = {{"index", 0}, {"moves", {"c1", "pass", "c8"}}, {"turn", 2},
        {"revision", 9}, {"clocks_ms", {30000, 24500}}, {"turn_started_ms", 13000}};
    auto next = apply_move_event(leg, 0, event);
    require(next.has_value(), "batch must append three history entries");
    require(next->at("history") == Json::array({
        {{"color", 1}, {"participant", 1}, {"move", 2}},
        {{"color", 2}, {"participant", 0}, {"move", -1}},
        {{"color", 1}, {"participant", 1}, {"move", 58}}}), "batch lost a move, pass or participant");
    require(next->at("board") == std::vector<int>(64, 1) && next->at("discs") == Json({64, 0}) &&
        next->at("placed") == Json({{"1", 33}, {"2", 27}}) && next->at("legal_moves").empty() && next->at("turn") == 2 &&
        next->at("revision") == 9 && next->at("clocks_ms") == event.at("clocks_ms") &&
        next->at("turn_started_ms") == 13000 && next->at("unrelated") == "preserved",
        "batch did not rebuild the leg view from all three moves");
    require(!apply_move_event(*next, 0, event), "an overlapping batch already in history must be ignored");
    leg.erase("black_participant");
    require(apply_move_event(leg, 1, event)->at("history")[0].at("participant") == 1,
        "leg 1 must default to participant 1 as black");
}

void check_move_placements() {
    auto leg = fixture()["state"]["legs"][0];
    leg["placed"] = {{"1", 0}, {"2", 0}};
    Json event = {{"index", 0}, {"moves", {"d3"}}, {"turn", 2}, {"revision", 1},
        {"clocks_ms", {59997, 60000}}, {"turn_started_ms", 10003}};
    auto after_black = apply_move_event(leg, 0, event);
    require(after_black && after_black->at("placed") == Json({{"1", 1}, {"2", 0}}), "black placement count");
    auto& known = after_black->at("history")[0];
    known["at_ms"] = 10003;
    known["eval"] = -2;
    known["opening"] = false;

    // The second update overlaps d3 and only adds the white move c3.
    event["moves"] = {"d3", "c3"};
    event["turn"] = 1;
    event["revision"] = 2;
    event["clocks_ms"] = {-0.25, 59997.75};
    event["turn_started_ms"] = 10006;
    auto after_white = apply_move_event(*after_black, 0, event);
    require(after_white && after_white->at("placed") == Json({{"1", 1}, {"2", 1}}),
        "white placement count or overlapping black move counted twice");
    require(after_white->at("history")[0] == known && after_white->at("clocks_ms") == event["clocks_ms"] &&
        !after_white->contains("result_discs"), "replay must preserve history metadata and fractional clocks");
    auto match = fixture();
    match["state"]["legs"] = Json::array({*after_white});
    require(parse_match(match, 1, 10006, 50000)[0].clock_deadline == 50000,
        "a negative fractional clock must yield zero remaining time");

    const std::array<Json, 5> malformed{58, nullptr, Json{{"1", 0}}, Json{{"1", 0}, {"2", 0.5}},
        Json{{"1", "0"}, {"2", 0}}};
    for (const auto& value : malformed) {
        leg["placed"] = value;
        auto next = apply_move_event(leg, 0, event);
        require(next && next->at("placed") == value && next->at("board") == after_white->at("board"),
            "malformed placement counts must not prevent replay");
    }
    leg.erase("placed");
    auto next = apply_move_event(leg, 0, event);
    require(next && !next->contains("placed") && next->at("board") == after_white->at("board"),
        "missing placement counts must not prevent replay");
}

int main() try {
    check_move_batch();
    check_move_placements();
    auto match = fixture();
    auto legs = parse_match(match, 1, 12000, 50000);
    require(legs.size() == 2 && legs[0].ours() && !legs[1].ours(), "paired colors");
    require(legs[0].deadline == 78000, "first move deadline");
    require(legs[0].clock_deadline == 108000, "the first-move limit must not shrink the game clock");
    require(legs[0].start_empties == 60, "start empties from the board and the history");
    auto no_history = match; no_history["state"]["legs"][0].erase("history");
    require(parse_match(no_history, 1, 12000, 50000)[0].start_empties == 0, "unknown start without history");
    auto fractional = match; fractional["id"] = -8; fractional["state"]["legs"][0]["clocks_ms"][0] = 60000.75;
    require(parse_match(fractional, 1, 12000, 50000)[0].deadline == 108000, "fractional millisecond clocks must round down conservatively");
    require(legs[0].legal == ((1ULL << 44) | (1ULL << 37) | (1ULL << 26) | (1ULL << 19)), "coordinate mask");
    require(legs[0].move_request(44)["move"] == 19 && legs[0].move_request(64)["move"] == -1, "coordinate conversion");
    require(legs[0].move_request(44, -5)["eval"] == -5 && legs[0].move_request(44, 70)["eval"] == 64 &&
            !legs[0].move_request(44).contains("eval") && !legs[0].move_request(64, 3).contains("eval"),
        "bot-match moves carry the evaluation in -64..64; passes and moves without a value do not");
    auto human_match = match; human_match["id"] = -8; human_match["round_no"] = 1; human_match["room_created_at"] = "2026-11-23 17:00:00";
    human_match["state"]["legs"].erase(1);
    require(!parse_match(human_match, 1, 12000, 50000)[0].move_request(44, 5).contains("eval"),
        "games against people send only the move");
    require(same_line(legs), "initial shared line");
    legs[0].history = {{1, 19}}; legs[1].history = {{1, 26}};
    require(!same_line(legs), "diverged histories");
    legs[1].history.clear();
    require(same_line(legs), "lagging shared leg");
    require(thread_plan(8, true, {true, false}, {false, true}) == std::array<int,2>{8,0}, "full threads shared");
    require(thread_plan(8, false, {true, true}, {false, false}) == std::array<int,2>{4,4}, "simultaneous searches");
    require(thread_plan(3, false, {true, false}, {false, true}) == std::array<int,2>{1,2}, "odd threads and ponder");
    require(thread_plan(1, false, {true, true}, {false, false}) == std::array<int,2>{1,1}, "one-thread simultaneous roots");
    require(send_at(10, 1000, 61000, 60, 200) == 2000, "low-level pacing");
    require(send_at(10, 1000, 2000, 60, 200) == 1000, "urgent move pacing");
    require(send_at(11, 1000, 61000, 60, 200) == 1000, "higher-level pacing");
    require(send_at(-1, 1000, 61000, 60, 200) == 1000, "time allocation pacing");
    match["state"]["legs"][0]["revision"] = 1;
    require(parse_match(match, 1, 12000, 50000)[0].published, "v2 boards are authoritative even when revision exceeds history length");
    match = fixture();
    match["state"]["legs"][0]["history"].push_back({{"auto", true}, {"participant", nullptr}, {"color", 2}, {"move", -1}});
    require(parse_match(match, 1, 12000, 50000).size() == 2, "server auto-pass with null participant must remain playable");
    match["state"]["legs"][0] = {{"status", "finished"}, {"turn", nullptr}, {"clocks_ms", nullptr}};
    auto remaining = parse_match(match, 2, 12000, 50000);
    require(remaining.size() == 1 && remaining[0].index == 1 && remaining[0].ours(), "finished null-valued leg must not stop the live leg");
    match = fixture();
    match["id"] = -7; match["round_no"] = 3; match["room_created_at"] = "room";
    legs = parse_match(match, 1, 12000, 50000);
    require(legs[0].deadline == 108000 && legs[0].move_request(44)["round_no"] == 3, "human clocks and identity");
    match = fixture(); match["state"]["game_mode"] = "anti";
    require(parse_match(match, 1, 12000, 50000).empty(), "unsupported rules");
    match = fixture(); match["state"]["legs"][0]["board"][0] = true;
    rejects([&] { parse_match(match, 1, 12000, 50000); });
    rejects([] { Endpoint("http://example.com/api"); });
    rejects([] { Endpoint("https://user@example.com/api"); });
    rejects([] { Endpoint("https://example.com/api?token=x"); });
    rejects([] { Endpoint("https://example.com:0/api"); });
    Endpoint endpoint("https://example.com:8443/api");
    require(endpoint.port == 8443 && endpoint.path == "/api", "endpoint parsing");
    std::vector<Json> events;
    EventLines lines([&](const Json& event) { events.push_back(event); });
    lines.append("{\"type\":\"hel", 12);
    std::string tail = "lo\"}\r\n\n{\"type\":\"ping\"}\n";
    lines.append(tail.data(), tail.size());
    require(events.size() == 2 && events[0]["type"] == "hello", "chunked NDJSON");
    rejects([&] { std::string huge(MAX_EVENT + 1, 'x'); lines.append(huge.data(), huge.size()); });
    std::cout << "PASS: FlipSight protocol, clocks, paired scheduling, pacing, endpoint validation, NDJSON\n";
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
