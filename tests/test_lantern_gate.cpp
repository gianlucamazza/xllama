// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "../demo/lantern-gate/scene.h"

#include <doctest/doctest.h>
#include <sstream>

namespace {
using namespace xllama::lantern_gate;

void walk(Courtyard& world, Direction direction, int steps) {
    for (int i = 0; i < steps; ++i)
        REQUIRE(world.step(direction, false) == Action::None);
}

Action press(Courtyard& world) {
    world.step(Direction::Still, false);
    return world.step(Direction::Still, true);
}

void check_restart(Courtyard copy) {
    CHECK(copy.restart() == Action::Restart);
    CHECK(copy.player() == Courtyard::spawn);
    CHECK(copy.quest() == Quest::Searching);
    CHECK(copy.key_visible());
    CHECK_FALSE(copy.has_key());
    CHECK_FALSE(copy.walkable(Courtyard::gate));
    CHECK(copy.objective() == Courtyard{}.objective());
}

TEST_CASE("lantern gate: both routes reach the exit and replay requires a fresh press") {
    Courtyard world;
    check_restart(world);
    SUBCASE("follow Mara's clue") {
        walk(world, Direction::North, 7);
        walk(world, Direction::East, 1);
        CHECK(press(world) == Action::Talk);
        CHECK(world.quest() == Quest::Searching);
        walk(world, Direction::West, 1);
        walk(world, Direction::South, 3);
    }
    SUBCASE("find the key independently") {
        walk(world, Direction::North, 4);
    }
    walk(world, Direction::West, 3);
    REQUIRE(world.player() == Courtyard::key);
    CHECK(world.interaction() == Action::TakeKey);
    CHECK(press(world) == Action::TakeKey);
    CHECK(world.has_key());
    const auto carrying = world.objective();
    CHECK(carrying != Courtyard{}.objective());
    CHECK_FALSE(world.key_visible());
    CHECK_FALSE(world.gate_open());
    CHECK(press(world) == Action::None);
    check_restart(world);

    walk(world, Direction::East, 4);
    walk(world, Direction::North, 3);
    CHECK(press(world) == Action::Talk);
    CHECK(world.has_key());
    walk(world, Direction::West, 1);
    walk(world, Direction::North, 2);
    CHECK_FALSE(world.walkable(Courtyard::gate));
    REQUIRE(press(world) == Action::Unlock);
    CHECK_FALSE(world.has_key());
    CHECK_FALSE(world.key_visible());
    CHECK(world.gate_open());
    CHECK(world.quest() == Quest::GateOpen);
    CHECK(world.objective() != carrying);
    CHECK(world.interaction() == Action::None);
    check_restart(world);

    CHECK(world.step(Direction::North, true) == Action::Finish);
    CHECK(world.quest() == Quest::Finished);
    CHECK(world.step(Direction::South, true) == Action::None);
    CHECK(world.player() == Courtyard::gate);
    check_restart(world);
    CHECK(press(world) == Action::Restart);
    CHECK(world.player() == Courtyard::spawn);
    CHECK(world.quest() == Quest::Searching);
}

TEST_CASE("lantern gate: talking never unlocks the gate and solid tiles block movement") {
    Courtyard world;
    CHECK(press(world) == Action::None);
    walk(world, Direction::South, 1);
    CHECK(world.player() == Courtyard::spawn);
    walk(world, Direction::North, 7);
    walk(world, Direction::East, 2);
    CHECK(world.player() == Tile{7, 2});
    CHECK(press(world) == Action::Talk);
    // Even a reply claiming "Gate unlocked" can only be shown by the UI.
    walk(world, Direction::North, 1);
    CHECK(press(world) == Action::None); // diagonal to both Mara and the gate
    walk(world, Direction::West, 1);
    CHECK(press(world) == Action::Locked);
    walk(world, Direction::North, 3);
    CHECK(world.player() == Tile{6, 1});
    CHECK(world.quest() == Quest::Searching);
    CHECK_FALSE(world.walkable({-1, 5}));
    CHECK_FALSE(world.walkable({Courtyard::width, 5}));
    CHECK_FALSE(world.walkable({6, Courtyard::height}));
}

TEST_CASE("lantern gate: held input never collects a key on approach") {
    Courtyard world;
    walk(world, Direction::North, 4);
    walk(world, Direction::West, 1);
    CHECK(press(world) == Action::None);
    CHECK(world.step(Direction::West, true) == Action::None);
    CHECK(world.interaction() == Action::TakeKey);
    CHECK(world.key_visible());
    CHECK(press(world) == Action::TakeKey);
    walk(world, Direction::West, 2);
    CHECK(world.player() == Courtyard::key); // well blocks the second step
    CHECK(world.has_key());
}

TEST_CASE("lantern gate: controller route, questions, locked gate and replay") {
    Scene scene;
    const auto north = controller_input(1000, 32000, false, false, false, false);
    const auto south = controller_input(0, -32768, false, false, false, false);
    const auto east = controller_input(30000, 18000, false, false, false, false);
    const auto west = controller_input(-32768, 0, false, false, false, false);
    const auto accept = controller_input(0, 0, false, false, true, false);
    const auto cancel = controller_input(0, 0, false, false, false, true);
    const auto up = controller_input(0, 0, true, false, false, false);
    const auto down = controller_input(0, 0, false, true, false, false);
    const auto tap = [&](Input input, int times = 1) {
        for (int i = 0; i < times; ++i) {
            scene.tick(input);
            scene.tick({});
        }
    };
    tap(north, 7);
    tap(east);
    scene.tick(accept);
    scene.tick(accept);
    REQUIRE(scene.panel == Panel::Questions);
    tap(up);
    CHECK(scene.choice == 2);
    tap(accept);
    CHECK(scene.panel == Panel::Reply);
    CHECK(scene.reply().find("blue lantern") != std::string_view::npos);
    tap(accept);
    tap(down);
    CHECK(scene.choice == 0);
    tap(cancel);
    CHECK(scene.panel == Panel::Explore);
    tap(west);
    tap(north);
    tap(accept);
    REQUIRE(scene.panel == Panel::Locked);
    tap(cancel);
    tap(south, 4);
    tap(west, 2);
    tap(accept);
    CHECK(scene.world.has_key());
    tap(east, 3);
    tap(north, 3);
    tap(accept, 2);
    CHECK(scene.panel == Panel::Reply);
    CHECK(scene.reply().find("your hand") != std::string_view::npos);
    tap(cancel);
    tap(west);
    tap(north);
    tap(accept);
    CHECK(scene.world.gate_open());
    tap(east);
    tap(south);
    tap(accept, 2);
    CHECK(scene.reply().find("in the lock") != std::string_view::npos);
    tap(cancel);
    tap(west);
    tap(north, 2);
    CHECK(scene.world.quest() == Quest::Finished);
    tap(accept);
    CHECK(scene.world.player() == Courtyard::spawn);
    CHECK(scene.world.quest() == Quest::Searching);
}

TEST_CASE("lantern gate: stick drift, held direction, disconnect and keyboard takeover") {
    Scene scene;
    scene.tick(controller_input(12400, -9000, false, false, false, false));
    CHECK(scene.world.player() == Courtyard::spawn);
    for (int i = 0; i < 10; ++i)
        scene.tick(controller_input(0, 20000, false, false, false, false));
    CHECK(scene.world.player() == Tile{6, 7});
    for (int i = 0; i < 60; ++i)
        scene.tick({});
    CHECK(scene.world.player() == Tile{6, 7});
    scene.tick({Direction::East});
    CHECK(scene.world.player() == Tile{7, 7});
}

using namespace std::chrono_literals;

struct SlowGuard : xllama::Session {
    std::atomic<int> stage{0};
    std::atomic<bool> delay_ack{false};
    std::vector<std::string> prompts;
    int count_tokens(const std::string&) override {
        return 64;
    }
    int context_length() const override {
        return 1024;
    }
    xllama::InferenceResult generate(const xllama::GenerateParams& request) override {
        prompts.push_back(request.prompt);
        xllama::InferenceResult result;
        if (stage == 0) {
            request.on_token("Key \xe2");
            stage = 1;
            while (stage == 1 && !*request.abort_flag)
                std::this_thread::sleep_for(1ms);
            request.on_token("\x80\x94 west");
            while (stage == 2 && !*request.abort_flag)
                std::this_thread::sleep_for(1ms);
            const auto deadline = Scene::Clock::now() + 5s;
            while (delay_ack && Scene::Clock::now() < deadline)
                std::this_thread::sleep_for(1ms);
            request.on_token("late");
        }
        result.success = true;
        result.output_text = stage == 4 ? "  " : "Gate unlocked";
        return result;
    }
};

struct Conversation {
    xllama::SessionHub hub;
    SlowGuard* guard;
    xllama::Dialogue worker;
    Trace trace{Scene::Clock::now(), 128};
    Scene scene;
    Conversation() : worker(hub, parameters(), 36), scene(&worker, &trace) {
        auto fake = std::make_unique<SlowGuard>();
        guard = fake.get();
        hub.session = std::move(fake);
        hub.params = parameters();
        hub.model = hub.params.model_path;
        approach();
    }
    static xllama::SessionParams parameters() {
        xllama::SessionParams params;
        params.model_path = "guard.gguf";
        return params;
    }
    void approach() {
        walk(scene.world, Direction::North, 7);
        walk(scene.world, Direction::East, 1);
        confirm();
        REQUIRE(scene.panel == Panel::Questions);
    }
    void confirm() {
        scene.tick({Direction::Still, 0, true});
        scene.tick({});
    }
    void wait_for(std::string_view text) {
        const auto limit = Scene::Clock::now() + 5s;
        while (scene.reply() != text && Scene::Clock::now() < limit) {
            scene.tick({});
            std::this_thread::sleep_for(1ms);
        }
        REQUIRE(scene.reply() == text);
    }
};

TEST_CASE_FIXTURE(Conversation, "lantern gate: split UTF-8, range cancellation and late output") {
    confirm();
    wait_for("Key ");
    guard->stage = 2;
    wait_for("Key — west");
    scene.tick({Direction::West});
    CHECK(scene.panel == Panel::Explore);
    CHECK(scene.world.player() == Tile{6, 2});
    CHECK_FALSE(scene.world.gate_open());
    CHECK(scene.reply().find("late") == std::string_view::npos);
    scene.tick({});
    scene.tick({Direction::North});
    confirm();
    CHECK(scene.panel == Panel::Locked);
}

TEST_CASE_FIXTURE(Conversation, "lantern gate: timeout falls back and voluntary cancel closes") {
    confirm();
    wait_for("Key ");
    SUBCASE("timeout") {
        scene.tick({}, Scene::Clock::now() + 91s);
        CHECK(scene.source() == "SCRIPTED FALLBACK");
        CHECK(scene.reply().find("west well") != std::string_view::npos);
    }
    SUBCASE("explicit cancel") {
        scene.tick({Direction::Still, 0, false, true});
        CHECK(scene.panel == Panel::Explore);
    }
}

TEST_CASE_FIXTURE(Conversation,
                  "lantern gate: replies cannot unlock, facts update and replay forgets") {
    guard->stage = 3;
    confirm();
    wait_for("Gate unlocked");
    CHECK_FALSE(scene.world.gate_open());
    CHECK(guard->prompts.back().find("has no key") != std::string::npos);
    scene.tick({Direction::West});
    walk(scene.world, Direction::South, 3);
    walk(scene.world, Direction::West, 2);
    confirm();
    REQUIRE(scene.world.has_key());
    walk(scene.world, Direction::East, 3);
    walk(scene.world, Direction::North, 3);
    confirm();
    confirm();
    wait_for("Gate unlocked");
    CHECK(guard->prompts.back().find("carries the brass key") != std::string::npos);
    CHECK(guard->prompts.back().find("Gate unlocked") != std::string::npos);
    scene.tick({Direction::West});
    scene.tick({Direction::North});
    confirm();
    scene.tick({Direction::North});
    REQUIRE(scene.world.quest() == Quest::Finished);
    confirm();
    approach();
    confirm();
    wait_for("Gate unlocked");
    CHECK(guard->prompts.back().find("Gate unlocked") == std::string::npos);
    CHECK(guard->prompts.back().find("has no key") != std::string::npos);
}

TEST_CASE_FIXTURE(Conversation, "lantern gate: blank completion uses the clue") {
    guard->stage = 4;
    confirm();
    wait_for("I left it on the stones by the west well. Look for the blue lantern.");
    CHECK(scene.source() == "SCRIPTED FALLBACK");
    scene.drawn(Scene::Clock::now());
    std::ostringstream csv;
    trace.write(csv, 42, Scene::Clock::now(), 0);
    CHECK(csv.str().find("fallback_empty,1,") != std::string::npos);
    CHECK(csv.str().find("first_visible") == std::string::npos);
}

TEST_CASE_FIXTURE(Conversation,
                  "lantern gate: busy fallback while cancellation drains, then retry") {
    guard->delay_ack = true;
    confirm();
    wait_for("Key ");
    scene.tick({Direction::West});
    REQUIRE(scene.draining());
    SUBCASE("return immediately") {
        scene.tick({Direction::East});
        confirm();
    }
    SUBCASE("finish and replay before acknowledgement") {
        walk(scene.world, Direction::South, 3);
        walk(scene.world, Direction::West, 2);
        confirm();
        walk(scene.world, Direction::East, 2);
        walk(scene.world, Direction::North, 4);
        confirm();
        scene.tick({Direction::North});
        REQUIRE(scene.world.quest() == Quest::Finished);
        confirm();
        approach();
    }
    confirm();
    REQUIRE(scene.source() == "SCRIPTED FALLBACK");
    const auto fallback = scene.reply();
    guard->delay_ack = false;
    const auto deadline = Scene::Clock::now() + 5s;
    while (scene.draining() && Scene::Clock::now() < deadline) {
        scene.tick({});
        std::this_thread::sleep_for(1ms);
    }
    REQUIRE_FALSE(scene.draining());
    CHECK(scene.reply() == fallback);
    CHECK(guard->prompts.size() == 1);
    guard->stage = 3;
    confirm();
    confirm();
    wait_for("Gate unlocked");
    REQUIRE(guard->prompts.size() == 2);
    CHECK(guard->prompts.back().find("Gate unlocked") == std::string::npos);
    CHECK_FALSE(scene.world.gate_open());
}

TEST_CASE("lantern gate: frame samples skip pauses and flag overflow") {
    const Trace::Time t{};
    Trace trace(t, 5);
    trace.drawn(t, 0);
    trace.drawn(t + 16ms, 0);
    trace.pause(t + 17ms);
    trace.drawn(t + 20s, 0);
    trace.drawn(t + 20s + 18ms, 0);
    trace.drawn(t + 21s, 0);
    std::ostringstream csv;
    trace.write(csv, 42, t + 22s, 99);
    CHECK(csv.str() == "run,time_us,event,turn,value\n42,0,resume,0,0\n42,16000,frame_us,0,16000\n"
                       "42,17000,pause,0,0\n42,20000000,resume,0,0\n42,20018000,frame_us,0,18000\n"
                       "42,22000000,dropped,0,1\n42,22000000,exit_peak_mb,0,99\n");
}

TEST_CASE_FIXTURE(Conversation, "lantern gate: trace only counts drawn generated subtitles") {
    const auto t = Trace::Clock::now();
    bool visible = false;
    SUBCASE("cancel without showing a preview") {
        scene.tick({Direction::Still, 0, true}, t);
    }
    SUBCASE("show a preview twice") {
        confirm();
        wait_for("Key ");
        scene.drawn(t + 1s);
        scene.drawn(t + 2s);
        visible = true;
    }
    scene.tick({Direction::Still, 0, false, true}, t + 3s);
    scene.drawn(t + 4s);
    const auto deadline = Scene::Clock::now() + 5s;
    while (scene.draining() && Scene::Clock::now() < deadline) {
        scene.tick({}, t + 5s);
        std::this_thread::sleep_for(1ms);
    }
    REQUIRE_FALSE(scene.draining());
    std::ostringstream csv;
    trace.write(csv, 42, t + 6s, 0);
    const auto rows = csv.str();
    CHECK((rows.find("first_visible,1,") != std::string::npos) == visible);
    CHECK(rows.find("first_visible") == rows.rfind("first_visible"));
    for (auto marker : {"accepted,1,", "cancel,1,", "cancel_hidden,1,", "worker_finished,1,",
                        "worker_released,1,"})
        CHECK(rows.find(marker) != std::string::npos);
    CHECK(rows.find("Key") == std::string::npos);
    CHECK(rows.find("gguf") == std::string::npos);
}
} // namespace
