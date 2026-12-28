// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "../demo/lantern-gate/scene.h"

#include <doctest/doctest.h>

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
} // namespace
