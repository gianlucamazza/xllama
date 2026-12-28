// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "courtyard.h"

#include <cstdlib>

namespace xllama::lantern_gate {

struct Input {
    Direction move = Direction::Still;
    int menu = 0;
    bool confirm = false;
    bool cancel = false;
};

// XInput's vertical axis is positive toward the north. Use the dominant
// component to prevent a diagonal push from taking two grid steps.
inline Input controller_input(short x, short y, bool up, bool down, bool a, bool b) {
    Input input{Direction::Still, int(down) - int(up), a, b};
    const int horizontal = std::abs(int(x));
    const int vertical = std::abs(int(y));
    if (horizontal >= 13500 || vertical >= 13500) {
        if (horizontal > vertical)
            input.move = x > 0 ? Direction::East : Direction::West;
        else
            input.move = y > 0 ? Direction::North : Direction::South;
    }
    return input;
}

enum class Panel { Explore, Questions, Reply, Locked };

struct Scene {
    Courtyard world;
    Panel panel = Panel::Explore;
    int choice = 0;
    static constexpr std::string_view questions[] = {"Where is the key?", "What lies beyond?",
                                                     "Let me through."};

    std::string_view reply() const {
        if (world.gate_open()) {
            constexpr std::string_view lines[] = {
                "The key stays in the lock. Leave it for the dawn patrol.",
                "Follow the high road. You'll see the harbour before sunrise.",
                "The way is clear. Go north, and mind the wet stones."};
            return lines[choice];
        }
        if (world.has_key()) {
            constexpr std::string_view lines[] = {
                "In your hand, traveller. Try it in the lock to the north.",
                "A winding path to the harbour. That key is your way out.",
                "You've earned your passage. Use the key at the north gate."};
            return lines[choice];
        }
        constexpr std::string_view lines[] = {
            "I left it on the stones by the west well. Look for the blue lantern.",
            "The harbour road. I can hear the bells from here on still nights.",
            "Even I need that key. Look beside the blue lantern to the west."};
        return lines[choice];
    }

    // One tick at 60 Hz. Keep button edges across panel transitions.
    void tick(Input input) {
        const bool confirm = input.confirm && !previous_.confirm;
        const bool cancel = input.cancel && !previous_.cancel;
        const bool select = input.menu && input.menu != previous_.menu;
        const bool changed = input.move != previous_.move;
        previous_ = input;
        if (panel != Panel::Explore) {
            world.step(Direction::Still, false);
            if (cancel)
                panel = Panel::Explore;
            else if (panel == Panel::Questions) {
                if (select)
                    choice = (choice + input.menu + 3) % 3;
                if (confirm)
                    panel = Panel::Reply;
            } else if (confirm)
                panel = panel == Panel::Reply ? Panel::Questions : Panel::Explore;
            return;
        }

        Direction direction = Direction::Still;
        if (changed || delay_ == 0) {
            direction = input.move;
            delay_ = 8;
        } else {
            --delay_;
        }
        switch (world.step(direction, confirm)) {
        case Action::Talk:
            choice = 0;
            panel = Panel::Questions;
            break;
        case Action::Locked:
            panel = Panel::Locked;
            break;
        case Action::Restart:
            choice = 0;
            break;
        default:
            break;
        }
    }

  private:
    Input previous_;
    int delay_ = 0;
};

} // namespace xllama::lantern_gate
