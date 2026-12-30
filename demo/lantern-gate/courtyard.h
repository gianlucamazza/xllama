// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <string_view>

namespace xllama::lantern_gate {

// Tile coordinates, with the origin at the north-west corner. The renderer
// can interpolate between steps without changing collision or interaction range.
struct Tile {
    int x;
    int y;

    constexpr bool operator==(Tile other) const {
        return x == other.x && y == other.y;
    }
};

enum class Direction { Still, North, South, East, West };
enum class Quest { Searching, CarryingKey, GateOpen, Finished };
enum class Action { None, Talk, Locked, TakeKey, Unlock, Finish, Restart };

class Courtyard {
  public:
    static constexpr int width = 13;
    static constexpr int height = 11;
    static constexpr Tile spawn{6, 9};
    static constexpr Tile gate{6, 0};
    static constexpr Tile mara{8, 2};
    static constexpr Tile well{2, 5};
    static constexpr Tile key{3, 5};

    Tile player() const {
        return player_;
    }
    Quest quest() const {
        return quest_;
    }
    bool key_visible() const {
        return quest_ == Quest::Searching;
    }
    bool has_key() const {
        return quest_ == Quest::CarryingKey;
    }
    bool gate_open() const {
        return quest_ == Quest::GateOpen || quest_ == Quest::Finished;
    }

    std::string_view objective() const {
        switch (quest_) {
        case Quest::Searching:
            return "Find the brass key by the blue lantern at the west well.";
        case Quest::CarryingKey:
            return "Use the brass key at the north gate.";
        case Quest::GateOpen:
            return "Walk through the north gate.";
        case Quest::Finished:
            return "You escaped the courtyard.";
        }
        return {};
    }

    bool walkable(Tile tile) const {
        if (tile == gate)
            return gate_open();
        return tile.x > 0 && tile.x < width - 1 && tile.y > 0 && tile.y < height - 1 &&
               !(tile == well || tile == mara);
    }

    // The prompt and the button handler share the same proximity rule.
    Action interaction() const {
        if (quest_ == Quest::Finished)
            return Action::Restart;
        if (near(mara))
            return Action::Talk;
        if (key_visible() && near(key))
            return Action::TakeKey;
        if (!gate_open() && near(gate))
            return has_key() ? Action::Unlock : Action::Locked;
        return Action::None;
    }

    // One movement step at most. Pass the current button level even when
    // stationary. A held press cannot trigger a new action after moving.
    // Dialogue is an outbound request only. Replies never enter this API.
    Action step(Direction direction, bool confirm) {
        const bool pressed = confirm && !held_;
        held_ = confirm;
        if (quest_ != Quest::Finished) {
            Tile next = player_;
            switch (direction) {
            case Direction::North:
                --next.y;
                break;
            case Direction::South:
                ++next.y;
                break;
            case Direction::East:
                ++next.x;
                break;
            case Direction::West:
                --next.x;
                break;
            case Direction::Still:
                break;
            }
            if (walkable(next))
                player_ = next;
            if (player_ == gate) {
                quest_ = Quest::Finished;
                return Action::Finish;
            }
        }
        const Action action = pressed ? interaction() : Action::None;
        switch (action) {
        case Action::TakeKey:
            quest_ = Quest::CarryingKey;
            break;
        case Action::Unlock:
            quest_ = Quest::GateOpen;
            break;
        case Action::Restart:
            return restart();
        default:
            break;
        }
        return action;
    }

    // The scene controller also clears the conversation on this event.
    Action restart() {
        player_ = spawn;
        quest_ = Quest::Searching;
        return Action::Restart;
    }

  private:
    bool near(Tile target) const {
        const int dx = player_.x - target.x;
        const int dy = player_.y - target.y;
        return dx * dx + dy * dy <= 1;
    }

    Tile player_ = spawn;
    Quest quest_ = Quest::Searching;
    bool held_ = false;
};

} // namespace xllama::lantern_gate
