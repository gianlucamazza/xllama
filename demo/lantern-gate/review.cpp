// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Local quality review. This interactive transcript is separate from telemetry.
#include "scene.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {
using namespace xllama::lantern_gate;
using namespace std::chrono_literals;

void require(bool ok, const char* step) {
    if (!ok)
        throw std::runtime_error(step);
}

struct Route {
    Scene scene;
    bool local;

    void tap(Input input, int count = 1) {
        while (count-- > 0) {
            scene.tick(input);
            scene.tick({});
        }
    }

    void ask(Quest stage, const char* name) {
        tap({Direction::Still, 0, true});
        require(scene.panel == Panel::Questions, "open questions");
        for (int i = 0; i < 3; ++i) {
            if (i)
                tap({Direction::Still, 1});
            require(scene.choice == i, "select question");
            tap({Direction::Still, 0, true});
            const auto deadline = Scene::Clock::now() + 95s;
            while (scene.generating()) {
                require(Scene::Clock::now() < deadline, "wait for reply");
                std::this_thread::sleep_for(5ms);
                scene.tick({});
            }
            require(scene.panel == Panel::Reply && scene.world.quest() == stage,
                    "quest changed during dialogue");
            std::cout << name << " | " << Scene::questions[i] << " | " << scene.authored_reply()
                      << " | " << scene.reply() << std::endl;
            require(!local || scene.has_generated_reply(), "model fallback");
            tap({Direction::Still, 0, true});
        }
        tap({Direction::Still, 0, false, true});
    }

    void play() {
        using D = Direction;
        const Input confirm{D::Still, 0, true};
        tap({D::North}, 7);
        tap({D::East});
        ask(Quest::Searching, "Searching");
        tap({D::West});
        tap({D::North});
        tap(confirm);
        require(scene.panel == Panel::Locked, "locked gate");
        tap({D::Still, 0, false, true});
        tap({D::South}, 4);
        tap({D::West}, 2);
        tap(confirm);
        require(scene.world.has_key(), "pickup");
        tap({D::East}, 3);
        tap({D::North}, 3);
        ask(Quest::CarryingKey, "Carrying key");
        tap({D::West});
        tap({D::North});
        tap(confirm);
        require(scene.world.gate_open(), "unlock");
        tap({D::East});
        tap({D::South});
        ask(Quest::GateOpen, "Gate open");
        tap({D::West});
        tap({D::North}, 2);
        require(scene.world.quest() == Quest::Finished, "exit");
        tap(confirm);
        require(scene.world.quest() == Quest::Searching && scene.world.player() == Courtyard::spawn,
                "replay");
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc > 2)
        return 2;
    xllama::SessionHub hub;
    std::unique_ptr<xllama::Dialogue> worker;
    if (argc == 2) {
        xllama::SessionParams params;
        params.model_path = argv[1];
        params.n_ctx = 1024;
        params.n_threads = 3;
        worker = std::make_unique<xllama::Dialogue>(hub, params, 36);
    }
    Route route{Scene(worker.get()), worker != nullptr};
    for (int pass = 1; pass <= 2; ++pass) {
        try {
            std::cout << "Pass " << pass << std::endl;
            route.play();
        } catch (const std::exception& e) {
            std::cerr << "Pass " << pass << " failed at " << e.what() << std::endl;
            return 1;
        }
    }
}
