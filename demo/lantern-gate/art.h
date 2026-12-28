// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "courtyard.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace xllama::lantern_gate {

// A small opaque BGRA surface. The courtyard is painted once and copied
// before adding the moving sprites, rain and light each frame.
class Art {
    using Color = std::uint32_t;
    unsigned seed_ = 716;
    int random(int n) {
        seed_ = seed_ * 1664525u + 1013904223u;
        return static_cast<int>((seed_ >> 8) % n);
    }

    void rect(int x, int y, int w, int h, Color color) {
        const int left = std::max(0, x), right = std::min(width, x + w);
        if (right <= left)
            return;
        for (int j = std::max(0, y); j < std::min(height, y + h); ++j)
            std::fill(pixels.begin() + j * width + left, pixels.begin() + j * width + right,
                      color | 0xff000000);
    }
    void oval(int x, int y, int rx, int ry, Color color) {
        for (int j = -ry; j <= ry; ++j) {
            const int r = static_cast<int>(rx * std::sqrt(1.0 - double(j * j) / (ry * ry)));
            rect(x - r, y + j, 2 * r + 1, 1, color);
        }
    }
    void glow(int x, int y, int radius, Color tint) {
        for (int j = std::max(0, y - radius); j < std::min(height, y + radius); ++j)
            for (int i = std::max(0, x - radius); i < std::min(width, x + radius); ++i) {
                const int weight = radius * radius - (i - x) * (i - x) - (j - y) * (j - y);
                if (weight <= 0)
                    continue;
                const float f = float(weight) / (radius * radius);
                auto& pixel = pixels[j * width + i];
                Color out = 0xff000000;
                for (int shift : {0, 8, 16}) {
                    int add = static_cast<int>(((tint >> shift) & 255) * f * f);
                    out |= static_cast<Color>(std::min(255, int((pixel >> shift) & 255) + add))
                           << shift;
                }
                pixel = out;
            }
    }
    void stone(int x, int y, int w, int h) {
        rect(x, y, w, h, 0x101d30);
        rect(x + 1, y + 1, w - 1, h - 2, 0x293950 + random(4) * 0x050607);
        rect(x + 1, y + 1, w - 2, 1, 0x586579);
        rect(x + 2 + random(w - 5), y + 3, 2, 1, 0x233145);
    }
    void bush(int x, int y, int r) {
        oval(x, y + 3, r + 1, r, 0x0b1926);
        oval(x, y, r, r, 0x103036);
        for (int i = 0; i < r * 3; ++i) {
            int dx = random(2 * r) - r, dy = random(2 * r) - r;
            if (dx * dx + dy * dy < r * r)
                rect(x + dx, y + dy, 3 + random(3), 2,
                     dy < 0 ? 0x21534c + random(3) * 0x08100a : 0x173f40);
        }
    }
    void lamp(int x, int y, bool blue) {
        rect(x - 2, y, 4, 13, 0x1e1c28);
        rect(x - 5, y - 6, 11, 11, 0x101725);
        rect(x - 6, y - 6, 13, 2, 0xb27b44);
        rect(x - 3, y - 9, 7, 3, 0x785038);
        rect(x, y - 11, 1, 2, 0xffd26b);
        rect(x - 3, y - 4, 7, 7, blue ? 0x17caff : 0xff9a32);
        rect(x - 1, y - 3, 3, 5, 0xfff9cd);
        glow(x, y, 25, blue ? 0x086dc0 : 0xb34b12);
    }
    void person(int x, int y, bool guard, int bob) {
        constexpr Color ink = 0x10152a;
        oval(x, y + 7, 9, 3, 0x101e29);
        if (guard) {
            rect(x + 8, y - 15, 2, 23, 0xa37645);
            oval(x + 9, y - 16, 2, 4, 0xbad5d4);
        }
        rect(x - 5, y + 2, 4, 6, ink);
        rect(x + 2, y + 2, 4, 6, ink);
        y -= bob;
        rect(x - 7, y - 5, 15, 10, ink);
        rect(x - 6, y - 4, 13, 7, guard ? 0x637695 : 0xae362a);
        rect(x - 4, y - 4, 7, 6, guard ? 0x91acbd : 0xef582c);
        rect(x - 4, y, 9, 2, 0x663444);
        rect(x, y, 2, 2, 0xffdc71);
        oval(x, y - 9, 8, 7, ink);
        oval(x, y - 10, 7, 6, guard ? 0x7799aa : 0xce4527);
        oval(x - 1, y - 12, 5, 3, guard ? 0xc7d7ce : 0xff8038);
        rect(x - 5, y - 11, 11, 7, ink);
        rect(x - 3, y - 10, 8, 5, guard ? 0x945543 : 0x5e3340);
        rect(x - 2, y - 9, 1, 2, 0xffedb2);
        rect(x + 3, y - 9, 1, 2, 0xffedb2);
        rect(x - 6, y - 5, 13, 2, guard ? 0x284053 : 0xffae41);
        if (guard) {
            rect(x - 1, y - 19, 3, 8, 0xeeba57);
            rect(x - 5, y - 20, 6, 3, 0xb63343);
            rect(x - 8, y - 19, 4, 5, 0xdf5146);
        } else {
            rect(x - 9, y - 4, 4, 3, 0xff792e);
            rect(x - 12, y - 2, 4, 2, 0xed492a);
        }
    }

  public:
    static constexpr int width = 320, height = 300;
    std::array<Color, width * height> pixels{};
    static int sx(Tile tile) {
        return 16 + 24 * tile.x;
    }
    static int sy(Tile tile) {
        return 30 + 24 * tile.y;
    }

    void landscape() {
        rect(0, 0, width, height, 0x0e1e30);
        for (int y = 40; y < 270; y += 4)
            for (int x = 20; x < 300; x += 5)
                rect(x, y, 5, 4, 0x19373e + random(4) * 0x020503);
        for (int i = 0; i < 4000; ++i) {
            int x = random(width), y = 40 + random(230);
            rect(x, y, 1 + random(3), 1, random(2) ? 0x29544f : 0x132e37);
            if (random(18) == 0)
                rect(x, y - 1, 1, 2, 0x408166);
        }
        // Interrupted courses of damp paving connect the gate, guard and well.
        for (int y = 35; y < 260; y += 6)
            for (int x = 25 + random(9); x < 295; x += 10) {
                const int dx = std::abs(x - 156);
                const int dy = std::abs(y - 148);
                if (dx < 12 + random(17) || (x > 58 && x < 171 && dy < 8 + random(14)) ||
                    (x < 216 && x > 156 && std::abs(y - 75) < 9 + random(10))) {
                    int w = 6 + random(4);
                    rect(x, y, w, 5, 0x263e49 + random(5) * 0x050606);
                    rect(x + 1, y, w - 2, 1, 0x587076);
                    if (random(6) == 0)
                        rect(x + 1, y + 3, w - 3, 1, 0x75949c);
                }
            }
        for (int y = 0; y < 45; y += 8)
            for (int x = -random(14); x < width; x += 16)
                stone(x, y, 16, 8);
        for (int y = 42; y < 270; y += 8)
            for (int x : {0, 14, 292, 306})
                stone(x, y, 14, 8);
        for (int x = 0; x < width; x += 16)
            for (int y = 258; y < height; y += 8)
                stone(x, y, 16, 8);
        for (int x : {35, 97, 223, 285}) {
            for (int y = 0; y < 50; y += 8)
                stone(x - 10, y, 20, 8);
            stone(x - 12, 41, 24, 10);
            rect(x - 6, 0, 13, 29, 0x64273a);
            rect(x - 5, 1, 11, 25, 0xa23a43);
            for (int j = -4; j <= 4; ++j)
                rect(x - 4 + std::abs(j), 13 + j, 9 - 2 * std::abs(j), 1, 0xffc15c);
        }
        for (int i = 0; i < 105; ++i) {
            int y = random(300);
            bush(random(2) ? random(27) : 294 + random(26), y, 6 + random(9));
            int x = random(320);
            bush(x, 274 + random(26), 9 + random(10));
            if (std::abs(x - 160) > 44)
                bush(x, random(10), 5 + random(10));
        }
        for (int y : {58, 111, 186, 238})
            for (int x : {32, 288})
                bush(x, y, 8);
        for (int i = 0; i < 90; ++i) {
            int x = 34 + random(250), y = 54 + random(195);
            if (std::abs(x - 160) > 39 && std::abs(y - 150) > 23)
                rect(x, y, 2, 2, random(2) ? 0xa48ad2 : 0xb09d56);
        }
        // Well, pulley beam and split shingle roof.
        const int x = sx(Courtyard::well), y = sy(Courtyard::well);
        oval(x, y + 7, 18, 6, 0x101f2a);
        oval(x, y + 2, 14, 8, 0x364355);
        for (int i = -12; i <= 12; i += 6)
            rect(x + i, y, 1, 8, 0x182535);
        oval(x, y - 3, 15, 7, 0x879294);
        oval(x, y - 3, 11, 5, 0x142535);
        oval(x, y - 1, 9, 3, 0x186181);
        rect(x - 6, y - 2, 7, 1, 0x7ae1ed);
        for (int i : {-12, 10})
            rect(x + i, y - 22, 3, 20, 0x775039);
        for (int j = 0; j < 12; ++j) {
            rect(x - 6 - j, y - 32 + j, 13 + j * 2, 1, j % 4 == 0 ? 0x161e38 : 0x355082);
            rect(x - 6 - j, y - 32 + j, 4, 1, 0x6786a8);
        }
        rect(x - 16, y - 20, 33, 2, 0x382738);
        // Stone arch and recessed doorway.
        oval(160, 28, 29, 28, 0x142033);
        for (int i = 0; i <= 12; ++i) {
            float a = i * 3.141593f / 12;
            stone(154 + int(24 * std::cos(a)), 24 - int(22 * std::sin(a)), 12, 10);
        }
        for (int x0 : {130, 178})
            for (int j = 26; j < 51; j += 8)
                stone(x0, j, 12, 8);
        oval(160, 29, 18, 17, 0x0b1524);
        rect(142, 29, 36, 19, 0x0b1524);
    }

    void frame(const Courtyard& world, int tick, int px, int py) {
        if (!world.gate_open()) {
            for (int x = -15; x <= 15; x += 5) {
                int y = 14 + x * x / 20;
                rect(158 + x, y, 4, 47 - y, 0x754135);
                rect(158 + x, y, 1, 47 - y, 0xb57046);
            }
            for (int y : {29, 40})
                rect(143, y, 34, 3, 0x302334);
            rect(156, 30, 9, 9, 0xffc552);
            rect(159, 32, 3, 5, 0x623b36);
        } else {
            glow(160, 40, 25, 0x1c9075);
            for (int i = -5; i <= 5; ++i)
                rect(160 + i, 28 + std::abs(i), 1, 2, 0xf5ffbf);
        }
        for (int x : {126, 194})
            lamp(x, 38, false);
        lamp(47, 141, true);
        const int bob = (tick / 32) % 2;
        if (world.key_visible()) {
            int x = sx(Courtyard::key), y = sy(Courtyard::key) - bob * 2;
            oval(x - 4, y, 5, 5, 0xffc83e);
            oval(x - 4, y, 3, 3, 0x35413c);
            rect(x, y - 1, 10, 3, 0xffcd48);
            rect(x + 7, y, 2, 5, 0xffcd48);
            rect(x + 3, y, 2, 4, 0xffcd48);
            glow(x, y, 17, 0x67460c);
        }
        person(sx(Courtyard::mara), sy(Courtyard::mara), true, bob);
        person(px, py, false, 1 - bob);
        for (int i = 0; i < 96; ++i) {
            int y = (i * 37 + tick * 2) % height;
            int x = (i * 113 + 320 - y / 4) % width;
            for (int k = 0; k < 4; ++k)
                rect(x - k / 3, y + k, 1, 1, 0x507185);
        }
    }
};
} // namespace xllama::lantern_gate
