// Minimal JSON output: Minutes writes one JSON object per line on stdout.
#pragma once

#include <string>
#include <vector>

namespace minutes {

std::string json_string(const std::string& s);

struct Word {
    std::string text;
    double start = 0, end = 0;  // seconds
    float p = 0;                // the model's confidence
};

struct Segment {
    double start = 0, end = 0;
    std::string text;
    std::vector<Word> words;
};

std::string to_json(const Segment& s);

}  // namespace minutes
