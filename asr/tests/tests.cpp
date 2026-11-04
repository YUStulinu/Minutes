// Tests for the parts of minutes-asr that do not need a model: WAV files, cutting at pauses, JSON.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "json.h"
#include "vad.h"
#include "wav.h"

using namespace minutes;

static int failures = 0;
#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

static std::vector<float> tone(double seconds, float amplitude, int rate = SAMPLE_RATE) {
    std::vector<float> v(std::size_t(seconds * rate));
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = amplitude * float(std::sin(2 * 3.14159265 * 220 * double(i) / rate));
    return v;
}

static std::vector<float> noise(double seconds, float amplitude) {
    std::vector<float> v(std::size_t(seconds * SAMPLE_RATE));
    unsigned x = 12345;
    for (float& s : v) {
        x = x * 1103515245u + 12345u;
        s = amplitude * (float((x >> 16) & 0x7FFF) / 16384.0f - 1.0f);
    }
    return v;
}

static void wav_round_trip() {
    auto path = (std::filesystem::temp_directory_path() / "minutes-test.wav").string();
    auto a = tone(0.5, 0.4f);
    CHECK(write_wav(path, a));
    std::vector<float> b;
    CHECK(read_wav(path, b));
    CHECK(b.size() == a.size());
    double err = 0;
    for (std::size_t i = 0; i < a.size(); ++i) err = std::max(err, double(std::abs(a[i] - b[i])));
    CHECK(err < 1e-3);
    std::string why;
    CHECK(!read_wav(path + ".missing", b, &why) && !why.empty());
    std::filesystem::remove(path);
}

static void resampling_keeps_duration() {
    auto a = tone(1.0, 0.3f, 48000);
    auto b = resample(a, 48000, SAMPLE_RATE);
    CHECK(b.size() == 16000);
}

static void segmenter_cuts_at_pauses() {
    // Quiet room, 2 s of speech, a 1 s pause, 1.5 s of speech, quiet.
    std::vector<float> s = noise(1.0, 0.001f);
    for (auto part : {tone(2.0, 0.3f), noise(1.0, 0.001f), tone(1.5, 0.3f), noise(1.0, 0.001f)}) s.insert(s.end(), part.begin(), part.end());
    Segmenter seg;
    std::vector<Utterance> got;
    for (std::size_t i = 0; i < s.size(); i += 1600) {  // arrives in 100 ms pieces
        auto u = seg.push(s.data() + i, std::min<std::size_t>(1600, s.size() - i));
        got.insert(got.end(), u.begin(), u.end());
    }
    if (auto last = seg.flush()) got.push_back(*last);
    CHECK(got.size() == 2);
    if (got.size() == 2) {
        CHECK(std::abs(got[0].start / 16000.0 - 1.0) < 0.3);
        CHECK(std::abs(got[0].end / 16000.0 - 3.0) < 0.3);
        CHECK(std::abs(got[1].start / 16000.0 - 4.0) < 0.3);
    }
}

static void segmenter_ignores_blips_and_cuts_monologues() {
    std::vector<float> s = noise(1.0, 0.001f);
    auto blip = tone(0.1, 0.3f);
    s.insert(s.end(), blip.begin(), blip.end());
    auto quiet = noise(1.0, 0.001f);
    s.insert(s.end(), quiet.begin(), quiet.end());
    Segmenter seg;
    CHECK(seg.push(s.data(), s.size()).empty());
    Segmenter::Options o;
    o.max_utterance_ms = 5000;
    Segmenter mono(o);
    auto talk = tone(12.0, 0.3f);
    auto parts = mono.push(talk.data(), talk.size());
    CHECK(parts.size() == 2);  // cut at 5 s and 10 s; the rest is still open
}

static void json_escaping() {
    CHECK(json_string("a\"b\\c\nd") == "\"a\\\"b\\\\c\\nd\"");
    Segment s{1.5, 2.25, "Hello", {{"Hello", 1.5, 2.25, 0.9f}}};
    CHECK(to_json(s) == "{\"start\": 1.50, \"end\": 2.25, \"text\": \"Hello\", \"words\": [{\"w\": \"Hello\", \"start\": 1.50, \"end\": 2.25, \"p\": 0.90}]}");
}

int main() {
    wav_round_trip();
    resampling_keeps_duration();
    segmenter_cuts_at_pauses();
    segmenter_ignores_blips_and_cuts_monologues();
    json_escaping();
    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
