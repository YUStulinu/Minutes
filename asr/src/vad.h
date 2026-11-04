// Cutting a live audio stream into utterances at pauses, so each can be transcribed as soon as
// it ends. An energy detector with an adaptive noise floor: a frame is speech when it is clearly
// louder than the quietest recent frames.
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace minutes {

struct Utterance {
    std::size_t start = 0;  // sample offsets in the stream
    std::size_t end = 0;
};

class Segmenter {
public:
    struct Options {
        int sample_rate = 16000;
        int frame_ms = 30;
        int min_silence_ms = 600;    // a pause this long ends an utterance
        int max_utterance_ms = 25000; // a monologue is cut here (Whisper handles up to 30 s)
        int min_speech_ms = 300;      // shorter blips are noise
        int pad_ms = 200;             // kept before and after speech
        float threshold_db = 9.0f;    // speech is this far above the noise floor
    };

    Segmenter() : Segmenter(Options{}) {}
    explicit Segmenter(Options o);

    // Feeds samples; returns any utterances that are now complete.
    std::vector<Utterance> push(const float* samples, std::size_t n);
    // The utterance still open at the end of the stream, if any.
    std::optional<Utterance> flush();

    float noise_floor_db() const { return floor_db_; }

private:
    void frame(float energy_db, std::vector<Utterance>& done);

    Options o_;
    std::size_t frame_len_;
    std::vector<float> pending_;
    std::size_t position_ = 0;  // samples consumed into whole frames
    float floor_db_ = -60.0f;
    bool in_speech_ = false;
    std::size_t speech_start_ = 0, last_voice_ = 0;
};

}  // namespace minutes
