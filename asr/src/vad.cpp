#include "vad.h"

#include <algorithm>
#include <cmath>

namespace minutes {

Segmenter::Segmenter(Options o) : o_(o), frame_len_(std::size_t(o.sample_rate) * o.frame_ms / 1000) {}

std::vector<Utterance> Segmenter::push(const float* samples, std::size_t n) {
    std::vector<Utterance> done;
    pending_.insert(pending_.end(), samples, samples + n);
    std::size_t used = 0;
    while (pending_.size() - used >= frame_len_) {
        double sum = 0;
        for (std::size_t i = 0; i < frame_len_; ++i) sum += double(pending_[used + i]) * pending_[used + i];
        float db = float(10.0 * std::log10(sum / frame_len_ + 1e-10));
        used += frame_len_;
        frame(db, done);
        position_ += frame_len_;
    }
    pending_.erase(pending_.begin(), pending_.begin() + std::ptrdiff_t(used));
    return done;
}

void Segmenter::frame(float db, std::vector<Utterance>& done) {
    // The floor follows quiet frames quickly and loud ones slowly, so it tracks the room's noise.
    float rate = db < floor_db_ ? 0.2f : 0.002f;
    floor_db_ += (db - floor_db_) * rate;
    const std::size_t sr = std::size_t(o_.sample_rate);
    const bool voice = db > floor_db_ + o_.threshold_db && db > -55.0f;
    const std::size_t frame_end = position_ + frame_len_;
    if (voice) {
        if (!in_speech_) {
            in_speech_ = true;
            speech_start_ = position_;
        }
        last_voice_ = frame_end;
    }
    if (!in_speech_) return;
    const std::size_t silence = frame_end - last_voice_;
    const std::size_t length = frame_end - speech_start_;
    const bool paused = silence >= sr * o_.min_silence_ms / 1000;
    const bool too_long = length >= sr * o_.max_utterance_ms / 1000;
    if (paused || too_long) {
        const std::size_t pad = sr * o_.pad_ms / 1000;
        const std::size_t voiced = last_voice_ - speech_start_;
        if (voiced >= sr * o_.min_speech_ms / 1000)
            done.push_back({speech_start_ > pad ? speech_start_ - pad : 0, std::min(last_voice_ + pad, frame_end)});
        in_speech_ = false;
        if (too_long && !paused) {  // still talking: carry on in a new utterance
            in_speech_ = true;
            speech_start_ = frame_end;
        }
    }
}

std::optional<Utterance> Segmenter::flush() {
    if (!in_speech_ || last_voice_ <= speech_start_) return std::nullopt;
    in_speech_ = false;
    return Utterance{speech_start_, last_voice_};
}

}  // namespace minutes
