// minutes-asr: speech to text with whisper.cpp, as JSON lines on stdout.
//
//   minutes-asr file <audio.wav> --model ggml-large-v3-turbo.bin [--vad-model ggml-silero.bin]
//       Transcribes a recording; one line per segment, with word timings.
//   minutes-asr live --model ggml-large-v3-turbo.bin [--record meeting.wav] [--device N]
//       Listens to the microphone and transcribes each utterance as soon as the speaker pauses.
//       Ends on "stop" (or end of input) on stdin; the recording can then be diarised.
//   minutes-asr vad <audio.wav> --vad-model ggml-silero.bin
//       Speech regions only ({"start": s, "end": s} lines), from Silero VAD: what diarisation
//       clusters.
//   minutes-asr devices
//       Lists the capture devices.
//
// Segment lines: {"start": s, "end": s, "text": "...", "words": [{"w", "start", "end", "p"}]}.
// Status lines go to stderr.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// windows.h (pulled in by miniaudio) must not define min and max macros.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_PLAYBACK
#include "miniaudio.h"

#include "json.h"
#include "vad.h"
#include "wav.h"
#include "whisper.h"

using namespace minutes;

namespace {

struct Options {
    std::string model;
    std::string vad_model;
    std::string record;
    std::string language = "en";
    int device = -1;
    int threads = 4;
    int beam = 5;
    bool verbose = false;
};

void quiet_log(enum ggml_log_level, const char*, void*) {}

whisper_context* load(const Options& o) {
    if (!o.verbose) whisper_log_set(quiet_log, nullptr);
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = true;
    whisper_context* ctx = whisper_init_from_file_with_params(o.model.c_str(), cp);
    if (!ctx) std::cerr << "cannot load the model " << o.model << "\n";
    return ctx;
}

whisper_full_params params(const Options& o) {
    whisper_full_params p = whisper_full_default_params(o.beam > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    p.beam_search.beam_size = o.beam;
    p.language = o.language.c_str();
    p.n_threads = o.threads;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_timestamps = false;
    p.print_special = false;
    p.token_timestamps = true;
    p.suppress_nst = true;  // no "[music]"-style tokens
    if (!o.vad_model.empty()) {
        // Silero VAD inside whisper.cpp: silences are skipped, which stops the model inventing
        // words in long quiet stretches of a meeting.
        p.vad = true;
        p.vad_model_path = o.vad_model.c_str();
    }
    return p;
}

// Runs Whisper on samples and returns its segments, shifted by `offset` seconds.
std::vector<Segment> transcribe(whisper_context* ctx, const whisper_full_params& p, const std::vector<float>& pcm, double offset) {
    std::vector<Segment> out;
    if (pcm.empty() || whisper_full(ctx, p, pcm.data(), int(pcm.size())) != 0) return out;
    const whisper_token eot = whisper_token_eot(ctx);
    for (int i = 0; i < whisper_full_n_segments(ctx); ++i) {
        Segment s;
        s.start = offset + whisper_full_get_segment_t0(ctx, i) / 100.0;
        s.end = offset + whisper_full_get_segment_t1(ctx, i) / 100.0;
        s.text = whisper_full_get_segment_text(ctx, i);
        if (!s.text.empty() && s.text[0] == ' ') s.text.erase(0, 1);
        // Tokens to words: a token starting with a space starts a new word.
        for (int j = 0; j < whisper_full_n_tokens(ctx, i); ++j) {
            whisper_token_data td = whisper_full_get_token_data(ctx, i, j);
            if (td.id >= eot) continue;
            std::string t = whisper_full_get_token_text(ctx, i, j);
            if (t.empty()) continue;
            double t0 = offset + td.t0 / 100.0, t1 = offset + td.t1 / 100.0;
            if (s.words.empty() || t[0] == ' ') {
                s.words.push_back({t[0] == ' ' ? t.substr(1) : t, t0, t1, td.p});
            } else {
                Word& w = s.words.back();
                w.text += t;
                w.end = t1;
                w.p = std::min(w.p, td.p);
            }
        }
        // With VAD, whisper.cpp maps segment times back to the original audio but leaves token
        // times on the shortened audio; spread the words over the segment's real span.
        if (!s.words.empty()) {
            double lo = s.words.front().start, hi = lo;
            for (const Word& w : s.words) hi = std::max(hi, w.end);
            double scale = hi > lo ? (s.end - s.start) / (hi - lo) : 0.0;
            for (Word& w : s.words) {
                w.start = s.start + (w.start - lo) * scale;
                w.end = std::max(w.start, s.start + (w.end - lo) * scale);
            }
        }
        if (!s.text.empty()) out.push_back(std::move(s));
    }
    return out;
}

int run_file(const std::string& path, const Options& o) {
    std::vector<float> pcm;
    std::string error;
    if (!read_wav(path, pcm, &error)) {
        std::cerr << error << "\n";
        return 1;
    }
    whisper_context* ctx = load(o);
    if (!ctx) return 1;
    auto t0 = std::chrono::steady_clock::now();
    for (const Segment& s : transcribe(ctx, params(o), pcm, 0.0)) std::cout << to_json(s) << "\n";
    std::cout.flush();
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "transcribed " << pcm.size() / double(SAMPLE_RATE) << " s of audio in " << secs << " s\n";
    whisper_free(ctx);
    return 0;
}

int run_vad(const std::string& path, const Options& o) {
    std::vector<float> pcm;
    std::string error;
    if (!read_wav(path, pcm, &error)) {
        std::cerr << error << "\n";
        return 1;
    }
    if (!o.verbose) whisper_log_set(quiet_log, nullptr);
    whisper_vad_context_params cp = whisper_vad_default_context_params();
    cp.n_threads = o.threads;
    whisper_vad_context* vctx = whisper_vad_init_from_file_with_params(o.vad_model.c_str(), cp);
    if (!vctx) {
        std::cerr << "cannot load the VAD model " << o.vad_model << "\n";
        return 1;
    }
    whisper_vad_params vp = whisper_vad_default_params();
    whisper_vad_segments* segs = whisper_vad_segments_from_samples(vctx, vp, pcm.data(), int(pcm.size()));
    if (!segs) {
        whisper_vad_free(vctx);
        return 1;
    }
    char buf[96];
    for (int i = 0; i < whisper_vad_segments_n_segments(segs); ++i) {
        // Segment times are in centiseconds.
        std::snprintf(buf, sizeof buf, "{\"start\": %.2f, \"end\": %.2f}", whisper_vad_segments_get_segment_t0(segs, i) / 100.0,
                      whisper_vad_segments_get_segment_t1(segs, i) / 100.0);
        std::cout << buf << "\n";
    }
    whisper_vad_free_segments(segs);
    whisper_vad_free(vctx);
    return 0;
}

// Audio from the capture callback to the main thread.
struct Capture {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<float> buffer;
};

void on_audio(ma_device* dev, void*, const void* input, ma_uint32 frames) {
    auto* cap = static_cast<Capture*>(dev->pUserData);
    const float* in = static_cast<const float*>(input);
    {
        std::lock_guard<std::mutex> lock(cap->mu);
        cap->buffer.insert(cap->buffer.end(), in, in + frames);
    }
    cap->cv.notify_one();
}

int list_devices() {
    ma_context context;
    if (ma_context_init(nullptr, 0, nullptr, &context) != MA_SUCCESS) return 1;
    ma_device_info* capture = nullptr;
    ma_uint32 n = 0;
    ma_context_get_devices(&context, nullptr, nullptr, &capture, &n);
    for (ma_uint32 i = 0; i < n; ++i)
        std::cout << "{\"device\": " << i << ", \"name\": " << json_string(capture[i].name)
                  << ", \"default\": " << (capture[i].isDefault ? "true" : "false") << "}\n";
    ma_context_uninit(&context);
    return 0;
}

int run_live(const Options& o) {
    whisper_context* ctx = load(o);
    if (!ctx) return 1;
    whisper_full_params p = params(o);
    p.vad = false;  // the segmenter already cuts at pauses

    ma_context context;
    ma_context_init(nullptr, 0, nullptr, &context);
    ma_device_info* devices = nullptr;
    ma_uint32 n_devices = 0;
    ma_context_get_devices(&context, nullptr, nullptr, &devices, &n_devices);
    Capture cap;
    ma_device_config cfg = ma_device_config_init(ma_device_type_capture);
    cfg.capture.format = ma_format_f32;
    cfg.capture.channels = 1;
    cfg.sampleRate = SAMPLE_RATE;
    cfg.dataCallback = on_audio;
    cfg.pUserData = &cap;
    if (o.device >= 0 && ma_uint32(o.device) < n_devices) cfg.capture.pDeviceID = &devices[o.device].id;
    ma_device device;
    if (ma_device_init(&context, &cfg, &device) != MA_SUCCESS || ma_device_start(&device) != MA_SUCCESS) {
        std::cerr << "cannot open the microphone\n";
        return 1;
    }
    std::cerr << "listening on " << device.capture.name << "\n";

    std::atomic<bool> stop{false};
    std::thread input([&] {
        std::string line;
        while (std::getline(std::cin, line))
            if (line == "stop") break;
        stop = true;
        cap.cv.notify_one();
    });

    Segmenter seg;
    std::vector<float> stream;  // everything heard, for the recording and for cutting utterances
    auto emit = [&](Utterance u) {
        std::vector<float> chunk(stream.begin() + std::ptrdiff_t(u.start), stream.begin() + std::ptrdiff_t(u.end));
        for (const Segment& s : transcribe(ctx, p, chunk, u.start / double(SAMPLE_RATE))) std::cout << to_json(s) << std::endl;
    };
    while (!stop) {
        std::vector<float> got;
        {
            std::unique_lock<std::mutex> lock(cap.mu);
            cap.cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return !cap.buffer.empty() || stop.load(); });
            got.swap(cap.buffer);
        }
        if (got.empty()) continue;
        stream.insert(stream.end(), got.begin(), got.end());
        for (Utterance u : seg.push(got.data(), got.size())) emit(u);
    }
    ma_device_uninit(&device);
    ma_context_uninit(&context);
    if (auto last = seg.flush()) emit(*last);
    if (!o.record.empty()) {
        write_wav(o.record, stream);
        std::cerr << "recording saved to " << o.record << "\n";
    }
    input.detach();
    whisper_free(ctx);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: minutes-asr file <audio.wav> | vad <audio.wav> | live | devices  [--model m] [--vad-model v] [--record out.wav] "
                     "[--device n] [--threads n] [--beam n] [--language en] [--verbose]\n";
        return 2;
    }
    std::string cmd = argv[1];
    Options o;
    std::string path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") o.model = next();
        else if (a == "--vad-model") o.vad_model = next();
        else if (a == "--record") o.record = next();
        else if (a == "--device") o.device = std::atoi(next().c_str());
        else if (a == "--threads") o.threads = std::atoi(next().c_str());
        else if (a == "--beam") o.beam = std::atoi(next().c_str());
        else if (a == "--language") o.language = next();
        else if (a == "--verbose") o.verbose = true;
        else path = a;
    }
    if (cmd == "devices") return list_devices();
    if (cmd == "vad") {
        if (o.vad_model.empty()) {
            std::cerr << "--vad-model is required\n";
            return 2;
        }
        return run_vad(path, o);
    }
    if (o.model.empty()) {
        std::cerr << "--model is required\n";
        return 2;
    }
    if (cmd == "file") return run_file(path, o);
    if (cmd == "live") return run_live(o);
    std::cerr << "unknown command " << cmd << "\n";
    return 2;
}
