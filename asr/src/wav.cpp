#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace minutes {

namespace {

template <typename T>
T read_le(const unsigned char* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));  // WAV is little-endian, as are the machines this runs on
    return v;
}

}  // namespace

std::vector<float> resample(const std::vector<float>& in, int from_rate, int to_rate) {
    if (from_rate == to_rate || in.empty()) return in;
    const double ratio = double(from_rate) / to_rate;
    const std::size_t n = std::size_t(double(in.size()) / ratio);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        double pos = i * ratio;
        std::size_t j = std::size_t(pos);
        double frac = pos - double(j);
        float a = in[std::min(j, in.size() - 1)], b = in[std::min(j + 1, in.size() - 1)];
        out[i] = float(a + (b - a) * frac);
    }
    return out;
}

bool read_wav(const std::string& path, std::vector<float>& out, std::string* error) {
    auto fail = [&](const char* why) {
        if (error) *error = path + ": " + why;
        return false;
    };
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail("cannot open");
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.size() < 12 || std::memcmp(data.data(), "RIFF", 4) != 0 || std::memcmp(data.data() + 8, "WAVE", 4) != 0)
        return fail("not a WAV file");
    int format = 0, channels = 0, rate = 0, bits = 0;
    const unsigned char* samples = nullptr;
    std::size_t bytes = 0;
    for (std::size_t pos = 12; pos + 8 <= data.size();) {
        std::uint32_t size = read_le<std::uint32_t>(&data[pos + 4]);
        const unsigned char* body = &data[pos + 8];
        std::size_t avail = std::min<std::size_t>(size, data.size() - pos - 8);
        if (std::memcmp(&data[pos], "fmt ", 4) == 0 && avail >= 16) {
            format = read_le<std::uint16_t>(body);
            channels = read_le<std::uint16_t>(body + 2);
            rate = int(read_le<std::uint32_t>(body + 4));
            bits = read_le<std::uint16_t>(body + 14);
            if (format == 0xFFFE && avail >= 26) format = read_le<std::uint16_t>(body + 24);  // extensible
        } else if (std::memcmp(&data[pos], "data", 4) == 0) {
            samples = body;
            bytes = avail;
        }
        pos += 8 + size + (size & 1);
    }
    if (!samples || channels < 1 || rate <= 0) return fail("no audio data");
    std::size_t frames;
    std::vector<float> mono;
    if (format == 1 && bits == 16) {
        frames = bytes / (2 * channels);
        mono.resize(frames);
        for (std::size_t i = 0; i < frames; ++i) {
            float s = 0;
            for (int c = 0; c < channels; ++c) s += read_le<std::int16_t>(samples + 2 * (i * channels + c)) / 32768.0f;
            mono[i] = s / channels;
        }
    } else if (format == 3 && bits == 32) {
        frames = bytes / (4 * channels);
        mono.resize(frames);
        for (std::size_t i = 0; i < frames; ++i) {
            float s = 0;
            for (int c = 0; c < channels; ++c) s += read_le<float>(samples + 4 * (i * channels + c));
            mono[i] = s / channels;
        }
    } else {
        return fail("only 16-bit PCM and 32-bit float WAV are supported");
    }
    out = resample(mono, rate, SAMPLE_RATE);
    return true;
}

bool write_wav(const std::string& path, const std::vector<float>& samples) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto u32 = [&](std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto u16 = [&](std::uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    std::uint32_t bytes = std::uint32_t(samples.size() * 2);
    f.write("RIFF", 4);
    u32(36 + bytes);
    f.write("WAVEfmt ", 8);
    u32(16);
    u16(1);
    u16(1);
    u32(SAMPLE_RATE);
    u32(SAMPLE_RATE * 2);
    u16(2);
    u16(16);
    f.write("data", 4);
    u32(bytes);
    for (float s : samples) {
        auto v = std::int16_t(std::lround(std::clamp(s, -1.0f, 1.0f) * 32767.0f));
        f.write(reinterpret_cast<const char*>(&v), 2);
    }
    return bool(f);
}

}  // namespace minutes
