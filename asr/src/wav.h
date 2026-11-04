// Reading and writing WAV files as 16 kHz mono float samples, the format Whisper expects.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace minutes {

constexpr int SAMPLE_RATE = 16000;

// Reads 16-bit PCM or 32-bit float WAV, any channel count and rate; mixes to mono and resamples
// to 16 kHz. Returns false (with a reason) if the file cannot be read.
bool read_wav(const std::string& path, std::vector<float>& out, std::string* error = nullptr);

// Writes 16 kHz mono 16-bit PCM.
bool write_wav(const std::string& path, const std::vector<float>& samples);

// Linear resampling.
std::vector<float> resample(const std::vector<float>& in, int from_rate, int to_rate);

}  // namespace minutes
