#include "json.h"

#include <cstdio>

namespace minutes {

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += char(c);  // UTF-8 passes through unchanged
                }
        }
    }
    return out + "\"";
}

static std::string num(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", v);
    return buf;
}

std::string to_json(const Segment& s) {
    std::string out = "{\"start\": " + num(s.start) + ", \"end\": " + num(s.end) + ", \"text\": " + json_string(s.text) +
                      ", \"words\": [";
    for (std::size_t i = 0; i < s.words.size(); ++i) {
        const Word& w = s.words[i];
        if (i) out += ", ";
        out += "{\"w\": " + json_string(w.text) + ", \"start\": " + num(w.start) + ", \"end\": " + num(w.end) +
               ", \"p\": " + num(w.p) + "}";
    }
    return out + "]}";
}

}  // namespace minutes
