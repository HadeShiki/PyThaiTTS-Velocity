#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstddef>

namespace py = pybind11;

static const std::vector<std::string> THAI_ONES = {"", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"};
static const std::vector<std::string> THAI_TENS = {"", "สิบ", "ยี่สิบ", "สามสิบ", "สี่สิบ", "ห้าสิบ", "หกสิบ", "เจ็ดสิบ", "แปดสิบ", "เก้าสิบ"};

std::string under_hundred(int num) {
    if (num == 0) return "ศูนย์";
    if (num < 10) return THAI_ONES[num];
    if (num < 20) {
        if (num == 10) return "สิบ";
        if (num == 11) return "สิบเอ็ด";
        return "สิบ" + THAI_ONES[num % 10];
    }
    if (num < 100) {
        int tens = num / 10;
        int ones = num % 10;
        std::string r = THAI_TENS[tens];
        if (ones == 1) r += "เอ็ด";
        else if (ones > 1) r += THAI_ONES[ones];
        return r;
    }
    return "";
}

std::string under_thousand(int num) {
    if (num < 100) return under_hundred(num);
    int h = num / 100;
    int rem = num % 100;
    std::string r;
    if (h == 1) r = "หนึ่งร้อย";
    else if (h == 2) r = "สองร้อย";
    else r = THAI_ONES[h] + "ร้อย";
    if (rem > 0) r += under_hundred(rem);
    return r;
}

std::string num_to_thai(const std::string& num_str) {
    std::string s = num_str;
    if (s.find('.') != std::string::npos) {
        size_t dot = s.find('.');
        std::string intpart = s.substr(0, dot);
        std::string decpart = s.substr(dot + 1);
        std::string r = num_to_thai(intpart) + "จุด";
        for (char ch : decpart) {
            int d = ch - '0';
            if (d >= 0 && d <= 9) {
                if (d > 0) r += THAI_ONES[d];
                else r += "ศูนย์";
            }
        }
        return r;
    }
    bool neg = false;
    if (!s.empty() && s[0] == '-') { neg = true; s = s.substr(1); }
    int num = 0;
    try { num = std::stoi(s); } catch (...) { return num_str; }
    if (num == 0) return "ศูนย์";
    std::string res;
    if (neg) res = "ลบ";
    if (num < 1000) {
        res += under_thousand(num);
    } else if (num < 10000) {
        int th = num / 1000;
        int rem = num % 1000;
        res += THAI_ONES[th] + "พัน";
        if (rem > 0) res += under_thousand(rem);
    } else if (num < 100000) {
        int tt = num / 10000;
        int rem = num % 10000;
        if (tt == 1) res += "หนึ่งหมื่น";
        else if (tt == 2) res += "สองหมื่น";
        else res += THAI_ONES[tt] + "หมื่น";
        if (rem > 0) {
            int th = rem / 1000;
            if (th > 0) res += THAI_ONES[th] + "พัน";
            rem = rem % 1000;
            if (rem > 0) res += under_thousand(rem);
        }
    } else if (num < 1000000) {
        int ht = num / 100000;
        int rem = num % 100000;
        res += THAI_ONES[ht] + "แสน";
        if (rem > 0) {
            int tt = rem / 10000;
            if (tt > 0) res += THAI_ONES[tt] + "หมื่น";
            rem = rem % 10000;
            int th = rem / 1000;
            if (th > 0) res += THAI_ONES[th] + "พัน";
            rem = rem % 1000;
            if (rem > 0) res += under_thousand(rem);
        }
    } else if (num < 10000000) {
        int m = num / 1000000;
        int rem = num % 1000000;
        res += THAI_ONES[m] + "ล้าน";
        if (rem > 0) res += num_to_thai(std::to_string(rem));
    } else {
        int m = num / 1000000;
        int rem = num % 1000000;
        res += num_to_thai(std::to_string(m)) + "ล้าน";
        if (rem > 0) res += num_to_thai(std::to_string(rem));
    }
    return res;
}

std::string expand_maiyamok(const std::string& text) {
    std::string out;
    out.reserve(text.size() * 2);
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = (unsigned char)text[i];
        if (c == 0xE0 && i + 2 < text.size() && (unsigned char)text[i+1] == 0xB9 && (unsigned char)text[i+2] == 0x86) {
            if (!out.empty()) {
                size_t j = out.size();
                while (j > 0) {
                    unsigned char b = (unsigned char)out[j-1];
                    if ((b & 0x80) == 0 || (b & 0xC0) == 0xC0) break;
                    --j;
                }
                out += out.substr(j);
            }
            i += 3;
        } else {
            out.push_back(text[i]);
            ++i;
        }
    }
    return out;
}

std::vector<int16_t> float32_to_pcm16(const std::vector<float>& samples) {
    std::vector<int16_t> pcm;
    pcm.reserve(samples.size());
    for (float sample : samples) {
        if (sample > 1.0f) sample = 1.0f;
        if (sample < -1.0f) sample = -1.0f;
        pcm.push_back(static_cast<int16_t>(sample * 32767.0f));
    }
    return pcm;
}

std::vector<float> crossfade(const std::vector<float>& left, const std::vector<float>& right, size_t crossfade_samples) {
    if (left.empty()) return right;
    if (right.empty()) return left;
    if (crossfade_samples == 0) {
        std::vector<float> joined;
        joined.reserve(left.size() + right.size());
        joined.insert(joined.end(), left.begin(), left.end());
        joined.insert(joined.end(), right.begin(), right.end());
        return joined;
    }

    size_t overlap = std::min({crossfade_samples, left.size(), right.size()});
    std::vector<float> joined;
    joined.reserve(left.size() + right.size() - overlap);
    joined.insert(joined.end(), left.begin(), left.end() - static_cast<ptrdiff_t>(overlap));
    for (size_t i = 0; i < overlap; ++i) {
        float amount = static_cast<float>(i) / static_cast<float>(overlap);
        joined.push_back(left[left.size() - overlap + i] * (1.0f - amount) + right[i] * amount);
    }
    joined.insert(joined.end(), right.begin() + static_cast<ptrdiff_t>(overlap), right.end());
    return joined;
}

PYBIND11_MODULE(_core, m) {
    m.def("num_to_thai", &num_to_thai);
    m.def("expand_maiyamok", &expand_maiyamok);
    m.def("float32_to_pcm16", &float32_to_pcm16);
    m.def("crossfade", &crossfade);
}
