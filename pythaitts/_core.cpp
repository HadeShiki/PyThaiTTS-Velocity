#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <regex>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include <mutex>

namespace py = pybind11;

static void replace_all(std::string& text, const std::string& old_value, const std::string& new_value);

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
                // Copy the last UTF-8 character (not the last byte) so the
                // result stays valid UTF-8. Step back over continuation bytes,
                // then onto the leading byte of that character.
                size_t start = out.size();
                while (start > 0 && ((unsigned char)out[start - 1] & 0xC0) == 0x80) {
                    --start;
                }
                if (start > 0) {
                    --start;
                }
                out += out.substr(start);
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

static bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static bool is_thai_digit(unsigned char c) {
    return false;
}

std::string normalize_text(const std::string& text) {
    static const std::unordered_map<std::string, std::string> thai_digits = {
        {"๐", "0"}, {"๑", "1"}, {"๒", "2"}, {"๓", "3"}, {"๔", "4"},
        {"๕", "5"}, {"๖", "6"}, {"๗", "7"}, {"๘", "8"}, {"๙", "9"}
    };
    static const std::unordered_map<std::string, std::string> abbreviations = {
        {"กทม.", "กรุงเทพมหานคร"}, {"ม.ค.", "มกราคม"}, {"ก.พ.", "กุมภาพันธ์"},
        {"มี.ค.", "มีนาคม"}, {"เม.ย.", "เมษายน"}, {"พ.ค.", "พฤษภาคม"},
        {"มิ.ย.", "มิถุนายน"}, {"ก.ค.", "กรกฎาคม"}, {"ส.ค.", "สิงหาคม"},
        {"ก.ย.", "กันยายน"}, {"ต.ค.", "ตุลาคม"}, {"พ.ย.", "พฤศจิกายน"},
        {"ธ.ค.", "ธันวาคม"}, {"น.ส.", "นางสาว"}, {"ดร.", "ด็อกเตอร์"},
        {"รพ.", "โรงพยาบาล"}, {"ร.พ.", "โรงพยาบาล"}
    };

    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        bool matched_digit = false;
        for (const auto& entry : thai_digits) {
            if (text.compare(i, entry.first.size(), entry.first) == 0) {
                out += entry.second;
                i += entry.first.size();
                matched_digit = true;
                break;
            }
        }
        if (matched_digit) continue;
        out.push_back(text[i]);
        ++i;
    }

    std::vector<std::pair<std::string, std::string>> sorted_abbreviations(
        abbreviations.begin(), abbreviations.end()
    );
    std::sort(
        sorted_abbreviations.begin(),
        sorted_abbreviations.end(),
        [](const auto& left, const auto& right) {
            return left.first.size() > right.first.size();
        }
    );
    for (const auto& entry : sorted_abbreviations) {
        size_t pos = 0;
        while ((pos = out.find(entry.first, pos)) != std::string::npos) {
            out.replace(pos, entry.first.size(), entry.second);
            pos += entry.second.size();
        }
    }

    std::string elongated;
    elongated.reserve(out.size());
    i = 0;
    while (i < out.size()) {
        unsigned char c = static_cast<unsigned char>(out[i]);
        if ((c & 0xC0) == 0x80) {
            elongated.push_back(out[i]);
            ++i;
            continue;
        }
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        std::string current = out.substr(i, len);
        if (current == "า" || current == "ำ" || current == "ิ" || current == "ี" ||
            current == "ึ" || current == "ื" || current == "ุ" || current == "ู" ||
            current == "เ" || current == "แ" || current == "โ" || current == "ใ" || current == "ไ") {
            size_t count = 0;
            size_t j = i;
            while (j < out.size() && out.compare(j, len, current) == 0) {
                ++count;
                j += len;
            }
            elongated += current;
            i = j;
            continue;
        }
        elongated += current;
        i += len;
    }

    std::string consonant_reduced;
    consonant_reduced.reserve(elongated.size());
    i = 0;
    while (i < elongated.size()) {
        unsigned char c = static_cast<unsigned char>(elongated[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        std::string current = elongated.substr(i, len);
        size_t j = i;
        size_t count = 0;
        while (j < elongated.size() && elongated.compare(j, len, current) == 0) {
            ++count;
            j += len;
        }
        bool thai_consonant = len == 3 && i + 2 < elongated.size() &&
            static_cast<unsigned char>(elongated[i]) == 0xE0 &&
            static_cast<unsigned char>(elongated[i + 1]) >= 0xB0 &&
            static_cast<unsigned char>(elongated[i + 1]) <= 0xBF;
        if (thai_consonant && count >= 3) {
            consonant_reduced += current;
            consonant_reduced += current;
            consonant_reduced += current;
        } else {
            consonant_reduced += elongated.substr(i, j - i);
        }
        i = j;
    }
    return consonant_reduced;
}

std::string ipa_to_kokoro_native(const std::string& ipa) {
    std::string result;
    std::istringstream stream(ipa);
    std::string token;
    bool first = true;
    while (stream >> token) {
        if (!token.empty() && token.front() == '/' && token.back() == '/') {
            token = token.substr(1, token.size() - 2);
        } else if (!token.empty() && token.front() == '/') {
            token = token.substr(1);
        } else if (!token.empty() && token.back() == '/') {
            token.pop_back();
        }
        if (token.empty()) continue;
        if (!first) result += " ";
        first = false;
        result += token;
    }
    if (result.empty()) {
        result = ipa;
        for (char c : std::string("/")) {
            size_t pos;
            while ((pos = result.find(c)) != std::string::npos) result.erase(pos, 1);
        }
    }
    replace_all(result, "t͡ɕʰ", "ʨʰ");
    replace_all(result, "t͡ɕ", "ʨ");
    replace_all(result, "˩˩˦", "↗");
    replace_all(result, "˥˩", "↘");
    replace_all(result, "˦˥", "↑");
    replace_all(result, "˨˩", "↓");
    replace_all(result, "˧", "→");
    replace_all(result, "̚", "");
    replace_all(result, "̯", "");
    replace_all(result, "͡", "");
    replace_all(result, "g", "ɡ");
    return result;
}

static void replace_all(std::string& text, const std::string& old_value, const std::string& new_value) {
    if (old_value.empty()) return;
    size_t pos = 0;
    while ((pos = text.find(old_value, pos)) != std::string::npos) {
        text.replace(pos, old_value.size(), new_value);
        pos += new_value.size();
    }
}

class Trie {
public:
    struct Node {
        std::unordered_map<std::string, size_t> children;
        bool terminal = false;
    };

    Trie() { nodes_.push_back(Node{}); }

    void add(const std::string& word) {
        size_t node = 0;
        size_t i = 0;
        while (i < word.size()) {
            unsigned char c = static_cast<unsigned char>(word[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            std::string symbol = word.substr(i, len);
            i += len;
            auto it = nodes_[node].children.find(symbol);
            if (it == nodes_[node].children.end()) {
                nodes_.push_back(Node{});
                size_t next = nodes_.size() - 1;
                nodes_[node].children[symbol] = next;
                node = next;
            } else {
                node = it->second;
            }
        }
        nodes_[node].terminal = true;
    }

    std::vector<std::string> longest_matches(const std::string& text) const {
        std::vector<std::string> result;
        size_t i = 0;
        while (i < text.size()) {
            size_t node = 0;
            size_t j = i;
            size_t best_end = i;
            while (j < text.size()) {
                unsigned char c = static_cast<unsigned char>(text[j]);
                size_t len = 1;
                if ((c & 0xE0) == 0xC0) len = 2;
                else if ((c & 0xF0) == 0xE0) len = 3;
                else if ((c & 0xF8) == 0xF0) len = 4;
                std::string symbol = text.substr(j, len);
                auto it = nodes_[node].children.find(symbol);
                if (it == nodes_[node].children.end()) break;
                node = it->second;
                j += len;
                if (nodes_[node].terminal) best_end = j;
            }
            if (best_end > i) {
                result.push_back(text.substr(i, best_end - i));
                i = best_end;
            } else {
                j = i;
                while (j < text.size()) {
                    unsigned char c = static_cast<unsigned char>(text[j]);
                    if (c < 0x80) break;
                    size_t len = 1;
                    if ((c & 0xE0) == 0xC0) len = 2;
                    else if ((c & 0xF0) == 0xE0) len = 3;
                    else if ((c & 0xF8) == 0xF0) len = 4;
                    j += len;
                }
                if (j == i) ++j;
                result.push_back(text.substr(i, j - i));
                i = j;
            }
        }
        return result;
    }

private:
    std::vector<Node> nodes_;
};

class CircularFloatBuffer {
public:
    explicit CircularFloatBuffer(size_t capacity)
        : buffer_(capacity > 0 ? capacity : 1),
          capacity_(capacity > 0 ? capacity : 1),
          read_(0),
          write_(0),
          size_(0) {}

    void write(const std::vector<float>& values) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (float value : values) {
            if (size_ == capacity_) {
                buffer_[write_] = value;
                read_ = (read_ + 1) % capacity_;
                write_ = (write_ + 1) % capacity_;
                continue;
            }
            buffer_[write_] = value;
            write_ = (write_ + 1) % capacity_;
            ++size_;
        }
    }

    std::vector<float> read(size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        count = std::min(count, size_);
        std::vector<float> values;
        values.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            values.push_back(buffer_[read_]);
            read_ = (read_ + 1) % capacity_;
            --size_;
        }
        return values;
    }

private:
    std::vector<float> buffer_;
    size_t capacity_;
    size_t read_;
    size_t write_;
    size_t size_;
    mutable std::mutex mutex_;
};

PYBIND11_MODULE(_core, m) {
    m.def("num_to_thai", &num_to_thai);
    m.def("expand_maiyamok", &expand_maiyamok);
    m.def("normalize_text", &normalize_text);
    m.def("ipa_to_kokoro", &ipa_to_kokoro_native);
    m.def("float32_to_pcm16", &float32_to_pcm16, py::call_guard<py::gil_scoped_release>());
    m.def("crossfade", &crossfade, py::call_guard<py::gil_scoped_release>());

    py::class_<Trie>(m, "Trie")
        .def(py::init<>())
        .def("add", &Trie::add)
        .def("longest_matches", &Trie::longest_matches);

    py::class_<CircularFloatBuffer>(m, "CircularFloatBuffer")
        .def(py::init<size_t>())
        .def("write", &CircularFloatBuffer::write, py::call_guard<py::gil_scoped_release>())
        .def("read", &CircularFloatBuffer::read, py::call_guard<py::gil_scoped_release>());
}
