#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

namespace py = pybind11;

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

PYBIND11_MODULE(_core, m) {
    m.def("expand_maiyamok", &expand_maiyamok);
}
