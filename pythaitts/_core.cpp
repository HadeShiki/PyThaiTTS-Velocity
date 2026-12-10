#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace py = pybind11;

namespace {

std::vector<int16_t> float32_to_pcm16(const std::vector<float>& samples) {
    std::vector<int16_t> pcm;
    pcm.reserve(samples.size());
    for (float sample : samples) {
        sample = std::min(1.0f, std::max(-1.0f, sample));
        pcm.push_back(static_cast<int16_t>(sample * 32767.0f));
    }
    return pcm;
}

std::vector<float> crossfade(
    const std::vector<float>& left,
    const std::vector<float>& right,
    std::size_t crossfade_samples
) {
    if (left.empty()) return right;
    if (right.empty()) return left;

    const std::size_t overlap = std::min({crossfade_samples, left.size(), right.size()});
    std::vector<float> joined;
    joined.reserve(left.size() + right.size() - overlap);
    joined.insert(joined.end(), left.begin(), left.end() - static_cast<std::ptrdiff_t>(overlap));
    for (std::size_t i = 0; i < overlap; ++i) {
        const float amount = overlap == 1
            ? 0.0f
            : static_cast<float>(i) / static_cast<float>(overlap - 1);
        joined.push_back(left[left.size() - overlap + i] * (1.0f - amount) + right[i] * amount);
    }
    joined.insert(joined.end(), right.begin() + static_cast<std::ptrdiff_t>(overlap), right.end());
    return joined;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.def("float32_to_pcm16", &float32_to_pcm16, py::call_guard<py::gil_scoped_release>());
    m.def("crossfade", &crossfade, py::call_guard<py::gil_scoped_release>());
}
