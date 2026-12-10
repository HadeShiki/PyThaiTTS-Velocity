#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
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

struct Float32View {
    const float* data;
    std::size_t size;
};

Float32View as_float32(py::buffer buf) {
    const auto info = buf.request();
    const std::string fmt = info.format;
    if (info.ndim != 1 || info.itemsize != static_cast<py::ssize_t>(sizeof(float))
        || (fmt != "f" && fmt != "=f" && fmt != "<f")
        || info.shape[0] < 0
        || (!info.strides.empty()
            && info.strides[0] != static_cast<py::ssize_t>(sizeof(float)))) {
        throw py::value_error("expected a contiguous 1-D float32 buffer");
    }
    return {static_cast<const float*>(info.ptr), static_cast<std::size_t>(info.shape[0])};
}

py::bytes float32_to_pcm16_bytes(py::buffer buf) {
    const Float32View samples = as_float32(buf);
    std::string out;
    out.resize(samples.size * sizeof(int16_t));
    auto* dst = reinterpret_cast<int16_t*>(out.data());
    for (std::size_t i = 0; i < samples.size; ++i) {
        const float sample = std::min(1.0f, std::max(-1.0f, samples.data[i]));
        dst[i] = static_cast<int16_t>(sample * 32767.0f);
    }
    return py::bytes(out.data(), out.size());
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

py::bytes crossfade_bytes(
    py::buffer left_buf,
    py::buffer right_buf,
    std::size_t crossfade_samples
) {
    const Float32View left = as_float32(left_buf);
    const Float32View right = as_float32(right_buf);
    const std::vector<float> joined = crossfade(
        std::vector<float>(left.data, left.data + left.size),
        std::vector<float>(right.data, right.data + right.size),
        crossfade_samples
    );
    return py::bytes(
        reinterpret_cast<const char*>(joined.data()),
        joined.size() * sizeof(float)
    );
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.def("float32_to_pcm16", &float32_to_pcm16, py::call_guard<py::gil_scoped_release>());
    m.def("float32_to_pcm16_bytes", &float32_to_pcm16_bytes);
    m.def("crossfade", &crossfade, py::call_guard<py::gil_scoped_release>());
    m.def("crossfade_bytes", &crossfade_bytes);
}
