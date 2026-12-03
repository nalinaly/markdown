#include "acl/acl.h"
#include "case_config.h"
#include "case_tiling.h"
#include "kernel_launch.h"
#include "tiling_adapter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double Microseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
void Acl(aclError code, const char* call) {
    if (code != ACL_SUCCESS) throw std::runtime_error(std::string(call) + ": ACL error " + std::to_string(code));
}
#define ACL(call) Acl((call), #call)

struct Options {
    int device = -1;
    int warmup = 5;
    int samples = 20;
    int repeats = 1;
    std::filesystem::path input;
    std::filesystem::path output;
};
int Integer(const std::string& text) {
    size_t used = 0;
    int value = std::stoi(text, &used);
    if (used != text.size()) throw std::runtime_error("Invalid integer: " + text);
    return value;
}
Options Parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::runtime_error("Missing option value");
        std::string key(argv[i]), value(argv[i + 1]);
        if (key == "--device") o.device = Integer(value);
        else if (key == "--input") o.input = value;
        else if (key == "--output") o.output = value;
        else if (key == "--warmup") o.warmup = Integer(value);
        else if (key == "--samples") o.samples = Integer(value);
        else if (key == "--repeats") o.repeats = Integer(value);
        else throw std::runtime_error("Unknown option: " + key);
    }
    if (o.device < 0 || o.input.empty() || o.output.empty() || o.warmup < 1 || o.samples < 1 ||
        o.repeats < 1 || o.samples > 10000 || o.repeats > 10000)
        throw std::runtime_error("usage: fa_run --device N --input DIR --output DIR "
                                 "[--warmup 5 --samples 20 --repeats 1]");
    if (const char* allocated = std::getenv("TASK_DEVICE")) {
        if (std::string(allocated) != std::to_string(o.device))
            throw std::runtime_error("--device must match the single device allocated in TASK_DEVICE");
    }
    return o;
}

template <class T> std::vector<T> Read(const std::filesystem::path& path, size_t count) {
    if (std::filesystem::file_size(path) != count * sizeof(T))
        throw std::runtime_error("Unexpected file size: " + path.string());
    std::vector<T> data(count);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(T));
    if (!f) throw std::runtime_error("Cannot read: " + path.string());
    return data;
}
void Write(const std::filesystem::path& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char*>(data), bytes);
    if (!f) throw std::runtime_error("Cannot write: " + path.string());
}

struct Runtime {
    int device;
    bool initialized = false;
    bool selected = false;
    aclrtStream stream = nullptr;
    aclrtEvent start = nullptr;
    aclrtEvent end = nullptr;
    std::vector<uint8_t*> allocations;
    explicit Runtime(int id) : device(id) {}
    void Init() {
        ACL(aclInit(nullptr)); initialized = true;
        ACL(aclrtSetDevice(device)); selected = true;
        ACL(aclrtCreateStream(&stream));
        ACL(aclrtCreateEventWithFlag(&start, ACL_EVENT_TIME_LINE));
        ACL(aclrtCreateEventWithFlag(&end, ACL_EVENT_TIME_LINE));
    }
    uint8_t* Allocate(size_t bytes, const void* input = nullptr) {
        void* data = nullptr;
        ACL(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        allocations.push_back(static_cast<uint8_t*>(data));
        if (input) ACL(aclrtMemcpy(data, bytes, input, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        else ACL(aclrtMemset(data, bytes, 0, bytes));
        return static_cast<uint8_t*>(data);
    }
    ~Runtime() {
        if (stream) (void)aclrtSynchronizeStreamWithTimeout(stream, 10000);
        if (end) (void)aclrtDestroyEvent(end);
        if (start) (void)aclrtDestroyEvent(start);
        for (auto* ptr : allocations) (void)aclrtFree(ptr);
        if (stream) (void)aclrtDestroyStream(stream);
        if (selected) (void)aclrtResetDevice(device);
        if (initialized) (void)aclFinalize();
    }
};

struct Accuracy { double max_abs = 0; double rmse = 0; size_t failures = 0; };
float HalfToFloat(uint16_t bits) {
    const unsigned exponent = (bits >> 10) & 31, fraction = bits & 1023;
    float value = exponent == 31 ? (fraction ? std::numeric_limits<float>::quiet_NaN() :
                                               std::numeric_limits<float>::infinity()) :
                  std::ldexp(static_cast<float>(exponent ? 1024 + fraction : fraction),
                             exponent ? static_cast<int>(exponent) - 25 : -24);
    return bits & 0x8000 ? -value : value;
}
Accuracy Validate(const std::vector<uint16_t>& output, const std::vector<float>& expected) {
    Accuracy result;
    for (size_t i = 0; i < output.size(); ++i) {
        const float actual = HalfToFloat(output[i]);
        const double error = std::abs(static_cast<double>(actual) - expected[i]);
        result.max_abs = std::max(result.max_abs, error);
        result.rmse += error * error;
        if (!std::isfinite(actual) || !std::isfinite(expected[i]) || error > 0.002 + 0.002 * std::abs(expected[i]))
            ++result.failures;
    }
    result.rmse = std::sqrt(result.rmse / output.size());
    if (result.failures) throw std::runtime_error("Numerical validation failed for " + std::to_string(result.failures) + " elements");
    return result;
}
void JsonArray(std::ostream& out, const std::vector<double>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) out << (i ? ", " : "") << values[i];
    out << ']';
}
}

int main(int argc, char** argv) {
    try {
        const auto options = Parse(argc, argv);
        using namespace fa_case;
        const size_t count = batch * heads * query_length * head_dim;
        const size_t kv_count = batch * heads * kv_length * head_dim;
        const size_t softmax_bytes = batch * heads * query_length * 8 * sizeof(float);
        auto query = Read<uint16_t>(options.input / "query.bin", count);
        auto key = Read<uint16_t>(options.input / "key.bin", kv_count);
        auto value = Read<uint16_t>(options.input / "value.bin", kv_count);
        auto expected = Read<float>(options.input / "reference.bin", count);
        std::filesystem::create_directories(options.output);
        Runtime runtime(options.device);
        runtime.Init();
        const char* soc_ptr = aclrtGetSocName();
        if (!soc_ptr) throw std::runtime_error("Cannot read current device SoC");
        const std::string soc(soc_ptr);
        const auto tiling_start = Clock::now();
        const auto tiling = RunOfficialTiling(soc);
        const double tiling_us = Microseconds(tiling_start);
        if (tiling.key != FA_TILING_KEY) throw std::runtime_error("Runtime tiling key differs from compiled kernel; rebuild for this SoC");
        int64_t cube_count = 0, vector_count = 0;
        ACL(aclrtGetDeviceInfo(options.device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube_count));
        ACL(aclrtGetDeviceInfo(options.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_count));
        if (tiling.block_dim > static_cast<uint32_t>(cube_count))
            throw std::runtime_error("Official blockDim exceeds device Cube core capacity");
        std::cout << "TASK_DEVICE=" << options.device << " soc=" << soc << " Cube=" << cube_count
                  << " Vector=" << vector_count << " blockDim=" << tiling.block_dim << '\n';
        auto* q = runtime.Allocate(query.size() * 2, query.data());
        auto* k = runtime.Allocate(key.size() * 2, key.data());
        auto* v = runtime.Allocate(value.size() * 2, value.data());
        auto* maximum = runtime.Allocate(softmax_bytes);
        auto* sum = runtime.Allocate(softmax_bytes);
        auto* output = runtime.Allocate(count * 2);
        auto* workspace = runtime.Allocate(tiling.workspace_bytes);
        // Generated tiling-copy code may read an aligned final 32-byte burst.
        std::vector<uint8_t> padded_tiling((tiling.data.size() + 31) / 32 * 32, 0);
        std::copy(tiling.data.begin(), tiling.data.end(), padded_tiling.begin());
        auto* tiling_device = runtime.Allocate(padded_tiling.size(), padded_tiling.data());
        auto launch = [&] { LaunchFlashAttention(tiling.block_dim, runtime.stream, q, k, v,
                                                 maximum, sum, output, workspace, tiling_device); };
        std::vector<uint16_t> actual(count);
        auto validate = [&] {
            ACL(aclrtMemcpy(actual.data(), count * 2, output, count * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            return Validate(actual, expected);
        };
        for (int i = 0; i < options.warmup; ++i) launch();
        ACL(aclrtSynchronizeStreamWithTimeout(runtime.stream, 10000));
        validate();
        std::vector<double> event_us, host_us;
        for (int i = 0; i < options.samples; ++i) {
            const auto begin = Clock::now();
            ACL(aclrtRecordEvent(runtime.start, runtime.stream));
            for (int j = 0; j < options.repeats; ++j) launch();
            ACL(aclrtRecordEvent(runtime.end, runtime.stream));
            ACL(aclrtSynchronizeStreamWithTimeout(runtime.stream, 10000));
            host_us.push_back(Microseconds(begin) / options.repeats);
            float elapsed_ms = 0;
            ACL(aclrtEventElapsedTime(&elapsed_ms, runtime.start, runtime.end));
            event_us.push_back(elapsed_ms * 1000.0 / options.repeats);
            validate();  // Outside the measured interval, checks every reading.
        }
        const auto accuracy = validate();
        Write(options.output / "attention.bin", actual.data(), count * 2);
        std::vector<float> stats(softmax_bytes / sizeof(float));
        ACL(aclrtMemcpy(stats.data(), softmax_bytes, maximum, softmax_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        Write(options.output / "softmax_max.bin", stats.data(), softmax_bytes);
        ACL(aclrtMemcpy(stats.data(), softmax_bytes, sum, softmax_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        Write(options.output / "softmax_sum.bin", stats.data(), softmax_bytes);
        Write(options.output / "runtime_tiling.bin", tiling.data.data(), tiling.data.size());
        std::ofstream result(options.output / "result.json");
        result << std::setprecision(12)
               << "{\n  \"device\": " << options.device << ",\n  \"soc\": \"" << soc << "\",\n"
               << "  \"cube_cores\": " << cube_count << ",\n  \"vector_cores\": " << vector_count
               << ",\n  \"tiling_key\": " << tiling.key << ",\n  \"block_dim\": " << tiling.block_dim
               << ",\n  \"workspace_bytes\": " << tiling.workspace_bytes
               << ",\n  \"host_tiling_us\": " << tiling_us
               << ",\n  \"warmup\": " << options.warmup << ",\n  \"samples\": " << options.samples
               << ",\n  \"repeats_per_sample\": " << options.repeats
               << ",\n  \"passed\": true,\n  \"max_absolute_error\": " << accuracy.max_abs
               << ",\n  \"rmse\": " << accuracy.rmse << ",\n  \"event_us_per_launch\": ";
        JsonArray(result, event_us);
        result << ",\n  \"host_us_per_launch\": "; JsonArray(result, host_us); result << "\n}\n";
        if (!result) throw std::runtime_error("Cannot write result.json");
        std::cout << "PASS max_abs=" << accuracy.max_abs << " event_mean_us="
                  << std::accumulate(event_us.begin(), event_us.end(), 0.0) / event_us.size() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
