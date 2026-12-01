// C ABI over the TensorRT C++ API, for Rust FFI.
//
// Every function returns `TRT_OK` (0) on success or a non-zero code on failure; the last error message
// is kept per thread and read with `trt_last_error`. Objects are opaque pointers owned by the caller and
// released with the matching `*_destroy` function.

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int32_t TRT_OK = 0;
constexpr int32_t TRT_ERROR = 1;

thread_local std::string g_last_error;

int32_t fail(std::string const& message) {
    g_last_error = message;
    return TRT_ERROR;
}

// Logs TensorRT messages at or above a severity threshold to stderr.
class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, char const* msg) noexcept override {
        if (static_cast<int32_t>(severity) <= mThreshold) {
            std::fprintf(stderr, "[TensorRT:%s] %s\n", name(severity), msg);
        }
        if (severity <= Severity::kERROR) {
            g_last_error = msg;
        }
    }
    void setThreshold(int32_t threshold) { mThreshold = threshold; }

private:
    static char const* name(Severity s) {
        switch (s) {
        case Severity::kINTERNAL_ERROR: return "internal-error";
        case Severity::kERROR: return "error";
        case Severity::kWARNING: return "warning";
        case Severity::kINFO: return "info";
        default: return "verbose";
        }
    }
    int32_t mThreshold = static_cast<int32_t>(Severity::kWARNING);
};

Logger& logger() {
    static Logger instance;
    return instance;
}

bool toDims(int64_t const* dims, int32_t nb_dims, nvinfer1::Dims& out) {
    if (nb_dims < 0 || nb_dims > nvinfer1::Dims::MAX_DIMS) {
        return false;
    }
    out.nbDims = nb_dims;
    for (int32_t i = 0; i < nb_dims; ++i) {
        out.d[i] = dims[i];
    }
    return true;
}

int32_t fromDims(nvinfer1::Dims const& d, int64_t* dims, int32_t* nb_dims) {
    if (d.nbDims < 0) {
        return fail("invalid dimensions");
    }
    *nb_dims = d.nbDims;
    for (int32_t i = 0; i < d.nbDims; ++i) {
        dims[i] = d.d[i];
    }
    return TRT_OK;
}

}  // namespace

extern "C" {

// Mirrors `BuildOptions` in `src/lib.rs`.
struct TrtBuildOptions {
    uint32_t precision_flags;      // bit 0: FP16, bit 1: BF16, bit 2: FP8.
    uint32_t fp32_normalization;   // non-zero: keep reductions, normalizations and powers in FP32.
    uint64_t workspace_bytes;      // 0: TensorRT default.
    int32_t optimization_level;    // -1: TensorRT default.
};

// One optimization profile for one input tensor.
struct TrtProfile {
    char const* input_name;
    int32_t nb_dims;
    int64_t const* min;
    int64_t const* opt;
    int64_t const* max;
};

char const* trt_last_error() { return g_last_error.c_str(); }

int32_t trt_version() { return getInferLibVersion(); }

int32_t trt_onnx_parser_version() { return getNvOnnxParserVersion(); }

void trt_set_log_threshold(int32_t threshold) { logger().setThreshold(threshold); }

// Parses an ONNX file, builds an engine with the given profiles and writes the serialized engine.
int32_t trt_build_engine_from_onnx(char const* onnx_path, TrtBuildOptions const* options, TrtProfile const* profiles,
                                   int32_t nb_profiles, char const* engine_path) {
    std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger())};
    if (!builder) return fail("createInferBuilder failed");
    std::unique_ptr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(0)};
    if (!network) return fail("createNetworkV2 failed");
    std::unique_ptr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, logger())};
    if (!parser) return fail("createParser failed");
    if (!parser->parseFromFile(onnx_path, static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::string message = "ONNX parse failed";
        for (int32_t i = 0; i < parser->getNbErrors(); ++i) {
            message += ": ";
            message += parser->getError(i)->desc();
        }
        return fail(message);
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
    if (!config) return fail("createBuilderConfig failed");
    if (options->precision_flags & 1u) config->setFlag(nvinfer1::BuilderFlag::kFP16);
    if (options->precision_flags & 2u) config->setFlag(nvinfer1::BuilderFlag::kBF16);
    if (options->precision_flags & 4u) config->setFlag(nvinfer1::BuilderFlag::kFP8);
    if (options->workspace_bytes > 0) {
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, options->workspace_bytes);
    }
    if (options->optimization_level >= 0) {
        config->setBuilderOptimizationLevel(options->optimization_level);
    }
    if (options->fp32_normalization && options->precision_flags != 0) {
        config->setFlag(nvinfer1::BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
        for (int32_t i = 0; i < network->getNbLayers(); ++i) {
            nvinfer1::ILayer* layer = network->getLayer(i);
            auto type = layer->getType();
            bool keep = type == nvinfer1::LayerType::kREDUCE || type == nvinfer1::LayerType::kNORMALIZATION ||
                        type == nvinfer1::LayerType::kSOFTMAX;
            if (type == nvinfer1::LayerType::kELEMENTWISE) {
                auto* ew = static_cast<nvinfer1::IElementWiseLayer*>(layer);
                keep = ew->getOperation() == nvinfer1::ElementWiseOperation::kPOW;
            }
            if (type == nvinfer1::LayerType::kUNARY) {
                auto* unary = static_cast<nvinfer1::IUnaryLayer*>(layer);
                keep = unary->getOperation() == nvinfer1::UnaryOperation::kSQRT;
            }
            if (keep) {
                layer->setPrecision(nvinfer1::DataType::kFLOAT);
            }
        }
    }

    for (int32_t p = 0; p < nb_profiles; ++p) {
        nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
        nvinfer1::Dims min{}, opt{}, max{};
        TrtProfile const& src = profiles[p];
        if (!toDims(src.min, src.nb_dims, min) || !toDims(src.opt, src.nb_dims, opt) ||
            !toDims(src.max, src.nb_dims, max)) {
            return fail("invalid profile dimensions");
        }
        if (!profile->setDimensions(src.input_name, nvinfer1::OptProfileSelector::kMIN, min) ||
            !profile->setDimensions(src.input_name, nvinfer1::OptProfileSelector::kOPT, opt) ||
            !profile->setDimensions(src.input_name, nvinfer1::OptProfileSelector::kMAX, max)) {
            return fail("setDimensions failed for profile " + std::to_string(p));
        }
        if (config->addOptimizationProfile(profile) < 0) {
            return fail("addOptimizationProfile failed for profile " + std::to_string(p));
        }
    }

    std::unique_ptr<nvinfer1::IHostMemory> serialized{builder->buildSerializedNetwork(*network, *config)};
    if (!serialized) return fail("buildSerializedNetwork failed: " + g_last_error);
    std::ofstream out(engine_path, std::ios::binary);
    if (!out) return fail(std::string("cannot open ") + engine_path);
    out.write(static_cast<char const*>(serialized->data()), static_cast<std::streamsize>(serialized->size()));
    if (!out) return fail(std::string("cannot write ") + engine_path);
    return TRT_OK;
}

void* trt_runtime_create() { return nvinfer1::createInferRuntime(logger()); }

void trt_runtime_destroy(void* runtime) { delete static_cast<nvinfer1::IRuntime*>(runtime); }

void* trt_engine_deserialize(void* runtime, void const* data, size_t size) {
    return static_cast<nvinfer1::IRuntime*>(runtime)->deserializeCudaEngine(data, size);
}

void trt_engine_destroy(void* engine) { delete static_cast<nvinfer1::ICudaEngine*>(engine); }

int32_t trt_engine_nb_io_tensors(void* engine) {
    return static_cast<nvinfer1::ICudaEngine*>(engine)->getNbIOTensors();
}

char const* trt_engine_io_tensor_name(void* engine, int32_t index) {
    return static_cast<nvinfer1::ICudaEngine*>(engine)->getIOTensorName(index);
}

// 1: input, 2: output, 0: neither.
int32_t trt_engine_tensor_io_mode(void* engine, char const* name) {
    return static_cast<int32_t>(static_cast<nvinfer1::ICudaEngine*>(engine)->getTensorIOMode(name));
}

// nvinfer1::DataType as an integer (0: FLOAT, 1: HALF, ...).
int32_t trt_engine_tensor_data_type(void* engine, char const* name) {
    return static_cast<int32_t>(static_cast<nvinfer1::ICudaEngine*>(engine)->getTensorDataType(name));
}

int32_t trt_engine_nb_profiles(void* engine) {
    return static_cast<nvinfer1::ICudaEngine*>(engine)->getNbOptimizationProfiles();
}

// `which`: 0 min, 1 opt, 2 max.
int32_t trt_engine_profile_shape(void* engine, char const* name, int32_t profile, int32_t which, int64_t* dims,
                                 int32_t* nb_dims) {
    auto d = static_cast<nvinfer1::ICudaEngine*>(engine)->getProfileShape(
        name, profile, static_cast<nvinfer1::OptProfileSelector>(which));
    return fromDims(d, dims, nb_dims);
}

int64_t trt_engine_device_memory_size(void* engine) {
    return static_cast<nvinfer1::ICudaEngine*>(engine)->getDeviceMemorySizeV2();
}

// Creates a context whose scratch memory is supplied with `trt_context_set_device_memory`.
void* trt_context_create(void* engine) {
    return static_cast<nvinfer1::ICudaEngine*>(engine)->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
}

void trt_context_destroy(void* context) { delete static_cast<nvinfer1::IExecutionContext*>(context); }

int32_t trt_context_set_device_memory(void* context, void* memory, int64_t size) {
    static_cast<nvinfer1::IExecutionContext*>(context)->setDeviceMemoryV2(memory, size);
    return TRT_OK;
}

int32_t trt_context_set_profile(void* context, int32_t profile, void* stream) {
    if (!static_cast<nvinfer1::IExecutionContext*>(context)->setOptimizationProfileAsync(
            profile, static_cast<cudaStream_t>(stream))) {
        return fail("setOptimizationProfileAsync failed for profile " + std::to_string(profile));
    }
    return TRT_OK;
}

int32_t trt_context_set_input_shape(void* context, char const* name, int64_t const* dims, int32_t nb_dims) {
    nvinfer1::Dims d{};
    if (!toDims(dims, nb_dims, d)) return fail("invalid input dimensions");
    if (!static_cast<nvinfer1::IExecutionContext*>(context)->setInputShape(name, d)) {
        return fail(std::string("setInputShape failed for ") + name);
    }
    return TRT_OK;
}

int32_t trt_context_tensor_shape(void* context, char const* name, int64_t* dims, int32_t* nb_dims) {
    return fromDims(static_cast<nvinfer1::IExecutionContext*>(context)->getTensorShape(name), dims, nb_dims);
}

int32_t trt_context_set_tensor_address(void* context, char const* name, void* address) {
    if (!static_cast<nvinfer1::IExecutionContext*>(context)->setTensorAddress(name, address)) {
        return fail(std::string("setTensorAddress failed for ") + name);
    }
    return TRT_OK;
}

int32_t trt_context_enqueue(void* context, void* stream) {
    if (!static_cast<nvinfer1::IExecutionContext*>(context)->enqueueV3(static_cast<cudaStream_t>(stream))) {
        return fail("enqueueV3 failed: " + g_last_error);
    }
    return TRT_OK;
}

// Name, compute capability and memory of a CUDA device.
int32_t trt_cuda_device_info(int32_t device, char* name, size_t name_len, int32_t* major, int32_t* minor,
                             uint64_t* free_bytes, uint64_t* total_bytes) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return fail("cudaGetDeviceProperties failed");
    std::snprintf(name, name_len, "%s", prop.name);
    *major = prop.major;
    *minor = prop.minor;
    if (cudaSetDevice(device) != cudaSuccess) return fail("cudaSetDevice failed");
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) return fail("cudaMemGetInfo failed");
    *free_bytes = free_mem;
    *total_bytes = total_mem;
    return TRT_OK;
}

}  // extern "C"
