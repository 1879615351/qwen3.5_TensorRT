/**
 * CausalConv1d Plugin with INT8 I/O support.
 * Accepts INT8 or FLOAT, dequants to FP32 internally, runs FP32 kernel, quants output.
 */
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <cmath>

using namespace nvinfer1;
static const char* PLUGIN_NAME = "CausalConv1d";
static const char* PLUGIN_VERSION = "1";

__device__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// INT8 dequant kernel: float[i] = int8[i] * scale
__global__ void dequant_kernel(const int8_t* in, float* out, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)in[i] * scale;
}

// INT8 quant kernel: int8[i] = clamp(round(float[i] / scale), -127, 127)
__global__ void quant_kernel(const float* in, int8_t* out, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = roundf(in[i] / scale);
        v = fminf(127.0f, fmaxf(-127.0f, v));
        out[i] = (int8_t)v;
    }
}

// FP32 conv kernel (unchanged)
__global__ void causal_conv1d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int dim, int seqlen, int width, bool silu)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * dim * seqlen;
    if (idx >= total) return;
    int t = idx % seqlen, tmp = idx / seqlen, c = tmp % dim, b = tmp / dim;
    int base = b * dim * seqlen + c * seqlen;
    float sum = (bias != NULL) ? bias[c] : 0.0f;
    for (int j = 0; j < width; j++) {
        int src_t = t - j;
        if (src_t >= 0) sum += weight[c * width + j] * x[base + src_t];
    }
    if (silu) sum = silu_f(sum);
    out[base + t] = sum;
}

class CausalConv1dPlugin : public IPluginV2DynamicExt {
    int dim_, width_; bool silu_;
    bool use_int8_ = false;
    float input_scale_ = 1.0f, output_scale_ = 1.0f;
    std::string ns_;
public:
    CausalConv1dPlugin(int d, int w, bool s) : dim_(d), width_(w), silu_(s) {}
    CausalConv1dPlugin(const void* d, size_t l) {
        const char* c = (const char*)d;
        memcpy(&dim_, c, 4); c += 4;
        memcpy(&width_, c, 4); c += 4;
        memcpy(&silu_, c, 1);
    }
    const char* getPluginType() const noexcept override { return PLUGIN_NAME; }
    const char* getPluginVersion() const noexcept override { return PLUGIN_VERSION; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    void destroy() noexcept override { delete this; }
    size_t getSerializationSize() const noexcept override { return 9; }
    void serialize(void* b) const noexcept {
        char* c = (char*)b;
        memcpy(c, &dim_, 4); c += 4;
        memcpy(c, &width_, 4); c += 4;
        memcpy(c, &silu_, 1);
    }
    IPluginV2DynamicExt* clone() const noexcept override {
        auto* p = new CausalConv1dPlugin(dim_, width_, silu_);
        p->setPluginNamespace(ns_.c_str()); return p;
    }
    DimsExprs getOutputDimensions(int i, const DimsExprs* in, int n,
                                   IExprBuilder& eb) noexcept override {
        DimsExprs o = in[0]; return o;
    }
    bool supportsFormatCombination(int p, const PluginTensorDesc* io,
                                    int ni, int no) noexcept override {
        return io[p].format == TensorFormat::kLINEAR &&
               (io[p].type == DataType::kFLOAT || io[p].type == DataType::kINT8);
    }
    void configurePlugin(const DynamicPluginTensorDesc* in, int n,
                         const DynamicPluginTensorDesc* out, int m) noexcept override {
        use_int8_ = (in[0].desc.type == DataType::kINT8);
        if (use_int8_) {
            input_scale_ = in[0].desc.scale;
            output_scale_ = out[0].desc.scale;
        }
    }
    size_t getWorkspaceSize(const PluginTensorDesc* in, int n,
                            const PluginTensorDesc* out, int m) const noexcept override {
        if (in[0].type == DataType::kINT8) {
            int B = in[0].dims.d[0], D = in[0].dims.d[1], S = in[0].dims.d[2];
            return (B * D * S * 3) * sizeof(float);  // temp FP32 buffers for x, weight, bias
        }
        return 0;
    }
    DataType getOutputDataType(int i, const DataType* it, int n) const noexcept override {
        return it[0];
    }
    int enqueue(const PluginTensorDesc* id, const PluginTensorDesc* od,
                const void* const* in, void* const* out, void* ws,
                cudaStream_t st) noexcept override {
        int B = id[0].dims.d[0], D = id[0].dims.d[1], S = id[0].dims.d[2];
        int total = B * D * S;
        int threads = 256, blocks = (total + threads - 1) / threads;

        if (id[0].type == DataType::kINT8) {
            // INT8 path: dequant inputs → FP32 kernel → quant output
            float* tmp_x = (float*)ws;
            float* tmp_w = tmp_x + total;
            float* tmp_o = tmp_w + D * width_;
            float ws_scale = input_scale_;

            // Dequant x
            dequant_kernel<<<blocks, threads, 0, st>>>(
                (const int8_t*)in[0], tmp_x, total, ws_scale);
            // Dequant weight
            dequant_kernel<<<(D * width_ + 255) / 256, 256, 0, st>>>(
                (const int8_t*)in[1], tmp_w, D * width_, ws_scale);

            // Run FP32 kernel
            causal_conv1d_kernel<<<blocks, threads, 0, st>>>(
                tmp_x, tmp_w, (const float*)in[2], tmp_o, B, D, S, width_, silu_);

            // Quant output
            quant_kernel<<<blocks, threads, 0, st>>>(
                tmp_o, (int8_t*)out[0], total, output_scale_);
        } else {
            // FP32 path: direct
            causal_conv1d_kernel<<<blocks, threads, 0, st>>>(
                (const float*)in[0], (const float*)in[1],
                (const float*)in[2], (float*)out[0],
                B, D, S, width_, silu_);
        }
        return 0;
    }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
};

class CausalConv1dPluginCreator : public IPluginCreator {
    PluginFieldCollection mFC{0, nullptr}; std::string ns_;
public:
    CausalConv1dPluginCreator() {}
    const char* getPluginName() const noexcept override { return PLUGIN_NAME; }
    const char* getPluginVersion() const noexcept override { return PLUGIN_VERSION; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &mFC; }
    IPluginV2* createPlugin(const char* n, const PluginFieldCollection* fc) noexcept override {
        int d = 0, w = 0; bool s = true;
        for (int i = 0; i < fc->nbFields; i++) {
            if (!strcmp(fc->fields[i].name, "dim")) d = *(int*)fc->fields[i].data;
            else if (!strcmp(fc->fields[i].name, "width")) w = *(int*)fc->fields[i].data;
            else if (!strcmp(fc->fields[i].name, "silu_activation")) s = *(int8_t*)fc->fields[i].data != 0;
        }
        auto* p = new CausalConv1dPlugin(d, w, s); p->setPluginNamespace(ns_.c_str()); return p;
    }
    IPluginV2* deserializePlugin(const char* n, const void* d, size_t l) noexcept override {
        auto* p = new CausalConv1dPlugin(d, l); p->setPluginNamespace(ns_.c_str()); return p;
    }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
};
REGISTER_TENSORRT_PLUGIN(CausalConv1dPluginCreator);
