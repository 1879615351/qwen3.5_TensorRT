/**
 * TensorRT Plugin: GatedDeltaRule — matches Qwen3.5 model exactly.
 *
 * Inputs:
 *   0. qkv:     [B, T, conv_dim]  float32 — combined q,k,v (after conv1d)
 *   1. a:       [B, T, H]         float32 — raw a_proj (g) output
 *   2. b:       [B, T, H]         float32 — raw b_proj (beta) output
 *   3. A_log:   [H]               float32 — per-head decay log-parameter
 *   4. dt_bias: [H]               float32 — per-head dt bias
 *
 * Outputs:
 *   0. out:     [B, T, H, V]      float32 — core_attn_out before gate/norm
 *
 * conv_dim = key_dim * 2 + value_dim = num_heads * head_k_dim * 2 + num_heads * head_v_dim
 * Layout of qkv: [0:key_dim] = q, [key_dim:2*key_dim] = k, [2*key_dim:] = v
 *
 * Internally fuses:
 *   beta = sigmoid(b)
 *   g    = -exp(A_log) * softplus(a + dt_bias)
 *   l2norm(q), l2norm(k)
 *   q *= scale
 *   recurrent GDR SSM
 */

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cstring>
#include <string>
#include <cmath>

using namespace nvinfer1;
static const char* PLUGIN_NAME = "GatedDeltaRule";
static const char* PLUGIN_VERSION = "1";

// INT8 dequant/quant kernels
__global__ void dequant_kernel(const int8_t* in, float* out, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)in[i] * scale;
}
__global__ void quant_kernel(const float* in, int8_t* out, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = roundf(in[i] / scale);
        v = fminf(127.0f, fmaxf(-127.0f, v));
        out[i] = (int8_t)v;
    }
}

__device__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ float softplus_f(float x) {
    if (x > 20.0f) return x;
    return logf(1.0f + expf(x));
}

__global__ void gdr_kernel(
    const float* __restrict__ qkv,    // [B, T, conv_dim]
    const float* __restrict__ a,      // [B, T, H]
    const float* __restrict__ b_raw,  // [B, T, H]
    const float* __restrict__ A_log,  // [H]
    const float* __restrict__ dt_bias,// [H]
    float* __restrict__ out,          // [B, T, H, V]
    int B, int T, int H, int Kdim, int Vdim, float scale)
{
    int bb = blockIdx.x / H;
    int h  = blockIdx.x % H;
    if (bb >= B) return;

    int tid = threadIdx.x;
    int kv = Kdim * Vdim;
    int key_dim = H * Kdim;            // 16*128 = 2048
    int conv_dim = key_dim * 2 + H * Vdim;  // 2048*2 + 2048 = 6144

    extern __shared__ float smem[];
    float* h_state = smem;  // [K*V]

    for (int i = tid; i < kv; i += blockDim.x)
        h_state[i] = 0.0f;
    __syncthreads();

    float A_log_h = A_log[h];
    float dt_bias_h = dt_bias[h];

    int conv_ts = conv_dim;    // stride per timestep in qkv
    int g_ts = H;              // stride per timestep in a/b

    for (int t = 0; t < T; t++) {
        // Gate computation
        float g_val = -expf(A_log_h) * softplus_f(
            a[bb * T * g_ts + t * g_ts + h] + dt_bias_h);
        float decay = expf(g_val);

        // Apply decay
        for (int i = tid; i < kv; i += blockDim.x)
            h_state[i] *= decay;
        __syncthreads();

        // smem layout: state[kv] | q_t[K] | k_t[K] | v_t[V] | red[2*BD]
        float* q_t = smem + kv;
        float* k_t = q_t + Kdim;
        float* v_t = k_t + Kdim;

        // Base pointers into qkv for this (b,t,h)
        int qkv_base = bb * T * conv_ts + t * conv_ts;
        int q_off = h * Kdim;                    // q: [0, key_dim)
        int k_off = key_dim + h * Kdim;          // k: [key_dim, 2*key_dim)
        int v_off = key_dim * 2 + h * Vdim;      // v: [2*key_dim, conv_dim)

        for (int i = tid; i < Kdim; i += blockDim.x) {
            q_t[i] = qkv[qkv_base + q_off + i];
            k_t[i] = qkv[qkv_base + k_off + i];
        }
        for (int i = tid; i < Vdim; i += blockDim.x)
            v_t[i] = qkv[qkv_base + v_off + i];
        __syncthreads();

        // L2 norm q, k
        float* red = v_t + Vdim;
        float qn = 0, kn = 0;
        for (int i = tid; i < Kdim; i += blockDim.x) {
            qn += q_t[i] * q_t[i];
            kn += k_t[i] * k_t[i];
        }
        red[tid * 2]     = qn;
        red[tid * 2 + 1] = kn;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                red[tid * 2]     += red[(tid + s) * 2];
                red[tid * 2 + 1] += red[(tid + s) * 2 + 1];
            }
            __syncthreads();
        }
        qn = red[0]; kn = red[1];
        __syncthreads();

        float q_inv = rsqrtf(qn + 1e-6f);
        float k_inv = rsqrtf(kn + 1e-6f);
        for (int i = tid; i < Kdim; i += blockDim.x) {
            q_t[i] = q_t[i] * q_inv * scale;
            k_t[i] = k_t[i] * k_inv;
        }
        __syncthreads();

        // Beta
        float beta_val = sigmoid_f(b_raw[bb * T * g_ts + t * g_ts + h]);

        // Core SSM
        int out_base = bb * T * H * Vdim + t * H * Vdim + h * Vdim;
        for (int vi = tid; vi < Vdim; vi += blockDim.x) {
            float kv_mem = 0;
            for (int ki = 0; ki < Kdim; ki++)
                kv_mem += h_state[ki * Vdim + vi] * k_t[ki];

            float delta = (v_t[vi] - kv_mem) * beta_val;

            for (int ki = 0; ki < Kdim; ki++)
                h_state[ki * Vdim + vi] += k_t[ki] * delta;

            float o_val = 0;
            for (int ki = 0; ki < Kdim; ki++)
                o_val += h_state[ki * Vdim + vi] * q_t[ki];

            out[out_base + vi] = o_val;
        }
        __syncthreads();
    }
}

// ─── Plugin class ──────────────────────────────────────────────────
class GatedDeltaRulePlugin : public IPluginV2DynamicExt {
    int H_, K_, V_, conv_dim_;
    float A_log_[32], dt_bias_[32];
    bool use_int8_ = false;
    float input_scale_ = 1.0f, output_scale_ = 1.0f;
    std::string ns_;
public:
    GatedDeltaRulePlugin(int h, int k, int v,
                         const float* a_log, const float* dt_bias)
        : H_(h), K_(k), V_(v), conv_dim_(k * 2 + v)
    {
        memcpy(A_log_, a_log, h * sizeof(float));
        memcpy(dt_bias_, dt_bias, h * sizeof(float));
    }
    GatedDeltaRulePlugin(const void* d, size_t l) {
        const char* c = (const char*)d;
        memcpy(&H_, c, 4); c += 4;
        memcpy(&K_, c, 4); c += 4;
        memcpy(&V_, c, 4); c += 4;
        conv_dim_ = K_ * 2 + V_;
        memcpy(A_log_, c, H_ * sizeof(float)); c += H_ * sizeof(float);
        memcpy(dt_bias_, c, H_ * sizeof(float));
    }

    const char* getPluginType() const noexcept override { return PLUGIN_NAME; }
    const char* getPluginVersion() const noexcept override { return PLUGIN_VERSION; }
    int getNbOutputs() const noexcept override { return 1; }

    int initialize() noexcept override {
        int smem = (K_*V_ + K_ + K_ + V_ + 256*2) * sizeof(float);
        cudaFuncSetAttribute(gdr_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        return 0;
    }
    void terminate() noexcept override {}
    void destroy() noexcept override { delete this; }

    size_t getSerializationSize() const noexcept override {
        return 12 + H_ * sizeof(float) * 2;
    }
    void serialize(void* b) const noexcept {
        char* c = (char*)b;
        memcpy(c, &H_, 4); c += 4;
        memcpy(c, &K_, 4); c += 4;
        memcpy(c, &V_, 4); c += 4;
        memcpy(c, A_log_, H_ * sizeof(float)); c += H_ * sizeof(float);
        memcpy(c, dt_bias_, H_ * sizeof(float));
    }

    IPluginV2DynamicExt* clone() const noexcept override {
        auto* p = new GatedDeltaRulePlugin(H_, K_, V_, A_log_, dt_bias_);
        p->setPluginNamespace(ns_.c_str());
        return p;
    }

    DimsExprs getOutputDimensions(int index, const DimsExprs* inputs,
                                   int nbInputs, IExprBuilder& eb) noexcept override {
        DimsExprs o; o.nbDims = 4;
        o.d[0] = inputs[0].d[0]; o.d[1] = inputs[0].d[1];
        o.d[2] = eb.constant(H_); o.d[3] = eb.constant(V_);
        return o;
    }

    bool supportsFormatCombination(int pos, const PluginTensorDesc* io,
                                    int nbInputs, int nbOutputs) noexcept override {
        return io[pos].format == TensorFormat::kLINEAR &&
               (io[pos].type == DataType::kFLOAT || io[pos].type == DataType::kINT8);
    }

    void configurePlugin(const DynamicPluginTensorDesc* in, int nbInputs,
                         const DynamicPluginTensorDesc* out, int nbOutputs) noexcept override {
        use_int8_ = (in[0].desc.type == DataType::kINT8);
        if (use_int8_) {
            input_scale_ = in[0].desc.scale;
            output_scale_ = out[0].desc.scale;
        }
    }

    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int nbInputs,
                            const PluginTensorDesc* outputs, int nbOutputs) const noexcept override {
        if (inputs[0].type == DataType::kINT8) {
            // Temp FP32 buffers: qkv + a + b + output
            int B = inputs[0].dims.d[0], T = inputs[0].dims.d[1];
            int conv_dim = H_ * K_ * 2 + H_ * V_;
            return (B * T * conv_dim +       // qkv_fp32
                    B * T * H_ * 2 +          // a_fp32 + b_fp32
                    B * T * H_ * V_) * sizeof(float);  // out_fp32
        }
        return 0;
    }

    DataType getOutputDataType(int index, const DataType* inputTypes,
                                int nbInputs) const noexcept override {
        return inputTypes[0];
    }

    int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                const void* const* inputs, void* const* outputs,
                void* workspace, cudaStream_t stream) noexcept override {
        int B = inputDesc[0].dims.d[0];
        int T = inputDesc[0].dims.d[1];
        float scale = 1.0f / sqrtf((float)K_);
        int smem = (K_*V_ + K_ + K_ + V_ + 256*2) * sizeof(float);
        int threads = 128;

        if (inputDesc[0].type == DataType::kINT8) {
            // INT8 path: dequant → FP32 kernel → quant
            int conv_dim = H_ * K_ * 2 + H_ * V_;
            int qkv_sz = B * T * conv_dim;
            int ab_sz = B * T * H_;
            int out_sz = B * T * H_ * V_;

            float* tmp_qkv = (float*)workspace;
            float* tmp_a = tmp_qkv + qkv_sz;
            float* tmp_b = tmp_a + ab_sz;
            float* tmp_out = tmp_b + ab_sz;

            // Dequant inputs
            int blk_qkv = (qkv_sz + 255) / 256;
            extern __global__ void dequant_kernel(const int8_t*, float*, int, float);
            dequant_kernel<<<blk_qkv, 256, 0, stream>>>((const int8_t*)inputs[0], tmp_qkv, qkv_sz, input_scale_);
            dequant_kernel<<<(ab_sz+255)/256, 256, 0, stream>>>((const int8_t*)inputs[1], tmp_a, ab_sz, input_scale_);
            dequant_kernel<<<(ab_sz+255)/256, 256, 0, stream>>>((const int8_t*)inputs[2], tmp_b, ab_sz, input_scale_);

            // FP32 kernel
            gdr_kernel<<<B * H_, threads, smem, stream>>>(
                tmp_qkv, tmp_a, tmp_b, (const float*)inputs[3], (const float*)inputs[4],
                tmp_out, B, T, H_, K_, V_, scale);

            // Quant output
            extern __global__ void quant_kernel(const float*, int8_t*, int, float);
            quant_kernel<<<(out_sz+255)/256, 256, 0, stream>>>(tmp_out, (int8_t*)outputs[0], out_sz, output_scale_);
        } else {
            gdr_kernel<<<B * H_, threads, smem, stream>>>(
                (const float*)inputs[0], (const float*)inputs[1], (const float*)inputs[2],
                (const float*)inputs[3], (const float*)inputs[4],
                (float*)outputs[0], B, T, H_, K_, V_, scale);
        }
        return 0;
    }

    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
};

// ─── Plugin Creator ────────────────────────────────────────────────
class GatedDeltaRulePluginCreator : public IPluginCreator {
    PluginFieldCollection mFC{0, nullptr};
    std::string ns_;
public:
    GatedDeltaRulePluginCreator() {}
    const char* getPluginName() const noexcept override { return PLUGIN_NAME; }
    const char* getPluginVersion() const noexcept override { return PLUGIN_VERSION; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &mFC; }

    IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override {
        int h = 16, k = 128, v = 128;
        float A_log[32] = {};
        float dt_bias[32] = {};

        for (int i = 0; i < fc->nbFields; i++) {
            const char* fn = fc->fields[i].name;
            if (!strcmp(fn, "num_heads"))
                h = *(int*)fc->fields[i].data;
            else if (!strcmp(fn, "key_dim"))
                k = *(int*)fc->fields[i].data;
            else if (!strcmp(fn, "value_dim"))
                v = *(int*)fc->fields[i].data;
            else if (!strcmp(fn, "A_log"))
                memcpy(A_log, fc->fields[i].data, h * sizeof(float));
            else if (!strcmp(fn, "dt_bias"))
                memcpy(dt_bias, fc->fields[i].data, h * sizeof(float));
        }
        auto* p = new GatedDeltaRulePlugin(h, k, v, A_log, dt_bias);
        p->setPluginNamespace(ns_.c_str());
        return p;
    }

    IPluginV2* deserializePlugin(const char* name, const void* data,
                                  size_t length) noexcept override {
        auto* p = new GatedDeltaRulePlugin(data, length);
        p->setPluginNamespace(ns_.c_str());
        return p;
    }

    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
};

REGISTER_TENSORRT_PLUGIN(GatedDeltaRulePluginCreator);
