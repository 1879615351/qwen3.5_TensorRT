/**
 * TensorRT Plugin: Gated Delta Rule (SSM recurrent state update).
 *
 * Implements the Gated Delta Rule from:
 *   "Gated Delta Networks" / Qwen3.5 linear_attention layers
 *
 * The recurrent SSM step (for decode, seq_len=1):
 *   h_new = h_old * exp(g)                    // decay state
 *   v_adj = v - einsum('bhd,bhdm->bhm', k, h_new)  // remove key from value
 *   v_adj = v_adj * beta                      // gate
 *   h_new = h_new + einsum('bhd,bhm->bhdm', k, v_adj)  // update state
 *   o = einsum('bhd,bhdm->bhm', q, h_new)     // output
 *
 * For prefill (seq_len > 1), loops over time dimension.
 *
 * Dimensions (Qwen3.5-0.8B):
 *   H=16 (num_heads), K=128 (key_dim), V=128 (value_dim)
 *   Q/K/V: [B, T, H, K] or [B, T, H, V]
 *   beta/g: [B, T, H]
 *   state:  [B, H, K, V]
 */
#pragma once

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <string>
#include <vector>
#include <cstring>

namespace trt_llm {
namespace plugin {

class GatedDeltaRulePlugin : public nvinfer1::IPluginV2DynamicExt {
public:
    GatedDeltaRulePlugin(int num_heads, int key_dim, int value_dim, bool use_qk_norm);
    GatedDeltaRulePlugin(const void* data, size_t length);
    ~GatedDeltaRulePlugin() override = default;

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;
    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, const nvinfer1::DimsExprs* inputs,
        int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(
        int pos, const nvinfer1::PluginTensorDesc* inOut,
        int nbInputs, int nbOutputs) noexcept override;
    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs) noexcept override;
    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs, int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs, int nbOutputs) const noexcept override;
    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc,
        const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override;

    nvinfer1::DataType getOutputDataType(
        int index, const nvinfer1::DataType* inputTypes,
        int nbInputs) const noexcept override;

    const char* getPluginType() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    int getNbOutputs() const noexcept override;
    int initialize() noexcept override;
    void terminate() noexcept override;
    void destroy() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    int num_heads_;
    int key_dim_;
    int value_dim_;
    bool use_qk_norm_;
    std::string namespace_;
};

class GatedDeltaRulePluginCreator : public nvinfer1::IPluginCreator {
public:
    GatedDeltaRulePluginCreator();
    const char* getPluginName() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override;
    nvinfer1::IPluginV2* createPlugin(
        const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept override;
    nvinfer1::IPluginV2* deserializePlugin(
        const char* name, const void* serialData, size_t serialLength) noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    static nvinfer1::PluginFieldCollection mFC;
    static std::vector<nvinfer1::PluginField> mPluginAttributes;
    std::string namespace_;
};

// CUDA kernel declarations
void gated_delta_rule_fp16(
    const half* q, const half* k, const half* v,
    const half* beta, const half* g,
    const half* initial_state,
    half* out, half* final_state,
    int batch, int seq_len, int num_heads, int key_dim, int value_dim,
    bool use_qk_norm, float scale,
    cudaStream_t stream);

void gated_delta_rule_fp32(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    const float* initial_state,
    float* out, float* final_state,
    int batch, int seq_len, int num_heads, int key_dim, int value_dim,
    bool use_qk_norm, float scale,
    cudaStream_t stream);

const char* GDR_PLUGIN_NAME = "GatedDeltaRule";
const char* GDR_PLUGIN_VERSION = "1";

} // namespace plugin
} // namespace trt_llm
