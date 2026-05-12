#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cstring>
#include <string>
#include <cmath>

using namespace nvinfer1;
static const char* PLUGIN_NAME = "GatedAttention";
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

extern "C" __global__ void attn_prefill(
    const float* __restrict__ q_gate,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ ow,
    float* __restrict__ out,
    int B, int S, int nqh, int nkvh, int hd, int rd, float theta, int hidden)
{
    int b = blockIdx.x, qh = blockIdx.y, pos = blockIdx.z;
    if (b >= B || qh >= nqh || pos >= S) return;
    int tid = threadIdx.x, kvh = qh / (nqh / nkvh);
    int Hq = nqh * hd, QG_dim = Hq * 2, K_dim = nkvh * hd, sp = hd * 2;
    extern __shared__ float smem[]; float* red = smem;

    float sq_q = 0;
    for (int i = tid; i < hd; i += blockDim.x) { float vv = q_gate[(b*S+pos)*QG_dim+qh*sp+i]; sq_q += vv*vv; }
    red[tid] = sq_q; __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
    float q_rms = rsqrtf(red[0]/hd + 1e-6f);

    float scores[64]; float mx = -1e10f; float sc = rsqrtf((float)hd);
    for (int src = 0; src <= pos; src++) {
        float sq_k = 0;
        for (int i = tid; i < hd; i += blockDim.x) { float vv = k[(b*S+src)*K_dim+kvh*hd+i]; sq_k += vv*vv; }
        red[tid] = sq_k; __syncthreads();
        for (int s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        float k_rms = rsqrtf(red[0]/hd + 1e-6f);
        float dot = 0;
        for (int i = tid; i < hd; i += blockDim.x) {
            float qi = q_gate[(b*S+pos)*QG_dim+qh*sp+i]*q_rms*qn[i];
            float ki = k[(b*S+src)*K_dim+kvh*hd+i]*k_rms*kn[i];
            if (i < rd && i % 2 == 0) {
                float qi1 = q_gate[(b*S+pos)*QG_dim+qh*sp+i+1]*q_rms*qn[i+1];
                float ki1 = k[(b*S+src)*K_dim+kvh*hd+i+1]*k_rms*kn[i+1];
                int pi = i/2; float f = __powf(theta,-(2.0f*pi)/(float)hd);
                float a = (float)(pos-src)*f, c = __cosf(a), si = __sinf(a);
                dot += (qi*ki+qi1*ki1)*c + (qi*ki1-qi1*ki)*si;
            } else if (i >= rd) { dot += qi*ki; }
        }
        red[tid] = dot; __syncthreads();
        for (int s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid+s]; __syncthreads(); }
        scores[src] = red[0]*sc; if (scores[src] > mx) mx = scores[src];
    }
    for (int src = pos+1; src < S; src++) scores[src] = -1e10f;
    float se = 0; for (int src=0; src<S; src++) { scores[src]=expf(scores[src]-mx); se+=scores[src]; }
    for (int src=0; src<S; src++) scores[src]/=se;
    for (int hh=tid; hh<hidden; hh+=blockDim.x) {
        float a=0;
        for (int d=0; d<hd; d++) {
            float vs=0; for (int src=0; src<=pos; src++) vs+=scores[src]*v[(b*S+src)*K_dim+kvh*hd+d];
            float gate=sigmoid_f(q_gate[(b*S+pos)*QG_dim+qh*sp+hd+d]);
            a+=vs*gate*ow[hh*Hq+qh*hd+d];
        }
        atomicAdd(&out[(b*S+pos)*hidden+hh], a);
    }
}

class GatedAttentionPlugin : public IPluginV2DynamicExt {
    int nqh_, nkvh_, hd_, hidden_, rd_; float theta_; std::string ns_;
public:
    GatedAttentionPlugin(int nqh,int nkvh,int hd,int hidden,int rd,float theta):nqh_(nqh),nkvh_(nkvh),hd_(hd),hidden_(hidden),rd_(rd),theta_(theta){}
    GatedAttentionPlugin(const void* d,size_t l){const char* c=(const char*)d;memcpy(&nqh_,c,4);c+=4;memcpy(&nkvh_,c,4);c+=4;memcpy(&hd_,c,4);c+=4;memcpy(&hidden_,c,4);c+=4;memcpy(&rd_,c,4);c+=4;memcpy(&theta_,c,4);}
    const char* getPluginType()const noexcept override{return PLUGIN_NAME;}
    const char* getPluginVersion()const noexcept override{return PLUGIN_VERSION;}
    int getNbOutputs()const noexcept override{return 1;}
    int initialize()noexcept override{return 0;}
    void terminate()noexcept override{}
    void destroy()noexcept override{delete this;}
    size_t getSerializationSize()const noexcept override{return 24;}
    void serialize(void* b)const noexcept{char* c=(char*)b;memcpy(c,&nqh_,4);c+=4;memcpy(c,&nkvh_,4);c+=4;memcpy(c,&hd_,4);c+=4;memcpy(c,&hidden_,4);c+=4;memcpy(c,&rd_,4);c+=4;memcpy(c,&theta_,4);}
    IPluginV2DynamicExt* clone()const noexcept override{auto* p=new GatedAttentionPlugin(nqh_,nkvh_,hd_,hidden_,rd_,theta_);p->setPluginNamespace(ns_.c_str());return p;}
    DimsExprs getOutputDimensions(int i,const DimsExprs* in,int n,IExprBuilder& eb)noexcept override{DimsExprs o;o.nbDims=2;o.d[0]=in[0].d[0];o.d[1]=eb.constant(hidden_);return o;}
    bool supportsFormatCombination(int p,const PluginTensorDesc* io,int ni,int no)noexcept override{return io[p].format==TensorFormat::kLINEAR&&io[p].type==DataType::kFLOAT;}
    void configurePlugin(const DynamicPluginTensorDesc* in,int n,const DynamicPluginTensorDesc* out,int m)noexcept override{}
    size_t getWorkspaceSize(const PluginTensorDesc* in,int n,const PluginTensorDesc* out,int m)const noexcept override{return 0;}
    DataType getOutputDataType(int i,const DataType* it,int n)const noexcept override{return it[0];}
    int enqueue(const PluginTensorDesc* id,const PluginTensorDesc* od,const void* const* in,void* const* out,void* ws,cudaStream_t st)noexcept override{
        int BS=id[0].dims.d[0],B=1,S=BS;
        const float* q=(const float*)in[0],*kk=(const float*)in[1],*vv=(const float*)in[2],*qn=(const float*)in[3],*kn=(const float*)in[4],*ow=(const float*)in[5];
        float* o=(float*)out[0];
        cudaMemsetAsync(o,0,BS*hidden_*sizeof(float),st);
        dim3 grid(B,nqh_,S);
        attn_prefill<<<grid,256,256*sizeof(float),st>>>(q,kk,vv,qn,kn,ow,o,B,S,nqh_,nkvh_,hd_,rd_,theta_,hidden_);
        return 0;
    }
    void setPluginNamespace(const char* ns)noexcept override{ns_=ns;}
    const char* getPluginNamespace()const noexcept override{return ns_.c_str();}
};

class GatedAttentionPluginCreator:public IPluginCreator{
    PluginFieldCollection mFC{0,nullptr};std::string ns_;
public:
    GatedAttentionPluginCreator(){}
    const char* getPluginName()const noexcept override{return PLUGIN_NAME;}
    const char* getPluginVersion()const noexcept override{return PLUGIN_VERSION;}
    const PluginFieldCollection* getFieldNames()noexcept override{return &mFC;}
    IPluginV2* createPlugin(const char* n,const PluginFieldCollection* fc)noexcept override{
        int nqh=8,nkvh=2,hd=256,hidden=1024,rd=64;float theta=10000000.0f;
        for(int i=0;i<fc->nbFields;i++){const char* fn=fc->fields[i].name;
            if(!strcmp(fn,"num_q_heads"))nqh=*(int*)fc->fields[i].data;
            else if(!strcmp(fn,"num_kv_heads"))nkvh=*(int*)fc->fields[i].data;
            else if(!strcmp(fn,"head_dim"))hd=*(int*)fc->fields[i].data;
            else if(!strcmp(fn,"hidden"))hidden=*(int*)fc->fields[i].data;
            else if(!strcmp(fn,"rotary_dim"))rd=*(int*)fc->fields[i].data;
            else if(!strcmp(fn,"rope_theta"))theta=*(float*)fc->fields[i].data;}
        auto* p=new GatedAttentionPlugin(nqh,nkvh,hd,hidden,rd,theta);p->setPluginNamespace(ns_.c_str());return p;
    }
    IPluginV2* deserializePlugin(const char* n,const void* d,size_t l)noexcept override{auto* p=new GatedAttentionPlugin(d,l);p->setPluginNamespace(ns_.c_str());return p;}
    void setPluginNamespace(const char* ns)noexcept override{ns_=ns;}
    const char* getPluginNamespace()const noexcept override{return ns_.c_str();}
};
REGISTER_TENSORRT_PLUGIN(GatedAttentionPluginCreator);
