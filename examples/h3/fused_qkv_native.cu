// H3-specific epilogue on the existing Nunchaku NVFP4 GEMM and LoRA-up.
// Split-half RoPE and BF16 norm materialization precede per-head INT8 IPC
// packing. No full QKV output or normalized-QKV tensor is written.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "kernels/zgemm/gemm_w4a4.cuh"

using namespace nunchaku::kernels;
using Config = GEMMConfig_W4A4_BF16;
using Gemm = GEMM_W4A4<Config>;
using Lowrank = Lora<Config>;
using Half = Gemm::half_t;

struct H3Packet {
    struct Arguments {
        uint8_t* packets[8];
        int bytes[8];
        const Half* rope;
        const Half* qw;
        const Half* kw;
        int tokens, heads, local_heads, chunk, rot_half;
        float epsilon;
    };
    __device__ __forceinline__ void operator()(Gemm::BlockInfo block, Gemm::fpsum_warp &sum,
                                              int M, int N, int K, Arguments const& args) {
        __shared__ __align__(128) uint8_t smem[Gemm::NUM_WARPS][Gemm::unpack_fpsum::SHMEM_SIZE];
        int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        int kind = block.bn / args.heads;
        int head = block.bn % args.heads;
        int destination = head / args.local_heads;
        int local_head = head % args.local_heads;
        int chunk_index = local_head / args.chunk;
        int chunk_start = chunk_index * args.chunk;
        int chunk_size = min(args.chunk, args.local_heads - chunk_start);
        int head_in_chunk = local_head - chunk_start;
        uint8_t* packet = args.packets[chunk_index] + destination * args.bytes[chunk_index];
        int rows = args.tokens * 3 * chunk_size;
        auto emit = [&](int row, Gemm::unpack_fpsum::pack_t &pack) {
            int token = block.bm * Gemm::BLOCK_M + warp * Gemm::WARP_M + row;
            float values[4];
            #pragma unroll
            for (int i=0; i<4; ++i) values[i] = float(pack[i]);
            if (kind < 2) {
                float squares = 0.f;
                #pragma unroll
                for (int i=0; i<4; ++i) squares = __fadd_rn(squares, __fmul_rn(values[i], values[i]));
                #pragma unroll
                for (int mask=16; mask; mask/=2) squares += __shfl_xor_sync(0xffffffff, squares, mask);
                float inverse = rsqrtf(squares * (1.f/128.f) + args.epsilon);
                auto weight = kind == 0 ? args.qw : args.kw;
                #pragma unroll
                for (int i=0; i<4; ++i)
                    values[i] = float(Half(__fmul_rn(__fmul_rn(values[i], inverse), float(weight[lane*4+i]))));
                #pragma unroll
                for (int i=0; i<4; ++i) {
                    int col=lane*4+i;
                    int partner = col < args.rot_half ? lane + args.rot_half/4 : col < args.rot_half*2 ? lane-args.rot_half/4 : lane;
                    float paired = __shfl_sync(0xffffffff, values[i], partner);
                    if (token < args.tokens && col < args.rot_half*2) {
                        auto rot=args.rope + token*args.rot_half*4 + (col%args.rot_half)*4 + (col/args.rot_half)*2;
                        float left=col<args.rot_half ? values[i] : paired;
                        float right=col<args.rot_half ? paired : values[i];
                        values[i] = float(Half(__fadd_rn(__fmul_rn(float(rot[0]), left), __fmul_rn(float(rot[1]), right))));
                    }
                }
            }
            float maximum=1e-8f;
            #pragma unroll
            for (int i=0; i<4; ++i) maximum=fmaxf(maximum,fabsf(values[i]));
            #pragma unroll
            for (int mask=16; mask; mask/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,mask));
            float scale=__fmul_rn(maximum,1.f/127.f);
            uint32_t codes=0;
            #pragma unroll
            for (int i=0; i<4; ++i) {
                int code=__float2int_rn(__fdiv_rn(values[i],scale));
                codes |= (uint32_t(uint8_t(int8_t(min(127,max(-127,code))))) << (8*i));
            }
            if (token < args.tokens) {
                int output_row=(token*3+kind)*chunk_size+head_in_chunk;
                *reinterpret_cast<uint32_t*>(packet+output_row*128+lane*4)=codes;
                if (lane==0) reinterpret_cast<float*>(packet+rows*128)[output_row]=scale;
                if (token==0 && kind==0 && head_in_chunk==0)
                    for (int tail=rows*132+lane; tail<args.bytes[chunk_index]; tail+=32) packet[tail]=0;
            }
        };
        // maxRows=maxCols=0 suppresses the generic half-output stores. The
        // plugin writes only validated real rows to the IPC packet buffers.
        Gemm::unpack_fpsum{}(sum, const_cast<Half*>(args.qw), 0, 0, 0, smem[warp], emit);
    }
};

template<bool Bias>
void launch(at::Tensor act,at::Tensor wgt,at::Tensor as,at::Tensor ws,at::Tensor low,at::Tensor up,
            at::Tensor bias,at::Tensor wc,float alpha,H3Packet::Arguments packet,cudaStream_t stream) {
    using Epi=Gemm::EpilogueCombination<Gemm::EpilogueBias<Bias,true>, Lowrank::EpilogueLoraUp,H3Packet,Gemm::EpilogueNop>;
    typename Lowrank::scale_t scales{};
    for(auto &s:scales) s=1.f;
    typename Epi::Arguments args{
        {Bias ? reinterpret_cast<Gemm::packed_wscale_t*>(bias.data_ptr()) : nullptr,
         reinterpret_cast<Gemm::packed_wscale_t*>(wc.data_ptr())},
        {low.data_ptr<float>(),reinterpret_cast<Gemm::packed_fpsum_t*>(up.data_ptr()),int(up.size(1)),scales,false},
        packet,{}};
    int m=act.size(0),n=wgt.size(0),k=act.size(1)*2;
    bool swap=m>n*2;
    dim3 grid(m/Gemm::BLOCK_M,n/Gemm::BLOCK_N);
    if(swap) std::swap(grid.x,grid.y);
    auto kernel=invoke_kernel<Gemm::gemm_w4a4_fp4_kernel<Epi,true>,
        const Gemm::packed_act_t*,const Gemm::packed_wgt_t*,const Gemm::packed_amscale_t*,const Gemm::packed_wmscale_t*,
        float,int,int,int,typename Epi::Arguments,bool,bool>;
    kernel<<<grid,256,0,stream>>>(reinterpret_cast<Gemm::packed_act_t*>(act.data_ptr()),
        reinterpret_cast<Gemm::packed_wgt_t*>(wgt.data_ptr()),reinterpret_cast<Gemm::packed_amscale_t*>(as.data_ptr()),
        reinterpret_cast<Gemm::packed_wmscale_t*>(ws.data_ptr()),alpha,m,n,k,args,swap,false);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void forward(at::Tensor act,at::Tensor wgt,at::Tensor as,at::Tensor ws,at::Tensor low,at::Tensor up,
             at::Tensor bias,at::Tensor wc,double alpha,at::Tensor rope,at::Tensor qw,at::Tensor kw,
             std::vector<at::Tensor> packets,int tokens,int world,int chunk,double epsilon) {
    c10::cuda::CUDAGuard guard(act.device());
    for(auto const& t:{act,wgt,as,ws,low,up,wc,rope,qw,kw})
        TORCH_CHECK(t.is_cuda() && t.device()==act.device() && t.is_contiguous(),"Expected contiguous same-device tensors");
    TORCH_CHECK((act.scalar_type()==at::kByte || act.scalar_type()==at::kChar)
        && (wgt.scalar_type()==at::kByte || wgt.scalar_type()==at::kChar),"Expected packed FP4 bytes");
    TORCH_CHECK(as.scalar_type()==at::kFloat8_e4m3fn && ws.scalar_type()==at::kFloat8_e4m3fn,"Expected E4M3 scales");
    TORCH_CHECK(low.scalar_type()==at::kFloat && up.scalar_type()==at::kBFloat16 && wc.scalar_type()==at::kBFloat16
                && rope.scalar_type()==at::kBFloat16 && qw.scalar_type()==at::kBFloat16 && kw.scalar_type()==at::kBFloat16,
                "Expected BF16 H3 parameters and FP32 low-rank activation");
    TORCH_CHECK(act.dim()==2 && wgt.dim()==2 && wgt.size(1)==act.size(1) && act.size(0)%256==0 && wgt.size(0)%384==0,
                "Invalid GEMM dimensions");
    int heads=wgt.size(0)/384;
    TORCH_CHECK(tokens>0 && tokens<=act.size(0) && world>0 && heads%world==0,"Invalid H3 token/head geometry");
    int local=heads/world;
    TORCH_CHECK(chunk>0 && chunk<=local && packets.size()==size_t((local+chunk-1)/chunk) && packets.size()<=8,
                "Invalid head chunk geometry");
    TORCH_CHECK(rope.dim()==6 && (rope.size(3)==48 || rope.size(3)==64)
        && rope.numel()==tokens*rope.size(3)*4 && qw.numel()==128 && kw.numel()==128,"Invalid norm/rotation tensors");
    TORCH_CHECK(up.dim()==2 && up.size(0)==wgt.size(0) && up.size(1)%16==0
                && low.sizes()==at::IntArrayRef({act.size(0),up.size(1)}) && wc.numel()==wgt.size(0),"Invalid low-rank parameters");
    TORCH_CHECK(as.numel()==act.size(0)*act.size(1)/8 && ws.numel()==wgt.size(0)*wgt.size(1)/8,"Invalid FP4 scales");
    H3Packet::Arguments args{};
    args.rope=reinterpret_cast<Half*>(rope.data_ptr());args.qw=reinterpret_cast<Half*>(qw.data_ptr());
    args.kw=reinterpret_cast<Half*>(kw.data_ptr());args.tokens=tokens;args.heads=heads;args.local_heads=local;
    args.chunk=chunk;args.epsilon=epsilon;args.rot_half=rope.size(3);
    for(size_t i=0;i<packets.size();++i) {
        int count=std::min(chunk,local-int(i)*chunk);
        int bytes=(tokens*3*count*132+255)/256*256;
        auto p=packets[i];
        TORCH_CHECK(p.is_cuda() && p.device()==act.device() && p.is_contiguous() && p.scalar_type()==at::kByte
            && p.dim()==2 && p.size(0)==world && p.size(1)==bytes,"Invalid packet destination");
        args.packets[i]=p.data_ptr<uint8_t>();args.bytes[i]=bytes;
    }
    if(bias.numel()) {
        TORCH_CHECK(bias.device()==act.device() && bias.is_contiguous() && bias.scalar_type()==at::kBFloat16
                    && bias.numel()==wgt.size(0),"Invalid bias");
        launch<true>(act,wgt,as,ws,low,up,bias,wc,alpha,args,at::cuda::getCurrentCUDAStream());
    } else launch<false>(act,wgt,as,ws,low,up,bias,wc,alpha,args,at::cuda::getCurrentCUDAStream());
}
#ifndef H3_NO_MODULE
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);}
#endif
