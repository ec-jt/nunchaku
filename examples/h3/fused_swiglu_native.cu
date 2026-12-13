// The FC1 rows are losslessly permuted into [64 gate,64 up] tiles before
// loading. Each GEMM CTA can then evaluate SwiGLU and pack the FC2 input.
#define H3_NO_MODULE
#include "fused_qkv_native.cu"

struct H3SwiGLU {
    struct Arguments { Half* activation; uint8_t* packed; uint8_t* scales; const Half* smooth; int rows, columns; };
    __device__ __forceinline__ void operator()(Gemm::BlockInfo block, Gemm::fpsum_warp &sum,
                                              int M, int N, int K, Arguments const& args) {
        __shared__ __align__(128) uint8_t smem[Gemm::NUM_WARPS][Gemm::unpack_fpsum::SHMEM_SIZE];
        int warp=threadIdx.x/32, lane=threadIdx.x%32;
        auto emit = [&](int row, Gemm::unpack_fpsum::pack_t &pack) {
            int m=block.bm*Gemm::BLOCK_M+warp*Gemm::WARP_M+row;
            float values[4];
            #pragma unroll
            for(int i=0;i<4;++i) {
                float gate=float(pack[i]);
                float up=__shfl_sync(0xffffffff,gate,(lane+16)%32);
                float silu=float(Half(__fdiv_rn(gate,__fadd_rn(1.f,expf(-gate)))));
                float activated=m<args.rows ? float(Half(__fmul_rn(silu,up))) : 0.f;
                int col=block.bn*64+(lane%16)*4+i;
                if(lane<16 && m<args.rows) args.activation[m*args.columns+col]=Half(activated);
                values[i]=float(Half(__fdiv_rn(activated,float(args.smooth[col]))));
            }
            float maximum=0.f;
            #pragma unroll
            for(int i=0;i<4;++i) maximum=fmaxf(maximum,fabsf(values[i]));
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,2));
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,1));
            float scale=fminf(__fmul_rn(maximum,1.f/6.f),448.f);
            if(lane<16) {
                int k=block.bn*64+lane*4;
                int qlane=(m%8)*4+(k%32)/8;
                int word=(k%64)/32*2+(m%16)/8;
                int offset=((((m/256)*(args.columns/64)+k/64)*8+(m%256)/32)*2+(m%32)/16)*512
                    +qlane*16+word*4+(k%8)/2;
                #pragma unroll
                for(int i=0;i<2;++i) {
                    float left=scale>0 ? __fmul_rn(values[i*2],cuda_frcp(scale)) : values[i*2];
                    float right=scale>0 ? __fmul_rn(values[i*2+1],cuda_frcp(scale)) : values[i*2+1];
                    uint32_t code;
                    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }"
                        : "=r"(code) : "f"(left),"f"(right));
                    args.packed[offset+i]=uint8_t(code);
                }
                if(lane%4==0) {
                    int slane=(m%8)*4+((m%32)/16)*2+(m%16)/8;
                    int index=(((m/256)*(args.columns/64)+k/64)*8+(m%256)/32)*128+slane*4+(k%64)/16;
                    uint32_t code;
                    asm("{ .reg .b16 b; cvt.rn.satfinite.e4m3x2.f32 b, 0.0, %1; cvt.u32.u16 %0, b; }"
                        : "=r"(code) : "f"(scale));
                    args.scales[index]=uint8_t(code);
                }
            }
        };
        Gemm::unpack_fpsum{}(sum,args.activation,0,0,0,smem[warp],emit);
    }
};

template<bool Bias>
void launch_swiglu(at::Tensor act,at::Tensor wgt,at::Tensor as,at::Tensor ws,at::Tensor low,at::Tensor up,
                   at::Tensor bias,at::Tensor wc,float alpha,H3SwiGLU::Arguments output,cudaStream_t stream) {
    using Epi=Gemm::EpilogueCombination<Gemm::EpilogueBias<Bias,true>,Lowrank::EpilogueLoraUp,H3SwiGLU,Gemm::EpilogueNop>;
    typename Lowrank::scale_t scales{};
    for(auto &s:scales) s=1.f;
    typename Epi::Arguments args{
        {Bias ? reinterpret_cast<Gemm::packed_wscale_t*>(bias.data_ptr()) : nullptr,reinterpret_cast<Gemm::packed_wscale_t*>(wc.data_ptr())},
        {low.data_ptr<float>(),reinterpret_cast<Gemm::packed_fpsum_t*>(up.data_ptr()),int(up.size(1)),scales,false},output,{}};
    int m=act.size(0),n=wgt.size(0),k=act.size(1)*2;
    bool swap=m>n*2;
    dim3 grid(m/Gemm::BLOCK_M,n/Gemm::BLOCK_N);
    if(swap) std::swap(grid.x,grid.y);
    auto kernel=invoke_kernel<Gemm::gemm_w4a4_fp4_kernel<Epi,true>,
        const Gemm::packed_act_t*,const Gemm::packed_wgt_t*,const Gemm::packed_amscale_t*,const Gemm::packed_wmscale_t*,
        float,int,int,int,typename Epi::Arguments,bool,bool>;
    kernel<<<grid,256,0,stream>>>(reinterpret_cast<Gemm::packed_act_t*>(act.data_ptr()),reinterpret_cast<Gemm::packed_wgt_t*>(wgt.data_ptr()),
        reinterpret_cast<Gemm::packed_amscale_t*>(as.data_ptr()),reinterpret_cast<Gemm::packed_wmscale_t*>(ws.data_ptr()),alpha,m,n,k,args,swap,false);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swiglu(at::Tensor act,at::Tensor wgt,at::Tensor as,at::Tensor ws,at::Tensor low,at::Tensor up,
            at::Tensor bias,at::Tensor wc,double alpha,at::Tensor smooth,at::Tensor activation,at::Tensor packed,at::Tensor scales) {
    c10::cuda::CUDAGuard guard(act.device());
    for(auto const& t:{act,wgt,as,ws,low,up,wc,smooth,activation,packed,scales})
        TORCH_CHECK(t.is_cuda() && t.device()==act.device() && t.is_contiguous(),"Expected contiguous same-device tensors");
    TORCH_CHECK(act.dim()==2 && wgt.dim()==2 && act.size(0)%256==0 && wgt.size(0)%128==0 && act.size(1)==wgt.size(1),"Invalid GEMM dimensions");
    int m=act.size(0),n=wgt.size(0),k=act.size(1)*2;
    TORCH_CHECK((act.scalar_type()==at::kByte || act.scalar_type()==at::kChar) && (wgt.scalar_type()==at::kByte || wgt.scalar_type()==at::kChar),"Expected packed FP4");
    TORCH_CHECK(as.scalar_type()==at::kFloat8_e4m3fn && ws.scalar_type()==at::kFloat8_e4m3fn && low.scalar_type()==at::kFloat,"Invalid GEMM scalar types");
    for(auto const& t:{up,wc,smooth,activation}) TORCH_CHECK(t.scalar_type()==at::kBFloat16,"BF16 required");
    TORCH_CHECK(packed.scalar_type()==at::kByte && scales.scalar_type()==at::kFloat8_e4m3fn,"Invalid output scalar types");
    TORCH_CHECK(activation.dim()==2 && activation.size(0)>0 && activation.size(0)<=m && activation.size(1)==n/2 && smooth.numel()==n/2,"Invalid activation dimensions");
    TORCH_CHECK(packed.sizes()==at::IntArrayRef({m,n/4}) && scales.numel()==m*n/32 && as.numel()==m*k/16 && ws.numel()==n*k/16,"Invalid packed dimensions");
    TORCH_CHECK(up.dim()==2 && up.size(0)==n && up.size(1)%16==0 && low.sizes()==at::IntArrayRef({m,up.size(1)}) && wc.numel()==n,"Invalid low rank dimensions");
    H3SwiGLU::Arguments args{reinterpret_cast<Half*>(activation.data_ptr()),packed.data_ptr<uint8_t>(),reinterpret_cast<uint8_t*>(scales.data_ptr()),reinterpret_cast<Half*>(smooth.data_ptr()),int(activation.size(0)),n/2};
    if(bias.numel()) {
        TORCH_CHECK(bias.is_cuda() && bias.device()==act.device() && bias.is_contiguous() && bias.scalar_type()==at::kBFloat16 && bias.numel()==n,"Invalid bias");
        launch_swiglu<true>(act,wgt,as,ws,low,up,bias,wc,alpha,args,at::cuda::getCurrentCUDAStream());
    } else launch_swiglu<false>(act,wgt,as,ws,low,up,bias,wc,alpha,args,at::cuda::getCurrentCUDAStream());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&swiglu);}
