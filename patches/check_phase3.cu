// Device check for the same kernels the server loads. No checkpoint needed.
#include "nc_phase3.cuh"
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "phase3: %s\n", cudaGetErrorString(rc));
        exit(1);
    }
}

template<class T> T* buffer(int n) {
    T* p;
    check(cudaMallocManaged(&p, sizeof(T)*n));
    return p;
}

int main() {
    constexpr int K=256, N=16, M=16, G=K/32;
    auto* x = buffer<__nv_bfloat16>(M*K);
    auto* packed = buffer<uint8_t>(M*(K+G));
    auto* w8 = buffer<uint8_t>(N*K);
    auto* w4 = buffer<uint8_t>(N*K/2);
    auto* scales = buffer<uint8_t>(N*G);
    auto* y = buffer<__nv_bfloat16>(M*N);
    auto* slots = buffer<uint32_t>(3);
    auto* live = buffer<uint32_t>(1);
    auto* order = buffer<uint32_t>(M);
    auto* table = buffer<ExpertPtrs>(1);
    table[0] = {w4, scales, w4, scales};
    live[0]=1; slots[0]=0; slots[1]=0;
    for (int i=0; i<M*K; ++i)
        x[i]=__float2bfloat16(float((i*7+i/K*3+i/32)%9-4) * ldexpf(1.f,-7+(i/32)%3));
    for (int i=0; i<N*G; ++i) scales[i]=124+(i+i/G)%4;
    for (int i=0; i<N*K; ++i) {
        int sign = ((i*13+i/K*7+i/8)%19)<9;
        w8[i]=sign ? 0xb8 : 0x38;  // +/-1
        const int q=sign ? 10 : 2;
        if (i%2) w4[i/2]|=q<<4;
        else w4[i/2]=q;
    }
    for (unsigned rows=1; rows<=M; ++rows) {
        slots[2]=rows;
        for (unsigned i=0; i<rows; ++i) order[i]=rows-1-i;
        nc_p3_pack<<<(rows*K/8+127)/128,128>>>(x,packed,rows,K);
        check(cudaDeviceSynchronize());
        for (unsigned mode=0; mode<3; ++mode) {
            XpArgs args{0,K,N,1,rows,16.f};
            nc_p3_mma<<<N/8,128>>>(packed,w8,scales,table,slots,live,order,y,args,mode);
            check(cudaDeviceSynchronize());
            for (unsigned r=0; r<rows; ++r) for (int c=0; c<N; ++c) {
                float sum=0;
                for (int j=0; j<K; ++j) {
                    const float v=__bfloat162float(x[(mode==1 ? order[r] : r)*K+j]);
                    sum+=ldexpf(w8[c*K+j]==0x38 ? v : -v, int(scales[c*G+j/32])-127);
                }
                if (mode==1) {
                    const float t=__bfloat162float(__float2bfloat16(16.f*tanhf(fmaxf(sum,0.f)/16.f)));
                    sum=t*t;
                }
                const float expected=__bfloat162float(__float2bfloat16(sum));
                const float got=__bfloat162float(y[r*N+c]);
                if (got!=expected) {
                    fprintf(stderr,"FAIL mode=%u rows=%u r=%u c=%d expected=%g got=%g\n",mode,rows,r,c,expected,got);
                    return 1;
                }
            }
        }
    }
    puts("PASS SM121a GDP, routed W1 and W2 for 1-16 rows");
}
