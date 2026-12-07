// Experimental FP32 dispersion arithmetic/real FFT with FP64 reductions.
// Formulas match DispersionMath.h (DMFF LGPL-3.0 adaptation; see NOTICE.txt).
#include "Engine.h"
#include "NeighborList.cuh"
#include <cufft.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace NativeDispersion {
namespace Mixed {
inline void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
inline void fftcheck(cufftResult e) { if(e!=CUFFT_SUCCESS) throw std::runtime_error("mixed cuFFT error "+std::to_string(e)); }
__device__ float ipow(float x,int n) { float y=1; for(int i=0;i<n;i++) y*=x; return y; }
__device__ float spline(float u) {
    if(u<0 || u>=6) return 0;
    if(u>3) u=6-u;
    float v=ipow(u,5);
    if(u>=1) v-=6*ipow(u-1,5);
    if(u>=2) v+=15*ipow(u-2,5);
    return v/120;
}
__device__ float dspline(float u) {
    if(u<0 || u>=6) return 0;
    float sign=1;
    if(u>3) {u=6-u; sign=-1;}
    float v=ipow(u,4);
    if(u>=1) v-=6*ipow(u-1,4);
    if(u>=2) v+=15*ipow(u-2,4);
    return sign*v/24;
}
__device__ float theta(int i,int n) {
    float w=2*3.14159265358979323846f*i/n;
    return (66+52*cosf(w)+2*cosf(2*w))/120;
}
__device__ float green(int ix,int iy,int iz,int nx,int ny,int nz,
                      float lx,float ly,float lz,float alpha,int component) {
    const float pi=3.14159265358979323846f;
    int kx=ix<=(nx-1)/2?ix:ix-nx, ky=iy<=(ny-1)/2?iy:iy-ny, kz=iz<=(nz-1)/2?iz:iz-nz;
    float k2=4*pi*pi*(kx*kx/(lx*lx)+ky*ky/(ly*ly)+kz*kz/(lz*lz));
    float t=k2/(4*alpha*alpha), x=sqrtf(t), ex=expf(-t), f, denom;
    if(component==0) {f=(1-2*t)*ex+2*x*t*sqrtf(pi)*erfcf(x); denom=3;}
    else if(component==1) {f=(3-2*t+4*t*t)*ex-4*x*t*t*sqrtf(pi)*erfcf(x); denom=45;}
    else {f=(15-6*t+4*t*t-8*t*t*t)*ex+8*x*t*t*t*sqrtf(pi)*erfcf(x); denom=1260;}
    float th=theta(ix,nx)*theta(iy,ny)*theta(iz,nz);
    return sqrtf(pi)*pi/(2*lx*ly*lz)*ipow(alpha,3+2*component)*f/(denom*th*th);
}
__device__ void realCorrection(float r2,float alpha,int component,float& e,float& f) {
    int m=3+component;
    float t=alpha*alpha*r2,term=1,sum=1,factorial=1;
    for(int j=1;j<m;j++) {term*=t/j; sum+=term; factorial*=j;}
    float h;
    if(t<0.5f) {
        term*=t/m; h=term;
        for(int j=m+1;j<m+30;j++) {term*=t/j; h+=term;}
        h*=expf(-t);
    } else h=1-expf(-t)*sum;
    float inv=1/ipow(r2,m);
    e=h*inv;
    f=(2*m*h-2*expf(-t)*ipow(t,m)/factorial)*inv/r2;
}
__device__ float selfFactor(float alpha,int c) {
    float denom[3]={12,48,240}; return ipow(alpha,6+2*c)/denom[c];
}
__global__ void convertPositions(int n,const double* source,float* target) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<3*n) target[i]=float(source[i]);
}
__global__ void realKernel(int n,const float* x,const float* q,
                           const size_t* offsets,const int* neighbors,
                           float lx,float ly,float lz,float cutoff,float alpha,
                           double* forces,double* energy) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=n) return;
    float box[3]={lx,ly,lz};
    double fi[3]={0,0,0},ei=0; // mixed: sum FP32 pair terms in FP64
    for(size_t pair=offsets[i]+lane;pair<offsets[i+1];pair+=32) {
        int j=neighbors[pair]; float dr[3],r2=0;
        for(int k=0;k<3;k++) {
            dr[k]=x[3*i+k]-x[3*j+k];
            dr[k]-=nearbyintf(dr[k]/box[k])*box[k]; r2+=dr[k]*dr[k];
        }
        if(r2>=cutoff*cutoff) continue;
        if(r2<1e-20f) {ei=NAN; continue;}
        float ff=0;
        for(int c=0;c<3;c++) {
            float e,f; realCorrection(r2,alpha,c,e,f);
            float qq=q[3*i+c]*q[3*j+c]; ei+=0.5f*qq*e; ff+=qq*f;
        }
        for(int k=0;k<3;k++) fi[k]+=ff*dr[k];
    }
    for(int shift=16;shift>0;shift/=2) {
        ei+=__shfl_down_sync(0xffffffff,ei,shift);
        for(int k=0;k<3;k++) fi[k]+=__shfl_down_sync(0xffffffff,fi[k],shift);
    }
    if(lane==0) {
        for(int c=0;c<3;c++) ei+=q[3*i+c]*q[3*i+c]*selfFactor(alpha,c);
        energy[i]=ei; for(int k=0;k<3;k++) forces[3*i+k]=fi[k];
    }
}
__device__ int wrap(int i,int n) {return (i%n+n)%n;}
__global__ void spreadGather(int n,int nx,int ny,int nz,const float* x,const float* q,
                            float lx,float ly,float lz,int c,float* mesh,double* forces,bool gather) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    int grid[3]={nx,ny,nz},ref[3];
    float box[3]={lx,ly,lz},w[3][6],dw[3][6],ff[3]={0,0,0};
    for(int k=0;k<3;k++) {
        float u=(x[3*i+k]/box[k]-floorf(x[3*i+k]/box[k]))*grid[k]; ref[k]=int(ceilf(u));
        for(int s=0;s<6;s++) {w[k][s]=spline(ref[k]-u+s); dw[k][s]=dspline(ref[k]-u+s);}
    }
    for(int a=0;a<6;a++) for(int b=0;b<6;b++) for(int d=0;d<6;d++) {
        size_t idx=(size_t(wrap(ref[0]+a-3,nx))*ny+wrap(ref[1]+b-3,ny))*nz+wrap(ref[2]+d-3,nz);
        if(!gather) atomicAdd(&mesh[idx],q[3*i+c]*w[0][a]*w[1][b]*w[2][d]);
        else {
            float v=-2*q[3*i+c]*mesh[idx];
            ff[0]+=v*dw[0][a]*w[1][b]*w[2][d]*nx/lx;
            ff[1]+=v*w[0][a]*dw[1][b]*w[2][d]*ny/ly;
            ff[2]+=v*w[0][a]*w[1][b]*dw[2][d]*nz/lz;
        }
    }
    if(gather) for(int k=0;k<3;k++) forces[3*i+k]+=ff[k];
}
__global__ void reciprocal(size_t count,int nx,int ny,int nz,float lx,float ly,float lz,
                           float alpha,int c,cufftComplex* mesh,double* energy) {
    __shared__ double sum[256];
    size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x; double e=0;
    if(idx<count) {
        int nzStored=nz/2+1, a=idx/(ny*nzStored),b=(idx/nzStored)%ny,d=idx%nzStored;
        float g=green(a,b,d,nx,ny,nz,lx,ly,lz,alpha,c);
        // FP64 energy accumulation, FP32 convolution/potential.
        double re=mesh[idx].x,im=mesh[idx].y;
        e=-double(g)*(re*re+im*im);
        if(d!=0 && !(nz%2==0 && d==nz/2)) e*=2;
        mesh[idx].x*=g; mesh[idx].y*=g;
    }
    sum[threadIdx.x]=e; __syncthreads();
    for(int s=128;s>0;s/=2) {if(threadIdx.x<s) sum[threadIdx.x]+=sum[threadIdx.x+s]; __syncthreads();}
    if(threadIdx.x==0) energy[blockIdx.x]=sum[0];
}
class CudaEngine : public Engine {
    Parameters p;
    size_t count,spectrumCount;
    double *preciseX=nullptr,*forces=nullptr,*energyBuffer=nullptr;
    float *x=nullptr,*q=nullptr,*realMesh=nullptr;
    cufftComplex* spectrum=nullptr;
    cufftHandle forward=0,inverse=0;
    std::unique_ptr<NeighborList> list;
public:
    explicit CudaEngine(const Parameters& params):p(params),count(size_t(p.grid[0])*p.grid[1]*p.grid[2]),
        spectrumCount(size_t(p.grid[0])*p.grid[1]*(p.grid[2]/2+1)) {
        try {
            check(cudaMalloc(&preciseX,3*p.n*sizeof(double)));
            check(cudaMalloc(&x,3*p.n*sizeof(float))); check(cudaMalloc(&q,3*p.n*sizeof(float)));
            check(cudaMalloc(&forces,3*p.n*sizeof(double)));
            check(cudaMalloc(&energyBuffer,std::max(size_t(p.n),(spectrumCount+255)/256)*sizeof(double)));
            check(cudaMalloc(&realMesh,count*sizeof(float)));
            check(cudaMalloc(&spectrum,spectrumCount*sizeof(cufftComplex)));
            std::vector<float> coefficients(p.q.begin(),p.q.end());
            check(cudaMemcpy(q,coefficients.data(),3*p.n*sizeof(float),cudaMemcpyHostToDevice));
            fftcheck(cufftPlan3d(&forward,p.grid[0],p.grid[1],p.grid[2],CUFFT_R2C));
            fftcheck(cufftPlan3d(&inverse,p.grid[0],p.grid[1],p.grid[2],CUFFT_C2R));
            list.reset(new NeighborList(p.n,p.cutoff));
        } catch(...) {release(); throw;}
    }
    void release() {
        if(forward) cufftDestroy(forward); if(inverse) cufftDestroy(inverse);
        cudaFree(preciseX);cudaFree(x);cudaFree(q);cudaFree(forces);cudaFree(energyBuffer);cudaFree(realMesh);cudaFree(spectrum);
    }
    ~CudaEngine() {release();}
    size_t getNeighborListBuildCount() const override {return list->getBuildCount();}
    size_t getNeighborListPairCount() const override {return list->getPairCount();}
    double evaluate(const double* positions,const double* box,double* output) override {
        check(cudaMemcpy(preciseX,positions,3*p.n*sizeof(double),cudaMemcpyHostToDevice));
        convertPositions<<<(3*p.n+127)/128,128>>>(p.n,preciseX,x);
        // Conservative list membership/rebuild checks retain corrected geometry.
        // All force kernels and PME arithmetic below consume FP32 coordinates.
        list->update(preciseX,box);
        realKernel<<<(p.n+3)/4,128>>>(p.n,x,q,list->getOffsets(),list->getNeighbors(),
            box[0],box[1],box[2],p.cutoff,p.alpha,forces,energyBuffer);
        std::vector<double> values(std::max(size_t(p.n),(spectrumCount+255)/256));
        check(cudaGetLastError()); check(cudaMemcpy(values.data(),energyBuffer,p.n*sizeof(double),cudaMemcpyDeviceToHost));
        double energy=0; for(int i=0;i<p.n;i++) energy+=values[i];
        for(int c=0;c<3;c++) {
            check(cudaMemset(realMesh,0,count*sizeof(float)));
            spreadGather<<<(p.n+127)/128,128>>>(p.n,p.grid[0],p.grid[1],p.grid[2],x,q,box[0],box[1],box[2],c,realMesh,forces,false);
            fftcheck(cufftExecR2C(forward,realMesh,spectrum));
            size_t blocks=(spectrumCount+255)/256;
            reciprocal<<<blocks,256>>>(spectrumCount,p.grid[0],p.grid[1],p.grid[2],box[0],box[1],box[2],p.alpha,c,spectrum,energyBuffer);
            check(cudaGetLastError()); check(cudaMemcpy(values.data(),energyBuffer,blocks*sizeof(double),cudaMemcpyDeviceToHost));
            for(size_t k=0;k<blocks;k++) energy+=values[k];
            fftcheck(cufftExecC2R(inverse,spectrum,realMesh));
            spreadGather<<<(p.n+127)/128,128>>>(p.n,p.grid[0],p.grid[1],p.grid[2],x,q,box[0],box[1],box[2],c,realMesh,forces,true);
        }
        check(cudaGetLastError()); check(cudaMemcpy(output,forces,3*p.n*sizeof(double),cudaMemcpyDeviceToHost));
        return energy;
    }
};
}
Engine* createCudaMixed(const Parameters& p) {return new Mixed::CudaEngine(p);}
}
