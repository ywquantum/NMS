// FFTProcessor_CUDA.cu
#include "FFTProcessor_CUDA.cuh"
#include <string.h>
#include <math.h>
#include "device_launch_parameters.h"

__global__ void applyWindowKernel(double* signal, int N, int windowCode) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double n = idx / (double)(N - 1);
        switch (windowCode) {
        case 0: // Hann
            signal[idx] *= 0.5 * (1 - cos(2 * 3.141592653589793 * n));
            break;
        case 1: // Hamming
            signal[idx] *= 0.54 - 0.46 * cos(2 * 3.141592653589793 * n);
            break;
        case 2: // Blackman
            signal[idx] *= 0.42 - 0.5 * cos(2 * 3.141592653589793 * n)
                + 0.08 * cos(4 * 3.141592653589793 * n);
            break;
        default: break;
        }
    }
}

void CUDA_applyWindow(double* d_signal, int length, const char* windowType) {
    int windowCode = 0;
    if (strcmp(windowType, "hann") == 0) windowCode = 0;
    else if (strcmp(windowType, "hamming") == 0) windowCode = 1;
    else if (strcmp(windowType, "blackman") == 0) windowCode = 2;

    dim3 block(256);
    dim3 grid((length + block.x - 1) / block.x);
    applyWindowKernel << <grid, block >> > (d_signal, length, windowCode);
    cudaDeviceSynchronize(); 
}

void CUDA_computeFFT(const double* d_input, CUDA_FFTComplex* d_output, int nfft) {
    cufftHandle plan;
    cufftPlan1d(&plan, nfft, CUFFT_D2Z, 1);
    cufftExecD2Z(plan, (cufftDoubleReal*)d_input, d_output);
    cufftDestroy(plan);
}