// FFTProcessor_CUDA.cuh
#ifndef FFT_PROCESSOR_CUDA_CUH
#define FFT_PROCESSOR_CUDA_CUH

#include <cuda_runtime.h>
#include <cufft.h>


#ifndef CUDA_FFTComplex
#define CUDA_FFTComplex cufftDoubleComplex
#endif


__global__ void applyWindowKernel(double* signal, int N, int windowCode);


void CUDA_applyWindow(double* d_signal, int length, const char* windowType);
void CUDA_computeFFT(const double* d_input, CUDA_FFTComplex* d_output, int nfft);

#endif