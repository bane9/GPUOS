// Trivial compute kernels for the direct-launch bring-up test.
extern "C" __global__ void fill42(unsigned int *out) { out[0] = 42u; }
extern "C" __global__ void vadd(const float *a, const float *b, float *c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i] + b[i];
}
