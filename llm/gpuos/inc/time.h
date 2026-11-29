#ifndef GPUOS_SHIM_TIME_H
#define GPUOS_SHIM_TIME_H
#define CLOCK_MONOTONIC 1
struct timespec
{
    long tv_sec;
    long tv_nsec;
};
int clock_gettime(int clk, struct timespec *ts);
#endif
