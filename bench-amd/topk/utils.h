#pragma once
#include <hip/hip_runtime.h>


#include <hipcub/hipcub.hpp>

#define GPU_CHECK(x) do { \
    hipError_t err = x; \
    if (err != hipSuccess) { \
        printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while (0)



