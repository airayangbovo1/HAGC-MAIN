#include <torch/extension.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>

using namespace nvcuda;
namespace cg = cooperative_groups;

// Configuration for A100 / Tensor Cores
#define BLOCK_SIZE 256
#define WARP_SIZE 32
#define TILE_SIZE 16      
#define PADDING 1         

// Helper to avoid bank conflicts in shared memory
template<typename T>
struct PaddedSharedMem {
    __device__ T* data(int stride) {
        extern __shared__ int __smem[];
        return reinterpret_cast<T*>(__smem) + (threadIdx.x % stride);
    }
};

/**
 * @brief Hardware-Aware Bilateral Hadamard Transform Kernel
 * Implements Y = D1 * (H * (D2 * X)) using WMMA instructions.
 */
__global__ void bhtBatchKernel_Optimized(
    half* output,           
    const half* input,      
    const half* D1,         
    const half* D2,         
    const half* H_kernel,   
    int N,                  
    int batch_size
) {
    // Dynamic shared memory allocation
    extern __shared__ half smem[];
    // Cast shared memory with padding stride
    half (*s_input)[TILE_SIZE + PADDING] = reinterpret_cast<half (*)[TILE_SIZE + PADDING]>(smem);
    half (*s_H)[TILE_SIZE + PADDING] = reinterpret_cast<half (*)[TILE_SIZE + PADDING]>(&smem[TILE_SIZE * (TILE_SIZE + PADDING)]);

    const int warpId = threadIdx.x / WARP_SIZE;
    const int laneId = threadIdx.x % WARP_SIZE;
    
    // Calculate global offset for the current warp
    int global_offset = blockIdx.x * (blockDim.x / WARP_SIZE * TILE_SIZE) + warpId * TILE_SIZE;
    int sample_offset = blockIdx.z * N; 

    if (global_offset >= N) return;

    // 1. Load Hadamard Kernel into Shared Memory
    if (laneId < TILE_SIZE) {
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; ++i) {
            s_H[i][laneId] = H_kernel[i * TILE_SIZE + laneId];
        }
    }

    // 2. Fused Load & Pre-computation (D2 * X)
    if (laneId < TILE_SIZE) {
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; ++i) {
            int idx = sample_offset + global_offset + i; 
            // Boundary check and fused multiplication
            if (idx < sample_offset + N) {
                half val_x = input[idx];
                half val_d2 = D2[idx]; 
                s_input[i][laneId] = __hmul(val_x, val_d2);
            } else {
                s_input[i][laneId] = __float2half(0.0f); // Zero padding
            }
        }
    }

    __syncwarp(); 

    // 3. Tensor Core Computation (WMMA)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag; 
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag; 
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c_frag; 

    wmma::fill_fragment(c_frag, 0.0f); 

    // Load from padded shared memory
    wmma::load_matrix_sync(a_frag, (half*)s_H, TILE_SIZE + PADDING);
    wmma::load_matrix_sync(b_frag, (half*)s_input, TILE_SIZE + PADDING);

    // Matrix Multiply: H * (D2 * X)
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    // Store result back to shared memory
    wmma::store_matrix_sync((half*)s_input, c_frag, TILE_SIZE + PADDING, wmma::mem_row_major);

    __syncwarp();

    // 4. Fused Post-computation (Apply D1) & Store
    if (laneId < TILE_SIZE) {
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; ++i) {
            int idx = sample_offset + global_offset + i;
            if (idx < sample_offset + N) {
                half val_temp = s_input[i][laneId]; 
                half val_d1 = D1[idx];
                // Final multiplication and global store
                output[idx] = __hmul(val_temp, val_d1);
            }
        }
    }
}

// C++ Launcher for the CUDA Kernel
void bhtBatchGPU(
    half* d_output,
    const half* d_input,
    const half* d_D1,
    const half* d_D2,
    const half* d_H_kernel,
    int batch_size,
    int N
) {
    // Grid calculation based on warp-level parallelism
    int num_warps_per_block = BLOCK_SIZE / WARP_SIZE;
    int total_warps = (N + TILE_SIZE - 1) / TILE_SIZE;
    
    dim3 grid((total_warps + num_warps_per_block - 1) / num_warps_per_block, batch_size);
    dim3 block(BLOCK_SIZE);
    
    // Calculate required shared memory size (Input tile + Hadamard tile)
    size_t shared_mem_size = 2 * TILE_SIZE * (TILE_SIZE + PADDING) * sizeof(half);

    bhtBatchKernel_Optimized<<<grid, block, shared_mem_size>>>(
        d_output, d_input, d_D1, d_D2, d_H_kernel, N, batch_size
    );
}

// ------------------------------------------------------------------
// Pybind11 / PyTorch Interface
// ------------------------------------------------------------------

void hagc_bht_forward(
    torch::Tensor output, 
    torch::Tensor input, 
    torch::Tensor D1, 
    torch::Tensor D2, 
    torch::Tensor H_kernel
) {
    // Basic checks
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
    
    int batch_size = input.size(0);
    int N = input.size(1);

    // Extract pointers and launch kernel
    bhtBatchGPU(
        reinterpret_cast<half*>(output.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(D1.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(D2.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(H_kernel.data_ptr<at::Half>()),
        batch_size,
        N
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bht_forward", &hagc_bht_forward, "HAGC Bilateral Hadamard Transform (CUDA)");
}