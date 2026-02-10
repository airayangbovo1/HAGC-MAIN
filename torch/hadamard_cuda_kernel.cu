#include <mma.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>

using namespace nvcuda;
namespace cg = cooperative_groups;


#define BLOCK_SIZE 256
#define WARP_SIZE 32
#define TILE_SIZE 16      
#define PADDING 1         


template<typename T>
struct PaddedSharedMem {
    __device__ T* data(int stride) {
        extern __shared__ int __smem[];
        return reinterpret_cast<T*>(__smem) + (threadIdx.x % stride);
    }
};

/**
 * @brief Hardware-Aware Bilateral Hadamard Transform Kernel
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
    
    extern __shared__ half smem[];
    half (*s_input)[TILE_SIZE + PADDING] = reinterpret_cast<half (*)[TILE_SIZE + PADDING]>(smem);
    half (*s_H)[TILE_SIZE + PADDING] = reinterpret_cast<half (*)[TILE_SIZE + PADDING]>(&smem[TILE_SIZE * (TILE_SIZE + PADDING)]);

    const int warpId = threadIdx.x / WARP_SIZE;
    const int laneId = threadIdx.x % WARP_SIZE;
    
   
    int global_offset = blockIdx.x * (blockDim.x / WARP_SIZE * TILE_SIZE) + warpId * TILE_SIZE;
    int sample_offset = blockIdx.z * N; 

    if (global_offset >= N) return;

    
    if (laneId < TILE_SIZE) {
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; ++i) {
            // Load H into padded shared memory
            s_H[i][laneId] = H_kernel[i * TILE_SIZE + laneId];
        }
    }

   
    if (laneId < TILE_SIZE) {
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; ++i) {
            int idx = sample_offset + global_offset + i; 
            // Boundary check
            if (idx < sample_offset + N) {
                half val_x = input[idx];
                half val_d2 = D2[idx]; 
                
                
                s_input[i][laneId] = __hmul(val_x, val_d2);
            } else {
                s_input[i][laneId] = __float2half(0.0f); 
            }
        }
    }

    __syncwarp(); /

    
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag; 
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag; 
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c_frag; 

    wmma::fill_fragment(c_frag, 0.0f); 

    wmma::load_matrix_sync(a_frag, (half*)s_H, TILE_SIZE + PADDING);
    wmma::load_matrix_sync(b_frag, (half*)s_input, TILE_SIZE + PADDING);

    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

   
    wmma::store_matrix_sync((half*)s_input, c_frag, TILE_SIZE + PADDING, wmma::mem_row_major);

    __syncwarp();

   
    if (laneId < TILE_SIZE) {
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; ++i) {
            int idx = sample_offset + global_offset + i;
            if (idx < sample_offset + N) {
                half val_temp = s_input[i][laneId]; 
                half val_d1 = D1[idx];
                
                
                output[idx] = __hmul(val_temp, val_d1);
            }
        }
    }
}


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
    // Each warp handles a 16-element segment (simplification for 1D transform)
    int num_warps_per_block = BLOCK_SIZE / WARP_SIZE;
    int total_warps = (N + TILE_SIZE - 1) / TILE_SIZE;
    
    dim3 grid((total_warps + num_warps_per_block - 1) / num_warps_per_block, batch_size);
    dim3 block(BLOCK_SIZE);
    
    
    size_t shared_mem_size = 2 * 16 * 17 * sizeof(half);

    bhtBatchKernel_Optimized<<<grid, block, shared_mem_size>>>(
        d_output, d_input, d_D1, d_D2, d_H_kernel, N, batch_size
    );
}