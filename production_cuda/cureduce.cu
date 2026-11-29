/**
 *	@file cureduce.cu
 *	@brief	Reduction functions based of NVIDIA examples.
 *				I have made modifications to account for AMD using a wavefront size on some GPUs.
 * @author D. Lawlor (Modifications for AMD)
 *
 * Licence
 * -------
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  - Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  - Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 */
#include <su2hmc.h>
#include <reduce.h>

///@brief	Use a larger block size for reductions.
constexpr unsigned int __RBSIZE__=512;
/// @todo __GFX9__ flag isn't set on the second HIP pass. Should ideally have && defined(__GFX9__)
#if defined(__HIP_PLATFORM_AMD__)
/// @brief Warp size
constexpr unsigned short __WSIZE__=32;
/// @brief Warp mask
/// @remark These mask values are just saying which threads in a warp are active. It isn't the number of threads!!!
/// 1 in that position means use the thread. 0 means don't.
constexpr unsigned long SU2_WARP_MASK=0xffffffffffffffffULL;   // 64-bit lane mask (HIP/AMD)
/// @brief Mask type
typedef unsigned long long __MTYPE__;
#else
/// @brief Warp size
constexpr unsigned short __WSIZE__=32;
/// @brief Warp mask
/// @remark These mask values are just saying which threads in a warp are active. It isn't the number of threads!!!
/// 1 in that position means use the thread. 0 means don't.
constexpr unsigned int SU2_WARP_MASK=0xffffffffU;             // 32-bit lane mask (CUDA)
/// @brief Mask type
typedef unsigned int __MTYPE__;
#endif	

#if (kvol & (kvol-1))
/// @brief Bitwise, 2^N = 100...000  and (2^N-1)=0111...111. So subtracting the two and doing a bitwise AND tells us if
/// the first value is a power of two (power of two will give zero).
constexpr bool po2=false;
#warning	Reduction note: Lattice volumne is NOT a power of two.
#else
/// @brief Bitwise, 2^N = 100...000  and (2^N-1)=0111...111. So subtracting the two and doing a bitwise AND tells us if
/// the first value is a power of two (power of two will give zero).
constexpr bool po2=true;
#warning	Reduction note: Lattice volumne is a power of two
#endif

namespace Device{
	/**
	 * @brief Reduction locally within a warp
	 *
	 * @paragraph<What's going on?>
	 * What's going on here is we add threads separated by offset. If the offset goes out of bounds the values of
	 * those threads just get added to themselves.
	 * 
	 * For NVIDIA with 32 threads in a warp that means
	 * 0+16, 1+17 ... 15+31 on the first iteration, stored on threads 0..15. The higher threads are rubbish
	 * On the second iteration we do 0+8, 1+9...7+15, sotred on thread 0..7. Again, ignore threads 8..31.
	 * Repeating, we eventually get down to 0+1, and the reduced value belongs to thread 0 in that wrap.
	 *
	 *	Whilst we return the value for each thread, we must later be careful to only use the value from thread zero.
	 *	
	 *	@param[in]		mast:		The mask for what treads are involved in the sum
	 *	@param[in,out]	mySum:	The values being reduced belonging to each thread
	 *
	 *	@return	@p mySum. Note that while we use all threads for summing, only the lowest indexed thread in a warp contains
	 *	the actual sum. That value needs to be extracted later.
	 */
	template <typename T> 
	__device__ __forceinline__ T warpReduceSum(__MTYPE__ mask, T mySum)
	{
		for (int offset = __WSIZE__ / 2; offset > 0; offset >>= 1) {
			mySum += __shfl_down_sync(mask, mySum, offset);
		}
		return mySum;
	}
}

namespace Kernels{
	/**
	 *  @brief Utility class used to avoid linker errors with extern
	 *	 unsized shared memory arrays with templated type
	 */
	template <typename T> struct SharedMemory
	{
		__device__ inline operator T *()
		{
			extern __shared__ int __smem[];
			return (T *)__smem;
		}
	/**
	 *
	 * @brief Specialise for double to avoid unaligned memory
	 * access compile errors. 
	 */
		__device__ inline operator const T *() const
		{
			extern __shared__ int __smem[];
			return (T *)__smem;
		}
	};
	/**
	* @brief Specialise for double to avoid unaligned memory
	* access compile errors
	*/
	template <> struct SharedMemory<double>
	{
		__device__ inline operator double *()
		{
			extern __shared__ double __smem_d[];
			return (double *)__smem_d;
		}

		__device__ inline operator const double *() const
		{
			extern __shared__ double __smem_d[];
			return (double *)__smem_d;
		}
	};

	/**
	 *	@brief reduce7 from the NVIDIA examples. Their "best" reduction routine
	 *
	 *	@param[in]	g_idata:	Array of values to be summed together
	 *	@param[out]	g_odata:	The output array. Dimension is equal to the grid size/number of blocks
	 *	@param[in]	n:			Length of the array being reduced
	 *	
	 *	@post	@p g_odata	updated to contain the partially summed values. For gsize=1 this is the entire reduction of the
	 *	array.
	 */
	template <typename T, unsigned short blockSize, bool nIsPow2>
		__global__ __launch_bounds__(__RBSIZE__) void reduce7(const T *__restrict__ g_idata, T *__restrict__ g_odata, const unsigned int n)
		{
			T *sdata = SharedMemory<T>();

			// perform first level of reduction,
			// reading from global memory, writing to shared memory
			const unsigned int tid        = threadIdx.x;
			unsigned int gridSize   = blockSize * gridDim.x;

			T mySum = 0;

			// we reduce multiple elements per thread.  The number is determined by the
			// number of active thread blocks (via gridDim).  More blocks will result
			// in a larger gridSize and therefore fewer elements per thread
			if (nIsPow2) {
				unsigned int i = blockIdx.x * blockSize * 2 + threadIdx.x;
				gridSize       = gridSize << 1;

				while (i < n) {
					mySum += g_idata[i];
					// ensure we don't read out of bounds -- this is optimised away for
					// powerOf2 sized arrays
					if ((i + blockSize) < n) {
						mySum += g_idata[i + blockSize];
					}
					i += gridSize;
				}
			}
			//Otherwise, each thread sums an element until we have summed every element
			//In practice for us, this is one element per thread at most.
			else {
				unsigned int i = blockIdx.x * blockSize + threadIdx.x;
				while (i < n) {
					mySum += g_idata[i];
					i += gridSize;
				}
			}

			//Posh CUDA next. For reducing with a warp, we need to determine how many threads are taking part.
			//A mask is an effective way of doing this.

			//First get the lenght of the mask. Quick way of doing this is to subtract one from the warp size, then do a
			//bit-wise comparison witht he block size. For us usually working with powers of two this will be zero.
			__MTYPE__ maskLength = (blockSize & __WSIZE__-1); 
			//If for some reaoson it isn't zero, use the difference between the warp size and the mask length.
			//If it is zero, then the mask size is 0 mod __WSIZE__ so stick with zero.
			maskLength              = (maskLength > 0) ? (__WSIZE__ - maskLength) : maskLength;
			//Lastly, we set the mask using a bit-shift from the maximum mask size on the device.
			const __MTYPE__ mask = (SU2_WARP_MASK) >> maskLength;
			// Reduce within warp using shuffle or reduce_add if T==int & CUDA_ARCH ==
			// SM 8.0
			mySum = Device::warpReduceSum<T>(mask, mySum);

			// each thread puts its local sum into shared memory
			if ((tid % __WSIZE__) == 0) {
				sdata[tid / __WSIZE__] = mySum;
			}

			__syncthreads();

			const unsigned int shmem_extent  = (blockSize / __WSIZE__) > 0 ? (blockSize / __WSIZE__) : 1;
			const unsigned int ballot_result = __ballot_sync(mask, tid < shmem_extent);
			if (tid < shmem_extent) {
				mySum = (tid < shmem_extent) ? sdata[tid] :0 ;
				// Reduce final warp using shuffle or reduce_add if T==int & CUDA_ARCH ==
				// SM 8.0
				if(tid <__WSIZE__)
				mySum = Device::warpReduceSum<T>(ballot_result, mySum);
			}

			// write result for this block to global mem
			if (tid == 0) {
				g_odata[blockIdx.x] = mySum;
			}
		}
}
double cureduce_sum_d(double *input, const unsigned int n,const unsigned short stream){
	unsigned int gsize=max(n/__RBSIZE__,1);
	const unsigned int smemSize=(__RBSIZE__<=__WSIZE__)?2*__RBSIZE__*sizeof(double):__RBSIZE__*sizeof(double);
	double *cacheout, *output_d;
	//Partial reduction output. One value for each thread block.
	cudaMallocAsync(&cacheout,gsize*sizeof(double),streams[stream]);
	//The final output. We reduce cacheout on a single thread block.
	cudaMallocAsync(&output_d,sizeof(double),streams[stream]);

	//Check if n is a power of two
	Kernels::reduce7<double,__RBSIZE__,po2><<<gsize,__RBSIZE__,smemSize,streams[stream]>>>(input,cacheout,n);
	Kernels::reduce7<double,__RBSIZE__,false><<<1,__RBSIZE__,smemSize,streams[stream]>>>(cacheout,output_d,gsize);

	//Don't need cacheout any more.
	cudaFreeAsync(cacheout,streams[stream]);

	//Since we need to free output_d, copy the output to CPU for return
	double output;
	cudaMemcpyAsync(&output,output_d,sizeof(double),cudaMemcpyDefault,streams[stream]);
	cudaFreeAsync(output_d,streams[stream]);
	cudaStreamSynchronize(streams[stream]);
	return output;
}
float cureduce_sum_f(float *input, const unsigned int n,const unsigned short stream){
	unsigned int gsize=max(n/__RBSIZE__,1);
	const unsigned int smemSize=(__RBSIZE__<=__WSIZE__)?2*__RBSIZE__*sizeof(float):__RBSIZE__*sizeof(float);
	float *cacheout, *output_d;
	//Partial reduction output. One value for each thread block.
	cudaMallocAsync(&cacheout,gsize*sizeof(float),streams[stream]);
	//The final output. We reduce cacheout on a single thread block.
	cudaMallocAsync(&output_d,sizeof(float),streams[stream]);

	//Check if n is a power of two
	Kernels::reduce7<float,__RBSIZE__,po2><<<gsize,__RBSIZE__,smemSize,streams[stream]>>>(input,cacheout,n);
	Kernels::reduce7<float,__RBSIZE__,false><<<1,__RBSIZE__,smemSize,streams[stream]>>>(cacheout,output_d,gsize);

	//Don't need cacheout any more.
	cudaFreeAsync(cacheout,streams[stream]);

	//Since we need to free output_d, copy the output to CPU for return
	float output;
	cudaMemcpyAsync(&output,output_d,sizeof(float),cudaMemcpyDefault,streams[stream]);
	cudaFreeAsync(output_d,streams[stream]);
	cudaStreamSynchronize(streams[stream]);
	return output;
}
