/**
 *	@file cufermionic.cu
 *	@brief Code for fermionic observables
 */
#include <cucoord.h>
#include <su2hmc.h>
#include <reduce.h>
#include	<thrust_complex.h>

namespace Kernels{
	template <typename T>
		/**
		 *	@brief Gets all the contributions for the number and energy density observables
		 *
		 *	@param[out]	xu,xd,xuu,xdd:		The four contributions (as arrays, reduction is later!)
		 *	@param[in]	u11t,u12:			Gauge fields
		 *	@param[in]	x:						Noisy estimator
		 *	@param[in]	xi:					@f$M^\dagger M@f$ times the noisy estimator
		 *	@param[in]	dk4m,dk4p:			Chemical potential contributions
		 *
		 *	@post	@p xu, @p xd, @p xuu, @p xdd overwritten with the components of the densities to be later summed up.
		 */
		__global__ __launch_bounds__(__BSIZE__) void Densities(T * __restrict__ xu, T * __restrict__ xd,
				T * __restrict__ xuu, T * __restrict__ xdd,
				const complex<T> * __restrict__ u11t, const complex<T> * __restrict__ u12t,
				const complex<T> * __restrict__ xi, const complex<T> * __restrict__ x, 
				const __grid_constant__ T dk4m, const __grid_constant__ T dk4p,const __grid_constant__ bool flip_bound){

			const unsigned int gsize = gridDim.x*gridDim.y*gridDim.z;
			const unsigned short bsize = blockDim.x*blockDim.y*blockDim.z;
			const unsigned int blockId = blockIdx.x+ blockIdx.y * gridDim.x+ gridDim.x * gridDim.y * blockIdx.z;
			const unsigned short bthreadId= (threadIdx.z * blockDim.y+ threadIdx.y)* blockDim.x+ threadIdx.x;
			const unsigned int gthreadId= blockId * bsize+bthreadId;
			const short mu=3;
			for(unsigned int i=gthreadId;i<kvol;i+=gsize*bsize){
				xu[i]=xd[i]=xuu[i]=xdd[i]=0;
				const unsigned int did = Device::HaloIndex(i,mu,DOWN,bthreadId);
				//Load the backwards ones
				unsigned int ind=did+kvolHalo*mu;
				const complex<T> u11sd=u11t[ind];	const complex<T> u12sd=u12t[ind];
				//Load gauge field components at i. These are needed second.
				ind=i+kvolHalo*mu;
				const complex<T> u11s=u11t[ind];	const complex<T> u12s=u12t[ind];

				const unsigned int uid = Device::HaloIndex(i,mu,UP,bthreadId);
				for(unsigned short igorkov=0; igorkov<ndirac*nc; igorkov+=nc){
					//xi: igorkov index
					complex<T> xiG=xi[i+kvol*(igorkov)]; complex<T> xiG1=xi[i+kvol*(igorkov+1)];

					unsigned short igork1=gamin[mu*ndirac+(igorkov>>1)]<<1;
					//xi: igork1 index
					complex<T> xig=xi[i+kvol*(igork1)]; complex<T> xig1=xi[i+kvol*(igork1+1)];

					//x: Neighbouring sites
					complex<T> xs0=x[did+kvolHalo*(igorkov)];
					complex<T> xs1=x[did+kvolHalo*(igorkov+1)];

					//Chemical potential 
					T dk4s = (flip_bound && did>kvol-kvol3) ? -dk4p:dk4p;
					//For the CUDA version I'll try and factorise where possible
					xu[i]+=dk4s*((conj(xs0))*(u11sd*(xig-xiG)+ u12sd*(xig1-xiG1))+
							conj(xs1)*(-conj(u12sd)*(xig-xiG)+conj(u11sd)*(xig1-xiG1))).real();

					//x: Neighbouring sites
					xs0=x[uid+kvolHalo*(igorkov)];
					xs1=x[uid+kvolHalo*(igorkov+1)];

					//Chemical potential 
					dk4s = (flip_bound && i>kvol-kvol3) ? -dk4m:dk4m;
					xd[i]+=dk4s*(conj(xs0)*(conj(u11s)*(xig+xiG)-u12s*(xig1+xiG1))+
							conj(xs1)*(conj(u12s)*(xig+xiG)+u11s*(xig1+xiG1))).real();

					//And second flavour
					const unsigned short igorkovPP=igorkov+ndirac*nc;
					//xi: igorkov index
					xiG=xi[i+kvol*(igorkovPP)]; xiG1=xi[i+kvol*(igorkovPP+1)];
					igork1=igork1+ndirac*nc;

					//xi: igork1 index
					xig=xi[i+kvol*(igork1)]; xig1=xi[i+kvol*(igork1+1)];

					//x: Neighbouring sites.
					xs0=x[did+kvolHalo*(igorkovPP)];
					xs1=x[did+kvolHalo*(igorkovPP+1)];

					//Chemical potential. did is now on the m term
					dk4s = (flip_bound && did>kvol-kvol3) ? -dk4m:dk4m;
					xuu[i]-=dk4s*(conj(xs0)*( u11sd*(xig-xiG)+u12sd*(xig1-xiG1))+
							conj(xs1)*(-conj(u12sd)*(xig-xiG)+conj(u11sd)*(xig1-xiG1))).real();

					//x: Neighbouring sites.
					xs0=x[uid+kvolHalo*(igorkovPP)];
					xs1=x[uid+kvolHalo*(igorkovPP+1)];

					//Chemical potential. did is now on the p term
					dk4s = (flip_bound && i>kvol-kvol3) ? -dk4p:dk4p;
					xdd[i]-=dk4s*(conj(xs0)*( conj(u11s)*(xig+xiG)- u12s*(xig1+xiG1))+
							conj(xs1)*(conj(u12s)*(xig+xiG)+u11s*(xig1+xiG1))).real();
				}
			}
			return;
		}
}
//Delibrately not preparing float caller. It needs to be double precision
__host__ void cuDensities(double *xu,double *xd,double *xuu,double *xdd,
		Complex *ut[2],const Complex *xi, const Complex *x,
		const double dk4m, const double dk4p){
	int device=-1;
	cudaGetDevice(&device);
	//Arrays for CUDA output. Will reduce later
	double *xu_a,*xd_a,*xuu_a,*xdd_a;

#ifdef __DEBUG
	cudaMallocManaged((void **)&xu_a,kvol*sizeof(double),cudaMemAttachGlobal);
	cudaMallocManaged((void **)&xd_a,kvol*sizeof(double),cudaMemAttachGlobal);
	cudaMallocManaged((void **)&xuu_a,kvol*sizeof(double),cudaMemAttachGlobal);
	cudaMallocManaged((void **)&xdd_a,kvol*sizeof(double),cudaMemAttachGlobal);
#else
	cudaMallocAsync((void **)&xu_a,kvol*sizeof(double),streams[0]);
	cudaMallocAsync((void **)&xd_a,kvol*sizeof(double),streams[1]);
	cudaMallocAsync((void **)&xuu_a,kvol*sizeof(double),streams[2]);
	cudaMallocAsync((void **)&xdd_a,kvol*sizeof(double),streams[3]);
	cudaDeviceSynchronise();
#endif
	Kernels::Densities<<<dimGrid,dimBlock>>>(xu_a,xd_a,xuu_a,xdd_a,ut[0],ut[1],xi,x,dk4m,dk4p,flip_bound);
	//Sync! Reductions are asynchronous
	cudaDeviceSynchronise();
	//And reduce
	*xu=cureduce_sum_d(xu_a,kvol,0); *xd=cureduce_sum_d(xd_a,kvol,1);
	*xuu=cureduce_sum_d(xuu_a,kvol,2); *xdd=cureduce_sum_d(xdd_a,kvol,3);
	//Another sync. Make sure we don't return control to the CPU until after the reductions are done
	cudaDeviceSynchronise();

#ifdef __DEBUG
	cudaDeviceSynchronise();
	cudaFree(xu_a); cudaFree(xd_a);
	cudaFree(xuu_a); cudaFree(xdd_a);
#else
	cudaFreeAsync(xu_a,streams[0]); cudaFreeAsync(xd_a,streams[1]);
	cudaFreeAsync(xuu_a,streams[2]); cudaFreeAsync(xdd_a,streams[3]);
#endif
	return;
}
