/**
 *	@file reduce.h
 *	@brief Reduction header.
 */
#pragma once

#ifdef __cplusplus
extern "C"
{
#endif
/**
 * @brief	Sum all terms in an array of doubles
 * @ingroup Helper
 * @param[in]	input:	Input array
 * @param[in]	n:			Number of terms
 * @param[in]	stream:	What stream to use (useful for simultaneous reductions)
 *
 * @return	Sum of all terms in input
 */
double cureduce_sum_d(double *input, const unsigned int n,const unsigned short stream);
/**
 * @brief	Sum all terms in an array of floats
 * @ingroup Helper
 * @param[in]	input:	Input array
 * @param[in]	n:			Number of terms
 * @param[in]	stream:	What stream to use (useful for simultaneous reductions)
 *
 * @return	Sum of all terms in input
 */
float cureduce_sum_f(float *input, const unsigned int n,const unsigned short stream);
#ifdef __cplusplus
}
#endif
