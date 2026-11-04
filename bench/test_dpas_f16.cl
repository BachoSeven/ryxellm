#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void test_dpas_f16_layout(
    __global const half *A,  /* 8 x 16 row-major: A[m * 16 + k] */
    __global const half *B,  /* 8 cols x 16 rows col-major: B[n * 16 + k] */
    __global float *C)       /* 8 x 8 row-major: C[m * 8 + n] */
{
    const int lane = get_sub_group_local_id(); // 0..7

    // Load row m = lane of A (16 halfs = 8 uints)
    int8 a_val = as_int8(vload8(0, (__global const uint *)(A + lane * 16)));

    // Load col n = lane of B (16 halfs = 8 uints)
    int8 b_val = as_int8(vload8(0, (__global const uint *)(B + lane * 16)));

    float8 acc = 0.0f;
    acc = intel_sub_group_f16_f16_matrix_mad_k16(a_val, b_val, acc);

    // acc in lane n holds column n for rows m = 0..7
    // Store C[m * 8 + lane] = acc.sm
    float c_elems[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int m = 0; m < 8; m++) {
        C[m * 8 + lane] = c_elems[m];
    }
}
