#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void test_dpas_block_read_kernel(
    __global const half *A_row_major, /* 8 rows x 16 cols standard row-major */
    __global const half *B_packed,    /* 8 cols x 16 rows column-packed */
    __global float *C_out)            /* 8 x 8 row-major */
{
    const int lane = get_sub_group_local_id();

    // 1. Load Matrix A directly from standard row-major using 8 block reads!
    int8 a_val;
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        uint val = intel_sub_group_block_read((__global const uint *)(A_row_major + m * 16));
        ((uint *)&a_val)[m] = val;
    }

    // 2. Load Matrix B (16 halfs per lane = 8 uints) using block_read8!
    // Since B_packed is 8 lanes x 8 uints = 256 bytes:
    // intel_sub_group_block_read8 reads 8 uints per lane in parallel!
    int8 b_val = as_int8(intel_sub_group_block_read8((__global const uint *)B_packed));

    // 3. DPAS!
    float8 acc = 0.0f;
    acc = intel_sub_group_f16_f16_matrix_mad_k16(a_val, b_val, acc);

    // 4. Output store
    float c_elems[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int m = 0; m < 8; m++) {
        C_out[m * 8 + lane] = c_elems[m];
    }
}
