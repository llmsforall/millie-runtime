#include "common.h"
#include "dequantize.h"
// Q1_0 dot product: dot = d * (2 * Σ(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (N_SIMDWIDTH/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (N_SIMDWIDTH/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Four lanes share each 32-value block. Reuse both activation vectors across four output rows.
struct phone_a4_block {float d;uchar q[16];};
kernel void phone_pack_a4(device const float *input,device phone_a4_block *out,
                         uint3 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    float v=input[tile.x*32+lane];float d=simd_max(abs(v))/7.0f;
    int code=d>0?clamp(int(rint(v/d)),-8,7)+8:8;
    ushort other=simd_shuffle(ushort(code),ushort((lane+16)%32));
    if(lane<16)out[tile.x].q[lane]=uchar(code|(other<<4));
    if(lane==0)out[tile.x].d=d;
}
kernel void phone_pack_a4_rows(device const float *input,device phone_a4_block *out,constant uint *args,
                              uint3 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    float v=input[tile.y*args[1]+tile.x*32+lane];float d=simd_max(abs(v))/7.0f;
    int code=d>0?clamp(int(rint(v/d)),-8,7)+8:8;ushort other=simd_shuffle(ushort(code),ushort((lane+16)%32));
    uint block=tile.y*args[0]+tile.x;
    if(lane<16)out[block].q[lane]=uchar(code|(other<<4));
    if(lane==0)out[block].d=d;
}
template<int format>
kernel void phone_id_a4(device const uchar *weights,device const phone_a4_block *x,device const int *ids,
                        device float *dst,constant uint *s,uint3 tile[[threadgroup_position_in_grid]],
                        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint first=tile.x*16+sg*4;
    const int expert=ids[tile.y];
    dst+=tile.y*s[4]+first;
    if(expert<0){if(lane==0)for(int r=0;r<4;++r)dst[r]=0;return;}
    x+=uint(tile.y%s[5])*s[0];
    weights+=ulong(expert)*s[3]+ulong(first)*s[2];
    float accum[4]={};
    constexpr short table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    short level=table[lane%16];const uint halfblock=(lane%2)*8;
    for(uint b=lane/2;b<s[0];b+=16){
        const uint j=b%8;
        FOR_UNROLL(int row=0;row<4;++row){
            device const uchar *w=weights+ulong(row)*s[2];float d=0,m=0;
            if(format==0){
                w+=(b/8)*144;half2 dm=*((device const half2*)w);device const uchar *p=w+4;
                int sc=j<4?p[j]&63:(p[j+4]&15)|((p[j-4]>>6)<<4);
                int bias=j<4?p[j+4]&63:(p[j+4]>>4)|((p[j]>>6)<<4);
                d=float(dm.x)*sc;m=-float(dm.y)*bias;w+=16+(j/2)*32;
            }else if(format==1){
                w+=(b/8)*136;uint high=*((device const ushort*)(w+2));
                int sc=(((w[4+j/2]>>(4*(j%2)))&15)|(((high>>(2*j))&3)<<4))-32;
                d=float(*((device const half*)w))*sc;w+=8+16*j;
            }else{
                w+=18*b;d=float(*((device const half*)w));w+=2;
            }
            short v=0,asum=0;
            FOR_UNROLL(int c=0;c<8;++c){
                ushort packed=x[b].q[halfblock+c];
                short ax=short(packed&15)-8,ay=short(packed>>4)-8;
                ushort q=w[halfblock+c];short low,high;
                if(format==0){
                    low=(q>>(4*(j%2)))&15;high=(w[halfblock+c+16]>>(4*(j%2)))&15;
                }else if(format==3){low=short(q&15)-8;high=short(q>>4)-8;}
                else {low=simd_shuffle(level,ushort(q&15));high=simd_shuffle(level,ushort(q>>4));}
                v+=ax*low+ay*high;asum+=ax+ay;
            }
            accum[row]+=x[b].d*(d*v+m*asum);
        }
    }
    FOR_UNROLL(int r=0;r<4;++r){float y=simd_sum(accum[r]);if(lane==0)dst[r]=y;}
}
typedef decltype(phone_id_a4<0>) phone_id_a4_t;
template [[host_name("phone_id_a4_k")]] kernel phone_id_a4_t phone_id_a4<0>;
template [[host_name("phone_id_a4_xs")]] kernel phone_id_a4_t phone_id_a4<1>;
template [[host_name("phone_id_a4_nl")]] kernel phone_id_a4_t phone_id_a4<2>;
template [[host_name("phone_id_a4_linear")]] kernel phone_id_a4_t phone_id_a4<3>;
// Each distinct expert in the block has one owning token. Reuse each decoded weight for all its matches.
template<int fmt, uint max_tokens=4>
kernel void phone_group(device const uchar *w,device const float *x,device const int *ids,
                        device float *output,constant uint *s,uint3 tile[[threadgroup_position_in_grid]],
                        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint first=tile.x*8+sg*2;
    const int expert=ids[tile.z*s[5]+tile.y];
    if(expert<0){if(lane==0)for(uint r=0;r<2;++r)output[tile.z*s[7]+tile.y*s[6]+first+r]=0;return;}
    uint src_off[max_tokens],dst_off[max_tokens],matches=0;
    for(uint t=0;t<s[9];++t){
        for(uint e=0;e<8;++e){
            if(ids[t*s[5]+e]!=expert)continue;
            if(t<tile.z)return;
            src_off[matches]=t*s[4]+(e%s[10])*s[3];
            dst_off[matches]=t*s[7]+e*s[6]+first;
            ++matches;break;
        }
    }
    w+=ulong(expert)*s[2]+ulong(first)*s[1];
    const uint j=lane/4,part=4*(lane%4);
    constexpr short levels[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    short level=levels[lane%16];
    float acc[2][max_tokens]={};
    for(uint block=0;block<s[0]/256;++block){
        float4 xa[max_tokens],xb[max_tokens];
        for(uint t=0;t<matches;++t){
            device const float4 *v=(device const float4 *)(x+src_off[t]+256*block+32*j+part);
            xa[t]=v[0];xb[t]=v[4];
        }
        FOR_UNROLL(int r=0;r<2;++r){
            device const uchar *g=w+ulong(r)*s[1];float d,m=0;uchar4 low,high;
            if(fmt==0){
                g+=block*144;half2 dm=*((device const half2*)g);device const uchar *p=g+4;
                uint scale=j<4?p[j]&63:(p[j+4]&15)|((p[j-4]>>6)<<4);
                uint bias=j<4?p[j+4]&63:(p[j+4]>>4)|((p[j]>>6)<<4);
                d=float(dm.x)*scale;m=-float(dm.y)*bias;
                g+=16+(j/2)*32+part;
                low=(uchar4(*((device const packed_uchar4*)g))>>(4*(j%2)))&uchar4(15);
                high=(uchar4(*((device const packed_uchar4*)(g+16)))>>(4*(j%2)))&uchar4(15);
            }else{
                if(fmt==1){
                    g+=block*136;uint h=*((device const ushort*)(g+2));
                    int sc=(((g[4+j/2]>>(4*(j%2)))&15)|(((h>>(2*j))&3)<<4))-32;
                    d=float(*((device const half*)g))*sc;g+=8+j*16+part;
                }else{g+=18*(block*8+j);d=float(*((device const half*)g));g+=2+part;}
                uchar4 v=uchar4(*((device const packed_uchar4*)g));low=v&uchar4(15);high=v>>4;
            }
            float4 wl,wh;
            if(fmt==1 || fmt==2){
                FOR_UNROLL(int n=0;n<4;++n){wl[n]=float(simd_shuffle(level,ushort(low[n])));wh[n]=float(simd_shuffle(level,ushort(high[n])));}
            }else{wl=float4(low);wh=float4(high);if(fmt==3){wl-=8;wh-=8;}}
            wl=wl*d+m;wh=wh*d+m;
            for(uint t=0;t<matches;++t)acc[r][t]+=dot(wl,xa[t])+dot(wh,xb[t]);
        }
    }
    for(uint t=0;t<matches;++t)for(uint r=0;r<2;++r){
        float v=simd_sum(acc[r][t]);if(lane==0)output[dst_off[t]+r]=v;
    }
}
typedef decltype(phone_group<0>) phone_group_t;
template [[host_name("phone_group_k")]] kernel phone_group_t phone_group<0>;
template [[host_name("phone_group_xs")]] kernel phone_group_t phone_group<1>;
template [[host_name("phone_group_nl")]] kernel phone_group_t phone_group<2>;
template [[host_name("phone_group_linear")]] kernel phone_group_t phone_group<3>;
template [[host_name("phone_group_linear_five")]] kernel phone_group_t phone_group<3,5>;
kernel void phone_mul_w4a4(device const block_q4_0 *weights,device const phone_a4_block *x,
                           device float *out,constant uint &blocks,uint3 tile[[threadgroup_position_in_grid]],
                           ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint first=tile.x*16+sg*4;
    float acc[4]={};
    for(uint k=lane;k<blocks;k+=32){
        FOR_UNROLL(int row=0;row<4;++row){
            device const block_q4_0 &w=weights[(first+row)*blocks+k];
            short4 partial=short4(0);
            FOR_UNROLL(int part=0;part<4;++part){
                uchar4 a=uchar4(*((device const packed_uchar4 *)(x[k].q+4*part)));
                uchar4 b=uchar4(*((device const packed_uchar4 *)(w.qs+4*part)));
                short4 al=short4(a&uchar4(15))-8,ah=short4(a>>4)-8;
                partial+=al*(short4(b&uchar4(15))-8)+ah*(short4(b>>4)-8);
            }
            acc[row]+=float(partial.x+partial.y+partial.z+partial.w)*(x[k].d*float(w.d));
        }
    }
    FOR_UNROLL(int row=0;row<4;++row){
        float sum=simd_sum(acc[row]);
        if(lane==0)out[first+row]=sum;
    }
}

template<int rows,bool half_dot=false,bool shifted=false>
kernel void phone_expert_dot(device const uchar *w,device const float *x,device const int *ids,
                             device float *output,constant uint *s,uint3 tile[[threadgroup_position_in_grid]],
                             ushort lane[[thread_index_in_simdgroup]],ushort group[[simdgroup_index_in_threadgroup]]) {
    const uint first=(tile.x*4+group)*rows;
    const int expert=ids[tile.z*s[5]+tile.y];
    device float *out=output+tile.z*s[7]+tile.y*s[6]+first;
    if(expert<0){if(lane==0)for(int r=0;r<rows;r++)out[r]=0;return;}
    device const uchar *weights=w+ulong(expert)*s[2];
    device const float *input=x+tile.z*s[4]+(tile.y%s[10])*s[3];
    float sums[rows]={};
    const int part=(lane%4)*4;
    for(int b=lane/4;b<s[0]/32;b+=8){
        const float4 lo=*((device const float4 *)(input+32*b+part));
        const float4 hi=*((device const float4 *)(input+32*b+part+16));
        FOR_UNROLL (int row=0;row<rows;++row){
            device const block_q4_0 *block=((device const block_q4_0 *)(weights+(first+row)*s[1]))+b;
            uchar4 bytes=uchar4(*((device const packed_uchar4 *)(block->qs+part)));
            float product;
            if(shifted){
                const float center=dot(lo+hi,float4(-8.0f));
                product=dot(float4(bytes&uchar4(15)),lo)+dot(float4(bytes&uchar4(240)),hi*(1.0f/16.0f))+center;
            }else{
                float4 low=float4(bytes & uchar4(15))-8.0f,high=float4(bytes >> 4)-8.0f;
                product=half_dot ? float(dot(half4(low),half4(lo)))+float(dot(half4(high),half4(hi))) :
                                   dot(low,lo)+dot(high,hi);
            }
            sums[row]=fma(float(block->d),product,sums[row]);
        }
    }
    FOR_UNROLL(int row=0;row<rows;row++){
        float v=simd_sum(sums[row]);
        if(lane==0)out[row]=v;
    }
}
// A lane reads a complete 18-byte group. Short down projections use both
// halves of a SIMD group for separate output rows.
template<int R>
kernel void phone_whole_group(device const uchar *w,device const float *x,device const int *ids,
        device float *out,constant uint *s,uint3 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint nb=s[0]/32,parts=nb==16?2:1,lanes=32/parts;
    const uint first=((tile.x*4+sg)*parts+lane/lanes)*R;
    const int expert=ids[tile.z*s[5]+tile.y];
    device float *dst=out+tile.z*s[7]+tile.y*s[6]+first;
    if(expert<0){if((lane%lanes)==0)for(int r=0;r<R;++r)dst[r]=0;return;}
    device const uchar *weights=w+ulong(expert)*s[2]+first*s[1];
    device const float4 *input=(device const float4 *)(x+tile.z*s[4]+(tile.y%s[10])*s[3]);
    float sum[R]={};
    for(uint k=lane%lanes;k<nb;k+=lanes){
        float4 lo[4],hi[4];
        FOR_UNROLL(int j=0;j<4;++j){lo[j]=input[8*k+j];hi[j]=input[8*k+j+4];}
        float center=dot(lo[0]+lo[1]+lo[2]+lo[3]+hi[0]+hi[1]+hi[2]+hi[3],float4(-8));
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &q=((device const block_q4_0 *)(weights+r*s[1]))[k];
            float product=center;
            FOR_UNROLL(int j=0;j<4;++j){
                uchar4 v=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
                product+=dot(float4(v&uchar4(15)),lo[j])+dot(float4(v>>4),hi[j]);
            }
            sum[r]=fma(float(q.d),product,sum[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){
        float v=sum[r];
        if(parts==1)v=simd_sum(v);
        else{v+=simd_shuffle_xor(v,ushort(8));v+=simd_shuffle_xor(v,ushort(4));v+=simd_shuffle_xor(v,ushort(2));v+=simd_shuffle_xor(v,ushort(1));}
        if((lane%lanes)==0)dst[r]=v;
    }
}
typedef decltype(phone_whole_group<2>) phone_whole_t;
template [[host_name("phone_whole_2")]] kernel phone_whole_t phone_whole_group<2>;
template [[host_name("phone_whole_4")]] kernel phone_whole_t phone_whole_group<4>;
template [[host_name("phone_whole_8")]] kernel phone_whole_t phone_whole_group<8>;
// Share one activation group across adjacent rows of a single-token dense projection.
template<int R>
kernel void phone_dense_whole(device const block_q4_0 *weights,device const float4 *input,device float *out,
        constant uint &groups,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint row=(tile*4+sg)*R;
    float sums[R]={};
    for(uint k=lane;k<groups;k+=32){
        float4 lo[4],hi[4],total=0;
        FOR_UNROLL(int j=0;j<4;++j){lo[j]=input[8*k+j];hi[j]=input[8*k+j+4];total+=lo[j]+hi[j];}
        const float center=dot(total,float4(-8));
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &q=weights[(row+r)*groups+k];
            float v=center;
            FOR_UNROLL(int j=0;j<4;++j){
                uchar4 u=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
                v+=dot(float4(u&uchar4(15)),lo[j])+dot(float4(u>>4),hi[j]);
            }
            sums[r]=fma(float(q.d),v,sums[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){float v=simd_sum(sums[r]);if(!lane)out[row+r]=v;}
}
// Each adjacent pair of 18-byte blocks occupies nine aligned words. A lane
// loads its four payload words and the boundary word containing the scales.
template<int R,bool BITS,bool FIXED>
kernel void phone_whole_words(device const uint *weights,device const float4 *input,device float *out,
        constant uint &blocks,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint threads[[threads_per_threadgroup]]){
    const uint groups=FIXED?64:blocks,row=(tile*(threads/32)+sg)*R;
    float sums[R]={};
    for(uint k=lane;k<groups;k+=32){
        float4 lo[4],hi[4],total=0;
        FOR_UNROLL(int j=0;j<4;j++){lo[j]=input[8*k+j];hi[j]=input[8*k+j+4];total+=lo[j]+hi[j];}
        float center=dot(total,float4(-8));
        FOR_UNROLL(int r=0;r<R;r++){
            const device uint *base=weights+(((row+r)*groups+k)/2)*9;
            const uint middle=base[4];bool high=(k&1)!=0;
            const uint4 block=uint4(*(device const packed_uint4 *)(base+(high?5:0)));
            uint4 payload=high?block:(block>>16)|(uint4(block.yzw,middle)<<16);
            float d=float(as_type<half>(ushort(high?middle>>16:block.x)));
            float v=center;
            FOR_UNROLL(int j=0;j<4;j++){
                const uchar4 q=as_type<uchar4>(payload[j]);float4 l,h;
                if constexpr(BITS){
                    l=as_type<float4>(uint4(q&15)|0x4b000000u)-8388608.f;
                    h=as_type<float4>(uint4(q>>4)|0x4b000000u)-8388608.f;
                }else{l=float4(q&15);h=float4(q>>4);}
                v+=dot(l,lo[j])+dot(h,hi[j]);
            }
            sums[r]=fma(d,v,sums[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;r++){float v=simd_sum(sums[r]);if(!lane)out[row+r]=v;}
}
typedef decltype(phone_whole_words<2,false,true>) phone_whole_words_t;
template [[host_name("phone_head_words_2_0")]] kernel phone_whole_words_t phone_whole_words<2,false,false>;
template [[host_name("phone_head_words_2_1")]] kernel phone_whole_words_t phone_whole_words<2,false,true>;
template [[host_name("phone_head_words_2_2")]] kernel phone_whole_words_t phone_whole_words<2,true,true>;
template [[host_name("phone_head_words_4_0")]] kernel phone_whole_words_t phone_whole_words<4,false,false>;
template [[host_name("phone_head_words_4_1")]] kernel phone_whole_words_t phone_whole_words<4,false,true>;
template [[host_name("phone_head_words_4_2")]] kernel phone_whole_words_t phone_whole_words<4,true,true>;
template [[host_name("phone_head_words_8_0")]] kernel phone_whole_words_t phone_whole_words<8,false,false>;
template [[host_name("phone_head_words_8_1")]] kernel phone_whole_words_t phone_whole_words<8,false,true>;
template [[host_name("phone_head_words_8_2")]] kernel phone_whole_words_t phone_whole_words<8,true,true>;
template<int R>
kernel void phone_dense_half(device const block_q4_0 *weights,device const float4 *input,device float *out,
        constant uint &groups,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=(tile*4+sg)*R;
    float sums[R]={};
    for(uint k=lane;k<groups;k+=32){
        half4 lo[4],hi[4];
        FOR_UNROLL(int j=0;j<4;++j){lo[j]=half4(input[8*k+j]);hi[j]=half4(input[8*k+j+4]);}
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &q=weights[(row+r)*groups+k];
            float v=0;
            FOR_UNROLL(int j=0;j<4;++j){
                uchar4 u=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
                v+=float(dot(half4(u&uchar4(15))-half4(8),lo[j]))+float(dot(half4(u>>4)-half4(8),hi[j]));
            }
            sums[r]=fma(float(q.d),v,sums[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){float v=simd_sum(sums[r]);if(!lane)out[row+r]=v;}
}
typedef decltype(phone_dense_half<1>) phone_dense_half_t;
template [[host_name("phone_dense_half1")]] kernel phone_dense_half_t phone_dense_half<1>;
template [[host_name("phone_dense_half2")]] kernel phone_dense_half_t phone_dense_half<2>;
template [[host_name("phone_dense_half4")]] kernel phone_dense_half_t phone_dense_half<4>;
typedef decltype(phone_dense_whole<1>) phone_dense_whole_t;
template [[host_name("phone_dense_whole1")]] kernel phone_dense_whole_t phone_dense_whole<1>;
template [[host_name("phone_dense_whole2")]] kernel phone_dense_whole_t phone_dense_whole<2>;
template [[host_name("phone_dense_whole4")]] kernel phone_dense_whole_t phone_dense_whole<4>;
// Two lanes cover one group-32 block, reading eight adjacent quantized bytes each.
template<int R>
kernel void phone_word_dot(device const uchar *w,device const float *x,device const int *ids,
        device float *out,constant uint *s,uint3 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort group[[simdgroup_index_in_threadgroup]]){
    const uint row=(tile.x*4+group)*R;
    const int id=ids[tile.z*s[5]+tile.y];
    device float *dest=out+tile.z*s[7]+tile.y*s[6]+row;
    if(id<0){if(!lane)for(int r=0;r<R;++r)dest[r]=0;return;}
    device const uchar *base=w+ulong(id)*s[2]+row*s[1];
    device const float *act=x+tile.z*s[4]+(tile.y%s[10])*s[3];
    float acc[R]={};
    const uint part=(lane&1)*8;
    for(uint b=lane/2;b<s[0]/32;b+=16){
        device const float4 *v=(device const float4 *)(act+32*b+part);
        float4 a=v[0],c=v[1],d=v[4],f=v[5];
        float4 le(a.x,a.z,c.x,c.z),lo(a.y,a.w,c.y,c.w);
        float4 he(d.x,d.z,f.x,f.z),ho(d.y,d.w,f.y,f.w);
        const float zero=-8.f*(dot(le+lo,float4(1))+dot(he+ho,float4(1)));
        lo*=1.f/256.f;he*=1.f/16.f;ho*=1.f/4096.f;
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 *q=(device const block_q4_0 *)(base+r*s[1])+b;
            ushort4 v=ushort4(*(device const packed_ushort4 *)(q->qs+part));
            float value=dot(float4(v&15),le)+dot(float4(v&3840),lo)+
                        dot(float4(v&240),he)+dot(float4(v&61440),ho)+zero;
            acc[r]=fma(float(q->d),value,acc[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){float v=simd_sum(acc[r]);if(!lane)dest[r]=v;}
}
typedef decltype(phone_word_dot<4>) phone_word_t;
template [[host_name("phone_word_2")]] kernel phone_word_t phone_word_dot<2>;
template [[host_name("phone_word_4")]] kernel phone_word_t phone_word_dot<4>;
template [[host_name("phone_word_8")]] kernel phone_word_t phone_word_dot<8>;
// A pair of verification positions can share a selected expert even when its rank changes.
template<int R,bool split=false>
kernel void phone_gate_dot(device const uchar *weights,device const float *x,device const int *ids,
                           device float *out,constant uint *s,device const uchar *up_weights,uint3 tile[[threadgroup_position_in_grid]],
                           ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=(tile.x*4+sg)*R;
    int expert=ids[tile.z*s[4]+tile.y];
    device float *dst=out+(tile.z*8+tile.y)*512+row;
    if(expert<0){if(lane==0)for(ushort r=0;r<R;++r)dst[r]=0;return;}
    device const uchar *w=weights+ulong(expert)*s[1]+row*s[0];
    device const float *v=x+tile.z*s[3]+(tile.y%s[5])*s[2];
    float sum[2*R]={};
    uint part=4*(lane%4);
    for(uint k=lane/4;k<64;k+=8){
        float4 lo=*((device const float4 *)(v+32*k+part)), hi=*((device const float4 *)(v+32*k+part+16));
        for(ushort r=0;r<2*R;++r){
            device const uchar *base=(split && r>=R)?up_weights+ulong(expert)*s[1]+row*s[0]:w;
            device const block_q4_0 &b=((device const block_q4_0 *)(base+(r%R+(split?0:512*(r/R)))*s[0]))[k];
            uchar4 q=uchar4(*((device const packed_uchar4 *)(b.qs+part)));
            sum[r]=fma(float(b.d),dot(float4(q&uchar4(15))-8,lo)+dot(float4(q>>4)-8,hi),sum[r]);
        }
    }
    for(ushort r=0;r<R;++r){
        float gate=simd_sum(sum[r]),up=simd_sum(sum[R+r]);
        if(lane==0)dst[r]=(gate/(1+exp(-gate)))*up;
    }
}
typedef decltype(phone_gate_dot<2>) phone_gate_dot_t;
template [[host_name("phone_gate_dot_2")]] kernel phone_gate_dot_t phone_gate_dot<2>;
template [[host_name("phone_gate_dot_4")]] kernel phone_gate_dot_t phone_gate_dot<4>;
template [[host_name("phone_gate_split_2")]] kernel phone_gate_dot_t phone_gate_dot<2,true>;
template [[host_name("phone_gate_split_4")]] kernel phone_gate_dot_t phone_gate_dot<4,true>;
template<int R>
kernel void phone_gate_whole(device const uchar *gate,device const float *x,device const int *ids,device float *out,
        constant uint *s,device const uchar *up,uint3 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint row=(tile.x*4+sg)*R;
    const int expert=ids[tile.z*s[4]+tile.y];
    device float *dst=out+(tile.z*8+tile.y)*512+row;
    if(expert<0){if(lane<R)dst[lane]=0;return;}
    const ulong off=ulong(expert)*s[1]+row*s[0];
    device const float4 *v=(device const float4 *)(x+tile.z*s[3]+(tile.y%s[5])*s[2]);
    float accum[2*R]={};
    FOR_UNROLL(int pass=0;pass<2;++pass){
        uint k=lane+pass*32;
        float4 low[4],high[4];
        FOR_UNROLL(int j=0;j<4;++j){low[j]=v[8*k+j];high[j]=v[8*k+4+j];}
        float center=dot(low[0]+low[1]+low[2]+low[3]+high[0]+high[1]+high[2]+high[3],float4(-8));
        FOR_UNROLL(int r=0;r<2*R;++r){
            device const block_q4_0 &q=((device const block_q4_0 *)((r<R?gate:up)+off+(r%R)*s[0]))[k];
            float product=center;
            FOR_UNROLL(int j=0;j<4;++j){
                uchar4 z=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
                product+=dot(float4(z&uchar4(15)),low[j])+dot(float4(z>>4),high[j]);
            }
            accum[r]=fma(float(q.d),product,accum[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){
        float a=simd_sum(accum[r]),b=simd_sum(accum[R+r]);
        if(!lane)dst[r]=b*(a/(1+exp(-a)));
    }
}
typedef decltype(phone_gate_whole<2>) phone_gate_whole_t;
template [[host_name("phone_gate_whole_1")]] kernel phone_gate_whole_t phone_gate_whole<1>;
template [[host_name("phone_gate_whole_2")]] kernel phone_gate_whole_t phone_gate_whole<2>;
template [[host_name("phone_gate_whole_4")]] kernel phone_gate_whole_t phone_gate_whole<4>;
kernel void phone_gate_pack4(device const float *x,device float4 *out,constant uint &stride,
        uint h[[thread_position_in_grid]]){
    uint t=h/128,k=(h%128)/2,part=(h%2)*8;
    device const float *v=x+t*stride+k*32+part;
    float4 a=float4(v[0],v[2],v[4],v[6]),b=float4(v[1],v[3],v[5],v[7]);
    float4 c=float4(v[16],v[18],v[20],v[22]),d=float4(v[17],v[19],v[21],v[23]);
    out[5*h]=a;out[5*h+1]=b/256.f;out[5*h+2]=c/16.f;out[5*h+3]=d/4096.f;
    out[5*h+4]=float4(dot(a+b+c+d,float4(-8.f)));
}


// Each lane reads two consecutive 18-byte Q4_0 blocks. The two scales sit
// inside nine naturally aligned words, so no unaligned vector load is needed.
template<int N,int R>
kernel void phone_wordpair_projection(device const uint *first,device const uint *second,
        device const float4 *input,device float *output,constant uint2 &rows,
        uint tid[[thread_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]) {
    uint row=(tid/32)*R;
    device const uint *bank=row<rows.x?first+row*288:second+(row-rows.x)*288;
    float values[R][N]={};
    FOR_UNROLL(int r=0;r<R;++r){
        device const uint *weights=bank+r*288+lane*9;
        uint4 begin=uint4(*(device const packed_uint4 *)weights);
        uint middle=weights[4];
        uint4 end=uint4(*(device const packed_uint4 *)(weights+5));
        uint4 q0=(begin>>16)|(uint4(begin.yzw,middle)<<16);
        float scale0=float(as_type<half>(ushort(begin.x))),scale1=float(as_type<half>(ushort(middle>>16)));
        FOR_UNROLL(int t=0;t<N;++t){
            device const float4 *x=input+t*512+lane*16;
            float u=0,v=0;
            FOR_UNROLL(int j=0;j<4;++j){
                uchar4 a=as_type<uchar4>(q0[j]),b=as_type<uchar4>(end[j]);
                u+=dot(float4(a&uchar4(15))-8.f,x[j])+dot(float4(a>>4)-8.f,x[4+j]);
                v+=dot(float4(b&uchar4(15))-8.f,x[8+j])+dot(float4(b>>4)-8.f,x[12+j]);
            }
            values[r][t]=fma(scale0,u,scale1*v);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r) FOR_UNROLL(int t=0;t<N;++t){
        float v=simd_sum(values[r][t]);if(!lane)output[t*rows.y+row+r]=v;
    }
}
typedef decltype(phone_wordpair_projection<1,1>) phone_wordpair_projection_t;
template [[host_name("phone_proj_wordpair_1_1")]] kernel phone_wordpair_projection_t phone_wordpair_projection<1,1>;
template [[host_name("phone_proj_wordpair_1_2")]] kernel phone_wordpair_projection_t phone_wordpair_projection<1,2>;
template [[host_name("phone_proj_wordpair_1_4")]] kernel phone_wordpair_projection_t phone_wordpair_projection<1,4>;
template [[host_name("phone_proj_wordpair_1_8")]] kernel phone_wordpair_projection_t phone_wordpair_projection<1,8>;
template [[host_name("phone_proj_wordpair_4_1")]] kernel phone_wordpair_projection_t phone_wordpair_projection<4,1>;
template [[host_name("phone_proj_wordpair_4_2")]] kernel phone_wordpair_projection_t phone_wordpair_projection<4,2>;
template [[host_name("phone_proj_wordpair_4_4")]] kernel phone_wordpair_projection_t phone_wordpair_projection<4,4>;
template [[host_name("phone_proj_wordpair_4_8")]] kernel phone_wordpair_projection_t phone_wordpair_projection<4,8>;
template<int N,int R>
kernel void phone_prepared_projection(device const block_q4_0 *first,device const block_q4_0 *second,
        device const float4 *input,device float *output,constant uint2 &rows,
        uint tid[[thread_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]) {
    uint row=(tid/32)*R;
    device const block_q4_0 *bank=row<rows.x?first+row*64:second+(row-rows.x)*64;
    float sum[R][N]={};
    for(uint h=lane;h<128;h+=32){
        float4 a[N],b[N],c[N],d[N];float correction[N];
        FOR_UNROLL(int t=0;t<N;++t){
            device const float4 *v=input+5*(128*t+h);
            a[t]=v[0];b[t]=v[1];c[t]=v[2];d[t]=v[3];correction[t]=v[4].x;
        }
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &w=bank[r*64+h/2];
            ushort4 q=ushort4(*(device const packed_ushort4 *)(w.qs+(h%2)*8));
            FOR_UNROLL(int t=0;t<N;++t){
                float v=correction[t]+dot(float4(q&15),a[t])+dot(float4(q&3840),b[t])+dot(float4(q&240),c[t])+dot(float4(q&61440),d[t]);
                sum[r][t]=fma(float(w.d),v,sum[r][t]);
            }
        }
    }
    FOR_UNROLL(int r=0;r<R;++r) FOR_UNROLL(int t=0;t<N;++t){
        float v=simd_sum(sum[r][t]);if(!lane)output[t*rows.y+row+r]=v;
    }
}
typedef decltype(phone_prepared_projection<1,1>) phone_prepared_projection_t;
template [[host_name("phone_proj_prepared_1_1")]] kernel phone_prepared_projection_t phone_prepared_projection<1,1>;
template [[host_name("phone_proj_prepared_1_2")]] kernel phone_prepared_projection_t phone_prepared_projection<1,2>;
template [[host_name("phone_proj_prepared_1_4")]] kernel phone_prepared_projection_t phone_prepared_projection<1,4>;
template [[host_name("phone_proj_prepared_1_8")]] kernel phone_prepared_projection_t phone_prepared_projection<1,8>;
template [[host_name("phone_proj_prepared_4_1")]] kernel phone_prepared_projection_t phone_prepared_projection<4,1>;
template [[host_name("phone_proj_prepared_4_2")]] kernel phone_prepared_projection_t phone_prepared_projection<4,2>;
template [[host_name("phone_proj_prepared_4_4")]] kernel phone_prepared_projection_t phone_prepared_projection<4,4>;
template [[host_name("phone_proj_prepared_4_8")]] kernel phone_prepared_projection_t phone_prepared_projection<4,8>;
template<int N,int R>
inline void phone_gate_packed_calc(device const uchar *gate,device const uchar *up,device const float4 *x,device float *out,
        constant uint *s,uint packed,uint row,ushort lane){
    uint dest[N],t[N];
    FOR_UNROLL(int i=0;i<N;++i){uint j=(packed>>(6*i))&63;t[i]=j/8;dest[i]=j*512+row;}
    float g[R][N]={},u[R][N]={};
    for(uint h=lane;h<128;h+=32){
        float4 a[N],b[N],c[N],d[N];float correction[N];
        FOR_UNROLL(int i=0;i<N;++i){
            device const float4 *v=x+5*(128*t[i]+h);
            a[i]=v[0];b[i]=v[1];c[i]=v[2];d[i]=v[3];correction[i]=v[4].x;
        }
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &wg=((device const block_q4_0 *)(gate+(row+r)*s[0]))[h/2];
            device const block_q4_0 &wu=((device const block_q4_0 *)(up+(row+r)*s[0]))[h/2];
            ushort4 qg=ushort4(*(device const packed_ushort4 *)(wg.qs+(h%2)*8));
            ushort4 qu=ushort4(*(device const packed_ushort4 *)(wu.qs+(h%2)*8));
            FOR_UNROLL(int i=0;i<N;++i){
                float sg=correction[i]+dot(float4(qg&15),a[i])+dot(float4(qg&3840),b[i])+dot(float4(qg&240),c[i])+dot(float4(qg&61440),d[i]);
                float su=correction[i]+dot(float4(qu&15),a[i])+dot(float4(qu&3840),b[i])+dot(float4(qu&240),c[i])+dot(float4(qu&61440),d[i]);
                g[r][i]=fma(float(wg.d),sg,g[r][i]);u[r][i]=fma(float(wu.d),su,u[r][i]);
            }
        }
    }
    FOR_UNROLL(int r=0;r<R;++r) FOR_UNROLL(int i=0;i<N;++i){
        float gate_sum=simd_sum(g[r][i]),up_sum=simd_sum(u[r][i]);
        if(!lane)out[dest[i]+r]=up_sum*(gate_sum/(1+exp(-gate_sum)));
    }
}
template<int R,bool SPLIT>
kernel void phone_scalar_packed_gate(device const uchar *gate,device const float4 *x,device const int *ids,
        device float *out,constant uint *cfg,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    uint row=(tile.x*(threads.x/32)+sg)*R;int id=ids[tile.y];
    if(id<0){if(!lane)for(int r=0;r<R;++r)out[tile.y*512+row+r]=0;return;}
    gate+=ulong(id)*cfg[1];up+=ulong(id)*cfg[1];
    if constexpr(!SPLIT){phone_gate_packed_calc<1,R>(gate,up,x,out,cfg,tile.y,row,lane);return;}
    device const uchar *bank=lane<16?gate:up;
    float values[R]={};
    for(uint h=lane%16;h<128;h+=16){
        device const float4 *a=x+5*h;
        float4 v0=a[0],v1=a[1],v2=a[2],v3=a[3];float correct=a[4].x;
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &w=((device const block_q4_0 *)(bank+(row+r)*cfg[0]))[h/2];
            ushort4 q=ushort4(*(device const packed_ushort4 *)(w.qs+(h%2)*8));
            float dotp=correct+dot(float4(q&15),v0)+dot(float4(q&3840),v1)+dot(float4(q&240),v2)+dot(float4(q&61440),v3);
            values[r]=fma(float(w.d),dotp,values[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){
        float v=values[r];
        FOR_UNROLL(int bit=8;bit>0;bit/=2)v+=simd_shuffle_xor(v,ushort(bit));
        float u=simd_shuffle_xor(v,ushort(16));
        if(!lane)out[tile.y*512+row+r]=u*(v/(1.f+exp(-v)));
    }
}
template [[host_name("phone_scalar_packed_2_16")]] kernel decltype(phone_scalar_packed_gate<2,true>) phone_scalar_packed_gate<2,true>;
template [[host_name("phone_scalar_packed_2_32")]] kernel decltype(phone_scalar_packed_gate<2,false>) phone_scalar_packed_gate<2,false>;
template [[host_name("phone_scalar_packed_4_16")]] kernel decltype(phone_scalar_packed_gate<4,true>) phone_scalar_packed_gate<4,true>;
template [[host_name("phone_scalar_packed_4_32")]] kernel decltype(phone_scalar_packed_gate<4,false>) phone_scalar_packed_gate<4,false>;
// Two adjacent group-32 Q4_0 blocks contain nine aligned 32-bit
// words. Eight SIMD lanes recover the scales and packed nibble groups.
inline uchar4 phone_paired_nibbles(device const uint *pair,ushort lane,thread float &scale){
    const ushort p=lane&7;
    const uint word=pair[p+(p>=4)],bridge=pair[4];
    const uint first=simd_shuffle(word,ushort(lane&~7));
    const uint next=simd_shuffle_down(word,ushort(1));
    scale=float(as_type<half>(ushort(p<4?first:(bridge>>16))));
    return as_type<uchar4>(p>=4?word:(word>>16)|((p==3?bridge:next)<<16));
}
template<int N,int R,int LANES=4,typename V=float4,bool SHARED=false,bool SCATTER=false,bool ALIGNED=false,bool MANTISSA=false>
inline void phone_gate_group_calc(device const uchar *gate,device const uchar *up,device const float *x,device float *out,
        constant uint *s,uint packed,uint row,ushort lane){
    uint xi[N],dest[N];
    FOR_UNROLL(int i=0;i<N;++i){
        uint j=(packed>>(6*i))&63;
        xi[i]=(j/8)*s[3]+((j%8)%s[5])*s[2];
        dest[i]=(SHARED?j/8:j)*512+row;
    }
    float g[R][N]={},u[R][N]={};
    for(uint k=lane/LANES;k<64;k+=32/LANES){
        FOR_UNROLL(int sub=0;sub<4/LANES;++sub){
        const uint part=((lane%LANES)+LANES*sub)*4;
        V xl[N],xh[N];
        FOR_UNROLL(int i=0;i<N;++i){
            device const float4 *v=(device const float4 *)(x+xi[i]+32*k+part);
            xl[i]=V(v[0]);xh[i]=V(v[4]);
        }
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &gb=((device const block_q4_0 *)(gate+(row+r)*s[0]))[k];
            device const block_q4_0 &ub=((device const block_q4_0 *)(up+(row+r)*s[0]))[k];
            uchar4 a,b;float gd,ud;
            if constexpr(ALIGNED){
                const uint pair=(k/2)*9;
                a=phone_paired_nibbles((device const uint *)(gate+(row+r)*s[0])+pair,lane,gd);
                b=phone_paired_nibbles((device const uint *)(up+(row+r)*s[0])+pair,lane,ud);
            }else{
                a=uchar4(*(device const packed_uchar4 *)(gb.qs+part));b=uchar4(*(device const packed_uchar4 *)(ub.qs+part));
                gd=float(gb.d);ud=float(ub.d);
            }
            V gl,gh,ul,uh;
            if constexpr(MANTISSA){
                constexpr uint exponent=0x4b000000u;
                constexpr float center=8388616.f;
                gl=as_type<float4>(uint4(a&15)|exponent)-center;
                gh=as_type<float4>(uint4(a>>4)|exponent)-center;
                ul=as_type<float4>(uint4(b&15)|exponent)-center;
                uh=as_type<float4>(uint4(b>>4)|exponent)-center;
            }else{
                gl=V(a&uchar4(15))-V(8);gh=V(a>>4)-V(8);
                ul=V(b&uchar4(15))-V(8);uh=V(b>>4)-V(8);
            }
            FOR_UNROLL(int i=0;i<N;++i){
                g[r][i]=fma(gd,float(dot(gl,xl[i]))+float(dot(gh,xh[i])),g[r][i]);
                u[r][i]=fma(ud,float(dot(ul,xl[i]))+float(dot(uh,xh[i])),u[r][i]);
            }
        }
    }
    }
    if constexpr(SCATTER){
        FOR_UNROLL(int r=0;r<R;++r){
            float value=0;ushort pos=0,writer=0;
            if constexpr(N==1){
                value=((lane&16)?u[r][0]:g[r][0])+simd_shuffle_xor((lane&16)?g[r][0]:u[r][0],ushort(16));
                value+=simd_shuffle_xor(value,ushort(8));value+=simd_shuffle_xor(value,ushort(4));
            }else if constexpr(N==2){
                float2 gate=float2(g[r][0],g[r][1]),upv=float2(u[r][0],u[r][1]);
                float2 pair=((lane&16)?upv:gate)+simd_shuffle_xor((lane&16)?gate:upv,ushort(16));
                value=((lane&8)?pair.y:pair.x)+simd_shuffle_xor((lane&8)?pair.x:pair.y,ushort(8));
                value+=simd_shuffle_xor(value,ushort(4));pos=(lane&8)/8;writer=pos*8;
            }else{
                float4 gate=float4(g[r][0],g[r][1],g[r][2],g[r][N-1]),upv=float4(u[r][0],u[r][1],u[r][2],u[r][N-1]);
                float4 four=((lane&16)?upv:gate)+simd_shuffle_xor((lane&16)?gate:upv,ushort(16));
                float2 two=((lane&8)?four.zw:four.xy)+simd_shuffle_xor((lane&8)?four.xy:four.zw,ushort(8));
                value=((lane&4)?two.y:two.x)+simd_shuffle_xor((lane&4)?two.x:two.y,ushort(4));
                pos=(lane&12)/4;writer=pos*4;
            }
            value+=simd_shuffle_xor(value,ushort(2));value+=simd_shuffle_xor(value,ushort(1));
            const float up_value=simd_shuffle_xor(value,ushort(16));
            if(lane==writer && pos<N)out[dest[pos]+r]=up_value*(value/(1.f+exp(-value)));
        }
        return;
    }
    FOR_UNROLL(int r=0;r<R;++r) FOR_UNROLL(int i=0;i<N;++i){
        float a=simd_sum(g[r][i]),b=simd_sum(u[r][i]);
        if(!lane)out[dest[i]+r]=b*(a/(1+exp(-a)));
    }
}

// Two neighboring SIMD groups own the two linear projections of one
// expert. Only their finished row sums cross the threadgroup boundary.
template<int N,int R>
inline void phone_gate_pair_work(device const uchar *bank,device const float *input,device float *out,
        constant uint *s,uint routes,uint row,ushort lane,ushort sg,threadgroup float *scratch) {
    uint dest[N],xi[N];
    FOR_UNROLL(int n=0;n<N;++n){
        dest[n]=(routes>>(6*n))&63;
        xi[n]=(dest[n]/8)*s[3]+((dest[n]%8)%s[5])*s[2];
    }
    const uint first=row+(sg/2)*R,part=(lane&3)*4;
    float sum[R][N]={};
    for(uint k=lane/4;k<64;k+=8){
        float4 lo[N],hi[N];
        FOR_UNROLL(int n=0;n<N;++n){
            device const float4 *a=(device const float4 *)(input+xi[n]+32*k+part);
            lo[n]=a[0];hi[n]=a[4];
        }
        FOR_UNROLL(int r=0;r<R;++r){
            const device block_q4_0 &w=((device const block_q4_0 *)(bank+(first+r)*s[0]))[k];
            uchar4 nib=uchar4(*(device const packed_uchar4 *)(w.qs+part));
            float4 l=as_type<float4>(uint4(nib&15)|0x4b000000u)-8388616.f;
            float4 h=as_type<float4>(uint4(nib>>4)|0x4b000000u)-8388616.f;
            FOR_UNROLL(int n=0;n<N;++n)sum[r][n]=fma(float(w.d),dot(l,lo[n])+dot(h,hi[n]),sum[r][n]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r)FOR_UNROLL(int n=0;n<N;++n){
        float z=simd_sum(sum[r][n]);
        if(!lane)scratch[(sg*N+n)*R+r]=z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!(sg&1) && lane<R*N){
        uint n=lane/R,r=lane%R;
        float a=scratch[sg*N*R+lane],b=scratch[(sg+1)*N*R+lane];
        out[dest[n]*512+first+r]=b*(a/(1.f+exp(-a)));
    }
}
template<int R,bool SCALAR>
kernel void phone_gate_simd_pair(device const uchar *gate,device const float *x,device const uint *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    const uint row=tile.x*(threads.x/64)*R;
    uint2 item;
    if constexpr(SCALAR){const int id=int(map[tile.y]);item=uint2(id<0?UINT_MAX:(uint(id)|256),tile.y);}
    else item=((device const uint2 *)map)[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(!(sg&1) && lane<R)out[tile.y*512+row+(sg/2)*R+lane]=0;return;}
    device const uchar *bank=((sg&1)?up:gate)+ulong(item.x&255)*s[1];
    threadgroup float scratch[8*(SCALAR?1:4)*R];
    if constexpr(SCALAR){phone_gate_pair_work<1,R>(bank,x,out,s,item.y,row,lane,sg,scratch);return;}
    switch(item.x>>8){
        case 1:phone_gate_pair_work<1,R>(bank,x,out,s,item.y,row,lane,sg,scratch);break;
        case 2:phone_gate_pair_work<2,R>(bank,x,out,s,item.y,row,lane,sg,scratch);break;
        case 3:phone_gate_pair_work<3,R>(bank,x,out,s,item.y,row,lane,sg,scratch);break;
        case 4:phone_gate_pair_work<4,R>(bank,x,out,s,item.y,row,lane,sg,scratch);break;
    }
}
template [[host_name("phone_gate_simdpair_1_2")]] kernel decltype(phone_gate_simd_pair<2,true>) phone_gate_simd_pair<2,true>;
template [[host_name("phone_gate_simdpair_1_4")]] kernel decltype(phone_gate_simd_pair<2,true>) phone_gate_simd_pair<4,true>;
template [[host_name("phone_gate_simdpair_1_8")]] kernel decltype(phone_gate_simd_pair<2,true>) phone_gate_simd_pair<8,true>;
template [[host_name("phone_gate_simdpair_4_2")]] kernel decltype(phone_gate_simd_pair<2,true>) phone_gate_simd_pair<2,false>;
template [[host_name("phone_gate_simdpair_4_4")]] kernel decltype(phone_gate_simd_pair<2,true>) phone_gate_simd_pair<4,false>;
template [[host_name("phone_gate_simdpair_4_8")]] kernel decltype(phone_gate_simd_pair<2,true>) phone_gate_simd_pair<8,false>;
template<int N,int R,int TILE>
inline void phone_gate_staged_calc(device const uchar *gate, device const uchar *up, device const float *x, device float *out,
        constant uint *s,uint packed,uint row,ushort lane,ushort tid,ushort threads,threadgroup float4 *cache){
    uint xi[N],dest[N];
    FOR_UNROLL(int i=0;i<N;++i){
        const uint j=(packed>>(6*i))&63;
        xi[i]=(j/8)*s[3]+((j%8)%s[5])*s[2];
        dest[i]=j*512+row;
    }
    float g[R][N]={},u[R][N]={};
    for(uint base=0;base<64;base+=TILE){
        for(uint index=tid;index<N*TILE*8;index+=threads){
            const uint pos=index/(TILE*8);
            cache[index]=((device const float4 *)(x+xi[pos]))[base*8+index%(TILE*8)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint inner=lane/4;inner<TILE;inner+=8){
            const uint k=base+inner,part=(lane%4)*4;
            float4 xl[N],xh[N];
            FOR_UNROLL(int i=0;i<N;++i){
                uint j=i*TILE*8+inner*8+lane%4;
                xl[i]=cache[j];xh[i]=cache[j+4];
            }
            FOR_UNROLL(int r=0;r<R;++r){
                const device block_q4_0 &gb=((device const block_q4_0 *)(gate+(row+r)*s[0]))[k];
                const device block_q4_0 &ub=((device const block_q4_0 *)(up+(row+r)*s[0]))[k];
                uchar4 a=uchar4(*(device const packed_uchar4 *)(gb.qs+part));
                uchar4 b=uchar4(*(device const packed_uchar4 *)(ub.qs+part));
                float4 gl=float4(a&uchar4(15))-8,gh=float4(a>>4)-8,ul=float4(b&uchar4(15))-8,uh=float4(b>>4)-8;
                FOR_UNROLL(int i=0;i<N;++i){
                    g[r][i]=fma(float(gb.d),dot(gl,xl[i])+dot(gh,xh[i]),g[r][i]);
                    u[r][i]=fma(float(ub.d),dot(ul,xl[i])+dot(uh,xh[i]),u[r][i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL(int r=0;r<R;++r) FOR_UNROLL(int i=0;i<N;++i){
        float a=simd_sum(g[r][i]),b=simd_sum(u[r][i]);
        if(!lane)out[dest[i]+r]=b*(a/(1+exp(-a)));
    }
}
template<int R,bool SCALAR,int TILE>
kernel void phone_gate_staged(device const uchar *gate,device const float *x,device const uint *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    threadgroup float4 cache[(SCALAR?1:4)*TILE*8];
    const uint row=(tile.x*(threads.x/32)+sg)*R;uint2 item;
    if constexpr(SCALAR){int id=int(map[tile.y]);item=uint2(id<0?UINT_MAX:(uint(id)|256),tile.y);}
    else item=((device const uint2 *)map)[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(!lane)for(int r=0;r<R;++r)out[tile.y*512+row+r]=0;return;}
    const ulong off=ulong(item.x&255)*s[1];
    if constexpr(SCALAR){phone_gate_staged_calc<1,R,TILE>(gate+off,up+off,x,out,s,item.y,row,lane,sg*32+lane,threads.x,cache);return;}
    switch(item.x>>8){
        case 1:phone_gate_staged_calc<1,R,TILE>(gate+off,up+off,x,out,s,item.y,row,lane,sg*32+lane,threads.x,cache);break;
        case 2:phone_gate_staged_calc<2,R,TILE>(gate+off,up+off,x,out,s,item.y,row,lane,sg*32+lane,threads.x,cache);break;
        case 3:phone_gate_staged_calc<3,R,TILE>(gate+off,up+off,x,out,s,item.y,row,lane,sg*32+lane,threads.x,cache);break;
        case 4:phone_gate_staged_calc<4,R,TILE>(gate+off,up+off,x,out,s,item.y,row,lane,sg*32+lane,threads.x,cache);break;
    }
}
typedef decltype(phone_gate_staged<2,true,16>) phone_gate_staged_t;
template [[host_name("phone_stage_gate_1_2_8")]] kernel phone_gate_staged_t phone_gate_staged<2,true,8>;
template [[host_name("phone_stage_gate_1_2_16")]] kernel phone_gate_staged_t phone_gate_staged<2,true,16>;
template [[host_name("phone_stage_gate_1_2_32")]] kernel phone_gate_staged_t phone_gate_staged<2,true,32>;
template [[host_name("phone_stage_gate_1_4_8")]] kernel phone_gate_staged_t phone_gate_staged<4,true,8>;
template [[host_name("phone_stage_gate_1_4_16")]] kernel phone_gate_staged_t phone_gate_staged<4,true,16>;
template [[host_name("phone_stage_gate_1_4_32")]] kernel phone_gate_staged_t phone_gate_staged<4,true,32>;
template [[host_name("phone_stage_gate_4_2_8")]] kernel phone_gate_staged_t phone_gate_staged<2,false,8>;
template [[host_name("phone_stage_gate_4_2_16")]] kernel phone_gate_staged_t phone_gate_staged<2,false,16>;
template [[host_name("phone_stage_gate_4_2_32")]] kernel phone_gate_staged_t phone_gate_staged<2,false,32>;
template [[host_name("phone_stage_gate_4_4_8")]] kernel phone_gate_staged_t phone_gate_staged<4,false,8>;
template [[host_name("phone_stage_gate_4_4_16")]] kernel phone_gate_staged_t phone_gate_staged<4,false,16>;
template [[host_name("phone_stage_gate_4_4_32")]] kernel phone_gate_staged_t phone_gate_staged<4,false,32>;
template<int R,bool SCALAR,bool ALIGNED=false,bool MANTISSA=false>
kernel void phone_gate_scatter(device const uchar *gate,device const float *x,device const uint *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    const uint row=(tile.x*(threads.x/32)+sg)*R;uint2 item;
    if constexpr(SCALAR){int id=int(map[tile.y]);item=uint2(id<0?UINT_MAX:(uint(id)|256),tile.y);}
    else item=((device const uint2 *)map)[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(!lane)for(int r=0;r<R;++r)out[tile.y*512+row+r]=0;return;}
    const ulong off=ulong(item.x&255)*s[1];
    if constexpr(SCALAR){phone_gate_group_calc<1,R,4,float4,false,!ALIGNED && !MANTISSA,ALIGNED,MANTISSA>(gate+off,up+off,x,out,s,item.y,row,lane);return;}
    switch(item.x>>8){
        case 1:phone_gate_group_calc<1,R,4,float4,false,!ALIGNED && !MANTISSA,ALIGNED,MANTISSA>(gate+off,up+off,x,out,s,item.y,row,lane);break;
        case 2:phone_gate_group_calc<2,R,4,float4,false,!ALIGNED && !MANTISSA,ALIGNED,MANTISSA>(gate+off,up+off,x,out,s,item.y,row,lane);break;
        case 3:phone_gate_group_calc<3,R,4,float4,false,!ALIGNED && !MANTISSA,ALIGNED,MANTISSA>(gate+off,up+off,x,out,s,item.y,row,lane);break;
        case 4:phone_gate_group_calc<4,R,4,float4,false,!ALIGNED && !MANTISSA,ALIGNED,MANTISSA>(gate+off,up+off,x,out,s,item.y,row,lane);break;
    }
}
typedef decltype(phone_gate_scatter<2,true>) phone_gate_scatter_t;
template [[host_name("phone_gate_bits_1_1")]] kernel phone_gate_scatter_t phone_gate_scatter<1,true,false,true>;
template [[host_name("phone_gate_bits_1_2")]] kernel phone_gate_scatter_t phone_gate_scatter<2,true,false,true>;
template [[host_name("phone_gate_bits_1_4")]] kernel phone_gate_scatter_t phone_gate_scatter<4,true,false,true>;
template [[host_name("phone_gate_bits_1_8")]] kernel phone_gate_scatter_t phone_gate_scatter<8,true,false,true>;
template [[host_name("phone_gate_bits_4_1")]] kernel phone_gate_scatter_t phone_gate_scatter<1,false,false,true>;
template [[host_name("phone_gate_bits_4_2")]] kernel phone_gate_scatter_t phone_gate_scatter<2,false,false,true>;
template [[host_name("phone_gate_bits_4_4")]] kernel phone_gate_scatter_t phone_gate_scatter<4,false,false,true>;
template [[host_name("phone_gate_bits_4_8")]] kernel phone_gate_scatter_t phone_gate_scatter<8,false,false,true>;
template [[host_name("phone_gate_words_1_1")]] kernel phone_gate_scatter_t phone_gate_scatter<1,true,true>;
template [[host_name("phone_gate_words_1_2")]] kernel phone_gate_scatter_t phone_gate_scatter<2,true,true>;
template [[host_name("phone_gate_words_1_4")]] kernel phone_gate_scatter_t phone_gate_scatter<4,true,true>;
template [[host_name("phone_gate_words_1_8")]] kernel phone_gate_scatter_t phone_gate_scatter<8,true,true>;
template [[host_name("phone_gate_words_4_1")]] kernel phone_gate_scatter_t phone_gate_scatter<1,false,true>;
template [[host_name("phone_gate_words_4_2")]] kernel phone_gate_scatter_t phone_gate_scatter<2,false,true>;
template [[host_name("phone_gate_words_4_4")]] kernel phone_gate_scatter_t phone_gate_scatter<4,false,true>;
template [[host_name("phone_gate_words_4_8")]] kernel phone_gate_scatter_t phone_gate_scatter<8,false,true>;
template [[host_name("phone_gate_scatter_1_1")]] kernel phone_gate_scatter_t phone_gate_scatter<1,true>;
template [[host_name("phone_gate_scatter_1_2")]] kernel phone_gate_scatter_t phone_gate_scatter<2,true>;
template [[host_name("phone_gate_scatter_1_4")]] kernel phone_gate_scatter_t phone_gate_scatter<4,true>;
template [[host_name("phone_gate_scatter_1_8")]] kernel phone_gate_scatter_t phone_gate_scatter<8,true>;
template [[host_name("phone_gate_scatter_4_1")]] kernel phone_gate_scatter_t phone_gate_scatter<1,false>;
template [[host_name("phone_gate_scatter_4_2")]] kernel phone_gate_scatter_t phone_gate_scatter<2,false>;
template [[host_name("phone_gate_scatter_4_4")]] kernel phone_gate_scatter_t phone_gate_scatter<4,false>;
template [[host_name("phone_gate_scatter_4_8")]] kernel phone_gate_scatter_t phone_gate_scatter<8,false>;
template<int WIDTH>
inline void phone_gate_single_subgroup(device const uchar *gate,device const uchar *up,device const float *x,
        device float *out,constant uint *s,uint route,uint base,ushort lane){
    const uint local=lane%WIDTH,row=base+lane/WIDTH,part=(local&1)*8;
    const uint xi=(route/8)*s[3]+((route%8)%s[5])*s[2];
    device const block_q4_0 *wg=(device const block_q4_0 *)(gate+row*s[0]);
    device const block_q4_0 *wu=(device const block_q4_0 *)(up+row*s[0]);
    float2 accum=0;
    for(uint k=local/2;k<64;k+=WIDTH/2){
        device const float *v=x+xi+32*k+part;
        float4 a=float4(v[0],v[2],v[4],v[6]),b=float4(v[1],v[3],v[5],v[7]);
        float4 c=float4(v[16],v[18],v[20],v[22]),d=float4(v[17],v[19],v[21],v[23]);
        const float center=dot(a+b+c+d,float4(-8.f));b/=256.f;c/=16.f;d/=4096.f;
        ushort4 g=ushort4(*(device const packed_ushort4 *)(wg[k].qs+part));
        ushort4 u=ushort4(*(device const packed_ushort4 *)(wu[k].qs+part));
        float2 prod=float2(center)+float2(dot(float4(g&15),a),dot(float4(u&15),a))
            +float2(dot(float4(g&3840),b),dot(float4(u&3840),b))
            +float2(dot(float4(g&240),c),dot(float4(u&240),c))
            +float2(dot(float4(g&61440),d),dot(float4(u&61440),d));
        accum=fma(float2(wg[k].d,wu[k].d),prod,accum);
    }
    FOR_UNROLL(int shift=WIDTH/2;shift>0;shift/=2)accum+=simd_shuffle_xor(accum,ushort(shift));
    if(!local)out[route*512+row]=accum.y*(accum.x/(1.f+exp(-accum.x)));
}

template<int N,int WIDTH>
inline void phone_warp_gate_calc(device const uchar *gate,device const uchar *up,device const float *x,
        device float *out,constant uint *s,uint routes,uint row,ushort lane){
    const uint local=lane%WIDTH,part=(local&1)*8;
    device const block_q4_0 *wg=(device const block_q4_0 *)(gate+row*s[0]);
    device const block_q4_0 *wu=(device const block_q4_0 *)(up+row*s[0]);
    uint route[N],xi[N];float2 accum[N];
    FOR_UNROLL(int n=0;n<N;++n){
        route[n]=(routes>>(6*n))&63;xi[n]=(route[n]/8)*s[3]+((route[n]%8)%s[5])*s[2];
        accum[n]=0;
    }
    for(uint k=local/2;k<64;k+=WIDTH/2){
        const uchar4 g0=uchar4(*(device const packed_uchar4 *)(wg[k].qs+part));
        const uchar4 g1=uchar4(*(device const packed_uchar4 *)(wg[k].qs+part+4));
        const uchar4 u0=uchar4(*(device const packed_uchar4 *)(wu[k].qs+part));
        const uchar4 u1=uchar4(*(device const packed_uchar4 *)(wu[k].qs+part+4));
        const float4 ga=float4(g0&15)-8,gb=float4(g1&15)-8,gc=float4(g0>>4)-8,gd=float4(g1>>4)-8;
        const float4 ua=float4(u0&15)-8,ub=float4(u1&15)-8,uc=float4(u0>>4)-8,ud=float4(u1>>4)-8;
        const float2 scales=float2(wg[k].d,wu[k].d);
        FOR_UNROLL(int n=0;n<N;++n){
            device const float4 *v=(device const float4 *)(x+xi[n]+32*k+part);
            float2 p=float2(dot(v[0],ga)+dot(v[4],gc),dot(v[0],ua)+dot(v[4],uc));
            p+=float2(dot(v[1],gb)+dot(v[5],gd),dot(v[1],ub)+dot(v[5],ud));
            accum[n]=fma(scales,p,accum[n]);
        }
    }
    FOR_UNROLL(int n=0;n<N;++n){
        FOR_UNROLL(int shift=WIDTH/2;shift;shift/=2)accum[n]+=simd_shuffle_xor(accum[n],ushort(shift));
        if(local==0)out[route[n]*512+row]=accum[n].y*(accum[n].x/(1.f+exp(-accum[n].x)));
    }
}
template<int WIDTH>
kernel void phone_warp_gate(device const uchar *w,device const float *x,device const uint2 *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    const uint2 item=map[tile.y];
    const uint row=(tile.x*(threads.x/32)+sg)*(32/WIDTH)+lane/WIDTH;
    if(!item.x)return;
    if(item.x==UINT_MAX){if(lane%WIDTH==0)out[tile.y*512+row]=0;return;}
    const ulong offset=ulong(item.x&255)*s[1];
    switch(item.x>>8){
        case 1:phone_warp_gate_calc<1,WIDTH>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 2:phone_warp_gate_calc<2,WIDTH>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 3:phone_warp_gate_calc<3,WIDTH>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 4:phone_warp_gate_calc<4,WIDTH>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
    }
}
typedef decltype(phone_warp_gate<8>) phone_warp_gate_t;
template [[host_name("phone_warp_gate_4")]] kernel phone_warp_gate_t phone_warp_gate<4>;
template [[host_name("phone_warp_gate_8")]] kernel phone_warp_gate_t phone_warp_gate<8>;
template [[host_name("phone_warp_gate_16")]] kernel phone_warp_gate_t phone_warp_gate<16>;
template [[host_name("phone_warp_gate_32")]] kernel phone_warp_gate_t phone_warp_gate<32>;
// For single-token routing, map several independent output rows to a SIMD
// group and broadcast the selected expert id across their lane subgroups.
template<int WIDTH>
kernel void phone_scalar_gate(device const uchar *gate, device const float *x, device const int *ids,
        device float *out, constant uint *s, device const uchar *up, uint3 tile [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        uint3 threads [[threads_per_threadgroup]]) {
    const uint row=(tile.x*(threads.x/32)+sg)*(32/WIDTH);
    const int id=ids[tile.y];
    if(id<0){
        if(lane%WIDTH==0)out[tile.y*512+row+lane/WIDTH]=0;
        return;
    }
    const ulong offset=ulong(id)*s[1];
    phone_gate_single_subgroup<WIDTH>(gate+offset,up+offset,x,out,s,tile.y,row,lane);
}
typedef decltype(phone_scalar_gate<8>) phone_scalar_gate_t;
template [[host_name("phone_scalar_gate_4")]] kernel phone_scalar_gate_t phone_scalar_gate<4>;
template [[host_name("phone_scalar_gate_8")]] kernel phone_scalar_gate_t phone_scalar_gate<8>;
template [[host_name("phone_scalar_gate_16")]] kernel phone_scalar_gate_t phone_scalar_gate<16>;
template [[host_name("phone_scalar_gate_32")]] kernel phone_scalar_gate_t phone_scalar_gate<32>;
template<int N,int MODE>
inline void phone_row_vector_gate_calc(device const uchar *g,device const uchar *u,device const float *x,device float *out,
        constant uint *s,uint ids,uint row,ushort lane){
    float4 sums[N]={};uint targets[N],offsets[N];
    for(ushort i=0;i<N;i++){uint id=(ids>>(6*i))&63;targets[i]=id*512+row;offsets[i]=(id/8)*s[3]+(id%8%s[5])*s[2];}
    for(uint k=lane/4;k<64;k+=8){
        const ushort part=(lane%4)*4;
        float4 lo[N],hi[N];for(ushort i=0;i<N;i++){const device float4 *v=(device const float4 *)(x+offsets[i]+32*k+part);lo[i]=v[0];hi[i]=v[4];}
        float4 wl[4],wh[4],scale;
        for(ushort j=0;j<4;j++){
            const device uchar *ptr=(j&1)?u:g;const device block_q4_0 &q=((device const block_q4_0*)(ptr+(row+j/2)*s[0]))[k];
            uchar4 bits=*(device const packed_uchar4*)(q.qs+part);scale[j]=float(q.d);
            if constexpr(MODE&1){
                wl[j]=as_type<float4>(uint4(bits&15)|0x4b000000u)-8388616.f;
                wh[j]=as_type<float4>(uint4(bits>>4)|0x4b000000u)-8388616.f;
            }else{wl[j]=float4(bits&15)-8;wh[j]=float4(bits>>4)-8;}
        }
        for(ushort i=0;i<N;i++){
            float4 v;for(ushort j=0;j<4;j++)v[j]=dot(wl[j],lo[i])+dot(wh[j],hi[i]);
            sums[i]=fma(scale,v,sums[i]);
        }
    }
    for(ushort i=0;i<N;i++){
        float4 total=simd_sum(sums[i]);
        if(!lane){float2 v=total.yw*(total.xz/(1.f+exp(-total.xz)));*(device float2*)(out+targets[i])=v;}
    }
}
kernel void phone_row_vector_gate_one(device const uchar *g,device const float *x,device const int *ids,device float *out,
        constant uint *s,device const uchar *u,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 size[[threads_per_threadgroup]]){
    const uint row=2*(tile.x*(size.x/32)+sg);
    const int expert=ids[tile.y];
    if(expert<0){if(!lane)*(device float2*)(out+tile.y*512+row)=float2(0);return;}
    ulong off=ulong(expert)*s[1];
    phone_row_vector_gate_calc<1,1>(g+off,u+off,x,out,s,tile.y,row,lane);
}
template<int R,int LANES=4,typename V=float4,int SINGLE_WIDTH=0>
kernel void phone_gate_group(device const uchar *w,device const float *x,device const uint2 *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=(tile.x*4+sg)*R;uint2 item=map[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(!lane)for(int r=0;r<R;r++)out[tile.y*512+row+r]=0;return;}
    ulong offset=ulong(item.x&255)*s[1];
    if(SINGLE_WIDTH && item.x>>8==1){
        if constexpr(SINGLE_WIDTH==-1)phone_row_vector_gate_calc<1,1>(w+offset,up+offset,x,out,s,item.y&63,row,lane);
        else phone_gate_single_subgroup<SINGLE_WIDTH?SINGLE_WIDTH:32>(w+offset,up+offset,x,out,s,item.y&63,row,lane);
        return;
    }
    switch(item.x>>8){
        case 1:phone_gate_group_calc<1,R,LANES,V>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 2:phone_gate_group_calc<2,R,LANES,V>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 3:phone_gate_group_calc<3,R,LANES,V>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 4:phone_gate_group_calc<4,R,LANES,V>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 5:phone_gate_group_calc<5,R,LANES,V>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
    }
}
template<int R>
kernel void phone_gate_packed(device const uchar *w,device const float4 *x,device const uint2 *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=(tile.x*4+sg)*R;uint2 item=map[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(!lane)for(int r=0;r<R;r++)out[tile.y*512+row+r]=0;return;}
    ulong offset=ulong(item.x&255)*s[1];
    switch(item.x>>8){
        case 1:phone_gate_packed_calc<1,R>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 2:phone_gate_packed_calc<2,R>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 3:phone_gate_packed_calc<3,R>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 4:phone_gate_packed_calc<4,R>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
        case 5:phone_gate_packed_calc<5,R>(w+offset,up+offset,x,out,s,item.y,row,lane);break;
    }
}
typedef decltype(phone_gate_packed<2>) phone_gate_packed_t;
template [[host_name("phone_gate_packed2")]] kernel phone_gate_packed_t phone_gate_packed<2>;
template [[host_name("phone_gate_packed4")]] kernel phone_gate_packed_t phone_gate_packed<4>;
typedef decltype(phone_gate_group<2>) phone_gate_group_t;
template [[host_name("phone_gate_vector_single_group")]] kernel phone_gate_group_t phone_gate_group<2,4,float4,-1>;
template [[host_name("phone_gate_f16_r2")]] kernel phone_gate_group_t phone_gate_group<2,4,half4>;
template [[host_name("phone_gate_f16_r4")]] kernel phone_gate_group_t phone_gate_group<4,4,half4>;
template [[host_name("phone_gate_single16")]] kernel phone_gate_group_t phone_gate_group<2,4,float4,16>;
template [[host_name("phone_gate_single8")]] kernel phone_gate_group_t phone_gate_group<4,4,float4,8>;
template [[host_name("phone_gate_l1_r2")]] kernel phone_gate_group_t phone_gate_group<2,1>;
template [[host_name("phone_gate_l2_r2")]] kernel phone_gate_group_t phone_gate_group<2,2>;
template [[host_name("phone_gate_l1_r4")]] kernel phone_gate_group_t phone_gate_group<4,1>;
template [[host_name("phone_gate_l2_r4")]] kernel phone_gate_group_t phone_gate_group<4,2>;
template [[host_name("phone_gate_group_2")]] kernel phone_gate_group_t phone_gate_group<2>;
template [[host_name("phone_gate_group_4")]] kernel phone_gate_group_t phone_gate_group<4>;
template<bool SPLIT_ROWS,bool SINGLE_VECTOR,int KPARTS=1,bool WORD_FRAG=false,bool SCALED_W=false>
kernel void phone_gate_mma(device const uchar *gate,device const float *x,device const uint2 *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    constexpr uint rows=SPLIT_ROWS?4:8;
    uint base=(tile.x*(4/KPARTS)+sg/KPARTS)*rows;uint2 item=map[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(lane<rows && sg%KPARTS==0)out[tile.y*512+base+lane]=0;return;}
    ulong off=ulong(item.x&255)*s[1];
    uint used=item.x>>8;
    if(SINGLE_VECTOR && used==1){
        for(uint r=0;r<rows;r+=2)phone_gate_group_calc<1,2>(gate+off,up+off,x,out,s,item.y,base+r,lane);
        return;
    }
    uint m=((lane/4)&4)+(lane/2)%4,n=((lane/4)&2)*2+(lane%2)*2;
    uint row=base+(SPLIT_ROWS?m%4:m);
    device const block_q4_0 *gw=(device const block_q4_0 *)((SPLIT_ROWS && m>=4?up:gate)+off+row*s[0]);
    device const block_q4_0 *uw=(device const block_q4_0 *)(up+off+row*s[0]);
    uint xi[2],dest[2];
    for(uint i=0;i<2;++i){
        uint j=(item.y>>(6*min(n+i,used-1)))&63;
        xi[i]=(j/8)*s[3]+((j%8)%s[5])*s[2];dest[i]=j*512+row;
    }
    float2 g=0,u=0;
    simdgroup_float8x8 gtotal=make_filled_simdgroup_matrix<float,8>(0.f),utotal=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint k=sg%KPARTS;k<64;k+=KPARTS){
        simdgroup_float8x8 ga=make_filled_simdgroup_matrix<float,8>(0.f),ua=make_filled_simdgroup_matrix<float,8>(0.f);
        if(WORD_FRAG){
            ushort2 gword=ushort2(*(device const packed_ushort2 *)(gw[k].qs+2*n));
            ushort2 uword=ushort2(0);
            if(!SPLIT_ROWS)uword=ushort2(*(device const packed_ushort2 *)(uw[k].qs+2*n));
            device const float2 *v0=(device const float2 *)(x+xi[0]+32*k+2*m);
            device const float2 *v1=(device const float2 *)(x+xi[1]+32*k+2*m);
            float2 av=v0[0],bv=v1[0],ah=v0[8]/16.f,bh=v1[8]/16.f;
            FOR_UNROLL(int z=0;z<4;++z){
                bool high=(z&1)!=0;
                float2 pair0=high?ah:av,pair1=high?bh:bv;
                simdgroup_float8x8 act;
                act.thread_elements()[0]=z>=2?pair0.y:pair0.x;
                act.thread_elements()[1]=z>=2?pair1.y:pair1.x;
                ushort mask=high?240:15;
                half center=high?1152.h:1032.h;
                ushort2 gq=z>=2?gword>>8:gword;
                half2 gv=as_type<half2>((gq&mask)|ushort2(0x6400))-center;
                simdgroup_half8x8 val;
                val.thread_elements()[0]=gv.x;val.thread_elements()[1]=gv.y;
                simdgroup_multiply_accumulate(ga,val,act,ga);
                if(!SPLIT_ROWS){
                    ushort2 uq=z>=2?uword>>8:uword;
                    half2 uv=as_type<half2>((uq&mask)|ushort2(0x6400))-center;
                    val.thread_elements()[0]=uv.x;val.thread_elements()[1]=uv.y;
                    simdgroup_multiply_accumulate(ua,val,act,ua);
                }
            }
        }else{
        FOR_UNROLL(int z=0;z<4;++z){
            simdgroup_float8x8 act;
            act.thread_elements()[0]=x[xi[0]+32*k+8*z+m];act.thread_elements()[1]=x[xi[1]+32*k+8*z+m];
            uint part=(8*z+n)%16;
            uchar2 a=uchar2(*(device const packed_uchar2 *)(gw[k].qs+part));
            half2 aq=half2(z<2?a&uchar2(15):a>>4)-half2(8);
            simdgroup_half8x8 q;q.thread_elements()[0]=aq.x;q.thread_elements()[1]=aq.y;
            if(SCALED_W){
                simdgroup_float8x8 val;
                val.thread_elements()[0]=float(aq.x)*float(gw[k].d);
                val.thread_elements()[1]=float(aq.y)*float(gw[k].d);
                simdgroup_multiply_accumulate(gtotal,val,act,gtotal);
            }else simdgroup_multiply_accumulate(ga,q,act,ga);
            if(!SPLIT_ROWS){
                uchar2 b=uchar2(*(device const packed_uchar2 *)(uw[k].qs+part));
                half2 bq=half2(z<2?b&uchar2(15):b>>4)-half2(8);
                q.thread_elements()[0]=bq.x;q.thread_elements()[1]=bq.y;
                if(SCALED_W){
                    simdgroup_float8x8 val;
                    val.thread_elements()[0]=float(bq.x)*float(uw[k].d);
                    val.thread_elements()[1]=float(bq.y)*float(uw[k].d);
                    simdgroup_multiply_accumulate(utotal,val,act,utotal);
                }else simdgroup_multiply_accumulate(ua,q,act,ua);
            }
        }
        }
        if(!SCALED_W)g=fma(float2(gw[k].d),float2(ga.thread_elements()[0],ga.thread_elements()[1]),g);
        if(!SCALED_W && !SPLIT_ROWS)u=fma(float2(uw[k].d),float2(ua.thread_elements()[0],ua.thread_elements()[1]),u);
    }
    if(SCALED_W){
        g=float2(gtotal.thread_elements()[0],gtotal.thread_elements()[1]);
        if(!SPLIT_ROWS)u=float2(utotal.thread_elements()[0],utotal.thread_elements()[1]);
    }
    if(KPARTS>1){
        threadgroup float2 gates[128],ups[128];
        gates[sg*32+lane]=g;
        if(!SPLIT_ROWS)ups[sg*32+lane]=u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg%KPARTS!=0)return;
        FOR_UNROLL(int p=1;p<KPARTS;++p){
            g+=gates[(sg+p)*32+lane];
            if(!SPLIT_ROWS)u+=ups[(sg+p)*32+lane];
        }
    }
    if(SPLIT_ROWS){u=simd_shuffle_xor(g,ushort(16));if(m>=4)return;}
    float2 value=u*(g/(1+exp(-g)));
    if(n<used)out[dest[0]]=value.x;
    if(n+1<used)out[dest[1]]=value.y;
}
typedef decltype(phone_gate_mma<true,false>) phone_gate_mma_t;
template [[host_name("phone_gate_scaled_4")]] kernel phone_gate_mma_t phone_gate_mma<true,false,1,false,true>;
template [[host_name("phone_gate_scaled_8")]] kernel phone_gate_mma_t phone_gate_mma<false,false,1,false,true>;
template [[host_name("phone_gate_scaled_14")]] kernel phone_gate_mma_t phone_gate_mma<true,true,1,false,true>;
template [[host_name("phone_gate_scaled_18")]] kernel phone_gate_mma_t phone_gate_mma<false,true,1,false,true>;
template [[host_name("phone_gate_scaled_24")]] kernel phone_gate_mma_t phone_gate_mma<true,false,2,false,true>;
template [[host_name("phone_gate_scaled_28")]] kernel phone_gate_mma_t phone_gate_mma<false,false,2,false,true>;
template [[host_name("phone_gate_scaled_44")]] kernel phone_gate_mma_t phone_gate_mma<true,false,4,false,true>;
template [[host_name("phone_gate_scaled_48")]] kernel phone_gate_mma_t phone_gate_mma<false,false,4,false,true>;
template [[host_name("phone_gate_word4_k2")]] kernel phone_gate_mma_t phone_gate_mma<true,false,2,true>;
template [[host_name("phone_gate_word8_k2")]] kernel phone_gate_mma_t phone_gate_mma<false,false,2,true>;
template [[host_name("phone_gate_word8_k4")]] kernel phone_gate_mma_t phone_gate_mma<false,false,4,true>;
template [[host_name("phone_gate_word8")]] kernel phone_gate_mma_t phone_gate_mma<false,false,1,true>;
template [[host_name("phone_gate_mma4_k2")]] kernel phone_gate_mma_t phone_gate_mma<true,false,2>;
template [[host_name("phone_gate_mma4_k4")]] kernel phone_gate_mma_t phone_gate_mma<true,false,4>;
template [[host_name("phone_gate_mma8_k2")]] kernel phone_gate_mma_t phone_gate_mma<false,false,2>;
template [[host_name("phone_gate_mma8_k4")]] kernel phone_gate_mma_t phone_gate_mma<false,false,4>;
template [[host_name("phone_gate_mma4")]] kernel phone_gate_mma_t phone_gate_mma<true,false>;
template [[host_name("phone_gate_mma8")]] kernel phone_gate_mma_t phone_gate_mma<false,false>;
template [[host_name("phone_gate_mma4_single")]] kernel phone_gate_mma_t phone_gate_mma<true,true>;
template [[host_name("phone_gate_mma8_single")]] kernel phone_gate_mma_t phone_gate_mma<false,true>;
template<int T>
kernel void phone_tile_head(device const uint *payload,device const half *scales,device const float *x,
                            device float *out,constant uint2 &cfg,uint tile[[threadgroup_position_in_grid]],
                            ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint pack=tile*4+sg, row=lane%8, part=lane/8;
    float sums[T]={};
    for(ushort b=0;b<64;++b){
        uint ix=pack*64+b;
        uchar4 q=as_type<uchar4>(payload[ix*32+lane]);
        float scale=float(scales[ix*8+row]);
        float4 lo=float4(q&uchar4(15))-8,hi=float4(q>>4)-8;
        for(ushort t=0;t<T;++t){
            device const float4 *v=(device const float4 *)(x+t*cfg.y+b*32+part*4);
            sums[t]=fma(scale,dot(lo,v[0])+dot(hi,v[4]),sums[t]);
        }
    }
    for(ushort t=0;t<T;++t){
        float v=sums[t];v+=simd_shuffle_xor(v,ushort(16));v+=simd_shuffle_xor(v,ushort(8));
        if(lane<8)out[t*cfg.x+pack*8+row]=v;
    }
}
typedef decltype(phone_tile_head<1>) phone_tile_head_t;
template [[host_name("phone_tile_head_1")]] kernel phone_tile_head_t phone_tile_head<1>;
template [[host_name("phone_tile_head_4")]] kernel phone_tile_head_t phone_tile_head<4>;
template [[host_name("phone_tile_head_5")]] kernel phone_tile_head_t phone_tile_head<5>;
kernel void phone_gdn_norm(device const float4 *q,device const float4 *k,device const float *v,
        device const float *gate,device const float *beta,device const float4 *history,device const float4 *z,
        device const float4 *gamma,device float4 *cell,device float4 *out,constant uint *cfg,constant float &eps,
        uint head[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint size[[threads_per_threadgroup]]){
    float4 key=k[(head%cfg[1])*cfg[3]+lane],query=q[(head%cfg[0])*cfg[2]+lane];
    float decay=exp(gate[head]),b=beta[head];
    threadgroup float y[128];
    for(uint row=sg;row<128;row+=size/32){
        uint offset=(head*128+row)*32+lane;
        float4 state=history[offset]*decay;
        float pred=0;for(ushort j=0;j<4;++j)pred+=state[j]*key[j];
        float delta=(v[head*cfg[4]+row]-simd_sum(pred))*b;
        state+=key*delta;cell[offset]=state;
        float part=0;for(ushort j=0;j<4;++j)part+=state[j]*query[j];
        float value=simd_sum(part)*(1.f/sqrt(128.f));if(!lane)y[row]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){
        float4 value=((threadgroup float4 *)y)[lane];
        float inv=rsqrt(simd_sum(dot(value,value))/128.f+eps);
        out[head*32+lane]=(value*inv)*gamma[lane]*(1.f/(1.f+exp(-z[head*32+lane])));
    }
}
kernel void phone_state_gate(device const float *x,device const float *g,device const float *w,device float *out,
                            constant uint *s,constant float &eps,uint2 tile[[threadgroup_position_in_grid]],
                            ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint h=tile.x*4+sg,t=tile.y;
    if(h>=s[4])return;
    float4 v=((device const float4 *)(x+h*s[0]+t*s[1]))[lane];
    float4 z=((device const float4 *)(g+h*s[2]+t*s[3]))[lane];
    float inv=rsqrt(simd_sum(dot(v,v))/128+eps);
    float4 result=(v*inv)*((device const float4 *)w)[lane]*(1.0f/(1.0f+exp(-z)));
    ((device float4 *)(out+(t*s[4]+h)*128))[lane]=result;
}
kernel void phone_top_routes(device const float *scores,device float *out,constant uint3 &shape,
                            constant float &eps,uint t[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    float local[8],chosen=0;uint selected=0;
    for(uint k=0;k<8;++k){uint id=k*32+lane;local[k]=id<shape.x?scores[t*shape.y+id]:-INFINITY;}
    for(uint r=0;r<8;++r){
        float best=-INFINITY;uint index=256;
        for(uint k=0;k<8;++k)if(local[k]>best){best=local[k];index=k*32+lane;}
        float maximum=simd_max(best);
        uint winner=simd_min(best==maximum?index:256u);
        if(lane==r){chosen=maximum;selected=winner;}
        if(index==winner)local[index/32]=-INFINITY;
    }
    float sum=simd_sum(chosen);
    if(lane<8){
        out[t*8+lane]=float(selected);
        out[(shape.z+t)*8+lane]=chosen/(eps>0?sum+eps:max(sum,6.103515625e-5f));
    }
}
kernel void phone_selected_routes(device const float *scores,device float *out,constant uint3 &shape,
                                 constant float &eps,uint t[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    device const float *row=scores+t*shape.y;
    uint id=lane<8?uint(row[128+lane]):0;
    float prob=lane<8?row[id]:0;
    float sum=simd_sum(prob);
    uint rank=0;
    for(ushort k=0;k<8;++k){
        float other=simd_shuffle(prob,k);
        uint slot=simd_shuffle(id,k);
        rank+=other>prob || (other==prob && slot<id);
    }
    if(lane<8){
        out[t*8+rank]=float(id);
        out[(shape.z+t)*8+rank]=prob/(eps>0?sum+eps:max(sum,6.103515625e-5f));
    }
}
kernel void phone_block_map(device const int *ids,device uint2 *map,constant uint *s,
                            ushort lane[[thread_index_in_threadgroup]]){
    threadgroup int picks[40];
    uint count=s[9]*8;
    if(lane<count)picks[lane]=ids[(lane/8)*s[5]+lane%8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane>=count)return;
    int id=picks[lane];
    uint mask=0;
    if(id>=0){
        for(uint t=0;t<s[9];++t){
            for(uint e=0;e<8;++e)if(picks[8*t+e]==id){
                if(8*t+e<lane){map[lane]=uint2(0,0);return;}
                mask|=(e+1)<<(4*t);break;
            }
        }
    }
    map[lane]=uint2(id,mask);
}
template<int R>
kernel void phone_block_dot(device const uchar *weights,device const float *x,device const uint2 *map,
                            device float *out,constant uint *s,uint2 tile[[threadgroup_position_in_grid]],
                            ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=(tile.x*4+sg)*R;
    uint2 item=map[tile.y];
    if(int(item.x)<0){if(lane==0)for(int r=0;r<R;++r)out[(tile.y/8)*s[7]+(tile.y%8)*s[6]+row+r]=0;return;}
    if(item.y==0)return;
    uint xin[5],dest[5],matches=0;
    for(uint t=0;t<s[9];++t){
        uint code=(item.y>>(4*t))&15;
        if(code){xin[matches]=t*s[4]+((code-1)%s[10])*s[3];dest[matches++]=t*s[7]+(code-1)*s[6]+row;}
    }
    device const uchar *bank=weights+ulong(item.x)*s[2]+row*s[1];
    uint part=(lane%4)*4;
    float sum[R][5]={};
    for(uint b=lane/4;b<s[0]/32;b+=8){
        float4 lo[5],hi[5];
        for(uint i=0;i<matches;++i){
            device const float4 *v=(device const float4 *)(x+xin[i]+32*b+part);
            lo[i]=v[0];hi[i]=v[4];
        }
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 *q=((device const block_q4_0 *)(bank+r*s[1]))+b;
            uchar4 z=uchar4(*((device const packed_uchar4 *)(q->qs+part)));
            float4 low=float4(z&uchar4(15))-8,high=float4(z>>4)-8;
            for(uint i=0;i<matches;++i)sum[r][i]=fma(float(q->d),dot(low,lo[i])+dot(high,hi[i]),sum[r][i]);
        }
    }
    for(uint i=0;i<matches;++i)for(int r=0;r<R;++r){
        float val=simd_sum(sum[r][i]);if(lane==0)out[dest[i]+r]=val;
    }
}
typedef decltype(phone_block_dot<2>) phone_block_dot_t;
template [[host_name("phone_block_dot_2")]] kernel phone_block_dot_t phone_block_dot<2>;
template [[host_name("phone_block_dot_4")]] kernel phone_block_dot_t phone_block_dot<4>;
kernel void phone_static_map(device const int *ids,device uint2 *map,constant uint *s,
        ushort lane[[thread_index_in_threadgroup]]){
    threadgroup int expert[40];const uint count=s[9]*8;
    if(lane<count)expert[lane]=ids[(lane/8)*s[5]+lane%8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane>=count)return;
    const int id=expert[lane];
    if(id<0){map[lane]=uint2(UINT_MAX,0);return;}
    uint packed=0,n=0;
    for(uint j=0;j<count;j++)if(expert[j]==id){
        if(j<lane){map[lane]=uint2(0);return;}
        packed|=j<<(6*n++);
    }
    map[lane]=uint2(uint(id)|(n<<8),packed);
}
template<int N,int R>
inline void phone_static_dot_impl(device const uchar *bank,device const float *x,device float *out,
        constant uint *s,uint packed,uint row,ushort lane){
    uint xi[N],yi[N];
    FOR_UNROLL(int i=0;i<N;++i){
        uint route=(packed>>(6*i))&63,t=route/8,rank=route%8;
        xi[i]=t*s[4]+(rank%s[10])*s[3];
        yi[i]=t*s[7]+rank*s[6]+row;
    }
    const uint part=4*(lane%4);
    float sums[R][N]={};
    for(uint b=lane/4;b<s[0]/32;b+=8){
        float4 al[N],ah[N];
        FOR_UNROLL(int i=0;i<N;++i){
            device const float4 *v=(device const float4 *)(x+xi[i]+32*b+part);
            al[i]=v[0];ah[i]=v[4];
        }
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 *q=((device const block_q4_0 *)(bank+(row+r)*s[1]))+b;
            uchar4 v=uchar4(*(device const packed_uchar4 *)(q->qs+part));
            float4 lo=float4(v&uchar4(15))-8,hi=float4(v>>4)-8;
            FOR_UNROLL(int i=0;i<N;++i)sums[r][i]=fma(float(q->d),dot(al[i],lo)+dot(ah[i],hi),sums[r][i]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r) FOR_UNROLL(int i=0;i<N;++i){
        float v=simd_sum(sums[r][i]);if(lane==0)out[yi[i]+r]=v;
    }
}
template<int T,bool SCALED,int MIN_MATRIX=1,bool SINGLE_DOT=false,bool WORD=false>
kernel void phone_matrix_group_impl(device const uchar *w,device const float *x,device const uint2 *map,
        device float *out,constant uint *s,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint2 item=map[tile.y];if(item.x==0)return;
    uint base=(tile.x*4+sg)*8*T;
    if(item.x==UINT_MAX){if(lane<8)for(int i=0;i<T;i++)out[(tile.y/8)*s[7]+(tile.y%8)*s[6]+base+lane+8*i]=0;return;}
    const uint m=((lane/4)&4)+(lane/2)%4,n=((lane/4)&2)*2+(lane%2)*2;
    uint row=base+m,used=item.x>>8;
    if(SINGLE_DOT && used==1 && s[0]==512){
        const uint route=item.y&63,t=route/8,rank=route%8;
        const uint part=8*(lane%2);
        device const float *v=x+t*s[4]+(rank%s[10])*s[3]+32*(lane/2)+part;
        float yl[16],sum=0;
        FOR_UNROLL(int j=0;j<8;j+=2){
            yl[j]=v[j];yl[j+1]=v[j+1]/256.f;yl[j+8]=v[j+16]/16.f;yl[j+9]=v[j+17]/4096.f;
            sum+=(v[j]+v[j+1])+(v[j+16]+v[j+17]);
        }
        device const uchar *bank=w+ulong(item.x&255)*s[2];
        FOR_UNROLL(int r=0;r<8*T;++r){
            device const block_q4_0 *q=(device const block_q4_0 *)(bank+(base+r)*s[1])+lane/2;
            float val=simd_sum(block_q_n_dot_y(q,sum,yl,part));
            if(!lane)out[t*s[7]+rank*s[6]+base+r]=val;
        }
        return;
    }
    if(MIN_MATRIX>1 && used<MIN_MATRIX){
        device const uchar *bank=w+ulong(item.x&255)*s[2];
        for(uint offset=0;offset<8*T;offset+=4){
            if(used==1)phone_static_dot_impl<1,4>(bank,x,out,s,item.y,base+offset,lane);
            else if(used==2)phone_static_dot_impl<2,4>(bank,x,out,s,item.y,base+offset,lane);
            else phone_static_dot_impl<3,4>(bank,x,out,s,item.y,base+offset,lane);
        }
        return;
    }
    device const uchar *weights=w+ulong(item.x&255)*s[2]+row*s[1];
    uint ix[2],dst[2];
    for(uint i=0;i<2;++i){
        uint col=min(n+i,used-1);uint route=(item.y>>(6*col))&63,t=route/8,rank=route%8;
        ix[i]=t*s[4]+(rank%s[10])*s[3];dst[i]=t*s[7]+rank*s[6]+row;
    }
    float2 acc[T]={};simdgroup_float8x8 full[T];
    FOR_UNROLL(int i=0;i<T;++i)full[i]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint k=0;k<s[0]/32;++k){
        simdgroup_float8x8 partial[T];float scales[T];
        FOR_UNROLL(int i=0;i<T;++i){
            partial[i]=make_filled_simdgroup_matrix<float,8>(0.f);
            scales[i]=float(((device const block_q4_0 *)(weights+i*8*s[1]))[k].d);
        }
        if(WORD){
            ushort2 packed[T];
            FOR_UNROLL(int t=0;t<T;++t){
                device const block_q4_0 &block=((device const block_q4_0 *)(weights+t*8*s[1]))[k];
                packed[t]=ushort2(*(device const packed_ushort2 *)(block.qs+2*n));
            }
            float2 lo[2],hi[2];
            FOR_UNROLL(int i=0;i<2;++i){
                device const float2 *v=(device const float2 *)(x+ix[i]+32*k+2*m);
                lo[i]=v[0];hi[i]=v[8]/16.f;
            }
            FOR_UNROLL(int z=0;z<4;++z){
                const bool high=z&1;
                float2 v0=high?hi[0]:lo[0],v1=high?hi[1]:lo[1];
                simdgroup_float8x8 b;
                b.thread_elements()[0]=z>=2?v0.y:v0.x;b.thread_elements()[1]=z>=2?v1.y:v1.x;
                FOR_UNROLL(int t=0;t<T;++t){
                    ushort2 q=z>=2?packed[t]>>8:packed[t];
                    half2 wq=as_type<half2>((q&ushort(high?240:15))|ushort2(0x6400))-half(high?1152:1032);
                    simdgroup_half8x8 a;a.thread_elements()[0]=wq.x;a.thread_elements()[1]=wq.y;
                    simdgroup_multiply_accumulate(partial[t],a,b,partial[t]);
                }
            }
        }else{
        FOR_UNROLL(int z=0;z<4;++z){
            simdgroup_float8x8 b;
            b.thread_elements()[0]=x[ix[0]+32*k+8*z+m];b.thread_elements()[1]=x[ix[1]+32*k+8*z+m];
            FOR_UNROLL(int i=0;i<T;++i){
                device const block_q4_0 &block=((device const block_q4_0 *)(weights+i*8*s[1]))[k];
                uchar2 packed=uchar2(*(device const packed_uchar2 *)(block.qs+(8*z+n)%16));
                half2 q=half2(z<2?packed&uchar2(15):packed>>4)-half2(8);
                if(SCALED){
                    simdgroup_float8x8 a;
                    a.thread_elements()[0]=float(q.x)*scales[i];a.thread_elements()[1]=float(q.y)*scales[i];
                    simdgroup_multiply_accumulate(full[i],a,b,full[i]);
                }else{
                    simdgroup_half8x8 a;
                    a.thread_elements()[0]=q.x;a.thread_elements()[1]=q.y;
                    simdgroup_multiply_accumulate(partial[i],a,b,partial[i]);
                }
            }
        }
        }
        if(!SCALED) FOR_UNROLL(int i=0;i<T;++i){
            float2 v=float2(partial[i].thread_elements()[0],partial[i].thread_elements()[1]);
            acc[i]=fma(float2(scales[i]),v,acc[i]);
        }
    }
    FOR_UNROLL(int i=0;i<T;++i){
        if(SCALED)acc[i]=float2(full[i].thread_elements()[0],full[i].thread_elements()[1]);
        if(n<used)out[dst[0]+8*i]=acc[i].x;if(n+1<used)out[dst[1]+8*i]=acc[i].y;
    }
}
template<int T,bool SCALED=false,bool EIGHT=false>
kernel void phone_dense_mma(device const block_q4_0 *w,device const float *x,device float *out,constant uint *s,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint m=((lane/4)&4)+(lane/2)%4,n=((lane/4)&2)*2+(lane%2)*2;
    uint row=(tile*4+sg)*8*T+m;
    uint a0=(EIGHT?n:min(n,s[3]-1))*s[1],a1=(EIGHT?n+1:min(n+1,s[3]-1))*s[1];
    float2 score[T]={};
    simdgroup_float8x8 full[T];
    if(SCALED)for(int t=0;t<T;++t)full[t]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint k=0;k<s[0];++k){
        simdgroup_float8x8 part[T];
        FOR_UNROLL(int t=0;t<T;++t)part[t]=make_filled_simdgroup_matrix<float,8>(0.f);
        FOR_UNROLL(int z=0;z<4;++z){
            simdgroup_float8x8 act;
            act.thread_elements()[0]=x[a0+32*k+8*z+m];
            act.thread_elements()[1]=x[a1+32*k+8*z+m];
            FOR_UNROLL(int t=0;t<T;++t){
                device const block_q4_0 &q=w[(row+8*t)*s[0]+k];
                uchar2 b=uchar2(*(device const packed_uchar2 *)(q.qs+(8*z+n)%16));
                half2 v=half2(z<2?b&uchar2(15):b>>4)-half2(8);
                if(SCALED){
                    simdgroup_float8x8 scaled;
                    scaled.thread_elements()[0]=float(v.x)*float(q.d);
                    scaled.thread_elements()[1]=float(v.y)*float(q.d);
                    simdgroup_multiply_accumulate(full[t],scaled,act,full[t]);
                }else{
                simdgroup_half8x8 weight;
                weight.thread_elements()[0]=v.x;weight.thread_elements()[1]=v.y;
                simdgroup_multiply_accumulate(part[t],weight,act,part[t]);
                }
            }
        }
        if(!SCALED) FOR_UNROLL(int t=0;t<T;++t){
            score[t]=fma(float2(w[(row+8*t)*s[0]+k].d),float2(part[t].thread_elements()[0],part[t].thread_elements()[1]),score[t]);
        }
    }
    FOR_UNROLL(int t=0;t<T;++t){
        if(SCALED)score[t]=float2(full[t].thread_elements()[0],full[t].thread_elements()[1]);
        if(EIGHT || n<s[3])out[n*s[2]+row+8*t]=score[t].x;
        if(EIGHT || n+1<s[3])out[(n+1)*s[2]+row+8*t]=score[t].y;
    }
}
typedef decltype(phone_dense_mma<1>) phone_dense_mma_t;
template [[host_name("phone_four_scaled8")]] kernel phone_dense_mma_t phone_dense_mma<1,true>;
template [[host_name("phone_four_scaled16")]] kernel phone_dense_mma_t phone_dense_mma<2,true>;
template [[host_name("phone_dense_mma8")]] kernel phone_dense_mma_t phone_dense_mma<1>;
template [[host_name("phone_dense_mma16")]] kernel phone_dense_mma_t phone_dense_mma<2>;
template [[host_name("phone_dense_exact_width8")]] kernel phone_dense_mma_t phone_dense_mma<2,false,true>;
typedef decltype(phone_matrix_group_impl<1,false>) phone_mma_group_t;
template [[host_name("phone_matrix_word1")]] kernel phone_mma_group_t phone_matrix_group_impl<1,false,1,false,true>;
template [[host_name("phone_matrix_word2")]] kernel phone_mma_group_t phone_matrix_group_impl<2,false,1,false,true>;
template [[host_name("phone_matrix_word4")]] kernel phone_mma_group_t phone_matrix_group_impl<4,false,1,false,true>;
template [[host_name("phone_matrix_single_dot")]] kernel phone_mma_group_t phone_matrix_group_impl<1,false,1,true>;
template [[host_name("phone_matrix_single_wide")]] kernel phone_mma_group_t phone_matrix_group_impl<2,false,1,true>;
template [[host_name("phone_matrix_wide_four")]] kernel phone_mma_group_t phone_matrix_group_impl<4,false>;
template [[host_name("phone_matrix_hybrid_3")]] kernel phone_mma_group_t phone_matrix_group_impl<1,false,3>;
template [[host_name("phone_matrix_hybrid_4")]] kernel phone_mma_group_t phone_matrix_group_impl<1,false,4>;
template [[host_name("phone_matrix_groups")]] kernel phone_mma_group_t phone_matrix_group_impl<1,false>;
template [[host_name("phone_matrix_groups_2")]] kernel phone_mma_group_t phone_matrix_group_impl<2,false>;
template [[host_name("phone_matrix_scaled")]] kernel phone_mma_group_t phone_matrix_group_impl<1,true>;
template [[host_name("phone_matrix_scaled_2")]] kernel phone_mma_group_t phone_matrix_group_impl<2,true>;
template<int N,int R>
kernel void phone_dense_block(device const uchar *w,device const float *x,device float *out,
        constant uint *s,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    constexpr uint positions=(8u<<6)|(16u<<12)|(24u<<18)|(32u<<24);
    phone_static_dot_impl<N,R>(w,x,out,s,positions,(tile*4+sg)*R,lane);
}

template<int ITEMS>
kernel void phone_vocab_top(device const float *logits,device uint *out,constant uint &count,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint list=tile*4+sg,begin=list*32*ITEMS+lane;
    if(list*32*ITEMS>=count)return;
    float scores[ITEMS];
    FOR_UNROLL(int i=0;i<ITEMS;++i)scores[i]=begin+32*i<count?logits[begin+32*i]:-INFINITY;
    uint live=(1u<<ITEMS)-1u,index=UINT_MAX;float top=-INFINITY;bool refresh=true;
    for(uint r=0;r<20;++r){
        if(refresh){
            index=UINT_MAX;top=-INFINITY;
            FOR_UNROLL(int i=0;i<ITEMS;++i){
                uint id=begin+32*i;
                if((live&(1u<<i)) && id<count && (scores[i]>top || (scores[i]==top && id<index))){index=id;top=scores[i];}
            }
        }
        float best=simd_max(top);uint winner=simd_min(top==best?index:UINT_MAX);
        if(!lane)out[20*list+r]=winner;
        refresh=winner==index && winner!=UINT_MAX;
        if(refresh)live&=~(1u<<((index-begin)/32));
    }
}
typedef decltype(phone_vocab_top<4>) phone_vocab_top_t;
template [[host_name("phone_vocab_top_4")]] kernel phone_vocab_top_t phone_vocab_top<4>;
template [[host_name("phone_vocab_top_8")]] kernel phone_vocab_top_t phone_vocab_top<8>;
template [[host_name("phone_vocab_top_16")]] kernel phone_vocab_top_t phone_vocab_top<16>;
// A tile outside the best twenty tile maxima cannot contain a top-twenty
// token. Token id resolves equal scores in both comparisons.
kernel void phone_indexed_attention_rows(device const int *top [[buffer(0)]],
        device const int *members [[buffer(1)]],device const int *tail [[buffer(2)]],
        device const half *visible [[buffer(3)]],device int *result [[buffer(4)]],
        constant uint *dims [[buffer(5)]],uint2 id [[thread_position_in_grid]]){
    uint j=id.x,t=id.y,slots=dims[0],budget=dims[2];
    if(j>=slots)return;
    int cell=-1;
    if(j<4*budget){
        int pool=top[t*budget+j/4];
        if(visible[t*dims[3]+pool]==0)cell=members[4*pool+j%4];
    }else if(j<4*budget+3)cell=tail[t*3+j-4*budget];
    if(cell>=int(dims[4]))cell=-1;
    result[t*slots+j]=cell;
    result[(dims[1]+t)*slots+j]=cell>=0?0:-100000;
}

kernel void phone_vocab_peaks(device const float *x,device uint *peaks,constant uint &size,
        uint group[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],
        ushort lane[[thread_index_in_simdgroup]]){
    uint tile=4*group+sg,base=256*tile+lane;
    if(tile*256>=size)return;
    uint id=UINT_MAX;float best=-INFINITY;
    FOR_UNROLL(uint i=0;i<8;i++){
        uint t=base+32*i;
        if(t<size){float v=x[t];if(v>best || (v==best && t<id)){best=v;id=t;}}
    }
    float peak=simd_max(best);uint winner=simd_min(peak==best?id:UINT_MAX);
    if(!lane)peaks[tile]=winner;
}
inline uint phone_vocab_sort_bin(float score,uint id,ushort lane){
    // Descending score, then ascending token id. Each lane keeps its sorted item.
    FOR_UNROLL(ushort size=2;size<=32;size<<=1){
        FOR_UNROLL(ushort gap=size/2;gap;gap>>=1){
            float v=simd_shuffle_xor(score,gap);uint j=simd_shuffle_xor(id,gap);
            bool before=v>score || (v==score && j<id);
            bool after=v<score || (v==score && j>id);
            bool take=(((lane&size)==0)==((lane&gap)==0))?before:after;
            if(take){score=v;id=j;}
        }
    }
    return id;
}
kernel void phone_vocab_peak_lists(device const float *x,device const uint *peaks,device uint *lists,
        constant uint &tiles,uint group[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    uint i=32*group+lane,id=i<tiles?peaks[i]:UINT_MAX;
    id=phone_vocab_sort_bin(id==UINT_MAX?-INFINITY:x[id],id,lane);
    if(lane<20)lists[20*group+lane]=id;
}
kernel void phone_vocab_collect_tiles(device const float *x,device uint *lists,constant uint &size,
        uint group[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup uint maxima[32];threadgroup float scores[32];
    for(uint j=sg;j<32;j+=8){
        uint base=(32*group+j)*256+lane;
        float best=-INFINITY;uint id=UINT_MAX;
        FOR_UNROLL(uint k=0;k<8;k++){
            uint t=base+32*k;if(t<size){
                float v=x[t];if(v>best || (v==best && t<id)){best=v;id=t;}
            }
        }
        float peak=simd_max(best);uint win=simd_min(peak==best?id:UINT_MAX);
        if(!lane){maxima[j]=win;scores[j]=peak;}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){uint id=phone_vocab_sort_bin(scores[lane],maxima[lane],lane);if(lane<20)lists[20*group+lane]=id;}
}
template<bool SPARSE>
kernel void phone_vocab_finish_tiles(device const float *x,device const uint *peak_lists,device uint *out,
        constant uint &size,ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup uint selected[20],ids[20][20],cutoff;
    uint tiles=(size+255)/256,groups=min((tiles+31)/32,32u);
    if(!sg){
        uint idx=0,id=lane<groups?peak_lists[20*lane]:UINT_MAX;
        for(uint r=0;r<20;r++){
            float score=id==UINT_MAX?-INFINITY:x[id],peak=simd_max(score);
            uint winner=simd_min(score==peak?id:UINT_MAX);
            if(!lane){selected[r]=winner/256;if(r==19)cutoff=winner;}
            if(id==winner && id!=UINT_MAX){idx++;id=idx<20?peak_lists[20*lane+idx]:UINT_MAX;}
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr(SPARSE){
        threadgroup uint sizes[8],shortlist[64];
        const uint offset=32*sg+lane,cut=cutoff;
        float lower=x[cut];uint mask=0;
        FOR_UNROLL(uint j=0;j<20;j++){
            uint id=selected[j]*256+offset;
            if(id<size){float v=x[id];if(v>lower || (v==lower && id<=cut))mask|=1u<<j;}
        }
        uint count=popcount(mask),local=simd_prefix_exclusive_sum(count),group_count=simd_sum(count);
        if(!lane)sizes[sg]=group_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base=0,total=0;FOR_UNROLL(uint i=0;i<8;i++){uint n=sizes[i];if(i<sg)base+=n;total+=n;}
        if(total<=64){
            for(uint bits=mask;bits;bits&=bits-1)shortlist[base+local++]=256*selected[ctz(bits)]+offset;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(total<=32){
                if(!sg){uint id=lane<total?shortlist[lane]:UINT_MAX;
                    id=phone_vocab_sort_bin(id==UINT_MAX?-INFINITY:x[id],id,lane);
                    if(lane<20)out[lane]=id;
                }
            }else{
                if(sg<2){uint i=32*sg+lane,id=i<total?shortlist[i]:UINT_MAX;
                    shortlist[i]=phone_vocab_sort_bin(id==UINT_MAX?-INFINITY:x[id],id,lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if(!sg){
                    uint id=shortlist[lane],other=shortlist[63-lane];
                    float v=x[id],b=other==UINT_MAX?-INFINITY:x[other];
                    if(b>v || (b==v && other<id)){id=other;v=b;}
                    FOR_UNROLL(ushort gap=16;gap;gap>>=1){
                        float z=simd_shuffle_xor(v,gap);uint j=simd_shuffle_xor(id,gap);
                        if(lane&gap?(z<v || (z==v && j>id)):(z>v || (z==v && j<id))){id=j;v=z;}
                    }
                    if(lane<20)out[lane]=id;
                }
            }
            return;
        }
    }
    for(uint list=sg;list<20;list+=8){
        uint base=256*selected[list]+lane,live=0;float a[8];
        FOR_UNROLL(uint j=0;j<8;j++){uint id=base+32*j;if(id<size){live|=1u<<j;a[j]=x[id];}else a[j]=-INFINITY;}
        for(uint r=0;r<20;r++){
            uint bestid=UINT_MAX;float best=-INFINITY;
            FOR_UNROLL(uint j=0;j<8;j++)if((live&(1u<<j)) && (a[j]>best || (a[j]==best && base+32*j<bestid))){best=a[j];bestid=base+32*j;}
            float peak=simd_max(best);uint win=simd_min(best==peak?bestid:UINT_MAX);
            if(!lane)ids[list][r]=win;
            if(bestid==win && win!=UINT_MAX)live&=~(1u<<((win-base)/32));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        uint idx=0,id=lane<20?ids[lane][0]:UINT_MAX;
        for(uint r=0;r<20;r++){
            float best=id==UINT_MAX?-INFINITY:x[id],peak=simd_max(best);
            uint win=simd_min(best==peak?id:UINT_MAX);if(!lane)out[r]=win;
            if(id==win && win!=UINT_MAX){idx++;id=idx<20?ids[lane][idx]:UINT_MAX;}
        }
    }
}
kernel void phone_dflash_collect_tiles(device const float *x,device uint *lists,constant uint &size,
        uint2 grid[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint group=grid.x;
    x+=size*grid.y;
    lists+=16*((size+8191)/8192)*grid.y;
    threadgroup uint maxima[32];threadgroup float scores[32];
    for(uint j=sg;j<32;j+=8){
        uint base=(32*group+j)*256+lane;
        float best=-INFINITY;uint id=UINT_MAX;
        FOR_UNROLL(uint k=0;k<8;k++){
            uint t=base+32*k;if(t<size){
                float v=x[t];if(v>best || (v==best && t<id)){best=v;id=t;}
            }
        }
        float peak=simd_max(best);uint win=simd_min(peak==best?id:UINT_MAX);
        if(!lane){maxima[j]=win;scores[j]=peak;}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){uint id=phone_vocab_sort_bin(scores[lane],maxima[lane],lane);if(lane<16)lists[16*group+lane]=id;}
}
kernel void phone_dflash_finish_tiles(device const float *x,device const uint *peak_lists,device uint *out,
        constant uint &size,uint2 grid[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    x+=size*grid.y;
    peak_lists+=16*((size+8191)/8192)*grid.y;
    out+=16*grid.y;
    threadgroup uint selected[16],ids[16][16];
    uint tiles=(size+255)/256,groups=min((tiles+31)/32,32u);
    if(!sg){
        uint idx=0,id=lane<groups?peak_lists[16*lane]:UINT_MAX;
        for(uint r=0;r<16;r++){
            float score=id==UINT_MAX?-INFINITY:x[id],peak=simd_max(score);
            uint winner=simd_min(score==peak?id:UINT_MAX);
            if(!lane)selected[r]=winner/256;
            if(id==winner && id!=UINT_MAX){idx++;id=idx<16?peak_lists[16*lane+idx]:UINT_MAX;}
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint list=sg;list<16;list+=8){
        uint base=256*selected[list]+lane,live=0;float a[8];
        FOR_UNROLL(uint j=0;j<8;j++){uint id=base+32*j;if(id<size){live|=1u<<j;a[j]=x[id];}else a[j]=-INFINITY;}
        for(uint r=0;r<16;r++){
            uint bestid=UINT_MAX;float best=-INFINITY;
            FOR_UNROLL(uint j=0;j<8;j++)if((live&(1u<<j)) && (a[j]>best || (a[j]==best && base+32*j<bestid))){best=a[j];bestid=base+32*j;}
            float peak=simd_max(best);uint win=simd_min(best==peak?bestid:UINT_MAX);
            if(!lane)ids[list][r]=win;
            if(bestid==win && win!=UINT_MAX)live&=~(1u<<((win-base)/32));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        uint idx=0,id=lane<16?ids[lane][0]:UINT_MAX;
        for(uint r=0;r<16;r++){
            float best=id==UINT_MAX?-INFINITY:x[id],peak=simd_max(best);
            uint win=simd_min(best==peak?id:UINT_MAX);if(!lane)out[r]=win;
            if(id==win && win!=UINT_MAX){idx++;id=idx<16?ids[lane][idx]:UINT_MAX;}
        }
    }
}
typedef decltype(phone_vocab_finish_tiles<false>) phone_vocab_finish_tiles_t;
template [[host_name("phone_vocab_finish_tiles")]] kernel phone_vocab_finish_tiles_t phone_vocab_finish_tiles<false>;
template [[host_name("phone_vocab_finish_sparse")]] kernel phone_vocab_finish_tiles_t phone_vocab_finish_tiles<true>;
kernel void phone_vocab_merge(device const float *logits,device const uint *lists,device uint *out,constant uint &count,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint group=tile*4+sg,list=32*group+lane;
    if(32*group>=count)return;
    uint pos=0,id=list<count?lists[20*list]:UINT_MAX;
    float score=id!=UINT_MAX?logits[id]:-INFINITY;
    for(uint r=0;r<20;++r){
        float best=simd_max(score);uint winner=simd_min(score==best?id:UINT_MAX);
        if(!lane)out[20*group+r]=winner;
        if(id==winner && winner!=UINT_MAX){
            ++pos;id=pos<20?lists[20*list+pos]:UINT_MAX;
            score=id!=UINT_MAX?logits[id]:-INFINITY;
        }
    }
}
template<typename T>
kernel void phone_qsa_pool(device const T *state,device const int4 *indices,device float4 *out,constant uint &stride,
        uint2 gid[[thread_position_in_grid]]){
    const int4 ids=indices[gid.y];uint pitch=stride/4;
    float4 v=float4(state[ids.x*pitch+gid.x]);
    v+=float4(state[ids.y*pitch+gid.x]);v+=float4(state[ids.z*pitch+gid.x]);v+=float4(state[ids.w*pitch+gid.x]);
    out[gid.y*32+gid.x]=v*0.25f;
}
template [[host_name("phone_qsa_pool_f32")]] kernel decltype(phone_qsa_pool<float4>) phone_qsa_pool<float4>;
template [[host_name("phone_qsa_pool_f16")]] kernel decltype(phone_qsa_pool<half4>) phone_qsa_pool<half4>;
template<typename T,bool STAGE=false,bool ROUND=false>
kernel void phone_qsa_pool_norm(device const T *state,device const int4 *indices,device float4 *out,
        constant uint &stride,device const float4 *weight,constant float &eps,uint2 gid[[thread_position_in_grid]]){
    const int4 ids=indices[gid.y];uint pitch=stride/4;
    float4 v=float4(state[ids.x*pitch+gid.x]);
    v+=float4(state[ids.y*pitch+gid.x]);v+=float4(state[ids.z*pitch+gid.x]);v+=float4(state[ids.w*pitch+gid.x]);
    v*=0.25f;
    threadgroup float4 averaged[STAGE?32:1];
    threadgroup float totals[STAGE?32:1];
    float sum;
    if constexpr(STAGE){
        averaged[gid.x]=v;totals[gid.x]=0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v=averaged[gid.x];sum=simd_sum(dot(v,v));
        if(!gid.x)totals[0]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum=simd_sum(totals[gid.x]);
    }else sum=simd_sum(dot(v,v));
    float scale=1.0f/sqrt(sum/128.f+eps);
    if constexpr(ROUND){
        volatile float4 normalized=v*scale;
        out[gid.y*32+gid.x]=float4(normalized)*weight[gid.x];
    }else out[gid.y*32+gid.x]=(v*scale)*weight[gid.x];
}
template [[host_name("phone_pool_norm_f16")]] kernel decltype(phone_qsa_pool_norm<half4>) phone_qsa_pool_norm<half4>;
template [[host_name("phone_pool_norm_f32")]] kernel decltype(phone_qsa_pool_norm<float4>) phone_qsa_pool_norm<float4>;
template [[host_name("phone_pool_rounded_f16")]] kernel decltype(phone_qsa_pool_norm<half4,false,true>) phone_qsa_pool_norm<half4,false,true>;
template [[host_name("phone_pool_rounded_f32")]] kernel decltype(phone_qsa_pool_norm<float4,false,true>) phone_qsa_pool_norm<float4,false,true>;
template [[host_name("phone_pool_stage_f16")]] kernel decltype(phone_qsa_pool_norm<half4,true>) phone_qsa_pool_norm<half4,true>;
template [[host_name("phone_pool_stage_f32")]] kernel decltype(phone_qsa_pool_norm<float4,true>) phone_qsa_pool_norm<float4,true>;
// Each pool has a distinct representative. Its source and destination
// occupy disjoint halves of the same persistent index-cache rows.
kernel void phone_pool_cache(device const half4 *state,device const int4 *indices,device const float4 *gamma,
        device const float4 *angles,device const long *reps,device half4 *dst,constant uint4 &cfg,
        constant float &eps,uint row[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    const int4 ids=indices[row];
    float4 v=float4(state[ids.x*cfg.x+lane])+float4(state[ids.y*cfg.x+lane]);
    v+=float4(state[ids.z*cfg.x+lane]);v+=float4(state[ids.w*cfg.x+lane]);v*=.25f;
    const float scale=1.f/sqrt(simd_sum(dot(v,v))/128.f+eps);
    volatile float4 normalized=v*scale;
    const float4 y=float4(normalized)*gamma[lane];
    const ushort half_width=cfg.w/2;
    const bool rotate=lane>=cfg.z && lane<cfg.z+cfg.w;
    const ushort offset=rotate?lane-cfg.z:0,first=cfg.z+(offset%half_width);
    const float4 a=simd_shuffle(y,first),b=simd_shuffle(y,ushort(first+half_width));
    float4 z=y;
    if(rotate){
        float4 cs=angles[32*row+first],sn=angles[32*row+first+half_width];
        z=offset<half_width?a*cs-b*sn:a*sn+b*cs;
    }
    dst[reps[row]*cfg.y+lane]=half4(z);
}
kernel void phone_gqa_strided_gate(device const float4 *x,device const float4 *gate,device float4 *out,
        constant uint *s,uint2 id[[thread_position_in_grid]]){
    uint i=id.x,t=id.y;
    if(i>=s[0]*s[1])return;
    uint p=t*s[0]*s[1]+i;
    out[p]=x[p]*(1.f/(1.f+exp(-gate[t*s[3]+(i/s[0])*s[2]+i%s[0]])));
}
template<int N,int R>
kernel void phone_gqa_qkv(device const uchar *q,device const uchar *k,device const uchar *v,
        device const float *x,device float *out,constant uint *s,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],uint threads[[threads_per_threadgroup]]){
    const uint row=(tile*(threads/32)+sg)*R,qr=s[7],kr=s[18];
    uint plane=row<qr?0:row<qr+kr?1:2;
    uint base=plane==0?0:plane==1?qr:qr+kr;
    constexpr uint positions=(8u<<6)|(16u<<12)|(24u<<18);
    phone_static_dot_impl<N,R>(plane==0?q:plane==1?k:v,x,out+N*base,s+plane*11,positions,row-base,lane);
}
template [[host_name("phone_gqa_qkv_1_1")]] kernel decltype(phone_gqa_qkv<1,1>) phone_gqa_qkv<1,1>;
template [[host_name("phone_gqa_qkv_1_2")]] kernel decltype(phone_gqa_qkv<1,2>) phone_gqa_qkv<1,2>;
template [[host_name("phone_gqa_qkv_1_4")]] kernel decltype(phone_gqa_qkv<1,4>) phone_gqa_qkv<1,4>;
template [[host_name("phone_gqa_qkv_4_1")]] kernel decltype(phone_gqa_qkv<4,1>) phone_gqa_qkv<4,1>;
template [[host_name("phone_gqa_qkv_4_2")]] kernel decltype(phone_gqa_qkv<4,2>) phone_gqa_qkv<4,2>;
template [[host_name("phone_gqa_qkv_4_4")]] kernel decltype(phone_gqa_qkv<4,4>) phone_gqa_qkv<4,4>;
template<typename V,int N>
kernel void phone_prepare_interleave(device const float *x,device V *packed,constant uint *s,uint item[[thread_position_in_grid]]){
    const uint block=item/4,part=item%4;
    if(block>=s[0])return;
    V total=0;
    for(uint j=0;j<8;++j){
        const uint k=block*32+part*4+j/2+16*(j%2);
        V v;
        if constexpr(N==1)v=x[k];
        else v=V(x[k],x[s[1]+k],x[2*s[1]+k],x[3*s[1]+k]);
        packed[block*36+j*4+part]=v;
        total+=v;
    }
    packed[block*36+32+part]=-8.f*total;
}
template<typename V,int N,int R>
kernel void phone_dense_interleave(device const block_q4_0 *weights,device const V *a,device float *out,
        constant uint *s,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort simd[[simdgroup_index_in_threadgroup]],uint threads[[threads_per_threadgroup]]){
    const uint first_row=(tile*(threads/32)+simd)*R,part=lane%4;
    V acc[R]={};
    for(uint block=lane/4;block<s[0];block+=8){
        V x[8];
        FOR_UNROLL(int j=0;j<8;++j)x[j]=a[block*36+j*4+part];
        const V center=a[block*36+32+part];
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &q=weights[(first_row+r)*s[0]+block];
            uchar4 values=uchar4(*(device const packed_uchar4 *)(q.qs+part*4));
            V dot=center;
            FOR_UNROLL(int j=0;j<4;++j){
                dot=fma(V(float(values[j]&15)),x[2*j],dot);
                dot=fma(V(float(values[j]>>4)),x[2*j+1],dot);
            }
            acc[r]=fma(V(float(q.d)),dot,acc[r]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){
        V v=simd_sum(acc[r]);
        if(!lane){
            if constexpr(N==1)out[first_row+r]=v;
            else FOR_UNROLL(int t=0;t<N;++t)out[t*s[2]+first_row+r]=v[t];
        }
    }
}
template [[host_name("phone_prepare_interleave_1")]] kernel decltype(phone_prepare_interleave<float,1>) phone_prepare_interleave<float,1>;
template [[host_name("phone_dense_interleave_1_1")]] kernel decltype(phone_dense_interleave<float,1,1>) phone_dense_interleave<float,1,1>;
template [[host_name("phone_dense_interleave_1_2")]] kernel decltype(phone_dense_interleave<float,1,2>) phone_dense_interleave<float,1,2>;
template [[host_name("phone_dense_interleave_1_4")]] kernel decltype(phone_dense_interleave<float,1,4>) phone_dense_interleave<float,1,4>;
template [[host_name("phone_prepare_interleave_4")]] kernel decltype(phone_prepare_interleave<float4,4>) phone_prepare_interleave<float4,4>;
template [[host_name("phone_dense_interleave_4_1")]] kernel decltype(phone_dense_interleave<float4,4,1>) phone_dense_interleave<float4,4,1>;
template [[host_name("phone_dense_interleave_4_2")]] kernel decltype(phone_dense_interleave<float4,4,2>) phone_dense_interleave<float4,4,2>;
template [[host_name("phone_dense_interleave_4_4")]] kernel decltype(phone_dense_interleave<float4,4,4>) phone_dense_interleave<float4,4,4>;
inline float phone_scatter_four(float4 acc,ushort lane){
    const float2 keep=(lane&16)?acc.zw:acc.xy,pass=(lane&16)?acc.xy:acc.zw;
    const float2 pair=keep+simd_shuffle_xor(pass,ushort(16));
    float val=((lane&8)?pair.y:pair.x)+simd_shuffle_xor((lane&8)?pair.x:pair.y,ushort(8));
    val+=simd_shuffle_xor(val,ushort(4));val+=simd_shuffle_xor(val,ushort(2));val+=simd_shuffle_xor(val,ushort(1));
    return val;
}
template<int N,int R>
kernel void phone_word_pairs(device const uint *weights,device const float4 *x,device float *out,constant uint *s,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint threads[[threads_per_threadgroup]]){
    const uint row=(tile*(threads/32)+sg)*R,part=lane%4;float4 acc[R]={};
    for(uint base=0;base<s[0];base+=8){
        const uint k=base+lane/4;float4 lo[N],hi[N];
        FOR_UNROLL(int t=0;t<N;++t){lo[t]=x[t*s[1]+k*8+part];hi[t]=x[t*s[1]+k*8+part+4];}
        FOR_UNROLL(int r=0;r<R;++r){
            const device uint *pair=weights+9*((row+r)*(s[0]/2)+base/2+lane/8);
            float scale;uchar4 bits=phone_paired_nibbles(pair,lane,scale);
            float4 a=float4(bits&15)-8,b=float4(bits>>4)-8;
            FOR_UNROLL(int t=0;t<N;++t)acc[r][t]=fma(scale,dot(a,lo[t])+dot(b,hi[t]),acc[r][t]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){
        if constexpr(N==4){
            float v=phone_scatter_four(acc[r],lane);if(!(lane&7))out[(lane/8)*s[2]+row+r]=v;
        }else{float v=simd_sum(acc[r].x);if(!lane)out[row+r]=v;}
    }
}
typedef decltype(phone_word_pairs<4,2>) phone_word_pairs_t;
template [[host_name("phone_word_pairs_1_1")]] kernel phone_word_pairs_t phone_word_pairs<1,1>;
template [[host_name("phone_word_pairs_1_2")]] kernel phone_word_pairs_t phone_word_pairs<1,2>;
template [[host_name("phone_word_pairs_1_4")]] kernel phone_word_pairs_t phone_word_pairs<1,4>;
template [[host_name("phone_word_pairs_1_8")]] kernel phone_word_pairs_t phone_word_pairs<1,8>;
template [[host_name("phone_word_pairs_4_1")]] kernel phone_word_pairs_t phone_word_pairs<4,1>;
template [[host_name("phone_word_pairs_4_2")]] kernel phone_word_pairs_t phone_word_pairs<4,2>;
template [[host_name("phone_word_pairs_4_4")]] kernel phone_word_pairs_t phone_word_pairs<4,4>;
template [[host_name("phone_word_pairs_4_8")]] kernel phone_word_pairs_t phone_word_pairs<4,8>;
template<int R>
inline void phone_scatter_projection(device const block_q4_0 *weights,device const float4 *x,device float *out,
        uint blocks,uint input_stride,uint output_stride,uint row,ushort lane){
    const uint part=lane%4;float4 acc[R]={};
    for(uint k=lane/4;k<blocks;k+=8){
        float4 lo[4],hi[4];
        FOR_UNROLL(int t=0;t<4;++t){lo[t]=x[t*input_stride+8*k+part];hi[t]=x[t*input_stride+8*k+part+4];}
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 &q=weights[(row+r)*blocks+k];
            const uchar4 z=uchar4(*(device const packed_uchar4 *)(q.qs+part*4));
            const float4 a=float4(z&15)-8,b=float4(z>>4)-8;
            FOR_UNROLL(int t=0;t<4;++t)acc[r][t]=fma(float(q.d),dot(a,lo[t])+dot(b,hi[t]),acc[r][t]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){float v=phone_scatter_four(acc[r],lane);if(!(lane&7))out[(lane/8)*output_stride+row+r]=v;}
}
template<int R>
kernel void phone_dense_scatter(device const block_q4_0 *weights,device const float4 *x,device float *out,
        constant uint *s,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint groupsize[[threads_per_threadgroup]]){
    const uint row=(tile*(groupsize/32)+sg)*R;
    phone_scatter_projection<R>(weights,x,out,s[0],s[1],s[2],row,lane);
}
template<int R>
kernel void phone_qkv_scatter(device const block_q4_0 *qkv,device const block_q4_0 *gate,device const float4 *x,
        device float *out,constant uint *s,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint groupsize[[threads_per_threadgroup]]){
    const uint row=(tile*(groupsize/32)+sg)*R, boundary=s[11];
    const bool second=row>=boundary;
    phone_scatter_projection<R>(second?gate:qkv,x,second?out+boundary:out,s[0]/32,s[4]/4,s[7],second?row-boundary:row,lane);
}
typedef decltype(phone_qkv_scatter<1>) phone_qkv_scatter_t;
template [[host_name("phone_qkv_scatter_1")]] kernel phone_qkv_scatter_t phone_qkv_scatter<1>;
template [[host_name("phone_qkv_scatter_2")]] kernel phone_qkv_scatter_t phone_qkv_scatter<2>;
template [[host_name("phone_qkv_scatter_4")]] kernel phone_qkv_scatter_t phone_qkv_scatter<4>;
template [[host_name("phone_qkv_scatter_8")]] kernel phone_qkv_scatter_t phone_qkv_scatter<8>;
typedef decltype(phone_dense_scatter<2>) phone_dense_scatter_t;
template [[host_name("phone_dense_scatter_1")]] kernel phone_dense_scatter_t phone_dense_scatter<1>;
template [[host_name("phone_dense_scatter_2")]] kernel phone_dense_scatter_t phone_dense_scatter<2>;
template [[host_name("phone_dense_scatter_4")]] kernel phone_dense_scatter_t phone_dense_scatter<4>;
template [[host_name("phone_dense_scatter_8")]] kernel phone_dense_scatter_t phone_dense_scatter<8>;
// Each SIMD group contracts eight independent 32-weight blocks for four
// output coordinates. Decode assigns those coordinates to adjacent channels,
// while width four assigns them to four actual token positions.
template<int NT,int R>
kernel void phone_token_stripe(device const block_q4_0 *w,device const float4 *input,device float *out,
        constant uint *s,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint threads[[threads_per_threadgroup]]){
    const uint coord=lane%4,column=lane/4,row0=(tile*(threads/32)+sg)*R*(NT==1?4:1);
    const uint pos=NT==4?coord:0;
    input+=pos*s[1];float accum[R]={};
    for(uint k=column;k<s[0];k+=8){
        float4 lo[4],hi[4];
        FOR_UNROLL(ushort j=0;j<4;++j){lo[j]=input[8*k+j];hi[j]=input[8*k+4+j];}
        FOR_UNROLL(ushort r=0;r<R;++r){
            const uint row=row0+(NT==1?4*r+coord:r);
            const device block_q4_0 &q=w[row*s[0]+k];
            float partial=0;
            FOR_UNROLL(ushort j=0;j<4;++j){
                uchar4 bytes=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
                partial+=dot(lo[j],float4(bytes&15)-8)+dot(hi[j],float4(bytes>>4)-8);
            }
            accum[r]=fma(float(q.d),partial,accum[r]);
        }
    }
    FOR_UNROLL(ushort r=0;r<R;++r){
        float a=accum[r];
        a+=simd_shuffle_xor(a,ushort(16));a+=simd_shuffle_xor(a,ushort(8));a+=simd_shuffle_xor(a,ushort(4));
        if(column==0)out[pos*s[2]+row0+(NT==1?4*r+coord:r)]=a;
    }
}
typedef decltype(phone_token_stripe<4,1>) phone_token_stripe_t;
template [[host_name("phone_token_stripe_1_1")]] kernel phone_token_stripe_t phone_token_stripe<1,1>;
template [[host_name("phone_token_stripe_1_2")]] kernel phone_token_stripe_t phone_token_stripe<1,2>;
template [[host_name("phone_token_stripe_1_4")]] kernel phone_token_stripe_t phone_token_stripe<1,4>;
template [[host_name("phone_token_stripe_1_8")]] kernel phone_token_stripe_t phone_token_stripe<1,8>;
template [[host_name("phone_token_stripe_4_1")]] kernel phone_token_stripe_t phone_token_stripe<4,1>;
template [[host_name("phone_token_stripe_4_2")]] kernel phone_token_stripe_t phone_token_stripe<4,2>;
template [[host_name("phone_token_stripe_4_4")]] kernel phone_token_stripe_t phone_token_stripe<4,4>;
template [[host_name("phone_token_stripe_4_8")]] kernel phone_token_stripe_t phone_token_stripe<4,8>;
template<int N,int R>
kernel void phone_target_head(device const uchar *weights, device const float *input, device float *out,
        constant uint *shape, uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    constexpr uint positions=(8u<<6)|(16u<<12)|(24u<<18);
    uint row=(group*(threads/32)+simd)*R;
    phone_static_dot_impl<N,R>(weights,input,out,shape,positions,row,lane);
}
typedef decltype(phone_target_head<1,1>) phone_target_head_t;
template [[host_name("phone_target_head_1_1")]] kernel phone_target_head_t phone_target_head<1,1>;
template [[host_name("phone_target_head_1_2")]] kernel phone_target_head_t phone_target_head<1,2>;
template [[host_name("phone_target_head_1_4")]] kernel phone_target_head_t phone_target_head<1,4>;
template [[host_name("phone_target_head_1_8")]] kernel phone_target_head_t phone_target_head<1,8>;
template [[host_name("phone_target_head_4_1")]] kernel phone_target_head_t phone_target_head<4,1>;
template [[host_name("phone_target_head_4_2")]] kernel phone_target_head_t phone_target_head<4,2>;
template [[host_name("phone_target_head_4_4")]] kernel phone_target_head_t phone_target_head<4,4>;
template [[host_name("phone_target_head_4_8")]] kernel phone_target_head_t phone_target_head<4,8>;
typedef decltype(phone_dense_block<1,2>) phone_dense_block_t;
template [[host_name("phone_dense_block_2")]] kernel phone_dense_block_t phone_dense_block<2,2>;
template [[host_name("phone_dense_block_1")]] kernel phone_dense_block_t phone_dense_block<1,2>;
template [[host_name("phone_dense_block_3")]] kernel phone_dense_block_t phone_dense_block<3,2>;
template [[host_name("phone_dense_block_4")]] kernel phone_dense_block_t phone_dense_block<4,2>;
template [[host_name("phone_dense_block_5")]] kernel phone_dense_block_t phone_dense_block<5,2>;
template<int R>
kernel void phone_static_dot(device const uchar *w,device const float *x,device const uint2 *map,
        device float *out,constant uint *s,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint2 item=map[tile.y];const uint row=(tile.x*4+sg)*R;
    if(item.x==0)return;
    if(item.x==UINT_MAX){if(!lane)for(int r=0;r<R;++r)out[(tile.y/8)*s[7]+(tile.y%8)*s[6]+row+r]=0;return;}
    device const uchar *bank=w+ulong(item.x&255)*s[2];
    switch(item.x>>8){
        case 1:phone_static_dot_impl<1,R>(bank,x,out,s,item.y,row,lane);break;
        case 2:phone_static_dot_impl<2,R>(bank,x,out,s,item.y,row,lane);break;
        case 3:phone_static_dot_impl<3,R>(bank,x,out,s,item.y,row,lane);break;
        case 4:phone_static_dot_impl<4,R>(bank,x,out,s,item.y,row,lane);break;
        case 5:phone_static_dot_impl<5,R>(bank,x,out,s,item.y,row,lane);break;
    }
}
typedef decltype(phone_static_dot<2>) phone_static_t;
template [[host_name("phone_static_2")]] kernel phone_static_t phone_static_dot<2>;
template [[host_name("phone_static_4")]] kernel phone_static_t phone_static_dot<4>;

template<ushort N,ushort W,ushort R,bool BIT>
inline void ordered_down_work(device const uchar *bank,device const float *x,device float *out,
        constant uint *s,uint packed,uint row,ushort lane){
    constexpr ushort parts=32/W;
    const ushort first=(lane%W)*parts;
    uint src[N],dst[N];
    for(ushort t=0;t<N;t++){
        const uint route=(packed>>(t*6))&63;
        src[t]=(route/8)*s[4]+((route%8)%s[10])*s[3];
        dst[t]=(route/8)*s[7]+(route%8)*s[6]+row;
    }
    float sums[R][N][parts]={};
    for(ushort stripe=0;stripe<2;stripe++){
        const uint k=first/4+stripe*8, offset=(first%4)*4;
        for(ushort r=0;r<R;r++){
            const device block_q4_0 &q=((const device block_q4_0*)(bank+(row+r)*s[1]))[k];
            const ushort4 qlo=*(device const packed_ushort4*)(q.qs+offset);
            ushort4 qhi=0;
            if constexpr(W==8)qhi=*(device const packed_ushort4*)(q.qs+8);
            for(ushort h=0;h<parts;h++){
                const uchar4 z=as_type<uchar4>((h<2?qlo:qhi).xy);
                const uchar4 u=h%2?as_type<uchar4>((h<2?qlo:qhi).zw):z;
                float4 lo,hi;
                if constexpr(BIT){lo=as_type<float4>(uint4(u&15)|0x4b000000u)-8388616.f;hi=as_type<float4>(uint4(u>>4)|0x4b000000u)-8388616.f;}
                else{lo=float4(u&15)-8;hi=float4(u>>4)-8;}
                for(ushort t=0;t<N;t++){
                    const device float4 *v=(device const float4*)(x+src[t]+32*k+offset+4*h);
                    sums[r][t][h]=fma(float(q.d),dot(v[0],lo)+dot(v[4],hi),sums[r][t][h]);
                }
            }
        }
    }
    for(ushort t=0;t<N;t++)for(ushort r=0;r<R;r++){
        volatile float vals[parts];
        for(ushort h=0;h<parts;h++)vals[h]=sums[r][t][h];
        volatile float pair0=vals[0]+vals[1];float val=pair0;
        if constexpr(parts==4){volatile float pair1=vals[2]+vals[3];val=pair0+pair1;}
        for(ushort gap=1;gap<W;gap*=2)val+=simd_shuffle_xor(val,gap);
        if(lane%W==0)out[dst[t]+r]=val;
    }
}
template<ushort W,ushort R,bool BIT>
kernel void ordered_down(device const uchar *w,device const float *x,device const uint2 *map,device float *out,
        constant uint *s,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 size[[threads_per_threadgroup]]){
    uint2 item=map[tile.y];if(!item.x)return;
    const uint row=((tile.x*(size.x/32)+sg)*(32/W)+lane/W)*R;
    if(item.x==UINT_MAX){if(lane%W==0)for(ushort r=0;r<R;++r)out[(tile.y/8)*s[7]+(tile.y%8)*s[6]+row+r]=0;return;}
    device const uchar *bank=w+ulong(item.x&255)*s[2];
    switch(item.x>>8){
        case 1:ordered_down_work<1,W,R,BIT>(bank,x,out,s,item.y,row,lane);break;
        case 2:ordered_down_work<2,W,R,BIT>(bank,x,out,s,item.y,row,lane);break;
        case 3:ordered_down_work<3,W,R,BIT>(bank,x,out,s,item.y,row,lane);break;
        case 4:ordered_down_work<4,W,R,BIT>(bank,x,out,s,item.y,row,lane);break;
    }
}
typedef decltype(ordered_down<8,1,true>) ordered_down_t;
template [[host_name("phone_q4_ordered_down")]] kernel ordered_down_t ordered_down<8,1,true>;

// Each pair of SIMD lanes consumes a complete 32-weight block. For K=512
// the sixteen lane pairs cover K in one pass with no inner block loop.
template<int N, int R>
inline void phone_down512_calc(device const uchar *bank, device const float *input, device float *out,
        constant uint *s, uint packed, uint row, ushort lane) {
    const uint block=lane/2, part=8*(lane%2);
    float4 a[N], b[N], c[N], d[N];
    uint dest[N];
    FOR_UNROLL(int i=0;i<N;++i) {
        const uint route=(packed>>(6*i))&63, t=route/8, rank=route%8;
        const device float4 *v=(const device float4 *)(input+t*s[4]+(rank%s[10])*s[3]+32*block+part);
        a[i]=v[0]; b[i]=v[1]; c[i]=v[4]; d[i]=v[5];
        dest[i]=t*s[7]+rank*s[6]+row;
    }
    FOR_UNROLL(int r=0;r<R;++r) {
        const device block_q4_0 *q=((const device block_q4_0 *)(bank+(row+r)*s[1]))+block;
        const device packed_uchar4 *qs=(const device packed_uchar4 *)(q->qs+part);
        const uchar4 l=uchar4(qs[0]), h=uchar4(qs[1]);
        const float4 l0=float4(l&15)-8, h0=float4(h&15)-8, l1=float4(l>>4)-8, h1=float4(h>>4)-8;
        FOR_UNROLL(int i=0;i<N;++i) {
            const float sum=simd_sum(float(q->d)*((dot(a[i],l0)+dot(c[i],l1))+(dot(b[i],h0)+dot(d[i],h1))));
            if(!lane) out[dest[i]+r]=sum;
        }
    }
}
template<int R>
kernel void phone_down512(device const uchar *w, device const float *x, device const uint2 *map,
        device float *out, constant uint *s, uint2 tile [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        uint2 threads [[threads_per_threadgroup]]) {
    const uint2 item=map[tile.y];
    const uint row=(tile.x*(threads.x/32)+sg)*R;
    if(!item.x) return;
    if(item.x==UINT_MAX) {
        if(!lane) for(int r=0;r<R;++r) out[(tile.y/8)*s[7]+(tile.y%8)*s[6]+row+r]=0;
        return;
    }
    device const uchar *bank=w+ulong(item.x&255)*s[2];
    switch(item.x>>8) {
        case 1: phone_down512_calc<1,R>(bank,x,out,s,item.y,row,lane); break;
        case 2: phone_down512_calc<2,R>(bank,x,out,s,item.y,row,lane); break;
        case 3: phone_down512_calc<3,R>(bank,x,out,s,item.y,row,lane); break;
        case 4: phone_down512_calc<4,R>(bank,x,out,s,item.y,row,lane); break;
    }
}
template<int N,int R>
inline void phone_resident_down_calc(device const uchar *bank,device const float4 *x,device float *out,constant uint *s,
        uint packed,uint first,ushort lane){
    const uint row=lane%8,part=lane/8;uint xi[N],yi[N];
    FOR_UNROLL(int t=0;t<N;++t){
        const uint route=N==1?packed:((packed>>(6*t))&63),pos=route/8,rank=route%8;
        xi[t]=(pos*s[2]+(rank%s[6])*s[1])/4;yi[t]=pos*s[5]+rank*s[4]+8*first+row;
    }
    float acc[R][N]={};
    FOR_UNROLL(int k=0;k<16;++k){
        float4 a[N],b[N];FOR_UNROLL(int t=0;t<N;++t){a[t]=x[xi[t]+8*k+part];b[t]=x[xi[t]+8*k+part+4];}
        FOR_UNROLL(int r=0;r<R;++r){
            device const uchar *tile=bank+(s[7]?k*256+first+r:(first+r)*16+k)*144;
            const uchar4 q=((device const uchar4 *)tile)[4*row+part];
            const float4 l=float4(q&15)-8,h=float4(q>>4)-8;
            const float scale=float(((device const half *)(tile+128))[row]);
            FOR_UNROLL(int t=0;t<N;++t)acc[r][t]=fma(scale,dot(a[t],l)+dot(b[t],h),acc[r][t]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r)FOR_UNROLL(int t=0;t<N;++t){
        float a=acc[r][t];a+=simd_shuffle_xor(a,ushort(16));a+=simd_shuffle_xor(a,ushort(8));
        if(part==0)out[yi[t]+8*r]=a;
    }
}
template<bool GROUPED,int R>
kernel void phone_resident_down(device const uchar *w,device const float4 *x,device const uint *map,device float *out,
        constant uint *s,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    const uint first=(tile.x*(threads.x/32)+sg)*R;
    uint2 item;
    if constexpr(GROUPED)item=((device const uint2 *)map)[tile.y];
    else{int id=int(map[(tile.y/8)*s[3]+tile.y%8]);item=uint2(id<0?UINT_MAX:uint(id)|256,tile.y);}
    if(item.x==0)return;
    if(item.x==UINT_MAX){if(lane<8)for(int r=0;r<R;++r)out[(tile.y/8)*s[5]+(tile.y%8)*s[4]+8*(first+r)+lane]=0;return;}
    device const uchar *bank=w+ulong(item.x&255)*s[0];
    if constexpr(!GROUPED){phone_resident_down_calc<1,R>(bank,x,out,s,item.y,first,lane);return;}
    switch(item.x>>8){
        case 1:phone_resident_down_calc<1,R>(bank,x,out,s,item.y,first,lane);break;
        case 2:phone_resident_down_calc<2,R>(bank,x,out,s,item.y,first,lane);break;
        case 3:phone_resident_down_calc<3,R>(bank,x,out,s,item.y,first,lane);break;
        case 4:phone_resident_down_calc<4,R>(bank,x,out,s,item.y,first,lane);break;
    }
}
typedef decltype(phone_resident_down<true,1>) phone_resident_down_t;
template [[host_name("phone_resident_down_0_1")]] kernel phone_resident_down_t phone_resident_down<false,1>;
template [[host_name("phone_resident_down_0_2")]] kernel phone_resident_down_t phone_resident_down<false,2>;
template [[host_name("phone_resident_down_0_4")]] kernel phone_resident_down_t phone_resident_down<false,4>;
template [[host_name("phone_resident_down_1_1")]] kernel phone_resident_down_t phone_resident_down<true,1>;
template [[host_name("phone_resident_down_1_2")]] kernel phone_resident_down_t phone_resident_down<true,2>;
template [[host_name("phone_resident_down_1_4")]] kernel phone_resident_down_t phone_resident_down<true,4>;
template<int N,int WIDTH,bool SIGNED=false>
inline void phone_warp_down_calc(device const uchar *bank,device const float *input,device float *out,
        constant uint *s,uint routes,uint row,ushort lane,device const float *gain=nullptr){
    const uint local=lane%WIDTH,part=(local&1)*8;
    const device block_q4_0 *weights=(const device block_q4_0 *)(bank+row*s[1]);
    uint input_base[N],dest[N];float acc[N];
    FOR_UNROLL(int n=0;n<N;++n){
        const uint route=(routes>>(n*6))&63,t=route/8,rank=route%8;
        input_base[n]=t*s[4]+(rank%s[10])*s[3];dest[n]=t*s[7]+rank*s[6]+row;acc[n]=0;
    }
    FOR_UNROLL(uint chunk=0;chunk<32/WIDTH;++chunk){
        const uint k=chunk*(WIDTH/2)+local/2;
        const device packed_uchar4 *qs=(const device packed_uchar4 *)(weights[k].qs+part);
        const uchar4 l=uchar4(qs[0]),h=uchar4(qs[1]);
        float4 a,b,c,d;float scale=float(weights[k].d);
        if constexpr(SIGNED){
            a=float4(as_type<char4>((l<<4)^uchar4(128)));
            b=float4(as_type<char4>((h<<4)^uchar4(128)));
            c=float4(as_type<char4>((l&uchar4(240))^uchar4(128)));
            d=float4(as_type<char4>((h&uchar4(240))^uchar4(128)));
            scale*=0.0625f;
        }else{a=float4(l&15)-8;b=float4(h&15)-8;c=float4(l>>4)-8;d=float4(h>>4)-8;}
        FOR_UNROLL(int n=0;n<N;++n){
            const device float4 *v=(const device float4 *)(input+input_base[n]+32*k+part);
            acc[n]=fma(scale,(dot(v[0],a)+dot(v[4],c))+(dot(v[1],b)+dot(v[5],d)),acc[n]);
        }
    }
    FOR_UNROLL(int n=0;n<N;++n){
        FOR_UNROLL(int shift=WIDTH/2;shift;shift/=2)acc[n]+=simd_shuffle_xor(acc[n],ushort(shift));
        if(!local)out[dest[n]]=gain ? acc[n]*gain[n] : acc[n];
    }
}
template<int N,int WIDTH,int R,bool WORD=false>
inline void phone_down_strip_calc(device const uchar *bank,device const float *input,device float *out,
        constant uint *s,uint routes,uint row,ushort lane){
    const uint local=lane%WIDTH,part=(local&1)*8;
    uint input_base[N],dest[N];float acc[R][N]={};
    FOR_UNROLL(int n=0;n<N;++n){
        const uint route=(routes>>(n*6))&63,t=route/8,rank=route%8;
        input_base[n]=t*s[4]+(rank%s[10])*s[3];dest[n]=t*s[7]+rank*s[6]+row;
    }
    FOR_UNROLL(uint chunk=0;chunk<32/WIDTH;++chunk){
        const uint k=chunk*(WIDTH/2)+local/2;float4 a[N],b[N],c[N],d[N];
        FOR_UNROLL(int n=0;n<N;++n){
            const device float4 *v=(const device float4 *)(input+input_base[n]+32*k+part);
            a[n]=v[0];b[n]=v[1];c[n]=v[4];d[n]=v[5];
        }
        FOR_UNROLL(int r=0;r<R;++r){
            const device block_q4_0 &q=((const device block_q4_0 *)(bank+(row+r)*s[1]))[k];
            float4 w0,w1,w2,w3;
            if constexpr(WORD){
                const ushort4 hw=*(const device packed_ushort4 *)(q.qs+part);
                const uchar4 l=as_type<uchar4>(hw.xy),h=as_type<uchar4>(hw.zw);
                w0=as_type<float4>(uint4(l&15)|0x4b000000u)-8388616.f;w1=as_type<float4>(uint4(h&15)|0x4b000000u)-8388616.f;
                w2=as_type<float4>(uint4(l>>4)|0x4b000000u)-8388616.f;w3=as_type<float4>(uint4(h>>4)|0x4b000000u)-8388616.f;
            }else{
                const device packed_uchar4 *qs=(const device packed_uchar4 *)(q.qs+part);
                const uchar4 l=uchar4(qs[0]),h=uchar4(qs[1]);
                w0=float4(l&15)-8;w1=float4(h&15)-8;w2=float4(l>>4)-8;w3=float4(h>>4)-8;
            }
            FOR_UNROLL(int n=0;n<N;++n)acc[r][n]=fma(float(q.d),(dot(a[n],w0)+dot(c[n],w2))+(dot(b[n],w1)+dot(d[n],w3)),acc[r][n]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r)FOR_UNROLL(int n=0;n<N;++n){
        float sum=acc[r][n];FOR_UNROLL(int shift=WIDTH/2;shift;shift/=2)sum+=simd_shuffle_xor(sum,ushort(shift));
        if(!local)out[dest[n]+r]=sum;
    }
}
kernel void phone_row_pack_down(device const uchar *w,device const float *x,device const uint *ids,
    device float *out,constant uint *s,uint2 tile[[threadgroup_position_in_grid]],
    ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]],uint2 threads[[threads_per_threadgroup]]){
    constexpr ushort R=2;using pack=float2;
    const uint local=lane%16,row=((tile.x*(threads.x/32)+sg)*2+lane/16)*R;
    const int id=int(ids[tile.y]);const uint slot=tile.y;
    if(id<0){if(!local)*((device pack*)(out+slot*s[6]+row))=pack(0);return;}
    const device uchar *bank=w+ulong(id)*s[2]+row*s[1];
    pack acc=0;
    for(ushort chunk=0;chunk<2;chunk++){
        uint k=8*chunk+local/2,part=(local&1)*8;
        const device float4 *src=(device const float4*)(x+(slot%s[10])*s[3]+32*k+part);
        float4 a=src[0],b=src[1],c=src[4],d=src[5];
        pack val,scales;
        for(ushort r=0;r<R;r++){
            const device block_q4_0 &q=((device const block_q4_0*)(bank+r*s[1]))[k];
            uchar4 l,h;
            l=*(device const packed_uchar4*)(q.qs+part);h=*(device const packed_uchar4*)(q.qs+part+4);
            float4 w0=float4(l&15)-8,w1=float4(h&15)-8,w2=float4(l>>4)-8,w3=float4(h>>4)-8;
            float v=(dot(a,w0)+dot(c,w2))+(dot(b,w1)+dot(d,w3));
            val[r]=v;scales[r]=float(q.d);
        }
        acc=fma(scales,val,acc);
    }
    for(ushort offset=8;offset;offset/=2)acc+=simd_shuffle_xor(acc,offset);
    if(!local)*(device pack*)(out+slot*s[6]+row)=acc;
}
template<int WIDTH,int R,bool SCALAR,bool REORDER=false,bool WORD=false,bool FIVE=false>
kernel void phone_down_strip(device const uchar *w,device const float *x,device const uint *map,device float *out,
        constant uint *s,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]],constant uint &stripe,uint2 grid[[threadgroups_per_grid]]){
    if constexpr(REORDER){
        uint flat=tile.x+tile.y*grid.x;
        tile=uint2((flat/(stripe*grid.y))*stripe+flat%stripe,(flat/stripe)%grid.y);
    }
    const uint row=((tile.x*(threads.x/32)+sg)*(32/WIDTH)+lane/WIDTH)*R;
    uint2 item;
    if constexpr(SCALAR){int id=int(map[tile.y]);item=uint2(id<0?UINT_MAX:(uint(id)|256),tile.y);}
    else item=((device const uint2 *)map)[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(lane%WIDTH==0)for(int r=0;r<R;++r)out[(tile.y/8)*s[7]+(tile.y%8)*s[6]+row+r]=0;return;}
    const device uchar *bank=w+ulong(item.x&255)*s[2];
    if constexpr(SCALAR){phone_down_strip_calc<1,WIDTH,R,WORD>(bank,x,out,s,item.y,row,lane);return;}
    switch(item.x>>8){
        case 1:phone_down_strip_calc<1,WIDTH,R,WORD>(bank,x,out,s,item.y,row,lane);break;
        case 2:phone_down_strip_calc<2,WIDTH,R,WORD>(bank,x,out,s,item.y,row,lane);break;
        case 3:phone_down_strip_calc<3,WIDTH,R,WORD>(bank,x,out,s,item.y,row,lane);break;
        case 4:phone_down_strip_calc<4,WIDTH,R,WORD>(bank,x,out,s,item.y,row,lane);break;
        case 5:if constexpr(FIVE)phone_down_strip_calc<5,WIDTH,R,WORD>(bank,x,out,s,item.y,row,lane);break;
    }
}
typedef decltype(phone_down_strip<8,2,true>) phone_down_strip_t;
template [[host_name("phone_word_pair_strip_1")]] kernel phone_down_strip_t phone_down_strip<16,2,true,false,true>;
template [[host_name("phone_word_strip_1")]] kernel phone_down_strip_t phone_down_strip<16,4,true,false,true>;
template [[host_name("phone_ordered_strip_1")]] kernel phone_down_strip_t phone_down_strip<16,2,true,true>;
template [[host_name("phone_ordered_strip_4")]] kernel phone_down_strip_t phone_down_strip<16,2,false,true>;
template [[host_name("phone_down_strip_1_8_2")]] kernel phone_down_strip_t phone_down_strip<8,2,true>;
template [[host_name("phone_down_strip_1_8_4")]] kernel phone_down_strip_t phone_down_strip<8,4,true>;
template [[host_name("phone_down_strip_1_16_2")]] kernel phone_down_strip_t phone_down_strip<16,2,true>;
template [[host_name("phone_down_strip_1_16_4")]] kernel phone_down_strip_t phone_down_strip<16,4,true>;
template [[host_name("phone_down_strip_1_32_2")]] kernel phone_down_strip_t phone_down_strip<32,2,true>;
template [[host_name("phone_down_strip_1_32_4")]] kernel phone_down_strip_t phone_down_strip<32,4,true>;
template [[host_name("phone_down_strip_4_8_2")]] kernel phone_down_strip_t phone_down_strip<8,2,false>;
template [[host_name("phone_down_strip_4_8_4")]] kernel phone_down_strip_t phone_down_strip<8,4,false>;
template [[host_name("phone_down_strip_4_16_2")]] kernel phone_down_strip_t phone_down_strip<16,2,false>;
template [[host_name("phone_down_strip_4_16_4")]] kernel phone_down_strip_t phone_down_strip<16,4,false>;
template [[host_name("phone_down_strip_4_32_2")]] kernel phone_down_strip_t phone_down_strip<32,2,false>;
template [[host_name("phone_down_strip_4_32_4")]] kernel phone_down_strip_t phone_down_strip<32,4,false>;
// Five-position verify blocks: an expert can repeat at all five positions. Separate instances keep
// the five-repeat path from raising register allocation in the four-position kernels.
template [[host_name("phone_down_strip_5_8_2")]] kernel phone_down_strip_t phone_down_strip<8,2,false,false,false,true>;
template [[host_name("phone_down_strip_5_16_2")]] kernel phone_down_strip_t phone_down_strip<16,2,false,false,false,true>;
template [[host_name("phone_down_strip_5_16_4")]] kernel phone_down_strip_t phone_down_strip<16,4,false,false,false,true>;
template [[host_name("phone_down_strip_5_32_2")]] kernel phone_down_strip_t phone_down_strip<32,2,false,false,false,true>;
template<int WIDTH,bool SCALAR,bool SIGNED=false>
kernel void phone_warp_down(device const uchar *w,device const float *x,device const uint *map,device float *out,
        constant uint *s,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    const uint row=(tile.x*(threads.x/32)+sg)*(32/WIDTH)+lane/WIDTH;
    uint2 item;
    if(SCALAR){
        int id=int(map[tile.y]);item=uint2(id<0?UINT_MAX:(uint(id)|256),tile.y);
    }else item=((device const uint2 *)map)[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(lane%WIDTH==0)out[(tile.y/8)*s[7]+(tile.y%8)*s[6]+row]=0;return;}
    const device uchar *bank=w+ulong(item.x&255)*s[2];
    if(SCALAR){phone_warp_down_calc<1,WIDTH,SIGNED>(bank,x,out,s,item.y,row,lane);return;}
    switch(item.x>>8){
        case 1:phone_warp_down_calc<1,WIDTH,SIGNED>(bank,x,out,s,item.y,row,lane);break;
        case 2:phone_warp_down_calc<2,WIDTH,SIGNED>(bank,x,out,s,item.y,row,lane);break;
        case 3:phone_warp_down_calc<3,WIDTH,SIGNED>(bank,x,out,s,item.y,row,lane);break;
        case 4:phone_warp_down_calc<4,WIDTH,SIGNED>(bank,x,out,s,item.y,row,lane);break;
    }
}
typedef decltype(phone_warp_down<8,false>) phone_warp_down_t;
template [[host_name("phone_warp_down_1_4")]] kernel phone_warp_down_t phone_warp_down<4,true>;
template [[host_name("phone_warp_down_1_8")]] kernel phone_warp_down_t phone_warp_down<8,true>;
template [[host_name("phone_warp_down_1_16")]] kernel phone_warp_down_t phone_warp_down<16,true>;
template [[host_name("phone_warp_down_1_32")]] kernel phone_warp_down_t phone_warp_down<32,true>;
template [[host_name("phone_warp_down_4_4")]] kernel phone_warp_down_t phone_warp_down<4,false>;
template [[host_name("phone_warp_down_4_8")]] kernel phone_warp_down_t phone_warp_down<8,false>;
template [[host_name("phone_warp_down_4_16")]] kernel phone_warp_down_t phone_warp_down<16,false>;
template [[host_name("phone_warp_down_4_32")]] kernel phone_warp_down_t phone_warp_down<32,false>;
template [[host_name("phone_signed_down_1_4")]] kernel phone_warp_down_t phone_warp_down<4,true,true>;
template [[host_name("phone_signed_down_1_8")]] kernel phone_warp_down_t phone_warp_down<8,true,true>;
template [[host_name("phone_signed_down_1_16")]] kernel phone_warp_down_t phone_warp_down<16,true,true>;
template [[host_name("phone_signed_down_1_32")]] kernel phone_warp_down_t phone_warp_down<32,true,true>;
template [[host_name("phone_signed_down_4_4")]] kernel phone_warp_down_t phone_warp_down<4,false,true>;
template [[host_name("phone_signed_down_4_8")]] kernel phone_warp_down_t phone_warp_down<8,false,true>;
template [[host_name("phone_signed_down_4_16")]] kernel phone_warp_down_t phone_warp_down<16,false,true>;
template [[host_name("phone_signed_down_4_32")]] kernel phone_warp_down_t phone_warp_down<32,false,true>;
typedef decltype(phone_down512<1>) phone_down512_t;
template [[host_name("phone_down512_1")]] kernel phone_down512_t phone_down512<1>;
template [[host_name("phone_down512_2")]] kernel phone_down512_t phone_down512<2>;
template [[host_name("phone_down512_4")]] kernel phone_down512_t phone_down512<4>;
template [[host_name("phone_down512_8")]] kernel phone_down512_t phone_down512<8>;
kernel void phone_pair_map(device const int *ids,device uint2 *map,constant uint *s,
        ushort lane[[thread_index_in_threadgroup]]){
    threadgroup int picks[40];const uint count=s[9]*8;
    if(lane<count)picks[lane]=ids[(lane/8)*s[5]+lane%8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane>=count)return;
    int id=picks[lane];uint prior=0,next=UINT_MAX;
    if(id>=0){
        for(uint j=0;j<lane;++j)prior+=picks[j]==id;
        for(uint j=lane+1;j<count;++j)if(picks[j]==id){next=j;break;}
    }
    map[lane]=uint2(uint(id),prior&1?UINT_MAX-1:next);
}
template<int R,bool across=false,bool mapped=false>
kernel void phone_expert_pair(device const uchar *w, device const float *x, device const int *ids,
                              device float *out, constant uint *s, uint3 tile[[threadgroup_position_in_grid]],
                              ushort lane[[thread_index_in_simdgroup]], ushort sg[[simdgroup_index_in_threadgroup]]) {
    const uint row=(tile.x*4+sg)*R, t=tile.z, rank=tile.y;
    const uint2 item=mapped?((device const uint2 *)ids)[8*t+rank]:uint2(0,0);
    const int id=mapped?int(item.x):ids[t*s[5]+rank];
    device float *here=out+t*s[7]+rank*s[6]+row;
    if(id<0){if(lane==0)for(int r=0;r<R;++r)here[r]=0;return;}
    uint neighbor=t^1u;
    ushort other=8;
    bool paired=false;
    if(mapped){
        if(item.y==UINT_MAX-1)return;
        paired=item.y!=UINT_MAX;neighbor=paired?item.y/8:t;other=paired?item.y%8:rank;
    }else if(across){
        const ushort cursor=ushort(8*t+rank),steps=ushort(8*s[9]);
        ushort before=0,next=64;
        for(ushort i=lane;i<steps;i+=32){
            if(ids[(i/8)*s[5]+(i%8)]!=id)continue;
            before+=i<cursor;
            if(i>cursor)next=min(next,i);
        }
        if(simd_sum(before)&1)return;
        next=simd_min(next);
        paired=next<steps;
        neighbor=next/8;
        other=next%8;
    }else{
        if(neighbor<s[9]){
            ushort candidate=(lane<8 && ids[neighbor*s[5]+lane]==id)?lane:ushort(8);
            other=simd_min(candidate);
        }
        paired=other<8;
        if(paired && (t&1u))return;
    }
    device const float *a=x+t*s[4]+(rank%s[10])*s[3];
    device const float *b=paired?x+neighbor*s[4]+(other%s[10])*s[3]:a;
    device const uchar *bank=w+ulong(id)*s[2]+row*s[1];
    const uint part=4*(lane%4);
    float sa[R]={}, sb[R]={};
    for(uint k=lane/4;k<s[0]/32;k+=8){
        const uint offset=32*k+part;
        const float4 al=*((device const float4 *)(a+offset)), ah=*((device const float4 *)(a+offset+16));
        float4 bl=0,bh=0;
        if(paired){bl=*((device const float4 *)(b+offset));bh=*((device const float4 *)(b+offset+16));}
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q4_0 *q=((device const block_q4_0 *)(bank+r*s[1]))+k;
            const uchar4 z=uchar4(*((device const packed_uchar4 *)(q->qs+part)));
            const float4 low=float4(z&uchar4(15))-8,high=float4(z>>4)-8;
            const float d=float(q->d);
            sa[r]=fma(d,dot(low,al)+dot(high,ah),sa[r]);
            if(paired)sb[r]=fma(d,dot(low,bl)+dot(high,bh),sb[r]);
        }
    }
    for(int r=0;r<R;++r){
        const float va=simd_sum(sa[r]);
        if(lane==0)here[r]=va;
        if(paired){
            const float vb=simd_sum(sb[r]);
            if(lane==0)out[neighbor*s[7]+other*s[6]+row+r]=vb;
        }
    }
}
typedef decltype(phone_expert_pair<4>) phone_pair_t;
template [[host_name("phone_mapped_pair_4")]] kernel phone_pair_t phone_expert_pair<4,false,true>;
template [[host_name("phone_mapped_pair_8")]] kernel phone_pair_t phone_expert_pair<8,false,true>;
template [[host_name("phone_pair_4")]] kernel phone_pair_t phone_expert_pair<4>;
template [[host_name("phone_pair_8")]] kernel phone_pair_t phone_expert_pair<8>;
template [[host_name("phone_across_4")]] kernel phone_pair_t phone_expert_pair<4,true>;
template [[host_name("phone_across_8")]] kernel phone_pair_t phone_expert_pair<8,true>;
template<int R>
kernel void phone_q3_expert(device const uchar *w,device const float *x,device const int *ids,
                            device float *out,constant uint *s,uint3 tile[[threadgroup_position_in_grid]],
                            ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint first=(tile.x*4+sg)*R, t=tile.z, rank=tile.y;
    int id=ids[t*s[5]+rank];
    device float *dst=out+t*s[7]+rank*s[6]+first;
    if(id<0){if(lane==0)for(int r=0;r<R;++r)dst[r]=0;return;}
    device const uchar *bank=w+ulong(id)*s[2]+first*s[1];
    device const float *src=x+t*s[4]+(rank%s[10])*s[3];
    float acc[R]={};
    for(uint b=lane/16;b<s[0]/256;b+=2){
        const uint sub=lane%16;
        device const float4 *v=(device const float4 *)(src+b*256+sub*16);
        float4 v0=v[0],v1=v[1],v2=v[2],v3=v[3];
        FOR_UNROLL(int r=0;r<R;++r){
            device const block_q3_K *block=(device const block_q3_K *)(bank+r*s[1])+b;
            float4x4 q;
            dequantize_q3_K(block,short(sub),q);
            acc[r]+=dot(q[0],v0)+dot(q[1],v1)+dot(q[2],v2)+dot(q[3],v3);
        }
    }
    for(int r=0;r<R;++r){float result=simd_sum(acc[r]);if(lane==0)dst[r]=result;}
}
typedef decltype(phone_q3_expert<4>) phone_q3_expert_t;
template [[host_name("phone_q3_expert_2")]] kernel phone_q3_expert_t phone_q3_expert<2>;
template [[host_name("phone_q3_expert_4")]] kernel phone_q3_expert_t phone_q3_expert<4>;
template [[host_name("phone_q3_expert_8")]] kernel phone_q3_expert_t phone_q3_expert<8>;
typedef decltype(phone_expert_dot<2>) phone_expert_dot_t;
template [[host_name("phone_shift_2")]] kernel phone_expert_dot_t phone_expert_dot<2,false,true>;
template [[host_name("phone_shift_4")]] kernel phone_expert_dot_t phone_expert_dot<4,false,true>;
template [[host_name("phone_shift_8")]] kernel phone_expert_dot_t phone_expert_dot<8,false,true>;
template [[host_name("phone_expert_dot_2")]] kernel phone_expert_dot_t phone_expert_dot<2>;
template [[host_name("phone_expert_dot_4")]] kernel phone_expert_dot_t phone_expert_dot<4>;
template [[host_name("phone_expert_dot_8")]] kernel phone_expert_dot_t phone_expert_dot<8>;

template [[host_name("phone_expert_half_2")]] kernel phone_expert_dot_t phone_expert_dot<2,true>;
template [[host_name("phone_expert_half_4")]] kernel phone_expert_dot_t phone_expert_dot<4,true>;
template [[host_name("phone_expert_half_8")]] kernel phone_expert_dot_t phone_expert_dot<8,true>;
// Each threadgroup owns a contiguous band of output channels. All eight
// routed experts are contracted into their weighted result in one dispatch.
template<int W,int R>
kernel void phone_mix_down(device const uchar *bank,device const float *inputs,device const int *ids,
        device const float *probs,device float *out,constant uint *s,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort tid[[thread_index_in_threadgroup]]){
    const ushort rank=tid/W,local=tid%W,part=(local%4)*4;
    const uint t=tile.y,row=tile.x*R;
    const int id=ids[t*s[4]+rank];float sums[R]={};
    if(id>=0){
        const device float *x=inputs+t*s[3]+rank*s[2];
        const device uchar *w=bank+ulong(id)*s[1]+row*s[0];
        FOR_UNROLL(int group=0;group<64/W;++group){
            uint block=group*(W/4)+local/4;
            float4 lo=*(device const float4 *)(x+32*block+part),hi=*(device const float4 *)(x+32*block+part+16);
            FOR_UNROLL(int r=0;r<R;++r){
                const device block_q4_0 &q=((device const block_q4_0 *)(w+r*s[0]))[block];
                uchar4 bits=uchar4(*(device const packed_uchar4 *)(q.qs+part));
                sums[r]=fma(float(q.d),dot(lo,float4(bits&15)-8)+dot(hi,float4(bits>>4)-8),sums[r]);
            }
        }
    }
    threadgroup float partials[8][R];
    FOR_UNROLL(int r=0;r<R;++r){
        float val=sums[r];
        FOR_UNROLL(int j=W/2;j>0;j/=2)val+=simd_shuffle_xor(val,ushort(j));
        val*=probs[t*8+rank];
        if constexpr(W==4){
            float total=simd_shuffle(val,ushort(0));
            FOR_UNROLL(int e=1;e<8;++e)total+=simd_shuffle(val,ushort(e*4));
            if(lane==0)out[t*s[5]+row+r]=total;
        }else if(local==0)partials[rank][r]=val;
    }
    if constexpr(W>4){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<R){
            float total=partials[0][tid];
            FOR_UNROLL(int e=1;e<8;++e)total+=partials[e][tid];
            out[t*s[5]+row+tid]=total;
        }
    }
}
typedef decltype(phone_mix_down<8,2>) phone_mix_down_t;
template [[host_name("phone_mix_down_4_2")]] kernel phone_mix_down_t phone_mix_down<4,2>;
template [[host_name("phone_mix_down_4_4")]] kernel phone_mix_down_t phone_mix_down<4,4>;
template [[host_name("phone_mix_down_4_8")]] kernel phone_mix_down_t phone_mix_down<4,8>;
template [[host_name("phone_mix_down_8_2")]] kernel phone_mix_down_t phone_mix_down<8,2>;
template [[host_name("phone_mix_down_8_4")]] kernel phone_mix_down_t phone_mix_down<8,4>;
template [[host_name("phone_mix_down_8_8")]] kernel phone_mix_down_t phone_mix_down<8,8>;
template [[host_name("phone_mix_down_16_2")]] kernel phone_mix_down_t phone_mix_down<16,2>;
template [[host_name("phone_mix_down_16_4")]] kernel phone_mix_down_t phone_mix_down<16,4>;
template [[host_name("phone_mix_down_16_8")]] kernel phone_mix_down_t phone_mix_down<16,8>;

// Keep the 16-lane decomposition of the scalar expert matvec, including its
// reduction order, while an entire workgroup owns all eight expert results.
template<int GROUPS,int R,bool COMBINE=false>
kernel void phone_strip_mix(device const uchar *bank,device const float *inputs,device const int *ids,
        device const float *probs,device float *out,constant uint *s,device const float *shared,device const float *residual,device const float *inject,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float weighted[8][2*R];
    uint local=lane&15,section=lane/16,part=(local&1)*8,t=tile.y,first=(2*tile.x+section)*R;
    for(uint rank=sg;rank<8;rank+=GROUPS){
        int id=ids[t*s[4]+rank];float acc[R]={};
        if(id>=0){
            const device float *x=inputs+t*s[3]+rank*s[2];
            const device uchar *w=bank+ulong(id)*s[1]+first*s[0];
            FOR_UNROLL(int z=0;z<2;++z){
                uint k=8*z+local/2;
                const device float4 *v=(const device float4 *)(x+k*32+part);
                float4 va=v[0],vb=v[1],vc=v[4],vd=v[5];
                FOR_UNROLL(int r=0;r<R;++r){
                    const device block_q4_0 &q=((const device block_q4_0 *)(w+r*s[0]))[k];
                    const device packed_uchar4 *qs=(const device packed_uchar4 *)(q.qs+part);
                    uchar4 l=uchar4(qs[0]),h=uchar4(qs[1]);
                    float4 w0=float4(l&15)-8,w1=float4(h&15)-8,w2=float4(l>>4)-8,w3=float4(h>>4)-8;
                    acc[r]=fma(float(q.d),(dot(va,w0)+dot(vc,w2))+(dot(vb,w1)+dot(vd,w3)),acc[r]);
                }
            }
        }
        FOR_UNROLL(int r=0;r<R;++r){
            float val=acc[r];
            FOR_UNROLL(int delta=8;delta;delta/=2)val+=simd_shuffle_xor(val,ushort(delta));
            if(!local)weighted[rank][section*R+r]=s[6]?val:val*probs[t*8+rank];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg && lane<2*R){
        float val=weighted[0][lane];
        if(s[6]){
            val*=probs[t*8];
            FOR_UNROLL(int e=1;e<8;++e)val=fma(weighted[e][lane],probs[t*8+e],val);
        }else{
            FOR_UNROLL(int e=1;e<8;++e)val+=weighted[e][lane];
        }
        uint r=2*tile.x*R+lane;
        if constexpr(COMBINE){
            float v=val+shared[r];
            FOR_UNROLL(int c=0;c<4;++c){
                float alpha=2.f/(1.f+exp(-inject[c]));
                out[c*s[5]+r]=fma(alpha,v,residual[c*s[5]+r]);
            }
        }else out[t*s[5]+r]=val;
    }
}
typedef decltype(phone_strip_mix<4,2>) phone_strip_mix_t;
template [[host_name("phone_strip_mix_2_2")]] kernel phone_strip_mix_t phone_strip_mix<2,2>;
template [[host_name("phone_strip_mix_2_4")]] kernel phone_strip_mix_t phone_strip_mix<2,4>;
template [[host_name("phone_strip_mix_2_8")]] kernel phone_strip_mix_t phone_strip_mix<2,8>;
template [[host_name("phone_strip_mix_4_2")]] kernel phone_strip_mix_t phone_strip_mix<4,2>;
template [[host_name("phone_strip_mix_4_4")]] kernel phone_strip_mix_t phone_strip_mix<4,4>;
template [[host_name("phone_strip_mix_4_8")]] kernel phone_strip_mix_t phone_strip_mix<4,8>;
template [[host_name("phone_strip_mix_8_2")]] kernel phone_strip_mix_t phone_strip_mix<8,2>;
template [[host_name("phone_strip_mix_8_4")]] kernel phone_strip_mix_t phone_strip_mix<8,4>;
template [[host_name("phone_strip_mix_8_8")]] kernel phone_strip_mix_t phone_strip_mix<8,8>;
template [[host_name("phone_strip_post_2_2")]] kernel phone_strip_mix_t phone_strip_mix<2,2,true>;
template [[host_name("phone_strip_post_2_4")]] kernel phone_strip_mix_t phone_strip_mix<2,4,true>;
template [[host_name("phone_strip_post_2_8")]] kernel phone_strip_mix_t phone_strip_mix<2,8,true>;
template [[host_name("phone_strip_post_4_2")]] kernel phone_strip_mix_t phone_strip_mix<4,2,true>;
template [[host_name("phone_strip_post_4_4")]] kernel phone_strip_mix_t phone_strip_mix<4,4,true>;
template [[host_name("phone_strip_post_4_8")]] kernel phone_strip_mix_t phone_strip_mix<4,8,true>;
template [[host_name("phone_strip_post_8_2")]] kernel phone_strip_mix_t phone_strip_mix<8,2,true>;
template [[host_name("phone_strip_post_8_4")]] kernel phone_strip_mix_t phone_strip_mix<8,4,true>;
template [[host_name("phone_strip_post_8_8")]] kernel phone_strip_mix_t phone_strip_mix<8,8,true>;
kernel void phone_down_reduce8(device const uchar *w, device const float *x, device const int *ids,
                               device const float *prob,device float *output,constant uint *s,
                               uint2 tile[[threadgroup_position_in_grid]], ushort lane[[thread_index_in_simdgroup]],
                               ushort expert_lane[[simdgroup_index_in_threadgroup]]){
    const uint row=tile.x*4,t=tile.y;
    const int id=ids[t*s[4]+expert_lane];
    threadgroup float results[8][4];
    float acc[4]={};
    if(id>=0){
        const uint part=(lane%4)*4;
        device const float *v=x+t*s[3]+expert_lane*s[2];
        device const uchar *bank=w+ulong(id)*s[1]+row*s[0];
        for(uint b=lane/4;b<16;b+=8){
            float4 lo=*((device const float4 *)(v+b*32+part));
            float4 hi=*((device const float4 *)(v+b*32+part+16));
            FOR_UNROLL(int r=0;r<4;++r){
                device const block_q4_0 *q=((device const block_q4_0 *)(bank+r*s[0]))+b;
                uchar4 bits=uchar4(*((device const packed_uchar4 *)(q->qs+part)));
                float4 low=float4(bits&uchar4(15))-8.0f,high=float4(bits>>4)-8.0f;
                acc[r]=fma(float(q->d),dot(low,lo)+dot(high,hi),acc[r]);
            }
        }
    }
    for(uint r=0;r<4;++r){
        float value=simd_sum(acc[r]);
        if(lane==0)results[expert_lane][r]=value*prob[t*8+expert_lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(expert_lane==0 && lane<4){
        float v=results[0][lane];
        for(uint i=1;i<8;++i)v+=results[i][lane];
        output[t*s[5]+row+lane]=v;
    }
}

kernel void phone_hc_wide(device const block_q4_0 *weights, device const float *lo,
                          device const float *xn, device float *out,constant uint &width,
                          uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
                          ushort sg[[simdgroup_index_in_threadgroup]]){
    uint pair=(tile.x*4+sg)*2, t=tile.y, block=lane/4, part=4*(lane%4);
    device const float *v=lo+t*256+32*block+part;
    float4 al=*((device const float4 *)v),ah=*((device const float4 *)(v+16));
    float2 mixed=0;
    FOR_UNROLL(int stream=0;stream<4;++stream){
        uint channel=stream*width+pair;
        FOR_UNROLL(int r=0;r<2;++r){
            device const block_q4_0 &q=weights[(channel+r)*8+block];
            uchar4 z=uchar4(*((device const packed_uchar4 *)(q.qs+part)));
            float score=simd_sum(float(q.d)*(dot(float4(z&uchar4(15))-8,al)+dot(float4(z>>4)-8,ah)));
            if(lane==0)mixed[r]+=xn[t*width*4+channel+r]/(1.f+exp(-score));
        }
    }
    if(lane==0)*((device float2 *)(out+t*width+pair))=mixed*0.25f;
}
kernel void phone_hc_four(device const block_q4_0 *weights,device const float *lo,
        device const float *xn,device float *out,constant uint &width,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint row=(tile.x*4+sg)*4+lane/8,block=lane%8,t=tile.y;
    device const float4 *v=(device const float4 *)(lo+t*256+32*block);
    float mix=0;
    FOR_UNROLL(int c=0;c<4;++c){
        const uint channel=c*width+row;
        device const block_q4_0 &q=weights[channel*8+block];
        float sum=0;
        FOR_UNROLL(int j=0;j<4;++j){
            uchar4 z=uchar4(*((device const packed_uchar4 *)(q.qs+4*j)));
            sum+=dot(float4(z&uchar4(15))-8,v[j])+dot(float4(z>>4)-8,v[j+4]);
        }
        sum*=float(q.d);
        sum+=simd_shuffle_xor(sum,4);sum+=simd_shuffle_xor(sum,2);sum+=simd_shuffle_xor(sum,1);
        if(!block)mix+=xn[t*4*width+channel]/(1.f+exp(-sum));
    }
    if(!block)out[t*width+row]=0.25f*mix;
}
inline void phone_hc_subgroup_work(device const block_q4_0 *weights, device const float *lo,
                              device const float *xn,device float *out,uint width,uint2 tile,ushort lane,ushort sg){
    uint row=tile.x*4+sg,t=tile.y,stream=lane/8,block=lane%8;
    const uint channel=stream*width+row;
    device const block_q4_0 &q=weights[channel*8+block];
    device const float4 *v=(device const float4 *)(lo+t*256+32*block);
    float sum=0;
    FOR_UNROLL(int j=0;j<4;++j){
        uchar4 z=uchar4(*((device const packed_uchar4 *)(q.qs+4*j)));
        sum+=dot(float4(z&uchar4(15))-8,v[j])+dot(float4(z>>4)-8,v[j+4]);
    }
    sum*=float(q.d);
    sum+=simd_shuffle_xor(sum,4);sum+=simd_shuffle_xor(sum,2);sum+=simd_shuffle_xor(sum,1);
    float gated=xn[t*4*width+channel]/(1.f+exp(-sum));
    float a=simd_shuffle(gated,0),b=simd_shuffle(gated,8),c=simd_shuffle(gated,16),d=simd_shuffle(gated,24);
    if(lane==0)out[t*width+row]=0.25f*(a+b+c+d);
}
kernel void phone_hc_subgroup(device const block_q4_0 *weights, device const float *lo,
                              device const float *xn,device float *out,constant uint &width,
                              uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
                              ushort sg[[simdgroup_index_in_threadgroup]]){
    phone_hc_subgroup_work(weights,lo,xn,out,width,tile,lane,sg);
}
template<int NT>
kernel void phone_hc_positions(device const block_q4_0 *weights,device const float4 *lo,
        device const float *xn,device float *out,constant uint &width,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=tile*4+sg,channel=(lane/8)*width+row,block=lane%8;
    device const block_q4_0 &q=weights[channel*8+block];float acc[NT]={};
    FOR_UNROLL(int j=0;j<4;++j){
        uchar4 bits=uchar4(*(device const packed_uchar4 *)(q.qs+j*4));
        float4 low=float4(bits&uchar4(15))-8.f, high=float4(bits>>4)-8.f;
        FOR_UNROLL(int t=0;t<NT;++t){
            device const float4 *v=lo+64*t+block*8;
            acc[t]+=dot(low,v[j])+dot(high,v[j+4]);
        }
    }
    FOR_UNROLL(int t=0;t<NT;++t){
        float val=acc[t]*float(q.d);
        val+=simd_shuffle_xor(val,4);val+=simd_shuffle_xor(val,2);val+=simd_shuffle_xor(val,1);
        float gated=xn[t*4*width+channel]/(1+exp(-val));
        float a=simd_shuffle(gated,0),b=simd_shuffle(gated,8),c=simd_shuffle(gated,16),d=simd_shuffle(gated,24);
        if(!lane)out[t*width+row]=0.25f*(a+b+c+d);
    }
}

// Assign one SIMD group to each of the four HC streams. The four lanes
// within a Q4 block consume disjoint 4-byte segments, so adjacent rows can
// reuse the same low-rank activation registers.
// Keep a different completed token on each lane pair. Each butterfly
// exchanges only the components the recipient still needs, in the original
// order of the eight-block reduction.
inline void phone_hc_reduce_scatter_work(device const block_q4_0 *weights,device const float4 *lo,
        device const float *xn,device float *out,uint width,uint tile,ushort lane,ushort sg){
    const uint row=tile*4+sg,channel=(lane/8)*width+row,block=lane%8;
    const device block_q4_0 &q=weights[channel*8+block];float4 acc=0;
    FOR_UNROLL(int j=0;j<4;++j){
        const uchar4 bits=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
        const float4 low=float4(bits&15)-8,high=float4(bits>>4)-8;
        FOR_UNROLL(int t=0;t<4;++t){const device float4 *v=lo+64*t+block*8;acc[t]+=dot(low,v[j])+dot(high,v[j+4]);}
    }
    acc*=float(q.d);
    const float2 keep=(lane&4)?acc.zw:acc.xy,pass=(lane&4)?acc.xy:acc.zw;
    const float2 two=keep+simd_shuffle_xor(pass,ushort(4));
    float score=((lane&2)?two.y:two.x)+simd_shuffle_xor((lane&2)?two.x:two.y,ushort(2));
    score+=simd_shuffle_xor(score,ushort(1));
    const ushort position=(lane&6)/2,source=position*2;
    const float response=xn[position*4*width+channel]/(1.f+exp(-score));
    const float a=simd_shuffle(response,source),b=simd_shuffle(response,ushort(source+8));
    const float c=simd_shuffle(response,ushort(source+16)),d=simd_shuffle(response,ushort(source+24));
    if(lane<8 && !(lane&1))out[position*width+row]=0.25f*(a+b+c+d);
}
kernel void phone_hc_reduce_scatter(device const block_q4_0 *weights,device const float4 *lo,
        device const float *xn,device float *out,constant uint &width,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    phone_hc_reduce_scatter_work(weights,lo,xn,out,width,tile,lane,sg);
}
template<ushort N>
kernel void phone_hc_up_pair(device const block_q4_0 *a,device const float *lo_a,device const float *x_a,
        device const block_q4_0 *b,device const float *lo_b,device const float *x_b,device float *out,
        constant uint &width,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    const bool forecast=tile.y!=0;
    device const block_q4_0 *w=forecast?b:a;
    device const float *lo=forecast?lo_b:lo_a,*x=forecast?x_b:x_a;
    out+=tile.y*N*width;
    if constexpr(N==1)phone_hc_subgroup_work(w,lo,x,out,width,uint2(tile.x,0),lane,sg);
    else phone_hc_reduce_scatter_work(w,(device const float4*)lo,x,out,width,tile.x,lane,sg);
}
template [[host_name("phone_hc_up_pair_1")]] kernel decltype(phone_hc_up_pair<1>) phone_hc_up_pair<1>;
template [[host_name("phone_hc_up_pair_4")]] kernel decltype(phone_hc_up_pair<1>) phone_hc_up_pair<4>;
// At width one the four coordinates are adjacent output rows. At width
// four they are token positions, with activation loads shared across rows.
inline float phone_hc_select_score(float4 acc,ushort lane){
    const float2 keep=(lane&4)?acc.zw:acc.xy,pass=(lane&4)?acc.xy:acc.zw;
    const float2 two=keep+simd_shuffle_xor(pass,ushort(4));
    float score=((lane&2)?two.y:two.x)+simd_shuffle_xor((lane&2)?two.x:two.y,ushort(2));
    return score+simd_shuffle_xor(score,ushort(1));
}
inline float phone_hc_mix_response(float response,ushort source){
    float v=simd_shuffle(response,source)+simd_shuffle(response,ushort(source+8));
    v+=simd_shuffle(response,ushort(source+16));
    return 0.25f*(v+simd_shuffle(response,ushort(source+24)));
}
template<int N,int R>
kernel void phone_hc_band(device const block_q4_0 *w,device const float4 *lo,device const float *xn,
        device float *out,constant uint &width,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint threads[[threads_per_threadgroup]]){
    const uint stream=lane/8,block=lane&7,row=(tile*(threads/32)+sg)*R,channel=stream*width+row;
    const ushort pos=(lane&6)/2,source=2*pos;
    float4 vals[R]={};
    FOR_UNROLL(int j=0;j<4;++j){
        float4 l[N],h[N];
        FOR_UNROLL(int t=0;t<N;++t){l[t]=lo[64*t+8*block+j];h[t]=lo[64*t+8*block+j+4];}
        FOR_UNROLL(int r=0;r<R;++r){
            const device auto &q=w[(channel+r)*8+block];
            const uchar4 bits=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
            float4 low=float4(bits&15)-8,high=float4(bits>>4)-8;
            FOR_UNROLL(int t=0;t<N;++t)vals[r][t]+=dot(low,l[t])+dot(high,h[t]);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r)vals[r]*=float(w[(channel+r)*8+block].d);
    if constexpr(N==1){
        float4 across=float4(vals[0].x,vals[1].x,vals[2].x,vals[3].x);
        float score=phone_hc_select_score(across,lane);
        float mix=phone_hc_mix_response(xn[channel+pos]/(1.f+exp(-score)),source);
        if(lane<8 && !(lane&1))out[row+pos]=mix;
    }else FOR_UNROLL(int r=0;r<R;++r){
        float score=phone_hc_select_score(vals[r],lane);
        float mixed=phone_hc_mix_response(xn[pos*4*width+channel+r]/(1.f+exp(-score)),source);
        if(lane<8 && !(lane&1))out[pos*width+row+r]=mixed;
    }
}
typedef decltype(phone_hc_band<4,2>) phone_hc_band_t;
template [[host_name("phone_hc_band_1_4")]] kernel phone_hc_band_t phone_hc_band<1,4>;
template [[host_name("phone_hc_band_4_1")]] kernel phone_hc_band_t phone_hc_band<4,1>;
template [[host_name("phone_hc_band_4_2")]] kernel phone_hc_band_t phone_hc_band<4,2>;
template [[host_name("phone_hc_band_4_4")]] kernel phone_hc_band_t phone_hc_band<4,4>;
template<int N,int R>
kernel void phone_hc_tiles(device const uchar *w,device const float4 *lo,device const float *xn,device float *out,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint block=lane%8,stream=lane/8,first=(tile*4+sg)*R;
    float4 a[N][4],b[N][4];
    FOR_UNROLL(int t=0;t<N;++t)FOR_UNROLL(int j=0;j<4;++j){a[t][j]=lo[t*64+8*block+j];b[t][j]=lo[t*64+8*block+4+j];}
    FOR_UNROLL(int r=0;r<R;++r){
        const uint row=first+r;device const uchar *base=w+row*576;
        const device uchar4 *payload=(device const uchar4 *)(base+lane*16);
        const float scale=float(((device const half *)(base+512))[lane]);float acc[N]={};
        FOR_UNROLL(int j=0;j<4;++j){
            const uchar4 q=payload[j];const float4 l=float4(q&15)-8,h=float4(q>>4)-8;
            FOR_UNROLL(int t=0;t<N;++t)acc[t]+=dot(a[t][j],l)+dot(b[t][j],h);
        }
        FOR_UNROLL(int t=0;t<N;++t){
            float v=scale*acc[t];
            v+=simd_shuffle_xor(v,ushort(4));v+=simd_shuffle_xor(v,ushort(2));v+=simd_shuffle_xor(v,ushort(1));
            float mixed=xn[(4*t+stream)*2048+row]/(1.f+exp(-v));
            float z0=simd_shuffle(mixed,0),z1=simd_shuffle(mixed,8),z2=simd_shuffle(mixed,16),z3=simd_shuffle(mixed,24);
            if(lane==0)out[t*2048+row]=0.25f*(z0+z1+z2+z3);
        }
    }
}
typedef decltype(phone_hc_tiles<1,1>) phone_hc_tiles_t;
template [[host_name("phone_hc_tiles_1_1")]] kernel phone_hc_tiles_t phone_hc_tiles<1,1>;
template [[host_name("phone_hc_tiles_1_2")]] kernel phone_hc_tiles_t phone_hc_tiles<1,2>;
template [[host_name("phone_hc_tiles_1_4")]] kernel phone_hc_tiles_t phone_hc_tiles<1,4>;
template [[host_name("phone_hc_tiles_4_1")]] kernel phone_hc_tiles_t phone_hc_tiles<4,1>;
template [[host_name("phone_hc_tiles_4_2")]] kernel phone_hc_tiles_t phone_hc_tiles<4,2>;
template [[host_name("phone_hc_tiles_4_4")]] kernel phone_hc_tiles_t phone_hc_tiles<4,4>;
template<int N,int R>
kernel void phone_hc_streams(device const block_q4_0 *weights, device const float4 *lo,
        device const float *xn, device float *out, constant uint &width,
        uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort stream [[simdgroup_index_in_threadgroup]]) {
    const uint block=lane/4, part=lane%4, first=group*R;
    float4 a[N], b[N];
    FOR_UNROLL(int t=0;t<N;++t) {
        a[t]=lo[t*64+block*8+part];
        b[t]=lo[t*64+block*8+part+4];
    }
    threadgroup float partial[4][R][N];
    FOR_UNROLL(int r=0;r<R;++r) {
        const uint channel=stream*width+first+r;
        device const block_q4_0 &q=weights[channel*8+block];
        uchar4 bits=uchar4(*(device const packed_uchar4 *)(q.qs+4*part));
        const float4 low=float4(bits&15)-8,high=float4(bits>>4)-8;
        FOR_UNROLL(int t=0;t<N;++t) {
            const float val=simd_sum(float(q.d)*(dot(low,a[t])+dot(high,b[t])));
            if(!lane)partial[stream][r][t]=xn[t*4*width+channel]/(1.f+exp(-val));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(stream==0 && lane<N*R) {
        const uint r=lane/N,t=lane%N;
        out[t*width+first+r]=0.25f*(partial[0][r][t]+partial[1][r][t]+partial[2][r][t]+partial[3][r][t]);
    }
}
typedef decltype(phone_hc_streams<1,1>) phone_hc_streams_t;
template [[host_name("phone_hc_streams_1_1")]] kernel phone_hc_streams_t phone_hc_streams<1,1>;
template [[host_name("phone_hc_streams_1_2")]] kernel phone_hc_streams_t phone_hc_streams<1,2>;
template [[host_name("phone_hc_streams_1_4")]] kernel phone_hc_streams_t phone_hc_streams<1,4>;
template [[host_name("phone_hc_streams_1_8")]] kernel phone_hc_streams_t phone_hc_streams<1,8>;
template [[host_name("phone_hc_streams_4_1")]] kernel phone_hc_streams_t phone_hc_streams<4,1>;
template [[host_name("phone_hc_streams_4_2")]] kernel phone_hc_streams_t phone_hc_streams<4,2>;
template [[host_name("phone_hc_streams_4_4")]] kernel phone_hc_streams_t phone_hc_streams<4,4>;
template [[host_name("phone_hc_streams_4_8")]] kernel phone_hc_streams_t phone_hc_streams<4,8>;
typedef decltype(phone_hc_positions<4>) phone_hc_pos_t;
template [[host_name("phone_hc_positions_4")]] kernel phone_hc_pos_t phone_hc_positions<4>;
template [[host_name("phone_hc_positions_5")]] kernel phone_hc_pos_t phone_hc_positions<5>;
template<int positions,int groups,int lanes>
inline void phone_q8_hcd_rows(device const block_q8_0 *down,device const float4 *input,device const block_q8_0 *inject,
                              device float *out,uint row,ushort lane,ushort simd,threadgroup float *partial){
    device const block_q8_0 *weights=row<256?down+row*256:inject+(row-256)*256;
    float total[positions]={};
    const uint part=lane%lanes;
    for(uint block=simd*(32/lanes)+lane/lanes;block<256;block+=groups*(32/lanes)){
        const device auto &w=weights[block];
        FOR_UNROLL(int vi=0;vi<8/lanes;++vi){
            const uint piece=part+lanes*vi;
            const float4 q=float4(char4(*((device const packed_char4 *)(w.qs+4*piece))));
            FOR_UNROLL(int t=0;t<positions;++t)
                total[t]+=dot(q,input[t*2048+block*8+piece])*float(w.d);
        }
    }

    FOR_UNROLL(int t=0;t<positions;++t){
        const float v=simd_sum(total[t]);
        if(lane==0)partial[t*groups+simd]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(simd==0)for(int t=0;t<positions;++t){
        const float v=.25f*simd_sum(lane<groups?partial[t*groups+lane]:0.f);
        if(lane==0){
            if(row<256)out[t*256+row]=v/(1.f+exp(-v));
            else out[positions*256+4*t+row-256]=v;
        }
    }
}
template<int positions,int groups,int lanes>
kernel void phone_q8_hc_down(device const block_q8_0 *down,device const float4 *input,
                             device const block_q8_0 *inject,device float *out,
                             uint row [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
                             ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[positions*groups];
    phone_q8_hcd_rows<positions,groups,lanes>(down,input,inject,out,row,lane,simd,partial);
}
// Two adjacent output rows share a workgroup. Each row retains the two-SIMD reduction order.
template<int positions>
kernel void phone_q8_hc_down_two_rows(device const block_q8_0 *down,device const float4 *input,
                                      device const block_q8_0 *inject,device float *out,
                                      uint group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
                                      ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[2*positions*2];
    const uint local_row=simd/2;
    phone_q8_hcd_rows<positions,2,4>(down,input,inject,out,2*group+local_row,lane,simd%2,
                                      partial+local_row*positions*2);
}
typedef decltype(phone_q8_hc_down_two_rows<1>) phone_q8_hc_down_two_rows_t;
template [[host_name("phone_q8_hcd_two_rows_one")]] kernel phone_q8_hc_down_two_rows_t phone_q8_hc_down_two_rows<1>;
template [[host_name("phone_q8_hcd_two_rows_four")]] kernel phone_q8_hc_down_two_rows_t phone_q8_hc_down_two_rows<4>;
template<int width>
kernel void phone_hcd_planes(device const uchar *down,device const float4 *input,device const uchar *inject,
                             device float *out,constant uint &positions,uint2 group [[threadgroup_position_in_grid]],
                             ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    uint row=group.x,first=group.y*width;
    const device uchar *w=row<256?down+row*8704:inject+(row-256)*8704;
    float sums[width]={};
    for(uint k=8*simd+lane/4;k<256;k+=16){
        const device uchar *stripe=w+544*(k/16);
        uint block=k%16,part=lane%4;
        const float scale=float(((device const half *)(stripe+512))[block]);
        FOR_UNROLL(int v=0;v<2;++v){
            float4 q=float4(*(device const char4 *)(stripe+256*v+16*block+4*part));
            FOR_UNROLL(int t=0;t<width;++t)sums[t]+=dot(q,input[2048*(first+t)+8*k+4*v+part])*scale;
        }
    }
    threadgroup float partial[2*width];
    FOR_UNROLL(int t=0;t<width;++t){
        float sum=simd_sum(sums[t]);if(lane==0)partial[2*t+simd]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(simd==0)for(int t=0;t<width;++t){
        float v=.25f*simd_sum(lane<2?partial[2*t+lane]:0.f);
        if(lane==0){
            if(row<256)out[256*(first+t)+row]=v/(1.f+exp(-v));
            else out[positions*256+4*(first+t)+row-256]=v;
        }
    }
}
typedef decltype(phone_hcd_planes<1>) phone_hcd_planes_t;
template [[host_name("phone_hcd_planes_one")]] kernel phone_hcd_planes_t phone_hcd_planes<1>;
template [[host_name("phone_hcd_planes_four")]] kernel phone_hcd_planes_t phone_hcd_planes<4>;
template<int positions>
kernel void phone_q8_paired_hcd(device const block_q8_0 *actual,device const float4 *xactual,
                                device const block_q8_0 *future,device const float4 *xfuture,
                                device const block_q8_0 *inject,device float *out,
                                uint row [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
                                ushort simd [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[positions*2];
    const bool next=row>=260;
    phone_q8_hcd_rows<positions,2,4>(next?future:actual,next?xfuture:xactual,inject,
                                     next?out+260*positions:out,next?row-260:row,lane,simd,partial);
}
template [[host_name("phone_q8_pair_down_1")]] kernel decltype(phone_q8_paired_hcd<1>) phone_q8_paired_hcd<1>;
template [[host_name("phone_q8_pair_down_2")]] kernel decltype(phone_q8_paired_hcd<2>) phone_q8_paired_hcd<2>;
template [[host_name("phone_q8_pair_down_3")]] kernel decltype(phone_q8_paired_hcd<3>) phone_q8_paired_hcd<3>;
template [[host_name("phone_q8_pair_down_4")]] kernel decltype(phone_q8_paired_hcd<4>) phone_q8_paired_hcd<4>;
template [[host_name("phone_q8_pair_down_5")]] kernel decltype(phone_q8_paired_hcd<5>) phone_q8_paired_hcd<5>;
typedef decltype(phone_q8_hc_down<1,4,8>) phone_q8_hc_down_t;
template [[host_name("phone_q8_hcd_one")]] kernel phone_q8_hc_down_t phone_q8_hc_down<1,4,8>;
template [[host_name("phone_q8_hcd_one_wide")]] kernel phone_q8_hc_down_t phone_q8_hc_down<1,2,4>;
template [[host_name("phone_q8_hcd_two")]] kernel phone_q8_hc_down_t phone_q8_hc_down<2,4,8>;
template [[host_name("phone_q8_hcd_two_wide")]] kernel phone_q8_hc_down_t phone_q8_hc_down<2,2,4>;
template [[host_name("phone_q8_hcd_three")]] kernel phone_q8_hc_down_t phone_q8_hc_down<3,4,8>;
template [[host_name("phone_q8_hcd_three_wide")]] kernel phone_q8_hc_down_t phone_q8_hc_down<3,2,4>;
template [[host_name("phone_q8_hcd_four")]] kernel phone_q8_hc_down_t phone_q8_hc_down<4,4,8>;
template [[host_name("phone_q8_hcd_four_wide")]] kernel phone_q8_hc_down_t phone_q8_hc_down<4,2,4>;
template [[host_name("phone_q8_hcd_five")]] kernel phone_q8_hc_down_t phone_q8_hc_down<5,4,8>;
template [[host_name("phone_q8_hcd_five_wide")]] kernel phone_q8_hc_down_t phone_q8_hc_down<5,2,4>;
template [[host_name("phone_q8_hcd_eight")]] kernel phone_q8_hc_down_t phone_q8_hc_down<8,2,4>;
template<int nt>
kernel void phone_q8_register_down(device const block_q8_0 *down,device const float4 *x,
        device const block_q8_0 *inject,device float *out,uint group [[threadgroup_position_in_grid]],
        ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    uint row=4*group+simd,piece=lane%4;
    device const block_q8_0 *w=row<256?down+256*row:inject+256*(row-256);
    float value[2][nt]={};
    for(uint first=lane/4;first<256;first+=16){
        for(ushort side=0;side<2;++side){
            uint b=first+8*side;
            for(ushort vi=0;vi<2;++vi){
                uint off=piece+4*vi;
                float4 q=float4(char4(*((device const packed_char4 *)(w[b].qs+4*off))));
                for(ushort t=0;t<nt;++t)value[side][t]+=dot(q,x[t*2048+b*8+off])*float(w[b].d);
            }
        }
    }
    for(ushort t=0;t<nt;++t){
        float a=simd_sum(value[0][t]),b=simd_sum(value[1][t]),v=(a+b)*.25f;
        if(!lane){
            if(row<256)out[t*256+row]=v/(1.f+exp(-v));
            else out[nt*256+4*t+row-256]=v;
        }
    }
}
typedef decltype(phone_q8_register_down<1>) phone_q8_register_down_t;
template [[host_name("phone_q8_register_down_1")]] kernel phone_q8_register_down_t phone_q8_register_down<1>;
template [[host_name("phone_q8_register_down_4")]] kernel phone_q8_register_down_t phone_q8_register_down<4>;
template<int positions,bool ballot=false,bool cached=false>
kernel void phone_q8_hc_mix(device const block_q8_0 *weights,device const float4 *lo,
                            device const float *normalized,device float *out,
                            uint3 group [[threadgroup_position_in_grid]],
                            ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    const uint row=group.x*(cached?8:4)+simd,block=lane/8,part=lane%8;
    float4 xlow[positions],xhigh[positions];
    if constexpr(cached){
        FOR_UNROLL(int t=0;t<positions;++t){xlow[t]=lo[t*64+lane];xhigh[t]=lo[t*64+32+lane];}
    }
    float mixed[positions]={};
    for(uint stream=0;stream<4;++stream){
        const uint channel=stream*2048+row;
        device const block_q8_0 *w=weights+channel*8+block;
        float4 low=float4(char4(*((device const packed_char4 *)(w[0].qs+4*part))));
        float4 high=float4(char4(*((device const packed_char4 *)(w[4].qs+4*part))));
        FOR_UNROLL(int t=0;t<positions;++t){
            float score=simd_sum(dot(low,cached?xlow[t]:lo[t*64+lane])*float(w[0].d)+dot(high,cached?xhigh[t]:lo[t*64+32+lane])*float(w[4].d));
            if constexpr(ballot){
                if(lane==stream)mixed[t]=score;
            }else mixed[t]+=normalized[8192*t+channel]/(1.f+exp(-score));
        }
    }
    FOR_UNROLL(int t=0;t<positions;++t){
        if constexpr(ballot){
            float value=lane<4?normalized[t*8192+lane*2048+row]/(1.f+exp(-mixed[t])):0.f;
            float a=simd_shuffle(value,0),b=simd_shuffle(value,1);
            float c=simd_shuffle(value,2),d=simd_shuffle(value,3);
            if(lane==0)out[t*2048+row]=(((a+b)+c)+d)*.25f;
        }else if(lane==0)out[t*2048+row]=mixed[t]*.25f;
    }
}
typedef decltype(phone_q8_hc_mix<1>) phone_q8_hc_mix_t;
template [[host_name("phone_q8_hc_one")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<1>;
template [[host_name("phone_q8_hc_two")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<2>;
template [[host_name("phone_q8_hc_three")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<3>;
template [[host_name("phone_q8_hc_four")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<4>;
template [[host_name("phone_q8_hc_five")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<5>;
template [[host_name("phone_q8_hc_eight")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<8>;
template [[host_name("phone_q8_hc_lane_one")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<1,true>;
template [[host_name("phone_q8_hc_lane_four")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<4,true>;
template [[host_name("phone_q8_cached_mix_1")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<1,false,true>;
template [[host_name("phone_q8_cached_mix_2")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<2,false,true>;
template [[host_name("phone_q8_cached_mix_3")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<3,false,true>;
template [[host_name("phone_q8_cached_mix_4")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<4,false,true>;
template [[host_name("phone_q8_cached_mix_5")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<5,false,true>;
template [[host_name("phone_q8_cached_mix_8")]] kernel phone_q8_hc_mix_t phone_q8_hc_mix<8,false,true>;
template<int nt,int streams,int block_lanes>
kernel void q8_up_split(device const block_q8_0 *weights,device const float4 *inputs,
                        device const float *residual,device float *out,
                        uint group [[threadgroup_position_in_grid]],ushort simd [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]){
    constexpr int span=32/streams,per=span/block_lanes;
    uint row=group*4+simd,channel_start=lane/span;
    const uint piece=lane%block_lanes,first=(lane%span)/block_lanes;
    float acc[nt]={};
    for(int group_stream=0;group_stream<4/streams;++group_stream){
        const uint stream=channel_start+group_stream*streams;
        const uint channel=row+2048*stream;
        float sum[nt]={};
        for(uint b=first;b<8;b+=per){
            const device auto &w=weights[8*channel+b];
            float dot_block[nt]={};
            for(uint j=piece;j<8;j+=block_lanes){
                float4 q=float4(char4(*((device const packed_char4 *)(w.qs+4*j))));
                FOR_UNROLL(int t=0;t<nt;++t)dot_block[t]+=dot(q,inputs[64*t+8*b+j]);
            }
            FOR_UNROLL(int t=0;t<nt;++t)sum[t]+=dot_block[t]*float(w.d);
        }
        FOR_UNROLL(int t=0;t<nt;++t){
            for(uint mask=span/2;mask>0;mask/=2)sum[t]+=simd_shuffle_xor(sum[t],mask);
            acc[t]+=residual[t*8192+channel]/(1.f+exp(-sum[t]));
        }
    }
    FOR_UNROLL(int t=0;t<nt;++t){
        float mix=simd_sum(lane%span==0?acc[t]:0.f);
        if(lane==0)out[t*2048+row]=mix*.25f;
    }
}
template [[host_name("phone_q8_split_1_22")]] kernel decltype(q8_up_split<1,2,2>) q8_up_split<1,2,2>;
template [[host_name("phone_q8_split_1_41")]] kernel decltype(q8_up_split<1,4,1>) q8_up_split<1,4,1>;
template [[host_name("phone_q8_split_1_48")]] kernel decltype(q8_up_split<1,4,8>) q8_up_split<1,4,8>;
template [[host_name("phone_q8_split_4_22")]] kernel decltype(q8_up_split<4,2,2>) q8_up_split<4,2,2>;
template [[host_name("phone_q8_split_4_41")]] kernel decltype(q8_up_split<4,4,1>) q8_up_split<4,4,1>;
template [[host_name("phone_q8_split_4_48")]] kernel decltype(q8_up_split<4,4,8>) q8_up_split<4,4,8>;
template<int positions,int pack>
kernel void q8_tile(device const uchar *weights,device const float4 *lo,device const float *normalized,device float *out,
                    uint2 group [[threadgroup_position_in_grid]],ushort simd [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]){
    lo+=64*positions*group.y;normalized+=8192*positions*group.y;out+=2048*positions*group.y;
    const uint row=group.x*4+simd,part=lane&7,stream=lane/8;
    const device uchar *src=weights+1088*row;
    const float scale=float(((device const half *)(src+1024))[lane]);
    float sum[positions]={};
    for(uint i=0;i<32/pack;++i){
        const device char4 *q=(device const char4 *)(src+(i*32+lane)*pack);
        for(uint j=0;j<pack/4;++j){
            const float4 code=float4(q[j]);
            FOR_UNROLL(int t=0;t<positions;++t)
                sum[t]+=dot(code,lo[64*t+part*8+i*(pack/4)+j]);
        }
    }
    for(int t=0;t<positions;++t){
        float score=sum[t]*scale;
        score+=simd_shuffle_xor(score,1);score+=simd_shuffle_xor(score,2);score+=simd_shuffle_xor(score,4);
        const float value=normalized[t*8192+stream*2048+row]/(1.f+exp(-score));
        const float mixed=simd_sum(part==0?value:0.f);
        if(lane==0)out[t*2048+row]=mixed*.25f;
    }
}
template [[host_name("phone_q8_tile_1_8")]] kernel decltype(q8_tile<1,8>) q8_tile<1,8>;
template [[host_name("phone_q8_tile_4_8")]] kernel decltype(q8_tile<4,8>) q8_tile<4,8>;
kernel void phone_q8_up_matrix_four(device const block_q8_0 *weights,device const float *lo,
                                     device const float *normalized,device float *out,
                                     uint tile [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
                                     ushort stream [[simdgroup_index_in_threadgroup]]){
    uint m=((lane/4)&4)+(lane/2)%4,n=((lane/4)&2)*2+(lane%2)*2;
    const uint row=8*tile+m,channel=2048*stream+row;
    float2 scores=0;
    for(int block=0;block<8;++block){
        const device auto &q=weights[channel*8+block];
        simdgroup_float8x8 prod=make_filled_simdgroup_matrix<float,8>(0.f);
        FOR_UNROLL(int z=0;z<4;++z){
            const char2 code=char2(*((device const packed_char2 *)(q.qs+8*z+n)));
            simdgroup_half8x8 a;
            a.thread_elements()[0]=half(code.x);a.thread_elements()[1]=half(code.y);
            simdgroup_float8x8 b;
            b.thread_elements()[0]=lo[(n%4)*256+32*block+8*z+m];
            b.thread_elements()[1]=lo[((n+1)%4)*256+32*block+8*z+m];
            simdgroup_multiply_accumulate(prod,a,b,prod);
        }
        scores=fma(float2(q.d),float2(prod.thread_elements()[0],prod.thread_elements()[1]),scores);
    }
    threadgroup float2 partial[4][32];
    if(n<4){
        const float2 res(normalized[n*8192+channel],normalized[(n+1)*8192+channel]);
        partial[stream][lane]=res/(1.f+exp(-scores));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(stream==0 && n<4){
        const float2 mix=((partial[0][lane]+partial[1][lane])+(partial[2][lane]+partial[3][lane]))*.25f;
        out[n*2048+row]=mix.x;out[(n+1)*2048+row]=mix.y;
    }
}
kernel void phone_bf16_hc_mix_one(device const ushort4 *weights,device const float4 *lo,
                                  device const float *normalized,device float *out,
                                  uint3 group [[threadgroup_position_in_grid]],
                                  ushort simd [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    uint row=group.x*4+simd;
    float4 response=0;
    for(uint stream=0;stream<4;++stream){
        uint channel=stream*2048+row;
        device const ushort4 *w=weights+64*channel;
        float4 a=as_type<float4>(uint4(w[lane])<<16);
        float4 b=as_type<float4>(uint4(w[32+lane])<<16);
        float sum=simd_sum(dot(a,lo[lane])+dot(b,lo[32+lane]));
        response[stream]=normalized[channel]/(1.f+exp(-sum));
    }
    if(lane==0)out[row]=((response.x+response.y)+(response.z+response.w))*.25f;
}
kernel void phone_hc_mix(device const block_q4_0 *weights, device const float *lo,
                         device const float *xn, device float *out,constant uint &width,
                         uint2 tile[[threadgroup_position_in_grid]], ushort lane[[thread_index_in_simdgroup]],
                         ushort sg[[simdgroup_index_in_threadgroup]]) {
    uint row=tile.x*4+sg, t=tile.y, block=lane/4, part=(lane%4)*4;
    device const float *v=lo+t*256+block*32+part;
    const float4 al=*((device const float4 *)v),ah=*((device const float4 *)(v+16));
    float mixed=0;
    FOR_UNROLL(int stream=0;stream<4;++stream){
        uint channel=stream*width+row;
        device const block_q4_0 &q=weights[channel*8+block];
        uchar4 z=uchar4(*((device const packed_uchar4 *)(q.qs+part)));
        float score=simd_sum(float(q.d)*(dot(float4(z&uchar4(15))-8,al)+dot(float4(z>>4)-8,ah)));
        if(lane==0)mixed+=xn[t*4*width+channel]/(1.f+exp(-score));
    }
    if(lane==0)out[t*width+row]=0.25f*mixed;
}
template<int N>
kernel void phone_dense_tile(device const uchar *packed,device const float *x,device float *out,constant uint *s,
                             uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
                             ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint blocks=s[0],height=s[1],tile4=tile*4+sg;
    const uint nt=N?N:s[2],part=(lane%4)*4;
    device const half *scales=(device const half *)(packed+size_t(height)*blocks*16);
    float acc[N?N:5][4]={};
    for(uint b=lane/4;b<blocks;b+=8){
        const uint idx=(tile4*blocks+b)*4;
        float4 lo[N?N:5],hi[N?N:5];
        for(uint t=0;t<nt;++t){
            device const float *row=x+(t*blocks+b)*32+part;
            lo[t]=*((device const float4 *)row);hi[t]=*((device const float4 *)(row+16));
        }
        FOR_UNROLL(int r=0;r<4;++r){
            uchar4 bits=*((device const uchar4 *)(packed+(idx+r)*16+part));
            const float4 a=float4(bits&uchar4(15))-8.0f,c=float4(bits>>4)-8.0f;
            float scale=float(scales[idx+r]);
            for(uint t=0;t<nt;++t)acc[t][r]=fma(scale,dot(a,lo[t])+dot(c,hi[t]),acc[t][r]);
        }
    }
    for(uint t=0;t<nt;++t)for(uint r=0;r<4;++r){
        float v=simd_sum(acc[t][r]);
        if(lane==0)out[t*height+tile4*4+r]=v;
    }
}
typedef decltype(phone_dense_tile<1>) phone_dense_tile_t;
template [[host_name("phone_dense_tile_1")]] kernel phone_dense_tile_t phone_dense_tile<1>;
template [[host_name("phone_dense_tile_4")]] kernel phone_dense_tile_t phone_dense_tile<4>;
template [[host_name("phone_dense_tile_5")]] kernel phone_dense_tile_t phone_dense_tile<5>;
template [[host_name("phone_dense_tile_var")]] kernel phone_dense_tile_t phone_dense_tile<0>;

template<bool reduce,bool PREWEIGHTED=false>
kernel void phone_ffn_post_impl(device const float4 *moe,device const float4 *shared,
                           device const float *gate,device const float4 *res,device const float *inject,
                           device float4 *out,constant uint *cfg,device const float *weights,uint2 gid[[thread_position_in_grid]]){
    if(gid.x>=cfg[0])return;
    const uint t=gid.y,p=t*cfg[0]+gid.x;
    float4 value;
    if(reduce){
        device const float4 *v=moe+t*8*cfg[0]+gid.x;
        value=v[0]*weights[8*t];
        for(ushort j=1;j<8;++j)value+=v[j*cfg[0]]*weights[8*t+j];
    }else value=moe[p];
    float4 f=PREWEIGHTED?value+shared[p]:value+shared[p]*(1.0f/(1.0f+exp(-gate[t])));
    for(ushort c=0;c<4;++c){
        const uint addr=(4*t+c)*cfg[0]+gid.x;
        out[addr]=res[addr]+f*(2.0f/(1.0f+exp(-inject[t*cfg[1]+c])));
    }
}
// Stock FFN rounds the eight products to float before its ordered add chain.
kernel void phone_rank_post_four(device const float4 *experts,device const float4 *shared,
        device const float *unused,device const float4 *residual,device const float *inject,
        device float4 *out,constant uint *cfg,device const float *weights,
        uint2 gid[[thread_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    if(gid.x>=cfg[0])return;
    const uint t=gid.y;
    const float rank_weight=lane<8?weights[8*t+lane]:0;
    const float gain=lane<4?2.f/(1.f+exp(-inject[t*cfg[1]+lane])):0;
    device const float4 *src=experts+8*t*cfg[0]+gid.x;
    float4 sum=src[0]*simd_shuffle(rank_weight,ushort(0));
    FOR_UNROLL(ushort j=1;j<8;++j){
        const float weight=simd_shuffle(rank_weight,j);
        if(cfg[2])sum=fma(src[j*cfg[0]],weight,sum);
        else{
            const volatile float4 product=src[j*cfg[0]]*weight;
            sum+=float4(product);
        }
    }
    const float4 value=sum+shared[t*cfg[0]+gid.x];
    FOR_UNROLL(ushort c=0;c<4;++c){
        const uint target=(4*t+c)*cfg[0]+gid.x;
        out[target]=fma(value,simd_shuffle(gain,c),residual[target]);
    }
}
typedef decltype(phone_ffn_post_impl<false>) phone_ffn_post_t;
template [[host_name("phone_pair_residual")]] kernel phone_ffn_post_t phone_ffn_post_impl<false,true>;
template [[host_name("phone_pair_residual_reduce")]] kernel phone_ffn_post_t phone_ffn_post_impl<true,true>;
template [[host_name("phone_ffn_post")]] kernel phone_ffn_post_t phone_ffn_post_impl<false>;
template [[host_name("phone_ffn_reduce")]] kernel phone_ffn_post_t phone_ffn_post_impl<true>;
template<typename T>
kernel void phone_ple_direct(device const float *old,device const float *x,device const T *weights,
        device const float *hidden,device const float *gated,device float *cell,device const int *idx,
        device float *out,constant uint *s,uint c[[thread_position_in_grid]]){
    const uint width=s[0],tokens=s[1],kernel_size=s[2],history=s[3],dilation=s[4];
    if(c>=width)return;
    const bool replay=s[5]!=0;
    float cols[32];
    for(uint j=0;j<history;++j)cols[j]=old[replay?idx[j]*width+c:c*history+j];
    for(uint t=0;t<tokens;++t)cols[history+t]=x[t*width+c];
    const uint written=history+(tokens==4?4:0);
    for(uint j=0;j<written;++j)cell[replay?j*width+c:c*history+j]=cols[history+tokens-written+j];
    for(uint t=0;t<tokens;++t){
        float v=0;
        for(uint k=0;k<kernel_size;++k)v=fma(float(weights[c*kernel_size+k]),cols[t+k*dilation],v);
        const uint i=t*width+c;out[i]=hidden[i]+(gated[i]+v/(1.f+exp(-v)));
    }
}
template [[host_name("phone_ple_direct_f32")]] kernel decltype(phone_ple_direct<float>) phone_ple_direct<float>;
template [[host_name("phone_ple_direct_f16")]] kernel decltype(phone_ple_direct<half>) phone_ple_direct<half>;
// Replay stores each history column contiguously. Each lane owns four channels
// across all columns, including when the source and destination state alias.
template<typename T, ushort NT>
kernel void phone_ple_replay_quad(device const float4 *old, device const float4 *x,
        device const T *weights, device const float4 *hidden, device const float4 *gated,
        device float4 *cell, device const int *idx, device float4 *out, constant uint *s,
        uint channel[[thread_position_in_grid]]) {
    const uint stride=s[0]/4;
    if(channel>=stride)return;
    float4 cols[9+NT];
    FOR_UNROLL(ushort j=0;j<9;++j)cols[j]=old[uint(idx[j])*stride+channel];
    FOR_UNROLL(ushort t=0;t<NT;++t)cols[9+t]=x[t*stride+channel];
    constexpr ushort written=NT==4?13:9;
    FOR_UNROLL(ushort j=0;j<written;++j)cell[j*stride+channel]=cols[9+NT-written+j];
    float4 taps[4];
    FOR_UNROLL(ushort k=0;k<4;++k){
        const device T *w=weights+channel*16+k;
        taps[k]=float4(w[0],w[4],w[8],w[12]);
    }
    FOR_UNROLL(ushort t=0;t<NT;++t){
        float4 v=0;
        FOR_UNROLL(ushort k=0;k<4;++k)v=fma(taps[k],cols[t+3*k],v);
        const uint i=t*stride+channel;
        volatile float4 activation=v/(1.f+exp(-v));
        out[i]=hidden[i]+(gated[i]+activation);
    }
}
typedef decltype(phone_ple_replay_quad<float,1>) phone_ple_quad_f32_t;
typedef decltype(phone_ple_replay_quad<half,1>) phone_ple_quad_f16_t;
template [[host_name("phone_ple_quad_f32_1")]] kernel phone_ple_quad_f32_t phone_ple_replay_quad<float,1>;
template [[host_name("phone_ple_quad_f32_4")]] kernel phone_ple_quad_f32_t phone_ple_replay_quad<float,4>;
template [[host_name("phone_ple_quad_f16_1")]] kernel phone_ple_quad_f16_t phone_ple_replay_quad<half,1>;
template [[host_name("phone_ple_quad_f16_4")]] kernel phone_ple_quad_f16_t phone_ple_replay_quad<half,4>;
template<typename T>
kernel void phone_ple_conv(device const float *a,device const T *w,device const float *hidden,
        device const float *gated,device float *out,constant uint *s,uint2 gid[[thread_position_in_grid]]){
    uint c=gid.x,t=gid.y;
    if(c>=s[0])return;
    float v=0;
    for(uint k=0;k<s[2];k++)v=fma(float(w[c*s[2]+k]),a[c*s[5]+(t+k*s[3])*s[4]],v);
    const uint i=t*s[0]+c;out[i]=hidden[i]+(gated[i]+v/(1.0f+exp(-v)));
}
template [[host_name("phone_ple_conv_f32")]] kernel decltype(phone_ple_conv<float>) phone_ple_conv<float>;
template [[host_name("phone_ple_conv_f16")]] kernel decltype(phone_ple_conv<half>) phone_ple_conv<half>;
// The stock Q4 matvec multiplies each quadrant by a power of two.
// Compute those activations and the half-block zero point once per input.
kernel void phone_prepare_native_mv(device const float *x,device float *prepared,constant uint &width,
        uint h [[thread_position_in_grid]]) {
    const device float *v=x+(h/2)*32+(h&1)*8;
    float sumy[2]={};
    float yl[16];
    FOR_UNROLL(short i=0;i<8;i+=2){
        sumy[0]+=v[i]+v[i+1];yl[i]=v[i];yl[i+1]=v[i+1]/256.f;
        sumy[1]+=v[i+16]+v[i+17];yl[i+8]=v[i+16]/16.f;yl[i+9]=v[i+17]/4096.f;
    }
    FOR_UNROLL(short i=0;i<16;++i)prepared[h*16+i]=yl[i];
    prepared[width+h]=sumy[0]+sumy[1];
}
template<short ROWS>
kernel void phone_paired_native_mv(device const block_q4_0 *first_bank,device const block_q4_0 *second_bank,
        device const float *input,device float *out,constant uint2 &shape,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],uint threads[[threads_per_threadgroup]]) {
    const uint first=(tile*(threads/32)+sg)*ROWS;
    const bool second=first>=shape.y;
    const uint row=second?first-shape.y:first;
    const device block_q4_0 *weights=second?second_bank:first_bank;
    device const block_q4_0 *bank[ROWS];
    FOR_UNROLL(short r=0;r<ROWS;++r)bank[r]=weights+(row+r)*(shape.x/32);
    float sums[ROWS]={};
    for(int h=lane;h<int(shape.x)/16;h+=32){
        float yl[16];
        FOR_UNROLL(short i=0;i<16;++i)yl[i]=input[16*h+i];
        const float center=input[int(shape.x)+h];
        FOR_UNROLL(short r=0;r<ROWS;++r)
            sums[r]+=block_q_n_dot_y(bank[r]+h/2,center,yl,(h&1)*8);
    }
    FOR_UNROLL(short r=0;r<ROWS;++r){
        const float sum=simd_sum(sums[r]);
        if(!lane)out[first+r]=sum;
    }
}
template [[host_name("phone_paired_native_mv_2")]] kernel decltype(phone_paired_native_mv<4>) phone_paired_native_mv<2>;
template [[host_name("phone_paired_native_mv_4")]] kernel decltype(phone_paired_native_mv<4>) phone_paired_native_mv<4>;
template [[host_name("phone_paired_native_mv_8")]] kernel decltype(phone_paired_native_mv<4>) phone_paired_native_mv<8>;
template<short ROWS>
kernel void phone_prepared_native_mv(constant ggml_metal_kargs_mul_mv &a,device const char *weights,
        device const float *input,device float *out,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]) {
    const uint first=(tile*FC_mul_mv_nsg+sg)*ROWS;
    device const block_q4_0 *bank[ROWS];
    FOR_UNROLL(short r=0;r<ROWS;++r)bank[r]=(device const block_q4_0 *)(weights+(first+r)*a.nb01);
    float sums[ROWS]={};
    for(int h=lane;h<a.ne00/16;h+=32){
        float yl[16];
        FOR_UNROLL(short i=0;i<16;++i)yl[i]=input[16*h+i];
        const float center=input[a.ne00+h];
        FOR_UNROLL(short r=0;r<ROWS;++r)
            sums[r]+=block_q_n_dot_y(bank[r]+h/2,center,yl,(h&1)*8);
    }
    FOR_UNROLL(short r=0;r<ROWS;++r){
        const float sum=simd_sum(sums[r]);
        if(!lane)out[first+r]=sum;
    }
}
template [[host_name("phone_prepared_native_mv_4")]] kernel decltype(phone_prepared_native_mv<4>) phone_prepared_native_mv<4>;
template [[host_name("phone_prepared_native_mv_8")]] kernel decltype(phone_prepared_native_mv<4>) phone_prepared_native_mv<8>;

template<bool STRIPED>
kernel void phone_conv_scalar(device const float *old,device const float *x,device const float4 *w,
        device float *state,device float *out,constant uint &normalized,constant float &eps,
        uint h[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]]){
    uint first=h*128+(STRIPED?lane:lane*4);float4 values;
    for(ushort j=0;j<4;++j){
        uint c=first+(STRIPED?32*j:j);
        float a=old[3*c],b=old[3*c+1],d=old[3*c+2],e=x[c];
        float z=dot(float4(a,b,d,e),w[c]);values[j]=z/(1.f+exp(-z));
        state[3*c]=b;state[3*c+1]=d;state[3*c+2]=e;
    }
    if(h<normalized)values*=rsqrt(simd_sum(dot(values,values))+eps);
    if(STRIPED){for(ushort j=0;j<4;++j)out[first+32*j]=values[j];}
    else *((device float4 *)(out+first))=values;
}
typedef decltype(phone_conv_scalar<false>) phone_conv_scalar_t;
template [[host_name("phone_conv_step")]] kernel phone_conv_scalar_t phone_conv_scalar<false>;
template [[host_name("phone_conv_scalar_striped")]] kernel phone_conv_scalar_t phone_conv_scalar<true>;


// Gather the three committed history columns once. Each lane owns its
// channels through the pending-history write, including when storage aliases.

kernel void phone_pending_store(device const float *k,device const float *v,device const float *g,
        device const float *beta,device float *ck,device float *cv,device float *cgb,constant uint *s,
        uint i [[thread_position_in_grid]]) {
    const uint nk=s[0]*128,nv=s[1]*128;
    if(i<s[11]*nk){
        const uint t=i/nk,rem=i%nk;
        ck[i]=k[t*s[3]+(rem/128)*s[2]+rem%128];
        return;
    }
    i-=s[11]*nk;
    if(i<s[11]*nv){
        const uint t=i/nv,rem=i%nv;
        cv[i]=v[t*s[5]+(rem/128)*s[4]+rem%128];
        return;
    }
    i-=s[11]*nv;
    if(i<s[11]*s[1]){
        const uint t=i/s[1],h=i%s[1];
        cgb[i]=g[t*s[7]+h*s[6]];
        cgb[s[10]*s[1]+i]=beta[t*s[9]+h*s[8]];
    }
}
template<int T>
kernel void phone_conv_replay_rows(device const float *hist,device const float *input,device const float4 *weights,
        device const int *indices,device float *pending,device float *out,constant uint *s,constant float &eps,
        uint head [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    float4 y[T];
    FOR_UNROLL(int j=0;j<4;++j){
        uint c=head*128+lane+32*j;
        float cols[T+3];
        FOR_UNROLL(int k=0;k<3;++k)cols[k]=hist[indices[k]*s[0]+c];
        FOR_UNROLL(int k=0;k<T;++k)cols[3+k]=input[k*s[1]+c];
        FOR_UNROLL(int k=0;k<(T==1?3:3+T);++k)pending[k*s[0]+c]=cols[k+(T==1)];
        float4 taps=weights[c];
        FOR_UNROLL(int t=0;t<T;++t){
            float z=dot(float4(cols[t],cols[t+1],cols[t+2],cols[t+3]),taps);
            y[t][j]=z/(1.f+exp(-z));
        }
    }
    FOR_UNROLL(int t=0;t<T;++t){
        if(head<s[2])y[t]*=rsqrt(simd_sum(dot(y[t],y[t]))+eps);
        FOR_UNROLL(int j=0;j<4;++j)out[t*s[0]+head*128+lane+32*j]=y[t][j];
    }
}
typedef decltype(phone_conv_replay_rows<4>) phone_conv_replay_rows_t;
template [[host_name("phone_conv_replay")]] kernel phone_conv_replay_rows_t phone_conv_replay_rows<4>;
template [[host_name("phone_conv_replay_five")]] kernel decltype(phone_conv_replay_rows<5>) phone_conv_replay_rows<5>;
template [[host_name("phone_scalar_conv_replay")]] kernel phone_conv_replay_rows_t phone_conv_replay_rows<1>;
// Assign one channel to each thread. For normalized heads, gather each
// native lane's four channels in the same order as the original reduction.
kernel void phone_conv_parallel_four(device const float *hist, device const float *input, device const float4 *weights,
        device const int *indices, device float *pending, device float *out, constant uint *shape, constant float &eps,
        uint head [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint width=shape[0], channel=head*128+tid;
    float cols[7];
    FOR_UNROLL (int j=0;j<3;++j) cols[j]=hist[indices[j]*width+channel];
    FOR_UNROLL (int j=0;j<4;++j) cols[3+j]=input[j*shape[1]+channel];
    FOR_UNROLL (int j=0;j<7;++j) pending[j*width+channel]=cols[j];
    const float4 taps=weights[channel];
    threadgroup float values[4][128];
    FOR_UNROLL (int t=0;t<4;++t) {
        const float z=dot(float4(cols[t],cols[t+1],cols[t+2],cols[t+3]),taps);
        const float y=z/(1.f+exp(-z));
        if(head<shape[2]) values[t][tid]=y;
        else out[t*width+channel]=y;
    }
    if(head>=shape[2]) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 row;
    FOR_UNROLL(int j=0;j<4;++j) row[j]=values[sg][lane+j*32];
    row*=rsqrt(simd_sum(dot(row,row))+eps);
    FOR_UNROLL(int j=0;j<4;++j) out[sg*width+head*128+lane+j*32]=row[j];
}

kernel void phone_conv_parallel_one(device const float *old,device const float *input,device const float4 *weights,
        device float *state,device float *out,constant uint &normalized,constant float &eps,
        uint head [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint channel=head*128+tid;
    const float a=old[3*channel],b=old[3*channel+1],c=old[3*channel+2],d=input[channel];
    const float z=dot(float4(a,b,c,d),weights[channel]);
    const float y=z/(1.f+exp(-z));
    state[3*channel]=b;state[3*channel+1]=c;state[3*channel+2]=d;
    if(head>=normalized) {out[channel]=y;return;}
    threadgroup float values[128];
    values[tid]=y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        float4 row=((threadgroup float4 *)values)[lane];
        row*=rsqrt(simd_sum(dot(row,row))+eps);
        ((device float4 *)(out+head*128))[lane]=row;
    }
}

template<int T>
kernel void phone_conv_view(device const float *x, device const float4 *w, device float *out,
        constant uint *cfg, constant float &eps, uint2 tile [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint first=tile.y*T, head=tile.x, stride=cfg[1];
    float4 y[T];
    FOR_UNROLL(int j=0;j<4;++j){
        const uint c=head*128+lane+32*j;
        float v[T+3];
        FOR_UNROLL(int k=0;k<T+3;++k)v[k]=x[(first+k)*stride+c];
        const float4 taps=w[c];
        FOR_UNROLL(int t=0;t<T;++t){
            float z=dot(float4(v[t],v[t+1],v[t+2],v[t+3]),taps);
            y[t][j]=z/(1.f+exp(-z));
        }
    }
    FOR_UNROLL(int t=0;t<T;++t){
        if(head<cfg[2])y[t]*=rsqrt(simd_sum(dot(y[t],y[t]))+eps);
        FOR_UNROLL(int j=0;j<4;++j)out[(first+t)*stride+head*128+lane+32*j]=y[t][j];
    }
}
typedef decltype(phone_conv_view<1>) phone_conv_view_t;
template [[host_name("phone_conv_view_1")]] kernel phone_conv_view_t phone_conv_view<1>;
template [[host_name("phone_conv_view_2")]] kernel phone_conv_view_t phone_conv_view<2>;
template [[host_name("phone_conv_view_4")]] kernel phone_conv_view_t phone_conv_view<4>;
kernel void phone_conv_qk(device const float *x,device const float4 *w,device float *out,
                          constant uint *cfg,constant float &eps,uint2 tile[[threadgroup_position_in_grid]],
                          ushort lane[[thread_index_in_simdgroup]]){
    const uint head=tile.x,t=tile.y;
    float4 y;
    for(ushort j=0;j<4;++j){
        const uint c=head*128+lane+32*j;
        const float z=dot(float4(*((device const packed_float4 *)(x+c*cfg[0]+t))),w[c]);
        y[j]=z/(1.0f+exp(-z));
    }
    if(head<cfg[2])y*=rsqrt(simd_sum(dot(y,y))+eps);
    for(ushort j=0;j<4;++j)out[t*cfg[1]+head*128+lane+32*j]=y[j];
}
kernel void phone_tile_experts(device const uchar *expert_bank,device const float *input,device const int *ids,
                               device float *out,constant uint *cfg,uint3 tile[[threadgroup_position_in_grid]],
                               ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint t=tile.z,rank=tile.y,group=4*tile.x+sg,row=lane/4,part=(lane%4)*4;
    int expert=ids[t*cfg[4]+rank];
    device float *dst=out+t*cfg[6]+rank*cfg[5]+8*group+row;
    if(expert<0){if((lane&3)==0)*dst=0;return;}
    device const uchar *bank=expert_bank+size_t(expert)*cfg[1]+group*cfg[0]*144;
    device const float *x=input+t*cfg[3]+(rank%cfg[7])*cfg[2]+part;
    float4 sum=0;
    for(uint b=0;b<cfg[0];++b){
        device const uchar *stripe=bank+144*b;
        uchar4 q=*((device const uchar4*)(stripe+lane*4));
        float4 lo=*((device const float4*)(x+32*b)),hi=*((device const float4*)(x+32*b+16));
        float val=dot(float4(q&uchar4(15))-8,lo)+dot(float4(q>>4)-8,hi);
        float d=float(((device const half*)(stripe+128))[row]);
        sum[b&3]=fma(d,val,sum[b&3]);
    }
    float v=(sum.x+sum.y)+(sum.z+sum.w);
    v+=simd_shuffle_xor(v,ushort(2));v+=simd_shuffle_xor(v,ushort(1));
    if((lane&3)==0)*dst=v;
}

// Decode both QKV and the output gate from their existing Q4 buffers. Four
// verification rows share one weight load without concatenating the tensors.
template<int N,int R>
kernel void phone_qkv_batch(device const uchar *a,device const uchar *b,device const float *x,
        device float *out,constant uint *s,uint tile [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
        uint threads [[threads_per_threadgroup]]) {
    const uint first=(tile*(threads/32)+sg)*R, boundary=s[11];
    const bool second=first>=boundary;
    constexpr uint positions=(8u<<6)|(16u<<12)|(24u<<18);
    phone_static_dot_impl<N,R>(second?b:a,x,second?out+boundary:out,s,positions,second?first-boundary:first,lane);
}
typedef decltype(phone_qkv_batch<1,1>) phone_qkv_batch_t;
template [[host_name("phone_qkv_batch_1_1")]] kernel phone_qkv_batch_t phone_qkv_batch<1,1>;
template [[host_name("phone_qkv_batch_1_2")]] kernel phone_qkv_batch_t phone_qkv_batch<1,2>;
template [[host_name("phone_qkv_batch_1_4")]] kernel phone_qkv_batch_t phone_qkv_batch<1,4>;
template [[host_name("phone_qkv_batch_1_8")]] kernel phone_qkv_batch_t phone_qkv_batch<1,8>;
template [[host_name("phone_qkv_batch_4_1")]] kernel phone_qkv_batch_t phone_qkv_batch<4,1>;
template [[host_name("phone_qkv_batch_4_2")]] kernel phone_qkv_batch_t phone_qkv_batch<4,2>;
template [[host_name("phone_qkv_batch_4_4")]] kernel phone_qkv_batch_t phone_qkv_batch<4,4>;
template [[host_name("phone_qkv_batch_4_8")]] kernel phone_qkv_batch_t phone_qkv_batch<4,8>;
kernel void phone_qkvz(device const block_q4_0 *a,device const block_q4_0 *b,device const float *x,
        device float *out,constant uint *s,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint r=(tile.x*4+sg)*4,nb=s[0]/32;
    device const block_q4_0 *w=r<s[1]?a+r*nb:b+(r-s[1])*nb;
    const ushort part=(lane%2)*8;
    float sums[4]={};
    for(uint k=lane/2;k<nb;k+=16){
        device const float *v=x+tile.y*s[0]+k*32+part;
        float yl[16];float sl=0,sh=0;
        FOR_UNROLL(short j=0;j<8;j+=2){
            sl+=v[j]+v[j+1];sh+=v[j+16]+v[j+17];
            yl[j]=v[j];yl[j+1]=v[j+1]/256.f;
            yl[j+8]=v[j+16]/16.f;yl[j+9]=v[j+17]/4096.f;
        }
        FOR_UNROLL(short j=0;j<4;j++)sums[j]+=block_q_n_dot_y(w+j*nb+k,sl+sh,yl,part);
    }
    FOR_UNROLL(short j=0;j<4;j++){float v=simd_sum(sums[j]);if(!lane)out[tile.y*s[2]+r+j]=v;}
}
template<int GAMMAS>
kernel void phone_post_rms_calc(device const float4 *x,device const float4 *residual,device const float *gate,
        device float4 *out,constant uint *s,constant float &eps,device const float4 *gamma,device const float4 *second,uint r[[threadgroup_position_in_grid]],
        ushort ti[[thread_index_in_threadgroup]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup float partial[16];
    float alpha=2.f/(1.f+exp(-gate[(r/4)*s[1]+r%4]));
    const uint i=r*512+ti;
    float4 value=fma(x[(r/4)*512+ti],float4(alpha),residual[i]);
    out[i]=value;
    if constexpr(GAMMAS==2){
        const float4 next=fma(x[(r/4)*512+ti+256],float4(alpha),residual[i+256]);
        out[i+256]=next;
        float sum=simd_sum(dot(value,value)+dot(next,next));
        if(!lane)partial[sg]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum=simd_sum(lane<8?partial[lane]:0.f);
        float inv=rsqrt(sum*(1.f/2048)+eps);
        const float4 u=value*inv,v=next*inv;
        const uint j=(r%4)*512+ti;
        out[s[0]*512+i]=u*gamma[j];out[s[0]*512+i+256]=v*gamma[j+256];
        out[2*s[0]*512+i]=u*second[j];out[2*s[0]*512+i+256]=v*second[j+256];
        return;
    }
    float sum=simd_sum(dot(value,value));
    if(!lane)partial[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(lane<16?partial[lane]:0.f);
    const float scale=1.f/sqrt(sum/float(s[2])+eps);
    const float4 v=value*scale;
    if constexpr(GAMMAS>0)out[s[0]*512+i]=v*gamma[(r%4)*512+ti];
    else out[s[0]*512+i]=v;
    if constexpr(GAMMAS==2)out[2*s[0]*512+i]=v*second[(r%4)*512+ti];
}
template [[host_name("phone_post_rms")]] kernel decltype(phone_post_rms_calc<0>) phone_post_rms_calc<0>;
template [[host_name("phone_post_rms_one")]] kernel decltype(phone_post_rms_calc<1>) phone_post_rms_calc<1>;
template [[host_name("phone_post_rms_two")]] kernel decltype(phone_post_rms_calc<2>) phone_post_rms_calc<2>;
template<int DOWN_LANES,bool TILED=false,int SLAB=1,int GATE_LANES=4>
kernel void phone_expert_tile(device const uchar *gate,device const uchar *up,device const uchar *down,
        device const float *input,device const int *ids,device float *out,constant uint *s,
        uint2 tile[[threadgroup_position_in_grid]],ushort ti[[thread_index_in_threadgroup]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const int id=ids[tile.y];
    out+=(tile.x*8+tile.y)*2048;
    if(id<0){for(uint r=ti;r<2048;r+=256)out[r]=0;return;}
    gate+=ulong(id)*s[1];up+=ulong(id)*s[1]+s[6];down+=ulong(id)*s[3];
    input+=(tile.y%s[5])*s[4];
    threadgroup float hidden[32*SLAB];
    float g[4*SLAB]={},u[4*SLAB]={};
    const uint base=tile.x*32*SLAB+sg*4*SLAB,part=lane%GATE_LANES*(16/GATE_LANES);
    for(uint k=lane/GATE_LANES;k<64;k+=32/GATE_LANES){
        device const float4 *xp=(device const float4 *)(input+k*32+part);
        if constexpr(GATE_LANES!=4){
            float4 lo[4/GATE_LANES],hi[4/GATE_LANES];
            float offset=0;
            FOR_UNROLL(int q=0;q<4/GATE_LANES;++q){
                lo[q]=xp[q];hi[q]=xp[4+q];offset+=dot(lo[q]+hi[q],float4(-8.f));
            }
            FOR_UNROLL(int r=0;r<4*SLAB;++r){
                device const block_q4_0 &gb=((device const block_q4_0 *)(gate+(base+r)*s[0]))[k];
                device const block_q4_0 &ub=((device const block_q4_0 *)(up+(base+r)*s[0]))[k];
                float ag=offset,au=offset;
                FOR_UNROLL(int q=0;q<4/GATE_LANES;++q){
                    uchar4 a=uchar4(*(device const packed_uchar4 *)(gb.qs+part+4*q));
                    uchar4 b=uchar4(*(device const packed_uchar4 *)(ub.qs+part+4*q));
                    ag+=dot(float4(a&15),lo[q])+dot(float4(a>>4),hi[q]);
                    au+=dot(float4(b&15),lo[q])+dot(float4(b>>4),hi[q]);
                }
                g[r]=fma(float(gb.d),ag,g[r]);u[r]=fma(float(ub.d),au,u[r]);
            }
        }else{
        float4 lo=xp[0],hi=xp[4];
        FOR_UNROLL(int r=0;r<4*SLAB;++r){
            device const block_q4_0 &gb=((device const block_q4_0 *)(gate+(base+r)*s[0]))[k];
            device const block_q4_0 &ub=((device const block_q4_0 *)(up+(base+r)*s[0]))[k];
            uchar4 a=uchar4(*(device const packed_uchar4 *)(gb.qs+part));
            uchar4 b=uchar4(*(device const packed_uchar4 *)(ub.qs+part));
            g[r]=fma(float(gb.d),dot(float4(a&15)-8,lo)+dot(float4(a>>4)-8,hi),g[r]);
            u[r]=fma(float(ub.d),dot(float4(b&15)-8,lo)+dot(float4(b>>4)-8,hi),u[r]);
        }
        }
    }
    FOR_UNROLL(int r=0;r<4*SLAB;++r){
        float a=simd_sum(g[r]),b=simd_sum(u[r]);
        if(!lane)hidden[sg*4*SLAB+r]=b*(a/(1.f+exp(-a)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p=lane%DOWN_LANES;
    for(uint r=ti/DOWN_LANES;r<2048;r+=256/DOWN_LANES){
        float total=0;
        FOR_UNROLL(int block=0;block<SLAB;++block){
        uint k=tile.x*SLAB+block;
        device const block_q4_0 &q=((device const block_q4_0 *)(down+r*s[2]))[k];
        device const uchar *stripe=down+(s[7]?k*256+r/8:(r/8)*16+k)*144;
        device const uchar *nibbles=TILED?stripe+16*(r%8):q.qs;
        const float scale=TILED?float(((device const half *)(stripe+128))[r%8]):float(q.d);
        float val=0;
        FOR_UNROLL(int j=0;j<4/DOWN_LANES;++j){
            uchar4 a=uchar4(*(device const packed_uchar4 *)(nibbles+4*(p+j*DOWN_LANES)));
            uint i=p+j*DOWN_LANES;
            threadgroup const float4 *v=(threadgroup const float4 *)(hidden+32*block);
            val+=dot(float4(a&15)-8,v[i])+dot(float4(a>>4)-8,v[i+4]);
        }
        if constexpr(DOWN_LANES==4){val+=simd_shuffle_xor(val,ushort(2));val+=simd_shuffle_xor(val,ushort(1));}
        total=fma(val,scale,total);
        }
        if(!p)out[r]=total;
    }
}
template [[host_name("phone_gatepart_r1")]] kernel decltype(phone_expert_tile<1,false,1,1>) phone_expert_tile<1,false,1,1>;
template [[host_name("phone_gatepart_r2")]] kernel decltype(phone_expert_tile<1,false,1,2>) phone_expert_tile<1,false,1,2>;
template [[host_name("phone_gatepart_p1")]] kernel decltype(phone_expert_tile<1,true,1,1>) phone_expert_tile<1,true,1,1>;
template [[host_name("phone_gatepart_p2")]] kernel decltype(phone_expert_tile<1,true,1,2>) phone_expert_tile<1,true,1,2>;
template [[host_name("phone_slab_r2")]] kernel decltype(phone_expert_tile<1,false,2>) phone_expert_tile<1,false,2>;
template [[host_name("phone_slab_p2")]] kernel decltype(phone_expert_tile<1,true,2>) phone_expert_tile<1,true,2>;
template [[host_name("phone_slab_r4")]] kernel decltype(phone_expert_tile<1,false,4>) phone_expert_tile<1,false,4>;
template [[host_name("phone_slab_p4")]] kernel decltype(phone_expert_tile<1,true,4>) phone_expert_tile<1,true,4>;
template [[host_name("phone_expert_tile1")]] kernel decltype(phone_expert_tile<1>) phone_expert_tile<1>;
template [[host_name("phone_expert_tile4")]] kernel decltype(phone_expert_tile<4>) phone_expert_tile<4>;
template [[host_name("phone_expert_packed_tile1")]] kernel decltype(phone_expert_tile<1,true>) phone_expert_tile<1,true>;
template [[host_name("phone_expert_packed_tile4")]] kernel decltype(phone_expert_tile<4,true>) phone_expert_tile<4,true>;

template<int N,int LANES,bool PACKED>
inline void phone_four_tile_calc(device const uchar *gate,device const uchar *up,device const uchar *down,
        device const float *x,device float *out,constant uint *s,uint routes,uint block,ushort ti,ushort lane,ushort sg,threadgroup float *h){
    uint src[N],dst[N];
    FOR_UNROLL(int t=0;t<N;++t){
        uint j=(routes>>(6*t))&63;
        src[t]=(j/8)*s[8]+((j%8)%s[5])*s[4];dst[t]=(block*32+j)*2048;
    }
    float ga[4][N]={},ua[4][N]={};
    uint base=block*32+4*sg,part=4*(lane%4);
    for(uint k=lane/4;k<64;k+=8){
        float4 lo[N],hi[N];
        FOR_UNROLL(int t=0;t<N;++t){
            device const float4 *v=(device const float4 *)(x+src[t]+32*k+part);
            lo[t]=v[0];hi[t]=v[4];
        }
        FOR_UNROLL(int r=0;r<4;++r){
            device const block_q4_0 &g=((device const block_q4_0 *)(gate+(base+r)*s[0]))[k];
            device const block_q4_0 &u=((device const block_q4_0 *)(up+(base+r)*s[0]))[k];
            uchar4 a=uchar4(*(device const packed_uchar4 *)(g.qs+part)),b=uchar4(*(device const packed_uchar4 *)(u.qs+part));
            float4 gl=float4(a&15)-8,gh=float4(a>>4)-8,ul=float4(b&15)-8,uh=float4(b>>4)-8;
            FOR_UNROLL(int t=0;t<N;++t){
                ga[r][t]=fma(float(g.d),dot(gl,lo[t])+dot(gh,hi[t]),ga[r][t]);
                ua[r][t]=fma(float(u.d),dot(ul,lo[t])+dot(uh,hi[t]),ua[r][t]);
            }
        }
    }
    FOR_UNROLL(int r=0;r<4;++r)FOR_UNROLL(int t=0;t<N;++t){
        float g=simd_sum(ga[r][t]),u=simd_sum(ua[r][t]);if(!lane)h[t*32+sg*4+r]=u*(g/(1+exp(-g)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p=lane%LANES;
    for(uint r=ti/LANES;r<2048;r+=256/LANES){
        device const block_q4_0 &q=((device const block_q4_0 *)(down+r*s[2]))[block];
        device const uchar *stripe=down+(s[7]?block*256+r/8:(r/8)*16+block)*144;
        device const uchar *qs=PACKED?stripe+16*(r%8):q.qs;
        const float scale=PACKED?float(((device const half *)(stripe+128))[r%8]):float(q.d);
        float sum[N]={};
        FOR_UNROLL(int j=0;j<4/LANES;++j){
            uint i=p+j*LANES;uchar4 z=uchar4(*(device const packed_uchar4 *)(qs+4*i));
            float4 a=float4(z&15)-8,b=float4(z>>4)-8;
            FOR_UNROLL(int t=0;t<N;++t){threadgroup const float4 *v=(threadgroup const float4 *)(h+t*32);sum[t]+=dot(a,v[i])+dot(b,v[i+4]);}
        }
        FOR_UNROLL(int t=0;t<N;++t){
            float v=sum[t];if constexpr(LANES==4){v+=simd_shuffle_xor(v,ushort(2));v+=simd_shuffle_xor(v,ushort(1));}
            if(!p)out[dst[t]+r]=v*scale;
        }
    }
}
template<int LANES,bool PACKED>
kernel void phone_four_expert_tiles(device const uchar *g,device const uchar *u,device const uchar *d,device const float *x,
        device const uint2 *map,device float *out,constant uint *s,uint2 tile[[threadgroup_position_in_grid]],
        ushort ti[[thread_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float h[4*32];uint2 item=map[tile.y];if(!item.x)return;
    if(item.x==UINT_MAX){for(uint r=ti;r<2048;r+=256)out[(tile.x*32+tile.y)*2048+r]=0;return;}
    uint id=item.x&255;g+=ulong(id)*s[1];u+=ulong(id)*s[1]+s[6];d+=ulong(id)*s[3];
    switch(item.x>>8){
        case 1:phone_four_tile_calc<1,LANES,PACKED>(g,u,d,x,out,s,item.y,tile.x,ti,lane,sg,h);break;
        case 2:phone_four_tile_calc<2,LANES,PACKED>(g,u,d,x,out,s,item.y,tile.x,ti,lane,sg,h);break;
        case 3:phone_four_tile_calc<3,LANES,PACKED>(g,u,d,x,out,s,item.y,tile.x,ti,lane,sg,h);break;
        case 4:phone_four_tile_calc<4,LANES,PACKED>(g,u,d,x,out,s,item.y,tile.x,ti,lane,sg,h);break;
    }
}
template [[host_name("phone_four_raw1")]] kernel decltype(phone_four_expert_tiles<1,false>) phone_four_expert_tiles<1,false>;
template [[host_name("phone_four_packed1")]] kernel decltype(phone_four_expert_tiles<1,true>) phone_four_expert_tiles<1,true>;
template [[host_name("phone_four_raw4")]] kernel decltype(phone_four_expert_tiles<4,false>) phone_four_expert_tiles<4,false>;
template [[host_name("phone_four_packed4")]] kernel decltype(phone_four_expert_tiles<4,true>) phone_four_expert_tiles<4,true>;
kernel void phone_expert_tile_sum(device const float4 *parts,device float4 *out,constant uint2 &cfg,uint i[[thread_position_in_grid]]){
    float4 sum=parts[i];for(uint k=1;k<cfg.y;++k)sum+=parts[k*cfg.x+i];out[i]=sum;
}
template<bool ROUND>
kernel void phone_qsa_rotate_impl(device const float4 *x,device const float4 *gamma,device const float4 *angles,
        device float4 *out,constant uint *s,constant float &eps,uint2 head[[threadgroup_position_in_grid]],
        ushort ti[[thread_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[2];threadgroup float4 unit[64];
    float4 v=x[head.y*s[1]+head.x*s[0]+ti];
    float sum=simd_sum(dot(v,v));
    if(!lane)partial[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(lane<2?partial[lane]:0.f);
    const float scale=1.f/sqrt(sum/float(s[5])+eps);
    if constexpr(ROUND){
        volatile float4 normalized=v*scale;
        unit[ti]=float4(normalized)*gamma[ti];
    }else unit[ti]=(v*scale)*gamma[ti];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 value=unit[ti];
    if(ti>=s[3] && ti<s[3]+s[4]){
        uint half_width=s[4]/2,first=s[3]+(ti-s[3])%half_width;
        float4 a=unit[first],b=unit[first+half_width];
        float4 cs=angles[head.y*64+first],sn=angles[head.y*64+first+half_width];
        value=ti<first+half_width?a*cs-b*sn:a*sn+b*cs;
    }
    out[(head.y*s[2]+head.x)*64+ti]=value;
}
template [[host_name("phone_qsa_norm_rotate")]] kernel decltype(phone_qsa_rotate_impl<false>) phone_qsa_rotate_impl<false>;
template [[host_name("phone_qsa_norm_rotate_rounded")]] kernel decltype(phone_qsa_rotate_impl<true>) phone_qsa_rotate_impl<true>;
kernel void phone_dual_norm(device const float4 *x,device const float4 *a,device const float4 *b,
        device float4 *out,constant float &eps,constant uint &rows,uint row[[threadgroup_position_in_grid]],
        ushort ti[[thread_index_in_threadgroup]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    uint start=row*512,offset=(row%4)*512+ti;
    float4 u=x[start+ti],v=x[start+ti+256];
    float sum=simd_sum(dot(u,u)+dot(v,v));threadgroup float partial[8];
    if(!lane)partial[sg]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){float s=lane<8?partial[lane]:0.f;s=simd_sum(s);if(!lane)partial[0]=rsqrt(s*(1.f/2048)+eps);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=partial[0];u*=inv;v*=inv;
    out[start+ti]=u*a[offset];out[start+ti+256]=v*a[offset+256];
    out[(rows+row)*512+ti]=u*b[offset];out[(rows+row)*512+ti+256]=v*b[offset+256];
}
inline void phone_hc_down_row(device const block_q4_0 *w,device const float *x,device const block_q4_0 *inject,
        device float *out,uint nt,uint r,uint t,ushort lane,ushort sg,threadgroup float *partial){
    const uint part=(lane%2)*8;
    device const block_q4_0 *weights=r<256?w+256*r:inject+256*(r-256);
    float sum=0;
    for(uint k=sg*16+lane/2;k<256;k+=64){
        device const float *v=x+t*8192+k*32+part;
        float yl[16],sl=0,sh=0;
        FOR_UNROLL(short j=0;j<8;j+=2){
            sl+=v[j]+v[j+1];sh+=v[j+16]+v[j+17];
            yl[j]=v[j];yl[j+1]=v[j+1]/256.f;yl[j+8]=v[j+16]/16.f;yl[j+9]=v[j+17]/4096.f;
        }
        sum+=block_q_n_dot_y(weights+k,sl+sh,yl,part);
    }
    float v=simd_sum(sum);if(!lane)partial[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg && !lane){
        v=((partial[0]+partial[1])+(partial[2]+partial[3]))*0.25f;
        if(r<256)out[t*256+r]=v/(1.f+exp(-v));
        else out[nt*256+t*4+(r-256)]=v;
    }
}

// Use the BF16 matvec's two-row reduction order so fusion preserves the
// projected values. The first 256 rows use SiLU; the four injection rows stay linear.
kernel void flash_bf16_hc_project(
        device const ushort4 *down,
        device const float4 *input,
        device const ushort4 *inject,
        device float *output,
        uint3 group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint vectors_per_row = 8192/4;
    const uint row = 2*group.x;
    device const ushort4 *weights = row < 256 ? down + row*vectors_per_row
                                               : inject + (row - 256)*vectors_per_row;
    float sums[2] = {};
    for (uint k = (simd*16 + lane/2)*8 + (lane%2)*4; k < vectors_per_row; k += 512) {
        for (uint r = 0; r < 2; ++r) {
            float subtotal = 0;
            for (uint i = 0; i < 4; ++i) {
                const float4 weight = as_type<float4>(uint4(weights[r*vectors_per_row + k + i]) << 16);
                subtotal += dot(weight, input[k + i]);
            }
            sums[r] += subtotal;
        }
    }
    threadgroup float parts[2][4];
    for (uint r = 0; r < 2; ++r) {
        const float sum = simd_sum(sums[r]);
        if (lane == 0) parts[r][simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        for (uint r = 0; r < 2; ++r) {
            const float value = simd_sum(lane < 4 ? parts[r][lane] : 0.f)*0.25f;
            if (lane == 0) output[row + r] = row < 256 ? value/(1.f + exp(-value)) : value;
        }
    }
}

kernel void phone_hc_down(device const block_q4_0 *w,device const float *x,device const block_q4_0 *inject,
        device float *out,constant uint &nt,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[4];
    phone_hc_down_row(w,x,inject,out,nt,tile.x,tile.y,lane,sg,partial);
}
kernel void phone_hc_paired(device const block_q4_0 *a,device const float *xa,device const block_q4_0 *b,
        device const float *xb,device const block_q4_0 *inject,device float *out,constant uint &nt,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[4];
    bool second=tile.x>=260;
    phone_hc_down_row(second?b:a,second?xb:xa,inject,second?out+260*nt:out,nt,second?tile.x-260:tile.x,tile.y,lane,sg,partial);
}
template<int GROUPS,int TOKENS,int MODE=0>
inline void phone_hc_project_row(device const block_q4_0 *w,device const float *x,device const block_q4_0 *inject,
        device float *out,uint nt,uint2 tile,uint r,ushort lane,ushort sg,threadgroup float (&partial)[TOKENS][GROUPS]){
    const uint part=(lane%4)*4;
    device const block_q4_0 *row=r<256?w+256*r:inject+256*(r-256);
    float accum[TOKENS]={};
    for(uint g=sg*8+lane/4;g<256;g+=GROUPS*8){
        uchar4 q;float d;
        if constexpr(MODE&1){
            q=phone_paired_nibbles((device const uint*)row+9*(g/2),lane,d);
        }else{
            q=uchar4(*(device const packed_uchar4 *)(row[g].qs+part));d=row[g].d;
        }
        float4 low,high;
        if constexpr(MODE&2){
            low=as_type<float4>(uint4(q&15)|0x4b000000u)-8388616.f;
            high=as_type<float4>(uint4(q>>4)|0x4b000000u)-8388616.f;
        }else{
            low=float4(q&uchar4(15))-8;high=float4(q>>4)-8;
        }
        FOR_UNROLL(int t=0;t<TOKENS;++t){
            device const float4 *v=(device const float4 *)(x+(tile.y+t)*8192+g*32+part);
            accum[t]=fma(d,dot(low,v[0])+dot(high,v[4]),accum[t]);
        }
    }
    FOR_UNROLL(int t=0;t<TOKENS;++t){
        float v=simd_sum(accum[t]);if(!lane)partial[t][sg]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg && lane<TOKENS){
        float sum=0;
        FOR_UNROLL(int j=0;j<GROUPS;++j)sum+=partial[lane][j];
        sum*=0.25f;uint t=tile.y+lane;
        if(r<256)out[t*256+r]=sum/(1.f+exp(-sum));else out[nt*256+t*4+r-256]=sum;
    }
}
template<ushort N,ushort W,bool BIT>
inline void phone_hc_dual_calc(device const block_q4_0 *w,device const float *x,device const block_q4_0 *inj,
        device float *out,uint nt,uint2 tile,ushort lane,ushort sg,threadgroup float *partial){
    constexpr ushort parts=32/W;
    const uint r=tile.x*parts+lane/W,local=(lane%W)*parts,part=(local%4)*4;
    device const block_q4_0 *row=r<256?w+r*256:inj+(r-256)*256;
    float acc[N][parts]={};
    for(ushort i=0;i<8;i++){
        const ushort k=sg*8+local/4+32*i;
        const device block_q4_0 &q=row[k];
        for(ushort h=0;h<parts;h++){
            const uchar4 z=uchar4(*(const device packed_uchar4 *)(q.qs+part+4*h));
            float4 lo,hi;
            if constexpr(BIT){lo=as_type<float4>(uint4(z&15)|0x4b000000u)-8388616.f;hi=as_type<float4>(uint4(z>>4)|0x4b000000u)-8388616.f;}
            else{lo=float4(z&15)-8;hi=float4(z>>4)-8;}
            for(ushort t=0;t<N;t++){
                const device float4 *v=(device const float4*)(x+t*8192+32*k+part+4*h);
                acc[t][h]=fma(float(q.d),dot(lo,v[0])+dot(hi,v[4]),acc[t][h]);
            }
        }
    }

    for(ushort t=0;t<N;t++){
        volatile float ary[parts];
        for(ushort h=0;h<parts;h++)ary[h]=acc[t][h];
        volatile float p0=ary[0]+ary[1];float val=p0;
        if constexpr(parts==4){volatile float p1=ary[2]+ary[3];val=p0+p1;}
        for(ushort mask=1;mask<W;mask*=2)val+=simd_shuffle_xor(val,mask);
        if(lane%W==0)partial[(t*parts+lane/W)*4+sg]=val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg && lane%W<N){
        ushort t=lane%W;float sum=0;for(ushort j=0;j<4;j++)sum+=partial[(t*parts+lane/W)*4+j];
        sum*=0.25f;if(r<256)out[t*256+r]=sum/(1.f+exp(-sum));else out[nt*256+t*4+r-256]=sum;
    }
}
template<ushort N,ushort W,bool BIT>
kernel void phone_hc_dual(device const block_q4_0 *w,device const float *x,device const block_q4_0 *inj,
        device float *out,constant uint &nt,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[N*(32/W)*4];
    phone_hc_dual_calc<N,W,BIT>(w,x,inj,out,nt,tile,lane,sg,partial);
}
template<ushort N>
kernel void phone_hc_paired_dual(device const block_q4_0 *a,device const float *xa,device const block_q4_0 *b,
        device const float *xb,device const block_q4_0 *inj,device float *out,constant uint &nt,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    // The forecast projection has 256 rows. The actual projection also emits four injection factors.
    if(tile.y && tile.x>=128)return;
    threadgroup float partial[N*2*4];
    phone_hc_dual_calc<N,16,true>(tile.y?b:a,tile.y?xb:xa,inj,out+(tile.y?260*N:0),nt,tile,lane,sg,partial);
}
template [[host_name("phone_hc_paired_dual_1")]] kernel decltype(phone_hc_paired_dual<1>) phone_hc_paired_dual<1>;
template [[host_name("phone_hc_paired_dual_4")]] kernel decltype(phone_hc_paired_dual<1>) phone_hc_paired_dual<4>;
template [[host_name("phone_hc_dual_1")]] kernel decltype(phone_hc_dual<1,16,true>) phone_hc_dual<1,16,true>;
template [[host_name("phone_hc_dual_4")]] kernel decltype(phone_hc_dual<1,16,true>) phone_hc_dual<4,16,true>;
kernel void phone_ple_prepare(device const float4 *key,device const float4 *query,device const float4 *value,
        device const float4 *gamma,device float4 *out,constant uint &rows,constant float &eps,
        uint row[[threadgroup_position_in_grid]],ushort ti[[thread_index_in_threadgroup]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint idx=row*512+ti;
    threadgroup float4 dots[16];
    threadgroup float norms[16];
    float4 subtotal=simd_sum(key[idx]*query[idx]);
    if(!lane)dots[sg]=subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total=simd_sum(lane<16?dots[lane]:float4(0));
    float s=(total.x+total.y+total.z+total.w)*(1.f/sqrt(2048.f));
    float weight=1.f/(1.f+exp(-sign(s)*sqrt(max(abs(s),1e-6f))));
    float4 y=weight*value[row/4*512+ti];
    float sub=simd_sum(dot(y,y));if(!lane)norms[sg]=sub;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm=1.f/sqrt(simd_sum(lane<16?norms[lane]:0.f)/2048.f+eps);
    out[idx]=y;out[rows*512+idx]=(y*norm)*gamma[(row%4)*512+ti];
}
template<int GROUPS>
kernel void phone_hc_down_matrix(device const block_q4_0 *w,device const float *x,device const block_q4_0 *inject,
        device float *out,constant uint &nt,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint m=((lane/4)&4)+(lane/2)%4,n=((lane/4)&2)*2+(lane%2)*2;
    uint r=tile*8+m;
    device const block_q4_0 *row=tile<32?w+r*256:inject+min(uint(m),3u)*256;
    float2 sum=0;
    for(uint k=sg;k<256;k+=GROUPS){
        simdgroup_float8x8 prod=make_filled_simdgroup_matrix<float,8>(0.f);
        const device block_q4_0 &q=row[k];
        FOR_UNROLL(int z=0;z<4;++z){
            uchar2 bits=uchar2(*(device const packed_uchar2 *)(q.qs+(8*z+n)%16));
            half2 v=half2(z<2?(bits&15):(bits>>4))-half2(8);
            simdgroup_half8x8 a;a.thread_elements()[0]=v.x;a.thread_elements()[1]=v.y;
            simdgroup_float8x8 b;
            b.thread_elements()[0]=x[(n%4)*8192+32*k+8*z+m];
            b.thread_elements()[1]=x[((n+1)%4)*8192+32*k+8*z+m];
            simdgroup_multiply_accumulate(prod,a,b,prod);
        }
        sum=fma(float2(q.d),float2(prod.thread_elements()[0],prod.thread_elements()[1]),sum);
    }
    threadgroup float2 partial[GROUPS][32];
    partial[sg][lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0 && n<4 && r<260){
        float2 v=partial[0][lane];
        FOR_UNROLL(int j=1;j<GROUPS;++j)v+=partial[j][lane];
        v*=0.25f;
        if(r<256){
            v=v/(1.f+exp(-v));
            out[n*256+r]=v.x;out[(n+1)*256+r]=v.y;
        }else{
            out[nt*256+n*4+r-256]=v.x;out[nt*256+(n+1)*4+r-256]=v.y;
        }
    }
}
typedef decltype(phone_hc_down_matrix<4>) phone_hc_down_matrix_t;
template [[host_name("phone_hc_down_matrix_4")]] kernel phone_hc_down_matrix_t phone_hc_down_matrix<4>;
template [[host_name("phone_hc_down_matrix_8")]] kernel phone_hc_down_matrix_t phone_hc_down_matrix<8>;
template<int G,int N,int R>
kernel void phone_hc_project_band(device const block_q4_0 *main,device const float4 *x,
        device const block_q4_0 *inject,device float *out,constant uint &nt,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]],ushort ti[[thread_index_in_threadgroup]]){
    const uint row=tile*R, part=lane%4;
    device const block_q4_0 *rows=row<256?main+row*256:inject+(row-256)*256;
    float sums[R][N]={};
    for(uint k=sg*8+lane/4;k<256;k+=G*8){
        float4 lo[N],hi[N];
        FOR_UNROLL(int t=0;t<N;++t){lo[t]=x[t*2048+k*8+part];hi[t]=x[t*2048+k*8+part+4];}
        FOR_UNROLL(int r=0;r<R;++r){
            const device auto &q=rows[r*256+k];
            const uchar4 bits=uchar4(*(device const packed_uchar4 *)(q.qs+4*part));
            const float4 a=float4(bits&15)-8,b=float4(bits>>4)-8;
            FOR_UNROLL(int t=0;t<N;++t)sums[r][t]=fma(float(q.d),dot(a,lo[t])+dot(b,hi[t]),sums[r][t]);
        }
    }
    threadgroup float partial[N*R][G];
    FOR_UNROLL(int r=0;r<R;++r)FOR_UNROLL(int t=0;t<N;++t){
        float sum=simd_sum(sums[r][t]);if(!lane)partial[t*R+r][sg]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(ti<N*R){
        float sum=0;FOR_UNROLL(int i=0;i<G;++i)sum+=partial[ti][i];
        const uint r=row+ti%R,t=ti/R;sum*=0.25f;
        if(r<256)out[t*256+r]=sum/(1.f+exp(-sum));
        else out[nt*256+t*4+r-256]=sum;
    }
}
typedef decltype(phone_hc_project_band<4,4,2>) phone_hc_project_band_t;
template [[host_name("phone_hcp_band_2_1_2")]] kernel phone_hc_project_band_t phone_hc_project_band<2,1,2>;
template [[host_name("phone_hcp_band_2_1_4")]] kernel phone_hc_project_band_t phone_hc_project_band<2,1,4>;
template [[host_name("phone_hcp_band_2_4_2")]] kernel phone_hc_project_band_t phone_hc_project_band<2,4,2>;
template [[host_name("phone_hcp_band_2_4_4")]] kernel phone_hc_project_band_t phone_hc_project_band<2,4,4>;
template [[host_name("phone_hcp_band_4_1_2")]] kernel phone_hc_project_band_t phone_hc_project_band<4,1,2>;
template [[host_name("phone_hcp_band_4_1_4")]] kernel phone_hc_project_band_t phone_hc_project_band<4,1,4>;
template [[host_name("phone_hcp_band_4_4_2")]] kernel phone_hc_project_band_t phone_hc_project_band<4,4,2>;
template [[host_name("phone_hcp_band_4_4_4")]] kernel phone_hc_project_band_t phone_hc_project_band<4,4,4>;
template [[host_name("phone_hcp_band_8_1_2")]] kernel phone_hc_project_band_t phone_hc_project_band<8,1,2>;
template [[host_name("phone_hcp_band_8_1_4")]] kernel phone_hc_project_band_t phone_hc_project_band<8,1,4>;
template [[host_name("phone_hcp_band_8_4_2")]] kernel phone_hc_project_band_t phone_hc_project_band<8,4,2>;
template [[host_name("phone_hcp_band_8_4_4")]] kernel phone_hc_project_band_t phone_hc_project_band<8,4,4>;
template<int GROUPS,int TOKENS,int MODE=0>
kernel void phone_hc_project(device const block_q4_0 *w,device const float *x,device const block_q4_0 *inject,
        device float *out,constant uint &nt,uint2 tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[TOKENS][GROUPS];
    phone_hc_project_row<GROUPS,TOKENS,MODE>(w,x,inject,out,nt,tile,tile.x,lane,sg,partial);
}
typedef decltype(phone_hc_project<4,1>) phone_hcp_unpack_t;
template [[host_name("phone_hcp_unpack_1_1")]] kernel phone_hcp_unpack_t phone_hc_project<4,1,1>;
template [[host_name("phone_hcp_unpack_1_2")]] kernel phone_hcp_unpack_t phone_hc_project<4,1,2>;
template [[host_name("phone_hcp_unpack_1_3")]] kernel phone_hcp_unpack_t phone_hc_project<4,1,3>;
template [[host_name("phone_hcp_unpack_4_1")]] kernel phone_hcp_unpack_t phone_hc_project<4,4,1>;
template [[host_name("phone_hcp_unpack_4_2")]] kernel phone_hcp_unpack_t phone_hc_project<4,4,2>;
template [[host_name("phone_hcp_unpack_4_3")]] kernel phone_hcp_unpack_t phone_hc_project<4,4,3>;
template<int GROUPS,int TOKENS>
kernel void phone_hc_paired_project(device const block_q4_0 *a,device const float *xa,device const block_q4_0 *b,
        device const float *xb,device const block_q4_0 *inject,device float *out,constant uint &nt,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[TOKENS][GROUPS];
    const bool second=tile.x>=260;
    phone_hc_project_row<GROUPS,TOKENS>(second?b:a,second?xb:xa,inject,second?out+260*nt:out,
                                       nt,tile,second?tile.x-260:tile.x,lane,sg,partial);
}
typedef decltype(phone_hc_paired_project<2,1>) phone_hc_paired_project_t;
template [[host_name("phone_hc_paired_project_2_1")]] kernel phone_hc_paired_project_t phone_hc_paired_project<2,1>;
template [[host_name("phone_hc_paired_project_2_4")]] kernel phone_hc_paired_project_t phone_hc_paired_project<2,4>;
template [[host_name("phone_hc_paired_project_4_1")]] kernel phone_hc_paired_project_t phone_hc_paired_project<4,1>;
template [[host_name("phone_hc_paired_project_4_4")]] kernel phone_hc_paired_project_t phone_hc_paired_project<4,4>;
template [[host_name("phone_hc_paired_project_8_1")]] kernel phone_hc_paired_project_t phone_hc_paired_project<8,1>;
template [[host_name("phone_hc_paired_project_8_4")]] kernel phone_hc_paired_project_t phone_hc_paired_project<8,4>;
typedef decltype(phone_hc_project<2,1>) phone_hc_project_t;
template [[host_name("phone_hc_project_2_1")]] kernel phone_hc_project_t phone_hc_project<2,1>;
template [[host_name("phone_hc_project_2_4")]] kernel phone_hc_project_t phone_hc_project<2,4>;
template [[host_name("phone_hc_project_2_5")]] kernel phone_hc_project_t phone_hc_project<2,5>;
template [[host_name("phone_hc_project_4_1")]] kernel phone_hc_project_t phone_hc_project<4,1>;
template [[host_name("phone_hc_project_4_4")]] kernel phone_hc_project_t phone_hc_project<4,4>;
template [[host_name("phone_hc_project_4_5")]] kernel phone_hc_project_t phone_hc_project<4,5>;
template [[host_name("phone_hc_project_8_1")]] kernel phone_hc_project_t phone_hc_project<8,1>;
template [[host_name("phone_hc_project_8_4")]] kernel phone_hc_project_t phone_hc_project<8,4>;
template [[host_name("phone_hc_project_8_5")]] kernel phone_hc_project_t phone_hc_project<8,5>;
template<int NT,int R,int TYPE>
kernel void phone_router_tile(device const uchar *weights_raw,device const float4 *x,device const float4 *a,
        device const float4 *b,device float *out,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float hidden[NT][8];
    const uint row=(tile*8+sg)*R;
    float adapter[NT]={},base[NT][R]={};
    for(uint k=lane;k<512;k+=32){
        float4 down=a[512*sg+k],weights[R];
        FOR_UNROLL(int r=0;r<R;++r){
            const uint idx=(row+r)*512+k;
            if constexpr(TYPE==0)weights[r]=((device const float4*)weights_raw)[idx];
            else if constexpr(TYPE==1)weights[r]=float4(((device const half4*)weights_raw)[idx]);
            else weights[r]=as_type<float4>(uint4(((device const ushort4*)weights_raw)[idx])<<16);
        }
        FOR_UNROLL(int t=0;t<NT;++t){
            float4 act=x[t*512+k];adapter[t]+=dot(down,act);
            FOR_UNROLL(int r=0;r<R;++r)base[t][r]+=dot(weights[r],act);
        }
    }
    FOR_UNROLL(int t=0;t<NT;++t){
        float v=simd_sum(adapter[t]);if(!lane)hidden[t][sg]=v;
        FOR_UNROLL(int r=0;r<R;++r)base[t][r]=simd_sum(base[t][r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0){
        FOR_UNROLL(int t=0;t<NT;++t){
            float4 a0=float4(hidden[t][0],hidden[t][1],hidden[t][2],hidden[t][3]);
            float4 a1=float4(hidden[t][4],hidden[t][5],hidden[t][6],hidden[t][7]);
            FOR_UNROLL(int r=0;r<R;++r)out[256*t+row+r]=base[t][r]+(dot(a0,b[2*(row+r)])+dot(a1,b[2*(row+r)+1]));
        }
    }
}
typedef decltype(phone_router_tile<1,1,0>) phone_router_tile_t;
template [[host_name("phone_router_tile_1_1_0")]] kernel phone_router_tile_t phone_router_tile<1,1,0>;
template [[host_name("phone_router_tile_1_1_1")]] kernel phone_router_tile_t phone_router_tile<1,1,1>;
template [[host_name("phone_router_tile_1_1_2")]] kernel phone_router_tile_t phone_router_tile<1,1,2>;
template [[host_name("phone_router_tile_1_2_0")]] kernel phone_router_tile_t phone_router_tile<1,2,0>;
template [[host_name("phone_router_tile_1_2_1")]] kernel phone_router_tile_t phone_router_tile<1,2,1>;
template [[host_name("phone_router_tile_1_2_2")]] kernel phone_router_tile_t phone_router_tile<1,2,2>;
template [[host_name("phone_router_tile_1_4_0")]] kernel phone_router_tile_t phone_router_tile<1,4,0>;
template [[host_name("phone_router_tile_1_4_1")]] kernel phone_router_tile_t phone_router_tile<1,4,1>;
template [[host_name("phone_router_tile_1_4_2")]] kernel phone_router_tile_t phone_router_tile<1,4,2>;
template [[host_name("phone_router_tile_4_1_0")]] kernel phone_router_tile_t phone_router_tile<4,1,0>;
template [[host_name("phone_router_tile_4_1_1")]] kernel phone_router_tile_t phone_router_tile<4,1,1>;
template [[host_name("phone_router_tile_4_1_2")]] kernel phone_router_tile_t phone_router_tile<4,1,2>;
template [[host_name("phone_router_tile_4_2_0")]] kernel phone_router_tile_t phone_router_tile<4,2,0>;
template [[host_name("phone_router_tile_4_2_1")]] kernel phone_router_tile_t phone_router_tile<4,2,1>;
template [[host_name("phone_router_tile_4_2_2")]] kernel phone_router_tile_t phone_router_tile<4,2,2>;
template [[host_name("phone_router_tile_4_4_0")]] kernel phone_router_tile_t phone_router_tile<4,4,0>;
template [[host_name("phone_router_tile_4_4_1")]] kernel phone_router_tile_t phone_router_tile<4,4,1>;
template [[host_name("phone_router_tile_4_4_2")]] kernel phone_router_tile_t phone_router_tile<4,4,2>;
template<bool PACK>
kernel void phone_index_native(device const float4 *x,device const long *ids,device half *cache,
        constant uint *s,device const uchar *weights,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const ushort col=tile*8+sg*4+lane/8,local=lane%8;float sum[4]={};
    for(ushort stripe=0;stripe<16;stripe++){
        float4 q[4];
        for(ushort ch=0;ch<4;ch++){
            uint j=col*512+stripe*32+local+ch*8;
            if constexpr(PACK)q[ch]=as_type<float4>(uint4(((device const ushort4*)weights)[j])<<16);
            else q[ch]=((device const float4*)weights)[j];
        }
        for(ushort ch=0;ch<4;ch++)for(ushort t=0;t<4;t++)sum[t]+=dot(q[ch],x[t*(s[0]/4)+stripe*32+local+ch*8]);
    }
    for(ushort t=0;t<4;t++){
        for(ushort step=4;step;step/=2)sum[t]+=simd_shuffle_down(sum[t],step);
        if(!local){ulong row=ulong(ids[t])*s[1];cache[row+col]=half(sum[t]);cache[row+128+col]=half(0);}
    }
}
template [[host_name("phone_index_native_f32")]] kernel decltype(phone_index_native<false>) phone_index_native<false>;
template [[host_name("phone_index_native_bf16")]] kernel decltype(phone_index_native<false>) phone_index_native<true>;

template<bool PACK>
kernel void phone_index_scalar(device const float4 *x,device const long *ids,device half *cache,
        constant uint *s,device const uchar *weights,uint tile[[threadgroup_position_in_grid]],
        ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint offset=sg*128+lane*4;
    float4 y[4];for(ushort i=0;i<4;i++)y[i]=x[offset+i];
    threadgroup float partial[2][4];
    for(ushort r=0;r<2;r++){
        float v=0;for(ushort i=0;i<4;i++){
            uint k=(tile*2+r)*512+offset+i;float4 w;
            if constexpr(PACK)w=as_type<float4>(uint4(((device const ushort4*)weights)[k])<<16);
            else w=((device const float4*)weights)[k];
            v+=dot(w,y[i]);
        }
        v=simd_sum(v);if(!lane)partial[r][sg]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg)for(ushort r=0;r<2;r++){
        float v=simd_sum(lane<4?partial[r][lane]:0.f);
        if(!lane){ulong row=ulong(ids[0])*s[1];cache[row+tile*2+r]=half(v);cache[row+tile*2+r+128]=half(0);}
    }
}
template [[host_name("phone_index_scalar_f32")]] kernel decltype(phone_index_scalar<false>) phone_index_scalar<false>;
template [[host_name("phone_index_scalar_bf16")]] kernel decltype(phone_index_scalar<false>) phone_index_scalar<true>;

template<typename D>
kernel void phone_pool_write(device const float *src,device const long *ids,device D *target,constant uint *cfg,
        uint t[[threadgroup_position_in_grid]],uint c[[thread_index_in_threadgroup]]){
    const ulong row=ulong(ids[t])*cfg[1];target[row+c]=D(src[t*cfg[0]+c]);target[row+128+c]=D(0);
}
template<int N,int TYPE,typename D>
kernel void phone_pool_project(device const float4 *x,device const long *ids,device D *target,constant uint *cfg,
        device const uchar *w,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint c=tile*4+sg;float sums[N]={};
    for(uint k=lane;k<512;k+=32){
        const uint j=c*512+k;float4 weight;
        if constexpr(TYPE==0)weight=((device const float4*)w)[j];
        else if constexpr(TYPE==1)weight=float4(((device const half4*)w)[j]);
        else weight=as_type<float4>(uint4(((device const ushort4*)w)[j])<<16);
        FOR_UNROLL(int t=0;t<N;++t)sums[t]+=dot(weight,x[t*(cfg[0]/4)+k]);
    }
    FOR_UNROLL(int t=0;t<N;++t){float val=simd_sum(sums[t]);if(!lane){ulong row=ulong(ids[t])*cfg[1];target[row+c]=D(val);target[row+c+128]=D(0);}}
}
template [[host_name("phone_pool_write_0")]] kernel decltype(phone_pool_write<float>) phone_pool_write<float>;
template [[host_name("phone_pool_write_1")]] kernel decltype(phone_pool_write<half>) phone_pool_write<half>;
template [[host_name("phone_pool_project_1_0_0")]] kernel decltype(phone_pool_project<1,0,float>) phone_pool_project<1,0,float>;
template [[host_name("phone_pool_project_1_0_1")]] kernel decltype(phone_pool_project<1,0,half>) phone_pool_project<1,0,half>;
template [[host_name("phone_pool_project_1_1_0")]] kernel decltype(phone_pool_project<1,1,float>) phone_pool_project<1,1,float>;
template [[host_name("phone_pool_project_1_1_1")]] kernel decltype(phone_pool_project<1,1,half>) phone_pool_project<1,1,half>;
template [[host_name("phone_pool_project_1_2_0")]] kernel decltype(phone_pool_project<1,2,float>) phone_pool_project<1,2,float>;
template [[host_name("phone_pool_project_1_2_1")]] kernel decltype(phone_pool_project<1,2,half>) phone_pool_project<1,2,half>;
template [[host_name("phone_pool_project_4_0_0")]] kernel decltype(phone_pool_project<4,0,float>) phone_pool_project<4,0,float>;
template [[host_name("phone_pool_project_4_0_1")]] kernel decltype(phone_pool_project<4,0,half>) phone_pool_project<4,0,half>;
template [[host_name("phone_pool_project_4_1_0")]] kernel decltype(phone_pool_project<4,1,float>) phone_pool_project<4,1,float>;
template [[host_name("phone_pool_project_4_1_1")]] kernel decltype(phone_pool_project<4,1,half>) phone_pool_project<4,1,half>;
template [[host_name("phone_pool_project_4_2_0")]] kernel decltype(phone_pool_project<4,2,float>) phone_pool_project<4,2,float>;
template [[host_name("phone_pool_project_4_2_1")]] kernel decltype(phone_pool_project<4,2,half>) phone_pool_project<4,2,half>;
kernel void phone_rank8_forecast(device const float *base,device const float4 *x,device const float4 *a,
            device const float4 *b,device float *out,uint t[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
            ushort sg[[simdgroup_index_in_threadgroup]],ushort e[[thread_index_in_threadgroup]]){
    threadgroup float4 hidden[2];
    float sum=0;
    for(uint k=lane;k<512;k+=32)sum+=dot(x[t*512+k],a[sg*512+k]);
    float v=simd_sum(sum);
    if(!lane)((threadgroup float *)hidden)[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[t*256+e]=base[t*256+e]+(dot(hidden[0],b[2*e])+dot(hidden[1],b[2*e+1]));
}
kernel void phone_rank8_fixed(device const float *base,device const float4 *x,device const float4 *a,
            device const float4 *b,device float *out,uint t[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
            ushort sg[[simdgroup_index_in_threadgroup]],ushort e[[thread_index_in_threadgroup]]){
    threadgroup float4 hidden[2];
    float sum=0;
    for(ushort step=0;step<16;++step){
        const uint k=step*32+lane;
        sum+=dot(x[t*512+k],a[sg*512+k]);
    }
    float v=simd_sum(sum);
    if(!lane)((threadgroup float *)hidden)[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[t*256+e]=base[t*256+e]+(dot(hidden[0],b[2*e])+dot(hidden[1],b[2*e+1]));
}
kernel void phone_first_mask(device const float *logits, device int *history,device float *out,constant uint &steps,
                            uint e[[thread_index_in_threadgroup]]){
    threadgroup int ages[256], hot[256], admitted[256];
    threadgroup float values[256];
    int age=history[e],position=history[1536];
    bool staging=history[1538]!=0;
    for(uint t=0;t<steps;++t){
        ages[e]=age;
        float actual=logits[t*256+e];values[e]=actual;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint newer=0;
        for(uint k=0;k<256;++k)newer+=ages[k]>age;
        bool resident=newer<64;hot[e]=int(resident);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rank=0;
        for(uint k=0;k<256;++k){
            // Compare resident bonuses without rounding a large logit plus a small increment.
            float delta=values[k]-actual;
            float bonus=0.5f*(int(resident)-hot[k]);
            rank+=delta>bonus || (delta==bonus && (hot[k]!=int(resident)?hot[k]>int(resident):k<e));
        }
        admitted[e]=rank<8;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(rank<8){
            uint order=0;
            for(uint k=0;k<256;++k)order+=admitted[k] && (actual>values[k] || (actual==values[k] && e<k));
            age=8*(position+int(t))+int(order);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ages[e]=age;history[(t+1)*256+e]=age;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        newer=0;for(uint k=0;k<256;++k)newer+=ages[k]>age;
        out[t*256+e]=newer<64?actual:-INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!staging)history[e]=age;
    if(!e){
        history[1537]=steps;
        if(!staging)history[1536]=position+int(steps);
    }
}
// Return the 64th largest age while keeping all experts in lane order for the next row.
inline int phone_resident_cutoff(int age,uint e,threadgroup int *shared){
    int sorted=age;
    for(uint size=2;size<=256;size*=2){
        for(uint stride=size/2;stride;stride/=2){
            int other;
            if(stride<32)other=simd_shuffle_xor(sorted,ushort(stride));
            else{
                shared[e]=sorted;threadgroup_barrier(mem_flags::mem_threadgroup);
                other=shared[e^stride];threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            sorted=(((e&size)==0)==((e&stride)==0))?max(sorted,other):min(sorted,other);
        }
    }
    if(e==63)shared[0]=sorted;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int cutoff=shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return cutoff;
}
kernel void phone_first_sort(device const float *logits,device int *history,device float *out,constant uint &steps,
                             uint e[[thread_index_in_threadgroup]]){
    threadgroup int scratch[256],hot[256],winners[8];
    threadgroup float scores[256];
    int age=history[e],position=history[1536];
    bool staging=history[1538]!=0;
    int cutoff=phone_resident_cutoff(age,e,scratch);
    for(uint t=0;t<steps;++t){
        const float actual=logits[t*256+e];
        scores[e]=actual;hot[e]=int(age>=cutoff);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int id=e;
        for(uint size=2;size<=256;size*=2){
            for(uint stride=size/2;stride;stride/=2){
                int other;
                if(stride<32)other=simd_shuffle_xor(id,ushort(stride));
                else{
                    scratch[e]=id;threadgroup_barrier(mem_flags::mem_threadgroup);
                    other=scratch[e^stride];threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float delta=scores[id]-scores[other],bonus=0.5f*(hot[other]-hot[id]);
                bool better=delta>bonus || (delta==bonus && (hot[id]!=hot[other]?hot[id]>hot[other]:id<other));
                if(better!=(((e&size)==0)==((e&stride)==0)))id=other;
            }
        }
        if(e<8)winners[e]=id;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool admitted=false;uint rank=0;
        for(uint j=0;j<8;++j){
            int peer=winners[j];admitted|=int(e)==peer;
            rank+=actual>scores[peer] || (actual==scores[peer] && int(e)<peer);
        }
        if(admitted)age=8*(position+int(t))+int(rank);
        history[(t+1)*256+e]=age;
        cutoff=phone_resident_cutoff(age,e,scratch);
        out[t*256+e]=age>=cutoff?actual:-INFINITY;
    }
    if(!staging)history[e]=age;
    if(!e){history[1537]=steps;if(!staging)history[1536]=position+int(steps);}
}
// Preserve the native BF16 four-position dot order for both router banks.
kernel void phone_router_pair_native_one(device const ushort4 *a,device const ushort4 *b,device const float4 *xa,
                                        device const float4 *xb,device float *out,constant uint &weight_type,
                                        uint2 tile [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
                                        ushort simd [[simdgroup_index_in_threadgroup]]){
    const uint offset=simd*128+lane*4;
    device const ushort4 *w=tile.y?b:a;device const float4 *x=tile.y?xb:xa;
    float4 val[4];for(uint i=0;i<4;++i)val[i]=x[offset+i];
    threadgroup float partial[2][4];
    for(uint r=0;r<2;++r){
        float sum=0;
        for(uint i=0;i<4;++i)sum+=dot(as_type<float4>(uint4(w[(tile.x*2+r)*512+offset+i])<<16),val[i]);
        sum=simd_sum(sum);if(!lane)partial[r][simd]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!simd)for(uint r=0;r<2;++r){
        float v=simd_sum(lane<4?partial[r][lane]:0.f);
        if(!lane)out[tile.y*256+tile.x*2+r]=v;
    }
}
kernel void phone_router_pair_native_four(device const ushort4 *actual,device const ushort4 *forecast,
        device const float4 *xa,device const float4 *xf,device float *out,constant uint &types,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint row=tile.x*8+sg*4+lane/8,local=lane%8;
    const device ushort4 *w=(tile.y?forecast:actual)+row*512;
    const device float4 *x=tile.y?xf:xa;
    float sum[4]={};
    for(ushort stripe=0;stripe<16;stripe++){
        float4 q[4];
        for(ushort j=0;j<4;j++)q[j]=as_type<float4>(uint4(w[stripe*32+local+j*8])<<16);
        for(ushort j=0;j<4;j++)for(ushort t=0;t<4;t++)
            sum[t]+=dot(q[j],x[t*512+stripe*32+local+j*8]);
    }
    for(ushort t=0;t<4;t++){
        for(ushort step=4;step;step/=2)sum[t]+=simd_shuffle_down(sum[t],step);
        if(!local)out[tile.y*1024+t*256+row]=sum[t];
    }
}
kernel void phone_router_pair_four(device const uchar *actual,device const uchar *forecast,
        device const float4 *xa,device const float4 *xf,device float *out,constant uint &types,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=tile.x*4+sg;
    uint type=(types>>(2*tile.y))&3;
    device const uchar *w=tile.y?forecast:actual;
    device const float4 *x=tile.y?xf:xa;
    float accum[4]={};
    for(uint k=lane;k<512;k+=32){
        const uint index=row*512+k;
        float4 weights;
        if(type==0)weights=as_type<float4>(uint4(((device const ushort4 *)w)[index])<<16);
        else if(type==1)weights=float4(((device const half4 *)w)[index]);
        else weights=((device const float4 *)w)[index];
        FOR_UNROLL(int t=0;t<4;++t)accum[t]+=dot(weights,x[t*512+k]);
    }
    FOR_UNROLL(int t=0;t<4;++t){
        float value=simd_sum(accum[t]);if(!lane)out[tile.y*1024+t*256+row]=value;
    }
}
template<int NT>
kernel void phone_shared_pair(device const uchar *g,device const uchar *u,device const float *x,device const float4 *score,
        device float *out,constant uint *cfg,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    if(tile==64){
        for(uint t=sg;t<NT;t+=4){
            const device float4 *v=(const device float4 *)(x+2048*t);float a=0;
            for(uint k=lane;k<512;k+=32)a+=dot(score[k],v[k]);
            a=simd_sum(a);if(!lane)out[NT*512+t]=1.f/(1.f+exp(-a));
        }
    }else{
        constexpr uint routes=(8u<<6)|(16u<<12)|(24u<<18)|(32u<<24);
        phone_gate_group_calc<NT,2,4,float4,true>(g,u,x,out,cfg,routes,(tile*4+sg)*2,lane);
    }
}

// Match the scalar Q4_0 matvec's two half-block reductions. Share its FP32
// activation loads between the separate gate and up matrices in the GGUF.
template<int K,int R,bool GATE>
inline void phone_scalar_reference_rows(device const block_q4_0 *g,device const block_q4_0 *u,
        device const float *x,device float *out,uint first,ushort lane,float gain){
    float a[R]={},b[R]={};ushort half_block=(lane&1)*8;
    for(uint k=lane/2;k<K/32;k+=16){
        device const float *v=x+k*32+half_block;
        float yl[16],lo=0,hi=0;
        FOR_UNROLL(int j=0;j<8;j+=2){
            lo+=v[j]+v[j+1];hi+=v[j+16]+v[j+17];
            yl[j]=v[j];yl[j+1]=v[j+1]/256.f;yl[j+8]=v[j+16]/16.f;yl[j+9]=v[j+17]/4096.f;
        }
        FOR_UNROLL(int r=0;r<R;++r){
            auto index=(first+r)*(K/32)+k;
            a[r]+=block_q_n_dot_y(g+index,lo+hi,yl,half_block);
            if constexpr(GATE)b[r]+=block_q_n_dot_y(u+index,lo+hi,yl,half_block);
        }
    }
    FOR_UNROLL(int r=0;r<R;++r){
        float gate=simd_sum(a[r]),scale=gain;
        if constexpr(GATE){scale=simd_sum(b[r]);gate=gate/(1.f+exp(-gate));}
        if(!lane)out[first+r]=gate*scale;
    }
}
kernel void phone_shared_one_scores(device const block_q4_0 *g,device const block_q4_0 *u,
        device const float *x,device const float4 *score,device float *out,constant uint *cfg,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    threadgroup float reduced[32];
    if(tile!=64){phone_scalar_reference_rows<2048,2,true>(g,u,x,out,(tile*4+sg)*2,lane,1.f);return;}
    if(!sg)reduced[lane]=0;
    uint k=sg*128+lane*4;
    device const float4 *in=(device const float4 *)x;
    float v=0;FOR_UNROLL(int j=0;j<4;++j)v+=dot(score[k+j],in[k+j]);
    v=simd_sum(v);threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!lane)reduced[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v=simd_sum(reduced[lane]);
    if(!sg && !lane)out[512]=1.f/(1.f+exp(-v));
}
kernel void phone_shared_one_down(device const block_q4_0 *w,device const float *x,device float *out,
        constant uint *cfg,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    phone_scalar_reference_rows<512,4,false>(w,w,x,out,(tile*4+sg)*4,lane,x[512]);
}
inline float phone_eight_sum(float s){
    s+=simd_shuffle_down(s,ushort(4));s+=simd_shuffle_down(s,ushort(2));s+=simd_shuffle_down(s,ushort(1));return s;
}
kernel void phone_shared_ref_scores(device const uchar *g,device const uchar *u,device const float *x,device const float4 *score,
        device float *out,constant uint *cfg,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    if(tile==64){
        device const float4 *v=(device const float4 *)(x+2048*sg);float s=0;
        for(uint k=lane%8;k<512;k+=32){
            FOR_UNROLL(int j=0;j<4;++j)s+=dot(score[k+8*j],v[k+8*j]);
        }
        s=phone_eight_sum(s);
        if(!lane)out[2048+sg]=1.f/(1.f+exp(-s));
    }else{
        constexpr uint routes=(8u<<6)|(16u<<12)|(24u<<18);
        phone_gate_group_calc<4,2,4,float4,true>(g,u,x,out,cfg,routes,(tile*4+sg)*2,lane);
    }
}
kernel void phone_shared_ref_down(device const block_q4_0 *w,device const float4 *x,device float *out,
        constant uint *cfg,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=tile*8+4*sg+lane/8,tx=lane%8;
    float sums[4]={};
    for(uint base=0;base<16;base+=4){
        float4 weights[4];
        FOR_UNROLL(int j=0;j<4;++j)dequantize_q4_0_t4(w+row*16+base+j,short(tx),weights[j]);
        FOR_UNROLL(int j=0;j<4;++j)FOR_UNROLL(int t=0;t<4;++t)
            sums[t]+=dot(weights[j],x[t*128+(base+j)*8+tx]);
    }
    FOR_UNROLL(int t=0;t<4;++t){
        float sum=phone_eight_sum(sums[t]);
        if(tx==0)out[t*2048+row]=sum*((device const float *)x)[2048+t];
    }
}
template<int NT,int WIDTH>
kernel void phone_shared_pair_down(device const uchar *w,device const float *x,device float *out,
        constant uint *cfg,uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]]){
    constexpr uint routes=(8u<<6)|(16u<<12)|(24u<<18)|(32u<<24);
    const uint row=(tile*4+sg)*(32/WIDTH)+lane/WIDTH;
    phone_warp_down_calc<NT,WIDTH>(w,x,out,cfg,routes,row,lane,x+512*NT);
}
typedef decltype(phone_shared_pair<1>) phone_shared_pair_t;
typedef decltype(phone_shared_pair_down<1,8>) phone_shared_pair_down_t;
template [[host_name("phone_shared_pair_1")]] kernel phone_shared_pair_t phone_shared_pair<1>;
template [[host_name("phone_shared_pair_2")]] kernel phone_shared_pair_t phone_shared_pair<2>;
template [[host_name("phone_shared_pair_3")]] kernel phone_shared_pair_t phone_shared_pair<3>;
template [[host_name("phone_shared_pair_4")]] kernel phone_shared_pair_t phone_shared_pair<4>;
template [[host_name("phone_shared_pair_5")]] kernel phone_shared_pair_t phone_shared_pair<5>;
template [[host_name("phone_shared_pair_down_1_8")]] kernel phone_shared_pair_down_t phone_shared_pair_down<1,8>;
template [[host_name("phone_shared_pair_down_1_16")]] kernel phone_shared_pair_down_t phone_shared_pair_down<1,16>;
template [[host_name("phone_shared_pair_down_1_32")]] kernel phone_shared_pair_down_t phone_shared_pair_down<1,32>;
template [[host_name("phone_shared_pair_down_2_8")]] kernel phone_shared_pair_down_t phone_shared_pair_down<2,8>;
template [[host_name("phone_shared_pair_down_2_16")]] kernel phone_shared_pair_down_t phone_shared_pair_down<2,16>;
template [[host_name("phone_shared_pair_down_2_32")]] kernel phone_shared_pair_down_t phone_shared_pair_down<2,32>;
template [[host_name("phone_shared_pair_down_3_8")]] kernel phone_shared_pair_down_t phone_shared_pair_down<3,8>;
template [[host_name("phone_shared_pair_down_3_16")]] kernel phone_shared_pair_down_t phone_shared_pair_down<3,16>;
template [[host_name("phone_shared_pair_down_3_32")]] kernel phone_shared_pair_down_t phone_shared_pair_down<3,32>;
template [[host_name("phone_shared_pair_down_4_8")]] kernel phone_shared_pair_down_t phone_shared_pair_down<4,8>;
template [[host_name("phone_shared_pair_down_4_16")]] kernel phone_shared_pair_down_t phone_shared_pair_down<4,16>;
template [[host_name("phone_shared_pair_down_4_32")]] kernel phone_shared_pair_down_t phone_shared_pair_down<4,32>;
template [[host_name("phone_shared_pair_down_5_8")]] kernel phone_shared_pair_down_t phone_shared_pair_down<5,8>;
template [[host_name("phone_shared_pair_down_5_16")]] kernel phone_shared_pair_down_t phone_shared_pair_down<5,16>;
template [[host_name("phone_shared_pair_down_5_32")]] kernel phone_shared_pair_down_t phone_shared_pair_down<5,32>;
template<int NT>
kernel void phone_shared_glu_batch(device const uchar *gate,device const uchar *up,device const float *x,
        device float *out,constant uint *cfg,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    constexpr uint tokens=(8u<<6)|(16u<<12)|(24u<<18)|(32u<<24);
    phone_gate_group_calc<NT,2,4,float4,true>(gate,up,x,out,cfg,tokens,(tile*4+sg)*2,lane);
}
typedef decltype(phone_shared_glu_batch<4>) phone_shared_glu_batch_t;
template [[host_name("phone_shared_glu_two")]] kernel phone_shared_glu_batch_t phone_shared_glu_batch<2>;
template [[host_name("phone_shared_glu_three")]] kernel phone_shared_glu_batch_t phone_shared_glu_batch<3>;
template [[host_name("phone_shared_glu_four")]] kernel phone_shared_glu_batch_t phone_shared_glu_batch<4>;
template [[host_name("phone_shared_glu_five")]] kernel phone_shared_glu_batch_t phone_shared_glu_batch<5>;
kernel void phone_shared_glu(device const block_q4_0 *g,device const block_q4_0 *u,device const float *x,
        device float *out,constant uint &width,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint row=tile.x*4+sg,part=(lane%2)*8;
    float gate=0,up=0;
    for(uint k=lane/2;k<64;k+=16){
        device const float *v=x+tile.y*2048+k*32+part;
        float yl[16],sl=0,sh=0;
        FOR_UNROLL(short j=0;j<8;j+=2){
            sl+=v[j]+v[j+1];sh+=v[j+16]+v[j+17];
            yl[j]=v[j];yl[j+1]=v[j+1]/256.f;yl[j+8]=v[j+16]/16.f;yl[j+9]=v[j+17]/4096.f;
        }
        gate+=block_q_n_dot_y(g+row*64+k,sl+sh,yl,part);up+=block_q_n_dot_y(u+row*64+k,sl+sh,yl,part);
    }
    gate=simd_sum(gate);up=simd_sum(up);
    if(!lane)out[tile.y*width+row]=up*(gate/(1.f+exp(-gate)));
}
kernel void phone_ssm_gates(device const block_q4_0 *a,device const block_q4_0 *b,device const float *x,
        device const float *dt,device const float *aw,device float *out,constant uint *s,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint h=tile.x*4+sg,nb=s[0]/32,part=(lane%2)*8;
    float sa=0,sb=0;
    for(uint k=lane/2;k<nb;k+=16){
        device const float *v=x+tile.y*s[0]+k*32+part;float yl[16],sl=0,sh=0;
        FOR_UNROLL(short j=0;j<8;j+=2){
            sl+=v[j]+v[j+1];sh+=v[j+16]+v[j+17];
            yl[j]=v[j];yl[j+1]=v[j+1]/256.f;yl[j+8]=v[j+16]/16.f;yl[j+9]=v[j+17]/4096.f;
        }
        sa+=block_q_n_dot_y(a+h*nb+k,sl+sh,yl,part);sb+=block_q_n_dot_y(b+h*nb+k,sl+sh,yl,part);
    }
    float ga=simd_sum(sa)+dt[h],be=simd_sum(sb);
    if(!lane){
        out[tile.y*s[1]+h]=1.f/(1.f+exp(-be));
        out[(s[2]+tile.y)*s[1]+h]=(ga>20.f?ga:log(1.f+exp(ga)))*aw[h];
    }
}
template<int NT>
kernel void phone_ssm_gates_batch(device const block_q4_0 *a,device const block_q4_0 *b,device const float *x,
        device const float *dt,device const float *aw,device float *out,constant uint *s,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint h=tile*4+sg,nb=s[0]/32,part=(lane%2)*8;
    float sa[NT]={},sb[NT]={};
    for(uint k=lane/2;k<nb;k+=16){
        const device block_q4_0 *ak=a+h*nb+k,*bk=b+h*nb+k;
        FOR_UNROLL(int t=0;t<NT;++t){
            device const float *v=x+uint(t)*s[0]+k*32+part;float yl[16],sl=0,sh=0;
            FOR_UNROLL(short j=0;j<8;j+=2){
                sl+=v[j]+v[j+1];sh+=v[j+16]+v[j+17];
                yl[j]=v[j];yl[j+1]=v[j+1]/256.f;yl[j+8]=v[j+16]/16.f;yl[j+9]=v[j+17]/4096.f;
            }
            sa[t]+=block_q_n_dot_y(ak,sl+sh,yl,part);sb[t]+=block_q_n_dot_y(bk,sl+sh,yl,part);
        }
    }
    const float dth=dt[h],awh=aw[h];
    FOR_UNROLL(int t=0;t<NT;++t){
        float ga=simd_sum(sa[t])+dth,be=simd_sum(sb[t]);
        if(!lane){
            out[uint(t)*s[1]+h]=1.f/(1.f+exp(-be));
            out[(s[2]+uint(t))*s[1]+h]=(ga>20.f?ga:log(1.f+exp(ga)))*awh;
        }
    }
}
typedef decltype(phone_ssm_gates_batch<4>) phone_ssm_gates_batch_t;
template [[host_name("phone_ssm_gates_batch_2")]] kernel phone_ssm_gates_batch_t phone_ssm_gates_batch<2>;
template [[host_name("phone_ssm_gates_batch_3")]] kernel phone_ssm_gates_batch_t phone_ssm_gates_batch<3>;
template [[host_name("phone_ssm_gates_batch_4")]] kernel phone_ssm_gates_batch_t phone_ssm_gates_batch<4>;
template [[host_name("phone_ssm_gates_batch_5")]] kernel phone_ssm_gates_batch_t phone_ssm_gates_batch<5>;
kernel void phone_weighted_sum8(device const float4 *experts,device const float *weights,
                                device float4 *out,constant uint &width,uint2 gid[[thread_position_in_grid]]){
    if(gid.x>=width)return;
    device const float4 *v=experts+gid.y*8*width+gid.x;
    device const float *w=weights+gid.y*8;
    float4 sum=v[0]*w[0];
    for(uint i=1;i<8;++i)sum+=v[i*width]*w[i];
    out[gid.y*width+gid.x]=sum;
}

template<short ROWS>
kernel void phone_native_q4_rows(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, ROWS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_q4_0_f32_native_r1")]] kernel decltype(phone_native_q4_rows<2>) phone_native_q4_rows<1>;
template [[host_name("kernel_mul_mv_q4_0_f32_native_r2")]] kernel decltype(phone_native_q4_rows<2>) phone_native_q4_rows<2>;
template [[host_name("kernel_mul_mv_q4_0_f32_native_r8")]] kernel decltype(phone_native_q4_rows<2>) phone_native_q4_rows<8>;
template [[host_name("kernel_mul_mv_q4_0_f32_native_r16")]] kernel decltype(phone_native_q4_rows<2>) phone_native_q4_rows<16>;
kernel void kernel_mul_mv_q4_0_f32_phone(
        constant ggml_metal_kargs_mul_mv &args,
        device const char *src0, device const char *src1, device char *dst,
        uint3 tile[[threadgroup_position_in_grid]], ushort lane[[thread_index_in_simdgroup]],
        ushort group[[simdgroup_index_in_threadgroup]]) {
    const int first=(tile.x*FC_mul_mv_nsg+group)*N_R0_Q4_0;
    const uint i12=tile.z%FC_mul_mv_ne12,i13=tile.z/FC_mul_mv_ne12;
    device const char *weights=src0+(i12/FC_mul_mv_r2)*args.nb02+(i13/FC_mul_mv_r3)*args.nb03;
    device const float *input=(device const float *)(src1+tile.y*args.nb11+i12*args.nb12+i13*args.nb13);
    float sums[N_R0_Q4_0]={};
    const int part=(lane%4)*4;
    for(int b=lane/4;b<args.ne00/32;b+=8){
        const float4 lo=*((device const float4 *)(input+32*b+part));
        const float4 hi=*((device const float4 *)(input+32*b+part+16));
        FOR_UNROLL (int row=0;row<N_R0_Q4_0;++row){
            device const block_q4_0 *block=((device const block_q4_0 *)(weights+(first+row)*args.nb01))+b;
            uchar4 bytes=uchar4(*((device const packed_uchar4 *)(block->qs+part)));
            float4 low=float4(bytes & uchar4(15))-8.0f,high=float4(bytes >> 4)-8.0f;
            sums[row]=fma(float(block->d),dot(low,lo)+dot(high,hi),sums[row]);
        }
    }
    device float *out=(device float *)dst+(uint64_t(tile.z)*args.ne1+tile.y)*args.ne0;
    FOR_UNROLL (int row=0;row<N_R0_Q4_0;++row){
        const float value=simd_sum(sums[row]);
        if(lane==0 && first+row<args.ne01)out[first+row]=value;
    }
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_bytes_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,32,phone_dequant_q4_bytes>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_nvfp4,  64, dequantize_nvfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;
#endif

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  bfloat>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int n0 = args.nr0;
    const int n1 = 32/n0;

    const int r0 = tgpig.x*n0 + tiisg%n0;
    const int r1 = tgpig.y*n1 + tiisg/n0;
    const int im = tgpig.z;

    if (tiisg >= n0*n1 || r0 >= args.ne01 || r1 >= args.ne11) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// Split a 256-weight affine superblock across all 32 lanes, including on short expert down projections.
template<int rows, typename args_t>
void phone_q4k(args_t args,device const char *src0,device const char *src1,device char *dst,
               threadgroup char *,uint3 tile,ushort lane,ushort group){
    const int first=(tile.x*FC_mul_mv_nsg+group)*rows;
    const int local=lane/4,part=(lane%4)*8,shift=4*(local%2);
    const uint i12=tile.z%FC_mul_mv_ne12,i13=tile.z/FC_mul_mv_ne12;
    device const char *weights=src0+(i12/FC_mul_mv_r2)*args.nb02+(i13/FC_mul_mv_r3)*args.nb03;
    device const float *input=(device const float *)(src1+tile.y*args.nb11+i12*args.nb12+i13*args.nb13);
    float acc[rows]={};
    for(int k=0;k<args.ne00/256;++k){
        device const float4 *y=(device const float4 *)(input+256*k+32*local+part);
        const float4 a=y[0],b=y[1];
        const float sum=dot(a+b,float4(1));
        FOR_UNROLL (int r=0;r<rows;++r){
            device const block_q4_K &block=((device const block_q4_K *)(weights+(first+r)*args.nb01))[k];
            device const uchar *s=block.scales;
            int scale=local<4 ? s[local]&63 : (s[local+4]&15)|((s[local-4]>>6)<<4);
            int bias=local<4 ? s[local+4]&63 : (s[local+4]>>4)|((s[local]>>6)<<4);
            device const packed_uchar4 *quants=(device const packed_uchar4 *)(block.qs+32*(local/2)+part);
            float4 qa=float4((uchar4(quants[0])>>shift)&uchar4(15));
            float4 qb=float4((uchar4(quants[1])>>shift)&uchar4(15));
            const half2 dm=*((device const half2 *)&block);
            acc[r]+=float(dm.x)*scale*(dot(qa,a)+dot(qb,b))-float(dm.y)*bias*sum;
        }
    }
    device float *out=(device float*)dst+(uint64_t(tile.z)*args.ne1+tile.y)*args.ne0;
    FOR_UNROLL (int r=0;r<rows;++r){
        const float value=simd_sum(acc[r]);if(lane==0 && first+r<args.ne0)out[first+r]=value;
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f};
            float4 acc2 = {0.f};
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                acc2[3] += h & hm4 ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// FC_mul_mv_split: for nb32 < 32 (nb32 divides 32), 32/nb32 threads share each chunk and each takes a slice of the rows
template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    //threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    //{
    //    int nval = 32;
    //    int pos  = (32*sgitg + tiisg)*nval;
    //    for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2s_grid[pos + i];
    //    threadgroup_barrier(mem_flags::mem_threadgroup);
    //}

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            for (short l = 0; l < 2; ++l) {
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                    sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t, bool shuffle=false>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    const float table_value=kvalues_iq4nl_f[tiisg%16];
    if(!shuffle){
        shmem_f32[tiisg]=table_value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {(shuffle ? simd_shuffle(table_value,ushort(q8[0])) : shmem_f32[q8[0]]), (shuffle ? simd_shuffle(table_value,ushort(q8[1])) : shmem_f32[q8[1]]), (shuffle ? simd_shuffle(table_value,ushort(q8[2])) : shmem_f32[q8[2]]), (shuffle ? simd_shuffle(table_value,ushort(q8[3])) : shmem_f32[q8[3]])};
            qf2 = {(shuffle ? simd_shuffle(table_value,ushort(q8[4])) : shmem_f32[q8[4]]), (shuffle ? simd_shuffle(table_value,ushort(q8[5])) : shmem_f32[q8[5]]), (shuffle ? simd_shuffle(table_value,ushort(q8[6])) : shmem_f32[q8[6]]), (shuffle ? simd_shuffle(table_value,ushort(q8[7])) : shmem_f32[q8[7]])};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {(shuffle ? simd_shuffle(table_value,ushort(q8[0])) : shmem_f32[q8[0]]), (shuffle ? simd_shuffle(table_value,ushort(q8[1])) : shmem_f32[q8[1]]), (shuffle ? simd_shuffle(table_value,ushort(q8[2])) : shmem_f32[q8[2]]), (shuffle ? simd_shuffle(table_value,ushort(q8[3])) : shmem_f32[q8[3]])};
            qf2 = {(shuffle ? simd_shuffle(table_value,ushort(q8[4])) : shmem_f32[q8[4]]), (shuffle ? simd_shuffle(table_value,ushort(q8[5])) : shmem_f32[q8[5]]), (shuffle ? simd_shuffle(table_value,ushort(q8[6])) : shmem_f32[q8[6]]), (shuffle ? simd_shuffle(table_value,ushort(q8[7])) : shmem_f32[q8[7]])};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4: a 64-weight block holds four 16-weight sub-blocks, each scaled by its own UE4M3 value.
// a thread handles the two sub-blocks of one half of the block, so 16 blocks per loop iteration
template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_NVFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[8];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_NVFP4 + it*32;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[2];
        yl[2] = y4[1];
        yl[3] = y4[3];
        yl[4] = y4[4];
        yl[5] = y4[6];
        yl[6] = y4[5];
        yl[7] = y4[7];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row*ns01 + ib];

            // a block is 36 bytes, so its 16 quant bytes are 4-byte aligned and read as four words
            device const uint32_t * pw = (device const uint32_t *)(xb.qs + 16*it);

            const uint32_t w0 = pw[0];
            const uint32_t w1 = pw[1];
            const uint32_t w2 = pw[2];
            const uint32_t w3 = pw[3];

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            float4 acc5 = yl[4]*e2m1_lo4(w2);
            float4 acc6 = yl[5]*e2m1_hi4(w2);
            float4 acc7 = yl[6]*e2m1_lo4(w3);
            float4 acc8 = yl[7]*e2m1_hi4(w3);

            acc1 = (acc1 + acc3) + (acc2 + acc4);
            acc5 = (acc5 + acc7) + (acc6 + acc8);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += ue4m3_to_fp32(xb.d[2*it + 0])*16384.0f*((acc1[0] + acc1[1]) + (acc1[2] + acc1[3])) +
                         ue4m3_to_fp32(xb.d[2*it + 1])*16384.0f*((acc5[0] + acc5[1]) + (acc5[2] + acc5[3]));
        }

        yb += 16 * QK_NVFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32")]]
kernel void kernel_mul_mv_nvfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (i02 == -1) {
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, float>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32_r2")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, 2>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32_r8")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, 8>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32_phone")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<phone_q4k   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32_phone")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS, ggml_metal_kargs_mul_mv, true>>>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;

inline float phone_head_q4_range(device const block_q4_0 *row,device const float *x,ushort lane,uint begin,uint end){
    float acc=0;
    const uint part=(lane&3)*4;
    for(uint g=begin+lane/4;g<end;g+=8){
        const device float4 *a=(const device float4 *)(x+32*g+part);
        const uchar4 q=uchar4(*(const device packed_uchar4 *)(row[g].qs+part));
        acc=fma(float(row[g].d),dot(float4(q&uchar4(15))-8,a[0])+dot(float4(q>>4)-8,a[4]),acc);
    }
    return simd_sum(acc);
}
kernel void phone_head_seed(device const block_q4_0 *w,device const float *x,device float *out,device const float4 *bounds,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint r=4*tile+sg;
    const float v=phone_head_q4_range(w+64*r,x,lane,0,64);
    if(!lane)out[r]=v;
}
kernel void phone_head_cut(device const block_q4_0 *w,device const float *x,device float *out,device const float4 *bounds,
        ushort ti[[thread_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    float best=-INFINITY;
    for(uint i=ti;i<4096;i+=128)best=max(best,out[i]);
    best=simd_max(best);
    float energy=0;
    for(uint i=ti;i<2048;i+=128)energy=fma(x[i],x[i],energy);
    energy=simd_sum(energy);
    threadgroup float mx[4],ss[4];if(!lane){mx[sg]=best;ss[sg]=energy;}
    const device float4 *h=(const device float4 *)(x+48*32+sg*128);
    float4 v=h[lane];
    float n=sqrt(simd_sum(dot(v,v)));
    if(!lane)out[248321+sg]=n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!ti){
        // Cover floating-point error in both the seed and the tested row.
        // 0.001 exceeds four times gamma(2048) for single precision.
        float norm=sqrt(ss[0]+ss[1]+ss[2]+ss[3]);
        float margin=0.001f*norm*((device const float *)bounds)[248320*4]+0.0001f;
        out[248320]=max(max(mx[0],mx[1]),max(mx[2],mx[3]))-margin;
    }
}
kernel void phone_four_cut(device const block_q4_0 *w,device const float *x,device float *out,device const float4 *bounds,
        uint t[[threadgroup_position_in_grid]],ushort ti[[thread_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    device float *meta=out+4*248320+8*t;
    x+=2048*t;out+=248320*t;
    float best=-INFINITY;
    for(uint i=ti;i<4096;i+=128)best=max(best,out[i]);
    best=simd_max(best);
    float energy=0;
    for(uint i=ti;i<2048;i+=128)energy=fma(x[i],x[i],energy);
    energy=simd_sum(energy);
    threadgroup float mx[4],ss[4];if(!lane){mx[sg]=best;ss[sg]=energy;}
    const device float4 *h=(const device float4 *)(x+48*32+sg*128);
    float4 v=h[lane];
    float n=sqrt(simd_sum(dot(v,v)));
    if(!lane)meta[1+sg]=n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!ti){
        // Cover floating-point error in both the seed and the tested row.
        // 0.001 exceeds four times gamma(2048) for single precision.
        float norm=sqrt(ss[0]+ss[1]+ss[2]+ss[3]);
        float margin=0.001f*norm*((device const float *)bounds)[248320*4]+0.0001f;
        meta[0]=max(max(mx[0],mx[1]),max(mx[2],mx[3]))-margin;
    }
}
inline float4 phone_four_dot(device const block_q4_0 *row,device const float *x,ushort lane,uint first,uint end){
    float4 v=0;const uint part=(lane&3)*4;
    for(uint k=first+lane/4;k<end;k+=8){
        uchar4 q=uchar4(*(device const packed_uchar4 *)(row[k].qs+part));
        float4 lo=float4(q&uchar4(15))-8,hi=float4(q>>4)-8;
        for(int t=0;t<4;++t){
            device const float4 *a=(device const float4 *)(x+t*2048+32*k+part);
            v[t]=fma(float(row[k].d),dot(lo,a[0])+dot(hi,a[4]),v[t]);
        }
    }
    return simd_sum(v);
}
template<bool SEED>
kernel void phone_four_head(device const block_q4_0 *w,device const float *x,device float *out,device const float4 *bounds,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint r=(SEED?0:4096)+4*tile+sg;
    device const block_q4_0 *row=w+r*64;
    float4 v=phone_four_dot(row,x,lane,0,SEED?64:48);
    if(!SEED){
        bool4 keep;float4 suffix=bounds[r];
        for(int t=0;t<4;++t){
            device const float *meta=out+4*248320+8*t;
            keep[t]=v[t]+dot(suffix,float4(meta[1],meta[2],meta[3],meta[4]))+0.05f>=meta[0];
        }
        if(any(keep))v+=phone_four_dot(row,x,lane,48,64);
        v=select(float4(-INFINITY),v,keep);
    }
    if(!lane)for(int t=0;t<4;++t)out[t*248320+r]=v[t];
}
typedef decltype(phone_four_head<false>) phone_four_head_t;
template [[host_name("phone_four_seed")]] kernel phone_four_head_t phone_four_head<true>;
template [[host_name("phone_four_bound")]] kernel phone_four_head_t phone_four_head<false>;
template<bool STAGED>
kernel void phone_head_bound_impl(device const block_q4_0 *w,device const float *x,device float *out,device const float4 *bounds,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint r=4096+4*tile+sg;
    const device block_q4_0 *row=w+64*r;
    float v=phone_head_q4_range(row,x,lane,0,48);
    float limit=dot(bounds[r],float4(out[248321],out[248322],out[248323],out[248324]));
    if(v+limit+0.05f<out[248320])v=-INFINITY;
    else if(STAGED){
        v+=phone_head_q4_range(row,x,lane,48,56);
        float last=dot(bounds[r].zw,float2(out[248323],out[248324]));
        if(v+last+0.05f<out[248320])v=-INFINITY;
        else v+=phone_head_q4_range(row,x,lane,56,64);
    }else v+=phone_head_q4_range(row,x,lane,48,64);
    if(!lane)out[r]=v;
}

template<int R>
kernel void phone_head_rows(device const block_q4_0 *w,device const float4 *x,device float *out,device const float4 *bounds,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    uint first=4096+(tile*4+sg)*R;
    float total[R]={};
    bool keep[R];for(int r=0;r<R;++r)keep[r]=true;
    float4 xnorm=float4(out[248321],out[248322],out[248323],out[248324]);
    for(int phase=0;phase<3;++phase){
        uint begin=phase==0?0:phase==1?48:56,end=phase==0?48:phase==1?56:64;
        float sum[R]={};
        for(uint k=begin+lane;k<end;k+=32){
            float4 lo[4],hi[4],center=0;
            FOR_UNROLL(int j=0;j<4;++j){lo[j]=x[k*8+j];hi[j]=x[k*8+j+4];center+=lo[j]+hi[j];}
            float bias=dot(center,float4(-8));
            FOR_UNROLL(int r=0;r<R;++r)if(keep[r]){
                device const block_q4_0 &q=w[(first+r)*64+k];
                float v=bias;
                FOR_UNROLL(int j=0;j<4;++j){
                    uchar4 u=uchar4(*(device const packed_uchar4 *)(q.qs+4*j));
                    v+=dot(float4(u&uchar4(15)),lo[j])+dot(float4(u>>4),hi[j]);
                }
                sum[r]=fma(float(q.d),v,sum[r]);
            }
        }
        bool any=false;
        FOR_UNROLL(int r=0;r<R;++r){
            total[r]+=simd_sum(sum[r]);
            if(phase<2 && keep[r]){
                float4 bn=bounds[first+r];
                float limit=phase==0?dot(bn,xnorm):dot(bn.zw,xnorm.zw);
                keep[r]=total[r]+limit+0.05f>=out[248320];
            }
            any|=keep[r];
        }
        if(!any)break;
    }
    if(!lane)for(int r=0;r<R;++r)out[first+r]=keep[r]?total[r]:-INFINITY;
}
typedef decltype(phone_head_rows<2>) phone_head_rows_t;
template [[host_name("phone_head_rows2")]] kernel phone_head_rows_t phone_head_rows<2>;
template [[host_name("phone_head_rows4")]] kernel phone_head_rows_t phone_head_rows<4>;
typedef decltype(phone_head_bound_impl<false>) phone_head_bound_t;
template [[host_name("phone_head_bound")]] kernel phone_head_bound_t phone_head_bound_impl<false>;
template [[host_name("phone_head_staged")]] kernel phone_head_bound_t phone_head_bound_impl<true>;

kernel void phone_mtp_q2_sym32(device const uchar *w,device const float *x,device const int *ids,
        device float *out,constant uint *s,uint3 g [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint k=s[0],m=s[1],e=g.y,t=g.z,r=g.x*4+sg,id=ids[t*s[6]+e];
    device const uchar *row=w+(id*m+r)*(k/32*10);
    device const float *v=x+t*s[5]+(e%s[3])*s[4];
    float acc=0;
    for(uint i=lane;i<k;i+=32){
        device const uchar *b=row+(i/32)*10;
        float d=float(*reinterpret_cast<device const half*>(b));
        float q=float((b[2+lane/4]>>(2*(lane%4)))&3)-1.5f;
        acc=fma(d*q,v[i],acc);
    }
    float val=simd_sum(acc);if(lane==0)out[(t*s[2]+e)*m+r]=val;
}

kernel void phone_ssm_gates_f32(device const float4 *a,device const float4 *b,device const float4 *x,
        device const float *dt,device const float *aw,device float *out,constant uint *s,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint head=tile.x*4+sg,width=s[0]/4;
    float alpha=0,beta=0;
    for(uint j=lane;j<width;j+=32){
        float4 v=x[tile.y*width+j];
        alpha+=dot(v,a[head*width+j]);beta+=dot(v,b[head*width+j]);
    }
    float z=simd_sum(alpha)+dt[head],g=simd_sum(beta);
    if(!lane){
        out[tile.y*s[1]+head]=1.f/(1.f+exp(-g));
        float v=exp(-abs(z));
        float soft=max(z,0.f)+(v<0.0001f?v*(1.f-0.5f*v):log(1.f+v));
        out[(s[2]+tile.y)*s[1]+head]=soft*aw[head];
    }
}
template<int ROWS>
kernel void phone_ssm_gates_f32_batch(device const float4 *a,device const float4 *b,device const float4 *x,
        device const float *dt,device const float *aw,device float *out,constant uint *s,
        uint tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint head=tile*4+sg,width=s[0]/4;
    float alpha[ROWS]={},beta[ROWS]={};
    for(uint j=lane;j<width;j+=32){
        const float4 av=a[head*width+j],bv=b[head*width+j];
        FOR_UNROLL(short r=0;r<ROWS;++r){
            const float4 v=x[uint(r)*width+j];
            alpha[r]+=dot(v,av);beta[r]+=dot(v,bv);
        }
    }
    const float dth=dt[head],awh=aw[head];
    FOR_UNROLL(short r=0;r<ROWS;++r){
        float z=simd_sum(alpha[r])+dth,g=simd_sum(beta[r]);
        if(!lane){
            out[uint(r)*s[1]+head]=1.f/(1.f+exp(-g));
            float v=exp(-abs(z));
            float soft=max(z,0.f)+(v<0.0001f?v*(1.f-0.5f*v):log(1.f+v));
            out[(s[2]+uint(r))*s[1]+head]=soft*awh;
        }
    }
}
template [[host_name("phone_ssm_gates_f32_batch_2")]] kernel decltype(phone_ssm_gates_f32_batch<2>) phone_ssm_gates_f32_batch<2>;
template [[host_name("phone_ssm_gates_f32_batch_3")]] kernel decltype(phone_ssm_gates_f32_batch<3>) phone_ssm_gates_f32_batch<3>;
template [[host_name("phone_ssm_gates_f32_batch_4")]] kernel decltype(phone_ssm_gates_f32_batch<4>) phone_ssm_gates_f32_batch<4>;
template [[host_name("phone_ssm_gates_f32_batch_5")]] kernel decltype(phone_ssm_gates_f32_batch<5>) phone_ssm_gates_f32_batch<5>;


struct phone_gate_weights { ushort4 alpha,beta; };
template<int ROWS>
kernel void phone_lossless_state_gates(device const phone_gate_weights *w,device const float4 *x,
        device const float *dt,device const float *aw,device float *out,constant uint *s,
        uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],ushort sg[[simdgroup_index_in_threadgroup]]){
    const uint head=tile.x*4+sg,width=s[0]/4,first=tile.y*ROWS;
    float alpha[ROWS]={},beta[ROWS]={};
    for(uint j=lane;j<width;j+=32){
        const phone_gate_weights v=w[head*width+j];
        const float4 a=as_type<float4>(uint4(v.alpha)<<16),b=as_type<float4>(uint4(v.beta)<<16);
        FOR_UNROLL(short r=0;r<ROWS;++r){
            const float4 input=x[(first+r)*width+j];
            alpha[r]+=dot(input,a);beta[r]+=dot(input,b);
        }
    }
    FOR_UNROLL(short r=0;r<ROWS;++r){
        float z=simd_sum(alpha[r])+dt[head],g=simd_sum(beta[r]);
        if(!lane){
            out[(first+r)*s[1]+head]=1.f/(1.f+exp(-g));
            float v=exp(-abs(z));
            float soft=max(z,0.f)+(v<0.0001f?v*(1.f-0.5f*v):log(1.f+v));
            out[(s[2]+first+r)*s[1]+head]=soft*aw[head];
        }
    }
}
template [[host_name("phone_lossless_state_1")]] kernel decltype(phone_lossless_state_gates<1>) phone_lossless_state_gates<1>;
template [[host_name("phone_lossless_state_2")]] kernel decltype(phone_lossless_state_gates<1>) phone_lossless_state_gates<2>;
template [[host_name("phone_lossless_state_3")]] kernel decltype(phone_lossless_state_gates<1>) phone_lossless_state_gates<3>;
template [[host_name("phone_lossless_state_4")]] kernel decltype(phone_lossless_state_gates<1>) phone_lossless_state_gates<4>;
template [[host_name("phone_lossless_state_5")]] kernel decltype(phone_lossless_state_gates<1>) phone_lossless_state_gates<5>;

template<ushort N,ushort R,ushort C>
inline void phone_gate_k_strip_work(device const block_q4_0 *gate,device const block_q4_0 *up,device const float *x,
        device float *out,constant uint *s,uint routes,uint row,ushort lane){
    uint dest[N],offset[N];
    for(ushort t=0;t<N;++t){dest[t]=(routes>>(6*t))&63;offset[t]=(dest[t]/8)*s[3]+((dest[t]%8)%s[5])*s[2];}
    float ga[R][N]={},ua[R][N]={};
    for(ushort group=0;group<8;group+=C){
        float4 low[C][N],high[C][N];
        for(ushort z=0;z<C;++z)for(ushort t=0;t<N;++t){
            uint k=8*(group+z)+lane/4;
            device const float4 *a=(device const float4 *)(x+offset[t]+32*k+4*(lane%4));
            low[z][t]=a[0];high[z][t]=a[4];
        }
        for(ushort r=0;r<R;++r)for(ushort z=0;z<C;++z){
            uint k=(row+r)*64+8*(group+z)+lane/4;
            device const block_q4_0 &g=gate[k],&u=up[k];
            uchar4 a=uchar4(*(device const packed_uchar4 *)(g.qs+4*(lane%4)));
            uchar4 b=uchar4(*(device const packed_uchar4 *)(u.qs+4*(lane%4)));
            float4 gl=as_type<float4>(uint4(a&15)|0x4b000000u)-8388616.f,gh=as_type<float4>(uint4(a>>4)|0x4b000000u)-8388616.f;
            float4 ul=as_type<float4>(uint4(b&15)|0x4b000000u)-8388616.f,uh=as_type<float4>(uint4(b>>4)|0x4b000000u)-8388616.f;
            for(ushort t=0;t<N;++t){
                ga[r][t]=fma(float(g.d),dot(gl,low[z][t])+dot(gh,high[z][t]),ga[r][t]);
                ua[r][t]=fma(float(u.d),dot(ul,low[z][t])+dot(uh,high[z][t]),ua[r][t]);
            }
        }
    }
    for(ushort r=0;r<R;++r)for(ushort t=0;t<N;++t){
        float a=simd_sum(ga[r][t]),b=simd_sum(ua[r][t]);if(!lane)out[dest[t]*512+row+r]=b*(a/(1.f+exp(-a)));
    }
}
template<ushort NT,ushort R,ushort C>
kernel void phone_gate_k_strip(device const uchar *gate,device const float *x,device const uint *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    uint2 item;
    if constexpr(NT==1){int id=int(map[tile.y]);item=uint2(id<0?UINT_MAX:uint(id)|256,tile.y);}
    else item=((device const uint2 *)map)[tile.y];
    uint row=(tile.x*(threads.x/32)+sg)*R;
    if(!item.x)return;
    if(item.x==UINT_MAX){if(lane<R)out[tile.y*512+row+lane]=0;return;}
    ulong offset=ulong(item.x&255)*s[1];
    device const block_q4_0 *g=(device const block_q4_0 *)(gate+offset),*u=(device const block_q4_0 *)(up+offset);
    if constexpr(NT==1){phone_gate_k_strip_work<1,R,C>(g,u,x,out,s,item.y,row,lane);return;}
    switch(item.x>>8){
        case 1:phone_gate_k_strip_work<1,R,C>(g,u,x,out,s,item.y,row,lane);break;
        case 2:phone_gate_k_strip_work<2,R,C>(g,u,x,out,s,item.y,row,lane);break;
        case 3:phone_gate_k_strip_work<3,R,C>(g,u,x,out,s,item.y,row,lane);break;
        case 4:phone_gate_k_strip_work<4,R,C>(g,u,x,out,s,item.y,row,lane);break;
    }
}
template [[host_name("phone_gate_k_strip_1_4_2")]] kernel decltype(phone_gate_k_strip<1,4,2>) phone_gate_k_strip<1,4,2>;
template [[host_name("phone_gate_k_strip_1_2_4")]] kernel decltype(phone_gate_k_strip<1,4,2>) phone_gate_k_strip<1,2,4>;
template [[host_name("phone_gate_k_strip_4_2_2")]] kernel decltype(phone_gate_k_strip<1,4,2>) phone_gate_k_strip<4,2,2>;

template<ushort N,ushort R,bool BIT>
inline void phone_gate_half_work(device const block_q4_0 *w,device const float *x,device float *out,
        constant uint *s,uint routes,uint row,ushort lane){
    const ushort half_lane=lane&15,part=(half_lane&1)*8;
    uint dest[N],xi[N];
    for(ushort t=0;t<N;++t){dest[t]=(routes>>(6*t))&63;xi[t]=(dest[t]/8)*s[3]+((dest[t]%8)%s[5])*s[2];}
    float2 sum[R][N]={};
    for(ushort stripe=0;stripe<8;++stripe){
        const uint k=8*stripe+half_lane/2;
        float4 lo[2][N],hi[2][N];
        for(ushort t=0;t<N;++t){
            const device float4 *p=(device const float4 *)(x+xi[t]+k*32+part);
            for(ushort h=0;h<2;++h){lo[h][t]=p[h];hi[h][t]=p[h+4];}
        }
        for(ushort r=0;r<R;++r){
            const device block_q4_0 &q=w[(row+r)*64+k];
            for(ushort h=0;h<2;++h){
                const uchar4 bytes=uchar4(*(device const packed_uchar4 *)(q.qs+part+h*4));
                float4 a,b;
                if constexpr(BIT){a=as_type<float4>(uint4(bytes&15)|0x4b000000u)-8388616.f;b=as_type<float4>(uint4(bytes>>4)|0x4b000000u)-8388616.f;}
                else{a=float4(bytes&15)-8;b=float4(bytes>>4)-8;}
                for(ushort t=0;t<N;++t)sum[r][t][h]=fma(float(q.d),dot(a,lo[h][t])+dot(b,hi[h][t]),sum[r][t][h]);
            }
        }
    }
    for(ushort r=0;r<R;++r)for(ushort t=0;t<N;++t){
        volatile float2 rounded=sum[r][t];float z=rounded.x+rounded.y;
        for(ushort gap=1;gap<16;gap*=2)z+=simd_shuffle_xor(z,gap);
        float u=simd_shuffle(z,ushort(16));
        if(!lane)out[dest[t]*512+row+r]=u*(z/(1.f+exp(-z)));
    }
}
template<ushort NT,ushort R,bool BIT>
kernel void phone_gate_half_simd(device const uchar *gate,device const float *x,device const uint *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    const uint row=(tile.x*(threads.x/32)+sg)*R;
    uint2 item;
    if constexpr(NT==1){int id=int(map[tile.y]);item=uint2(id<0?UINT_MAX:(uint(id)|256),tile.y);}
    else item=((device const uint2 *)map)[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(lane<R)out[tile.y*512+row+lane]=0;return;}
    const device block_q4_0 *bank=(device const block_q4_0 *)((lane<16?gate:up)+ulong(item.x&255)*s[1]);
    if constexpr(NT==1){phone_gate_half_work<1,R,BIT>(bank,x,out,s,item.y,row,lane);return;}
    switch(item.x>>8){
        case 1:phone_gate_half_work<1,R,BIT>(bank,x,out,s,item.y,row,lane);break;
        case 2:phone_gate_half_work<2,R,BIT>(bank,x,out,s,item.y,row,lane);break;
        case 3:phone_gate_half_work<3,R,BIT>(bank,x,out,s,item.y,row,lane);break;
        case 4:phone_gate_half_work<4,R,BIT>(bank,x,out,s,item.y,row,lane);break;
    }
}
template<ushort R,ushort HALF_LIMIT>
kernel void phone_gate_mixed_layout(device const uchar *gate,device const float *x,device const uint2 *map,device float *out,
        constant uint *s,device const uchar *up,uint2 tile[[threadgroup_position_in_grid]],ushort lane[[thread_index_in_simdgroup]],
        ushort sg[[simdgroup_index_in_threadgroup]],uint2 threads[[threads_per_threadgroup]]){
    const uint row=(tile.x*(threads.x/32)+sg)*R;
    const uint2 item=map[tile.y];
    if(!item.x)return;
    if(item.x==UINT_MAX){if(lane<R)out[tile.y*512+row+lane]=0;return;}
    const ulong off=ulong(item.x&255)*s[1];
    const device block_q4_0 *bank=(device const block_q4_0 *)((lane<16?gate:up)+off);
    switch(item.x>>8){
        case 1:phone_gate_half_work<1,R,true>(bank,x,out,s,item.y,row,lane);break;
        case 2:
            if constexpr(HALF_LIMIT==2)phone_gate_half_work<2,R,true>(bank,x,out,s,item.y,row,lane);
            else phone_gate_group_calc<2,R,4,float4,false,false,false,true>(gate+off,up+off,x,out,s,item.y,row,lane);
            break;
        case 3:phone_gate_group_calc<3,R,4,float4,false,false,false,true>(gate+off,up+off,x,out,s,item.y,row,lane);break;
        case 4:phone_gate_group_calc<4,R,4,float4,false,false,false,true>(gate+off,up+off,x,out,s,item.y,row,lane);break;
    }
}
template [[host_name("phone_mixed_gate_2_1")]] kernel decltype(phone_gate_mixed_layout<2,1>) phone_gate_mixed_layout<2,1>;
template [[host_name("phone_mixed_gate_2_2")]] kernel decltype(phone_gate_mixed_layout<2,1>) phone_gate_mixed_layout<2,2>;
template [[host_name("phone_mixed_gate_4_1")]] kernel decltype(phone_gate_mixed_layout<2,1>) phone_gate_mixed_layout<4,1>;
template [[host_name("phone_gate_half_1")]] kernel decltype(phone_gate_half_simd<1,4,true>) phone_gate_half_simd<1,4,1>;
template [[host_name("phone_gate_half_4")]] kernel decltype(phone_gate_half_simd<1,4,true>) phone_gate_half_simd<4,1,0>;

// Short-context scalar projections have fixed K and tightly packed Q4_0 rows.
// Preserve the native half-block arithmetic and SIMD reduction order.
template<ushort Blocks>
kernel void phone_fixed_native_projection(device const block_q4_0 *w,device const float *x,
        device float *out,uint tile [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    constexpr ushort rows=4;
    const uint first=(tile*4+sg)*rows;
    const ushort il=(lane%2)*8,first_block=lane/2;
    float sums[rows]={};
    for(ushort pass=0;pass<Blocks/16;++pass){
        ushort block=16*pass+first_block;
        device const float *v=x+32*block+il;
        float y[16],lo=0,hi=0;
        FOR_UNROLL(ushort i=0;i<8;i+=2){
            lo+=v[i]+v[i+1];hi+=v[i+16]+v[i+17];
            y[i]=v[i];y[i+1]=v[i+1]/256.f;
            y[i+8]=v[i+16]/16.f;y[i+9]=v[i+17]/4096.f;
        }
        FOR_UNROLL(ushort r=0;r<rows;++r)sums[r]+=block_q_n_dot_y(w+(first+r)*Blocks+block,lo+hi,y,il);
    }
    FOR_UNROLL(ushort r=0;r<rows;++r){
        float value=simd_sum(sums[r]);if(lane==0)out[first+r]=value;
    }
}
template [[host_name("phone_fixed_projection_64")]] kernel decltype(phone_fixed_native_projection<64>) phone_fixed_native_projection<64>;
template [[host_name("phone_fixed_projection_128")]] kernel decltype(phone_fixed_native_projection<64>) phone_fixed_native_projection<128>;

// Hyperconnection down-projection for a few positions. The 8192-wide input is
// split across a 1024-thread group: each thread keeps 8 values of every
// position in registers (one quarter of a Q8_0 block) and streams `rows`
// output rows, so the input is read once per group instead of once per output
// row. Per-row partial sums reduce through SIMD sums and threadgroup memory.
template<int nt,int rows>
kernel void phone_q8_hcd_ksplit(device const block_q8_0 *down,device const float4 *input,
        device const block_q8_0 *inject,device float *out,constant uint &total,
        uint group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    threadgroup float partial[rows*nt*32];
    const uint block=tid/4,piece=tid%4;
    float4 xa[nt],xb[nt];
    FOR_UNROLL(int t=0;t<nt;++t){
        xa[t]=input[t*2048+block*8+2*piece];
        xb[t]=input[t*2048+block*8+2*piece+1];
    }
    const uint first=group*rows;
    for(int r=0;r<rows;++r){
        const uint row=min(first+r,total-1);
        device const block_q8_0 &w=(row<256?down+row*256:inject+(row-256)*256)[block];
        const float d=float(w.d);
        const float4 qa=float4(char4(*((device const packed_char4 *)(w.qs+8*piece))));
        const float4 qb=float4(char4(*((device const packed_char4 *)(w.qs+8*piece+4))));
        FOR_UNROLL(int t=0;t<nt;++t){
            const float v=simd_sum((dot(qa,xa[t])+dot(qb,xb[t]))*d);
            if(lane==0)partial[(r*nt+t)*32+simd]=v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<rows*nt){
        const uint r=tid/nt,t=tid%nt,row=first+r;
        if(row<total){
            float s=0;
            for(int i=0;i<32;++i)s+=partial[tid*32+i];
            const float v=.25f*s;
            if(row<256)out[t*256+row]=v/(1.f+exp(-v));
            else out[nt*256+4*t+row-256]=v;
        }
    }
}
// Paired form: groups [0, split) project the actual residual through `down` (+ `inject` rows),
// the rest project the forecast residual through the next layer's `ahead` matrix, in one dispatch.
// Output matches the paired CPU op: actual at [0, 260*nt), forecast SiLU rows at 260*nt + t*256.
template<int nt,int rows>
kernel void phone_q8_pair_ksplit(device const block_q8_0 *down,device const float4 *actual,
        device const block_q8_0 *ahead,device const float4 *forecast,device const block_q8_0 *inject,
        device float *out,constant uint &split,
        uint group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    threadgroup float partial[rows*nt*32];
    const bool second=group>=split;
    const uint total=second?256:260,first=(second?group-split:group)*rows;
    device const float4 *input=second?forecast:actual;
    device const block_q8_0 *weights=second?ahead:down;
    const uint block=tid/4,piece=tid%4;
    float4 xa[nt],xb[nt];
    FOR_UNROLL(int t=0;t<nt;++t){
        xa[t]=input[t*2048+block*8+2*piece];
        xb[t]=input[t*2048+block*8+2*piece+1];
    }
    for(int r=0;r<rows;++r){
        const uint row=min(first+r,total-1);
        device const block_q8_0 &w=(row<256?weights+row*256:inject+(row-256)*256)[block];
        const float d=float(w.d);
        const float4 qa=float4(char4(*((device const packed_char4 *)(w.qs+8*piece))));
        const float4 qb=float4(char4(*((device const packed_char4 *)(w.qs+8*piece+4))));
        FOR_UNROLL(int t=0;t<nt;++t){
            const float v=simd_sum((dot(qa,xa[t])+dot(qb,xb[t]))*d);
            if(lane==0)partial[(r*nt+t)*32+simd]=v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<rows*nt){
        const uint r=tid/nt,t=tid%nt,row=first+r;
        if(row<total){
            float s=0;
            for(int i=0;i<32;++i)s+=partial[tid*32+i];
            const float v=.25f*s;
            if(second)out[260*nt+t*256+row]=v/(1.f+exp(-v));
            else if(row<256)out[t*256+row]=v/(1.f+exp(-v));
            else out[nt*256+4*t+row-256]=v;
        }
    }
}
// Wide-lane hc down-projection (PHONE_HC_WIDE): 512 threads, each lane owns 16 consecutive input
// columns of every position as half in registers, so a (row, position) needs 16 SIMD sums instead
// of 32 and a row's weights load as one 16-byte read per lane. Isolated (260 x 8192 Q8_0, nt 5):
// 0.050 ms against 0.073 ms for phone_q8_hcd_ksplit.
template<int nt,int rows>
inline void phone_q8_hcd_w_rows(device const block_q8_0 *weights,device const block_q8_0 *inject,
        thread const half4 (&x)[nt][4],uint first,uint total,uint block,uint off,
        threadgroup float *partial,ushort simd,ushort lane){
    for(int r=0;r<rows;++r){
        const uint row=min(first+r,total-1);
        device const block_q8_0 &w=(row<256?weights+row*256:inject+(row-256)*256)[block];
        const float d=float(w.d);
        float acc[nt]={};
        FOR_UNROLL(int c=0;c<4;++c){
            const float4 q=float4(char4(*((device const packed_char4 *)(w.qs+off+4*c))));
            FOR_UNROLL(int t=0;t<nt;++t)acc[t]+=dot(q,float4(x[t][c]));
        }
        FOR_UNROLL(int t=0;t<nt;++t){
            const float v=simd_sum(acc[t]*d);
            if(lane==0)partial[(r*nt+t)*16+simd]=v;
        }
    }
}
template<int nt>
kernel void phone_q8_hcd_w(device const block_q8_0 *down,device const float4 *input,
        device const block_q8_0 *inject,device float *out,constant uint &total,
        uint group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    threadgroup float partial[10*nt*16];
    const uint col0=tid*16,block=col0/32,off=col0%32;
    half4 x[nt][4];
    FOR_UNROLL(int t=0;t<nt;++t)FOR_UNROLL(int c=0;c<4;++c)x[t][c]=half4(input[t*2048+col0/4+c]);
    const uint first=group*10;
    phone_q8_hcd_w_rows<nt,10>(down,inject,x,first,total,block,off,partial,simd,lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<10*nt){
        const uint r=tid/nt,t=tid%nt,row=first+r;
        if(row<total){
            float s=0;
            FOR_UNROLL(int i=0;i<16;++i)s+=partial[tid*16+i];
            const float v=.25f*s;
            if(row<256)out[t*256+row]=v/(1.f+exp(-v));
            else out[nt*256+4*t+row-256]=v;
        }
    }
}
template<int nt>
kernel void phone_q8_pair_w(device const block_q8_0 *down,device const float4 *actual,
        device const block_q8_0 *ahead,device const float4 *forecast,device const block_q8_0 *inject,
        device float *out,constant uint &split,
        uint group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    threadgroup float partial[10*nt*16];
    const bool second=group>=split;
    const uint total=second?256:260,first=(second?group-split:group)*10;
    device const float4 *input=second?forecast:actual;
    const uint col0=tid*16,block=col0/32,off=col0%32;
    half4 x[nt][4];
    FOR_UNROLL(int t=0;t<nt;++t)FOR_UNROLL(int c=0;c<4;++c)x[t][c]=half4(input[t*2048+col0/4+c]);
    phone_q8_hcd_w_rows<nt,10>(second?ahead:down,inject,x,first,total,block,off,partial,simd,lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<10*nt){
        const uint r=tid/nt,t=tid%nt,row=first+r;
        if(row<total){
            float s=0;
            FOR_UNROLL(int i=0;i<16;++i)s+=partial[tid*16+i];
            const float v=.25f*s;
            if(second)out[260*nt+t*256+row]=v/(1.f+exp(-v));
            else if(row<256)out[t*256+row]=v/(1.f+exp(-v));
            else out[nt*256+4*t+row-256]=v;
        }
    }
}
typedef decltype(phone_q8_hcd_w<4>) phone_q8_hcd_w_t;
template [[host_name("phone_q8_hcd_w_1")]] kernel phone_q8_hcd_w_t phone_q8_hcd_w<1>;
template [[host_name("phone_q8_hcd_w_3")]] kernel phone_q8_hcd_w_t phone_q8_hcd_w<3>;
template [[host_name("phone_q8_hcd_w_4")]] kernel phone_q8_hcd_w_t phone_q8_hcd_w<4>;
template [[host_name("phone_q8_hcd_w_5")]] kernel phone_q8_hcd_w_t phone_q8_hcd_w<5>;
typedef decltype(phone_q8_pair_w<4>) phone_q8_pair_w_t;
template [[host_name("phone_q8_pair_w_1")]] kernel phone_q8_pair_w_t phone_q8_pair_w<1>;
template [[host_name("phone_q8_pair_w_3")]] kernel phone_q8_pair_w_t phone_q8_pair_w<3>;
template [[host_name("phone_q8_pair_w_4")]] kernel phone_q8_pair_w_t phone_q8_pair_w<4>;
template [[host_name("phone_q8_pair_w_5")]] kernel phone_q8_pair_w_t phone_q8_pair_w<5>;
typedef decltype(phone_q8_pair_ksplit<4,10>) phone_q8_pair_ksplit_t;
template [[host_name("phone_q8_pair_ksplit_1_10")]] kernel phone_q8_pair_ksplit_t phone_q8_pair_ksplit<1,10>;
template [[host_name("phone_q8_pair_ksplit_3_10")]] kernel phone_q8_pair_ksplit_t phone_q8_pair_ksplit<3,10>;
template [[host_name("phone_q8_pair_ksplit_4_10")]] kernel phone_q8_pair_ksplit_t phone_q8_pair_ksplit<4,10>;
template [[host_name("phone_q8_pair_ksplit_5_10")]] kernel phone_q8_pair_ksplit_t phone_q8_pair_ksplit<5,10>;
typedef decltype(phone_q8_hcd_ksplit<4,10>) phone_q8_hcd_ksplit_t;
template [[host_name("phone_q8_hcd_ksplit_1_10")]] kernel phone_q8_hcd_ksplit_t phone_q8_hcd_ksplit<1,10>;
template [[host_name("phone_q8_hcd_ksplit_3_10")]] kernel phone_q8_hcd_ksplit_t phone_q8_hcd_ksplit<3,10>;
template [[host_name("phone_q8_hcd_ksplit_4_5")]] kernel phone_q8_hcd_ksplit_t phone_q8_hcd_ksplit<4,5>;
template [[host_name("phone_q8_hcd_ksplit_4_10")]] kernel phone_q8_hcd_ksplit_t phone_q8_hcd_ksplit<4,10>;
template [[host_name("phone_q8_hcd_ksplit_4_20")]] kernel phone_q8_hcd_ksplit_t phone_q8_hcd_ksplit<4,20>;
template [[host_name("phone_q8_hcd_ksplit_5_10")]] kernel phone_q8_hcd_ksplit_t phone_q8_hcd_ksplit<5,10>;

// Hyperconnection mix. One thread owns a (row, stream) channel and computes its
// full 256-wide gate dot for every position, with `lo` staged once in
// threadgroup memory. The four streams of a row are adjacent lanes and combine
// with two xor shuffles; no per-dot SIMD reductions are needed.
template<int nt>
kernel void phone_q8_hc_channel(device const block_q8_0 *weights,device const float4 *lo,
        device const float *normalized,device float *out,
        uint group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]){
    threadgroup float4 staged[nt*64];
    for(uint i=tid;i<nt*64;i+=256)staged[i]=lo[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row=group*64+tid/4,stream=tid%4,channel=stream*2048+row;
    device const block_q8_0 *w=weights+channel*8;
    float score[nt]={};
    FOR_UNROLL(int b=0;b<8;++b){
        float part[nt]={};
        FOR_UNROLL(int p=0;p<8;++p){
            const float4 q=float4(char4(*((device const packed_char4 *)(w[b].qs+4*p))));
            FOR_UNROLL(int t=0;t<nt;++t)part[t]+=dot(q,staged[t*64+b*8+p]);
        }
        const float d=float(w[b].d);
        FOR_UNROLL(int t=0;t<nt;++t)score[t]+=part[t]*d;
    }
    FOR_UNROLL(int t=0;t<nt;++t){
        float v=normalized[8192*t+channel]/(1.f+exp(-score[t]));
        v+=simd_shuffle_xor(v,1);
        v+=simd_shuffle_xor(v,2);
        if(stream==0)out[t*2048+row]=v*.25f;
    }
}
typedef decltype(phone_q8_hc_channel<4>) phone_q8_hc_channel_t;
template [[host_name("phone_q8_hc_channel_1")]] kernel phone_q8_hc_channel_t phone_q8_hc_channel<1>;
template [[host_name("phone_q8_hc_channel_3")]] kernel phone_q8_hc_channel_t phone_q8_hc_channel<3>;
template [[host_name("phone_q8_hc_channel_4")]] kernel phone_q8_hc_channel_t phone_q8_hc_channel<4>;
template [[host_name("phone_q8_hc_channel_5")]] kernel phone_q8_hc_channel_t phone_q8_hc_channel<5>;

// Hyperconnection mix with coalesced weights: a SIMD group owns `rows`
// consecutive output rows, lanes read contiguous bytes of each channel as in
// phone_q8_hc_mix, and `lo` is loaded into registers once per SIMD group
// instead of once per (row, stream), cutting activation traffic by 4*rows.
template<int nt,int rows>
kernel void phone_q8_hc_rows(device const block_q8_0 *weights,device const float4 *lo,
        device const float *normalized,device float *out,
        uint group [[threadgroup_position_in_grid]],
        ushort simd [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    const uint block=lane/8,part=lane%8;
    float4 xl[nt],xh[nt];
    FOR_UNROLL(int t=0;t<nt;++t){xl[t]=lo[t*64+lane];xh[t]=lo[t*64+32+lane];}
    const uint first=(group*8+simd)*rows;
    for(int r=0;r<rows;++r){
        const uint row=first+r;
        float mixed[nt]={};
        FOR_UNROLL(int stream=0;stream<4;++stream){
            const uint channel=stream*2048+row;
            device const block_q8_0 *w=weights+channel*8+block;
            const float4 low=float4(char4(*((device const packed_char4 *)(w[0].qs+4*part))));
            const float4 high=float4(char4(*((device const packed_char4 *)(w[4].qs+4*part))));
            const float dl=float(w[0].d),dh=float(w[4].d);
            FOR_UNROLL(int t=0;t<nt;++t){
                const float score=simd_sum(dot(low,xl[t])*dl+dot(high,xh[t])*dh);
                mixed[t]+=normalized[8192*t+channel]/(1.f+exp(-score));
            }
        }
        if(lane==0)FOR_UNROLL(int t=0;t<nt;++t)out[t*2048+row]=mixed[t]*.25f;
    }
}
typedef decltype(phone_q8_hc_rows<4,4>) phone_q8_hc_rows_t;
template [[host_name("phone_q8_hc_rows_1_2")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<1,2>;
template [[host_name("phone_q8_hc_rows_1_4")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<1,4>;
template [[host_name("phone_q8_hc_rows_2_4")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<2,4>;
template [[host_name("phone_q8_hc_rows_3_4")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<3,4>;
template [[host_name("phone_q8_hc_rows_4_2")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<4,2>;
template [[host_name("phone_q8_hc_rows_4_4")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<4,4>;
template [[host_name("phone_q8_hc_rows_4_8")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<4,8>;
template [[host_name("phone_q8_hc_rows_5_4")]] kernel phone_q8_hc_rows_t phone_q8_hc_rows<5,4>;

// Output head for a few positions: Q4_0 weights [k, rows] times nt f32 columns.
// Each SIMD group owns NR0 consecutive rows; lane pairs split a block in halves as in
// ggml's q4_0 matvec, and all nt activation columns stay in registers so every weight
// byte is read once per dispatch instead of once per column.
template<int nt,int NR0>
kernel void phone_q4_head(device const block_q4_0 *weights,device const float *x,device float *out,
        constant int4 &shape,
        uint group [[threadgroup_position_in_grid]],ushort sgs [[simdgroups_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    const int k=shape.x,rows=shape.y,blocks=k/32;
    const int first=(int(group)*sgs+sg)*NR0;
    if(first>=rows)return;
    const short ix=lane/2,il=(lane%2)*8;
    float sum[NR0][nt]={};
    for(int ib=ix;ib<blocks;ib+=16){
        float yl[nt][16];float sumy[nt];
        FOR_UNROLL(int t=0;t<nt;++t){
            device const float *yb=x+t*k+ib*32+il;
            float s=0;
            FOR_UNROLL(int i=0;i<8;i+=2){
                s+=yb[i]+yb[i+1]+yb[i+16]+yb[i+17];
                yl[t][i]=yb[i];yl[t][i+1]=yb[i+1]/256.f;
                yl[t][i+8]=yb[i+16]/16.f;yl[t][i+9]=yb[i+17]/4096.f;
            }
            sumy[t]=s;
        }
        FOR_UNROLL(int r=0;r<NR0;++r){
            const int row=min(first+r,rows-1);
            device const block_q4_0 &b=weights[size_t(row)*blocks+ib];
            device const ushort *qs=(device const ushort *)b.qs+il/2;
            const float d=float(b.d);
            ushort q[4];FOR_UNROLL(int i=0;i<4;++i)q[i]=qs[i];
            FOR_UNROLL(int t=0;t<nt;++t){
                float a0=0,a1=0;
                FOR_UNROLL(int i=0;i<8;i+=2){
                    a0+=yl[t][i]*(q[i/2]&0x000F)+yl[t][i+1]*(q[i/2]&0x0F00);
                    a1+=yl[t][i+8]*(q[i/2]&0x00F0)+yl[t][i+9]*(q[i/2]&0xF000);
                }
                sum[r][t]+=d*(sumy[t]*-8.f+a0+a1);
            }
        }
    }
    FOR_UNROLL(int r=0;r<NR0;++r)FOR_UNROLL(int t=0;t<nt;++t){
        const float v=simd_sum(sum[r][t]);
        if(lane==0 && first+r<rows)out[size_t(t)*rows+first+r]=v;
    }
}
typedef decltype(phone_q4_head<4,4>) phone_q4_head_t;
template [[host_name("phone_q4_head_1_4")]] kernel phone_q4_head_t phone_q4_head<1,4>;
template [[host_name("phone_q4_head_2_4")]] kernel phone_q4_head_t phone_q4_head<2,4>;
template [[host_name("phone_q4_head_3_4")]] kernel phone_q4_head_t phone_q4_head<3,4>;
template [[host_name("phone_q4_head_4_2")]] kernel phone_q4_head_t phone_q4_head<4,2>;
template [[host_name("phone_q4_head_4_4")]] kernel phone_q4_head_t phone_q4_head<4,4>;
template [[host_name("phone_q4_head_4_8")]] kernel phone_q4_head_t phone_q4_head<4,8>;
template [[host_name("phone_q4_head_5_4")]] kernel phone_q4_head_t phone_q4_head<5,4>;

// Output head, K split across the threadgroup's SIMD groups: lane pairs own one Q4_0
// block of K (4 SIMD groups x 16 blocks = 2048), so each lane loads its 16 activations of
// every column once and keeps them in registers for all the rows the threadgroup covers.
// 32/nt rows are accumulated at a time; a butterfly transpose leaves lane i with the
// full SIMD-group sum of value i in 31 shuffles, and SIMD group 0 adds the K slices.
template<int nt>
kernel void phone_q4_head_k(device const block_q4_0 *weights,device const float *x,device float *out,
        constant int4 &shape,threadgroup float *partial [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],ushort sgs [[simdgroups_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    constexpr int R=32/nt;
    const int k=shape.x,rows=shape.y,per=shape.z,blocks=k/32;
    const int ib=sg*16+lane/2;const short il=(lane%2)*8;
    float yl[nt][16],sumy[nt];
    FOR_UNROLL(int t=0;t<nt;++t){
        device const float *yb=x+t*k+ib*32+il;
        float s=0;
        FOR_UNROLL(int i=0;i<8;i+=2){
            s+=yb[i]+yb[i+1]+yb[i+16]+yb[i+17];
            yl[t][i]=yb[i];yl[t][i+1]=yb[i+1]/256.f;
            yl[t][i+8]=yb[i+16]/16.f;yl[t][i+9]=yb[i+17]/4096.f;
        }
        sumy[t]=-8.f*s;
    }
    const int first=int(group)*per,last=min(first+per,rows);
    for(int base=first;base<last;base+=R){
        float v[32];
        FOR_UNROLL(int r=0;r<R;++r){
            const int row=min(base+r,rows-1);
            device const block_q4_0 &b=weights[size_t(row)*blocks+ib];
            device const ushort *qs=(device const ushort *)b.qs+il/2;
            const float d=float(b.d);
            float lo[8],hi[8];
            FOR_UNROLL(int i=0;i<4;++i){
                const ushort q=qs[i];
                lo[2*i]=q&0x000F;lo[2*i+1]=q&0x0F00;hi[2*i]=q&0x00F0;hi[2*i+1]=q&0xF000;
            }
            FOR_UNROLL(int t=0;t<nt;++t){
                float a=sumy[t];
                FOR_UNROLL(int i=0;i<8;++i)a+=yl[t][(i/2)*2+(i%2)]*lo[i]+yl[t][(i/2)*2+(i%2)+8]*hi[i];
                v[r*nt+t]=d*a;
            }
        }
        FOR_UNROLL(int s=16;s>=1;s/=2){
            const bool upper=lane&s;
            FOR_UNROLL(int i=0;i<s;++i){
                const float keep=upper?v[i+s]:v[i],send=upper?v[i]:v[i+s];
                v[i]=keep+simd_shuffle_xor(send,ushort(s));
            }
        }
        partial[sg*32+lane]=v[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0){
            float total=0;for(int s=0;s<sgs;++s)total+=partial[s*32+lane];
            const int row=base+lane/nt,t=lane%nt;
            if(row<last)out[size_t(t)*rows+row]=total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
typedef decltype(phone_q4_head_k<4>) phone_q4_head_k_t;
template [[host_name("phone_q4_head_k_1")]] kernel phone_q4_head_k_t phone_q4_head_k<1>;
template [[host_name("phone_q4_head_k_2")]] kernel phone_q4_head_k_t phone_q4_head_k<2>;
template [[host_name("phone_q4_head_k_4")]] kernel phone_q4_head_k_t phone_q4_head_k<4>;

// Output head variant without the pre-scaled activation trick: each weight nibble is
// unpacked once into centred float4s shared by every column, and activations are read
// as raw float4s (16 per block for 4 columns), so per-block preparation is just loads.
template<int nt,int NR0>
kernel void phone_q4_head_v(device const block_q4_0 *weights,device const float4 *x,device float *out,
        constant int4 &shape,
        uint group [[threadgroup_position_in_grid]],ushort sgs [[simdgroups_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    const int k=shape.x,rows=shape.y,blocks=k/32;
    const int first=(int(group)*sgs+sg)*NR0;
    if(first>=rows)return;
    const short ix=lane/2,il=(lane%2)*8;
    float sum[NR0][nt]={};
    for(int ib=ix;ib<blocks;ib+=16){
        float4 xl0[nt],xl1[nt],xh0[nt],xh1[nt];
        FOR_UNROLL(int t=0;t<nt;++t){
            const int base=(t*k+ib*32+il)/4;
            xl0[t]=x[base];xl1[t]=x[base+1];xh0[t]=x[base+4];xh1[t]=x[base+5];
        }
        FOR_UNROLL(int r=0;r<NR0;++r){
            const int row=min(first+r,rows-1);
            device const block_q4_0 &b=weights[size_t(row)*blocks+ib];
            device const ushort *qs=(device const ushort *)b.qs+il/2;
            const ushort q0=qs[0],q1=qs[1],q2=qs[2],q3=qs[3];
            const float d=float(b.d);
            const float4 wl0=float4(q0&15,(q0>>8)&15,q1&15,(q1>>8)&15)-8.f;
            const float4 wl1=float4(q2&15,(q2>>8)&15,q3&15,(q3>>8)&15)-8.f;
            const float4 wh0=float4((q0>>4)&15,q0>>12,(q1>>4)&15,q1>>12)-8.f;
            const float4 wh1=float4((q2>>4)&15,q2>>12,(q3>>4)&15,q3>>12)-8.f;
            FOR_UNROLL(int t=0;t<nt;++t)
                sum[r][t]+=d*(dot(wl0,xl0[t])+dot(wl1,xl1[t])+dot(wh0,xh0[t])+dot(wh1,xh1[t]));
        }
    }
    FOR_UNROLL(int r=0;r<NR0;++r)FOR_UNROLL(int t=0;t<nt;++t){
        const float v=simd_sum(sum[r][t]);
        if(lane==0 && first+r<rows)out[size_t(t)*rows+first+r]=v;
    }
}
typedef decltype(phone_q4_head_v<4,4>) phone_q4_head_v_t;
template [[host_name("phone_q4_head_v_1_4")]] kernel phone_q4_head_v_t phone_q4_head_v<1,4>;
template [[host_name("phone_q4_head_v_4_2")]] kernel phone_q4_head_v_t phone_q4_head_v<4,2>;
template [[host_name("phone_q4_head_v_4_4")]] kernel phone_q4_head_v_t phone_q4_head_v<4,4>;
template [[host_name("phone_q4_head_v_4_8")]] kernel phone_q4_head_v_t phone_q4_head_v<4,8>;

// Output head for 2-5 positions with few live registers: activations stream in one float4 per
// column at a time and the block scale folds into the dequant (w = q*d - 8d), so only
// sum[NR0][nt] stays live across the K loop. Isolated on an iPhone 15 Pro (248320 x 2048):
// 7.6 ms at nt=4 and 9.7 ms at nt=5, against 10.0 and 12.8 for phone_q4_head_v.
template<int nt,int NR0>
kernel void phone_q4_head_s(device const block_q4_0 *weights,device const float4 *x,device float *out,
        constant int4 &shape,
        uint group [[threadgroup_position_in_grid]],ushort sgs [[simdgroups_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    const int k=shape.x,rows=shape.y,blocks=k/32;
    const int first=(int(group)*sgs+sg)*NR0;
    if(first>=rows)return;
    const short ix=lane/2,il=(lane%2)*8;
    float sum[NR0][nt]={};
    device const block_q4_0 *rp[NR0];
    FOR_UNROLL(int r=0;r<NR0;++r)rp[r]=weights+size_t(min(first+r,rows-1))*blocks;
    for(int ib=ix;ib<blocks;ib+=16){
        ushort q[NR0][4];float d[NR0],m[NR0];
        FOR_UNROLL(int r=0;r<NR0;++r){
            device const ushort *qs=(device const ushort *)rp[r][ib].qs+il/2;
            FOR_UNROLL(int j=0;j<4;++j)q[r][j]=qs[j];
            d[r]=float(rp[r][ib].d);m[r]=-8.f*d[r];
        }
        const int base=(ib*32+il)/4;
        FOR_UNROLL(int c=0;c<4;++c){
            float4 xc[nt];
            const int off=base+(c&1)+(c>>1)*4;
            FOR_UNROLL(int t=0;t<nt;++t)xc[t]=x[t*(k/4)+off];
            FOR_UNROLL(int r=0;r<NR0;++r){
                const ushort a=q[r][(c&1)*2],b=q[r][(c&1)*2+1];
                const int s=(c>>1)*4;
                const float4 w=fma(float4((a>>s)&15,(a>>(s+8))&15,(b>>s)&15,(b>>(s+8))&15),d[r],m[r]);
                FOR_UNROLL(int t=0;t<nt;++t)sum[r][t]+=dot(w,xc[t]);
            }
        }
    }
    FOR_UNROLL(int r=0;r<NR0;++r)FOR_UNROLL(int t=0;t<nt;++t){
        const float v=simd_sum(sum[r][t]);
        if(lane==0 && first+r<rows)out[size_t(t)*rows+first+r]=v;
    }
}
typedef decltype(phone_q4_head_s<4,4>) phone_q4_head_s_t;
template [[host_name("phone_q4_head_s_2_4")]] kernel phone_q4_head_s_t phone_q4_head_s<2,4>;
template [[host_name("phone_q4_head_s_3_4")]] kernel phone_q4_head_s_t phone_q4_head_s<3,4>;
template [[host_name("phone_q4_head_s_4_4")]] kernel phone_q4_head_s_t phone_q4_head_s<4,4>;
template [[host_name("phone_q4_head_s_5_4")]] kernel phone_q4_head_s_t phone_q4_head_s<5,4>;
// phone_q4_head_s with the positions staged once per threadgroup as half4 in threadgroup memory
// (k must be 2048), so the per-row re-reads of x hit threadgroup memory rather than L1/L2.
// Isolated on an iPhone 15 Pro (248320 x 2048): 6.6 ms at nt=4 and 7.1 ms at nt=5, against 7.7 and 9.8.
template<int nt,int NR0>
kernel void phone_q4_head_g(device const block_q4_0 *weights,device const float4 *x,device float *out,
        constant int4 &shape,
        uint group [[threadgroup_position_in_grid]],ushort sgs [[simdgroups_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    threadgroup half4 xs[nt*512];
    const int k=shape.x,rows=shape.y,blocks=k/32;
    const int tid=sg*32+lane,nthreads=sgs*32;
    for(int i=tid;i<nt*(k/4);i+=nthreads)xs[i]=half4(x[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int first=(int(group)*sgs+sg)*NR0;
    if(first>=rows)return;
    const short ix=lane/2,il=(lane%2)*8;
    float sum[NR0][nt]={};
    device const block_q4_0 *rp[NR0];
    FOR_UNROLL(int r=0;r<NR0;++r)rp[r]=weights+size_t(min(first+r,rows-1))*blocks;
    for(int ib=ix;ib<blocks;ib+=16){
        ushort q[NR0][4];float d[NR0],m[NR0];
        FOR_UNROLL(int r=0;r<NR0;++r){
            device const ushort *qs=(device const ushort *)rp[r][ib].qs+il/2;
            FOR_UNROLL(int j=0;j<4;++j)q[r][j]=qs[j];
            d[r]=float(rp[r][ib].d);m[r]=-8.f*d[r];
        }
        const int base=(ib*32+il)/4;
        FOR_UNROLL(int c=0;c<4;++c){
            float4 xc[nt];
            const int off=base+(c&1)+(c>>1)*4;
            FOR_UNROLL(int t=0;t<nt;++t)xc[t]=float4(xs[t*(k/4)+off]);
            FOR_UNROLL(int r=0;r<NR0;++r){
                const ushort a=q[r][(c&1)*2],b=q[r][(c&1)*2+1];
                const int s=(c>>1)*4;
                const float4 w=fma(float4((a>>s)&15,(a>>(s+8))&15,(b>>s)&15,(b>>(s+8))&15),d[r],m[r]);
                FOR_UNROLL(int t=0;t<nt;++t)sum[r][t]+=dot(w,xc[t]);
            }
        }
    }
    FOR_UNROLL(int r=0;r<NR0;++r)FOR_UNROLL(int t=0;t<nt;++t){
        const float v=simd_sum(sum[r][t]);
        if(lane==0 && first+r<rows)out[size_t(t)*rows+first+r]=v;
    }
}
typedef decltype(phone_q4_head_g<4,4>) phone_q4_head_g_t;
template [[host_name("phone_q4_head_g_1_4")]] kernel phone_q4_head_g_t phone_q4_head_g<1,4>;
template [[host_name("phone_q4_head_g_2_4")]] kernel phone_q4_head_g_t phone_q4_head_g<2,4>;
template [[host_name("phone_q4_head_g_3_4")]] kernel phone_q4_head_g_t phone_q4_head_g<3,4>;
template [[host_name("phone_q4_head_g_4_4")]] kernel phone_q4_head_g_t phone_q4_head_g<4,4>;
template [[host_name("phone_q4_head_g_5_4")]] kernel phone_q4_head_g_t phone_q4_head_g<5,4>;

#pragma STDC FP_CONTRACT OFF
kernel void phone_dflash2_conv(
        device const float *hidden [[buffer(0)]],
        device const float *dynamic [[buffer(1)]],
        device const float *base [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant uint *cfg [[buffer(4)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]){
    const uint hidden_size=cfg[0],block_size=cfg[1],kernel_size=cfg[2],group_size=cfg[3];
    const uint side=cfg[4],h_stride=cfg[5],d_stride=cfg[6],n_taps=cfg[7];
    const uint c=group.x*128+tid,t=group.y;
    if(c>=hidden_size)return;
    const uint n_groups=hidden_size/group_size;
    const uint pos=t%block_size;
    const uint g=c/group_size;
    device const float *dyn_t=dynamic+size_t(t)*d_stride+size_t(side*kernel_size)*n_groups+g;
    device const float *base_s=base+size_t(side*kernel_size)*hidden_size+c;
    float acc=0.0f;
    for(uint tap=0;tap<n_taps;++tap){
        const float w=dyn_t[tap*n_groups]+base_s[tap*hidden_size];
        const float v=(pos>=tap)?hidden[size_t(t-tap)*h_stride+c]:0.0f;
        const float term=w*v;
        acc=(tap==0)?term:(acc+term);
    }
    out[size_t(t)*hidden_size+c]=acc;
}

kernel void phone_dflash2_selector(
        device const float *logits [[buffer(0)]],
        device const int *candidates [[buffer(1)]],
        device const int *tokens [[buffer(2)]],
        device const float *gate [[buffer(3)]],
        device const block_q8_0 *sel_next [[buffer(4)]],
        device const block_q8_0 *sel_prev [[buffer(5)]],
        device float *out [[buffer(6)]],
        constant uint *cfg [[buffer(7)]],
        uint p [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort slane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]){
    const uint n_embd=cfg[0],block_size=cfg[1],omit_anchor=cfg[2];
    const uint logits_stride=cfg[3],gate_stride=cfg[4];
    const float softcap=as_type<float>(cfg[5]);
    if(p>=block_size)return;
    device float *out_row=out+size_t(p)*n_embd;
    if(p==0){
        for(uint i=tid;i<n_embd;i+=256)out_row[i]=0.0f;
        return;
    }
    threadgroup float sh_cond[16][256];
    threadgroup int sh_succ_id[16];
    threadgroup float sh_unary[16];

    const uint row_cur=p-omit_anchor;
    if(tid<16){
        const int sid=candidates[row_cur*16+tid];
        sh_succ_id[tid]=sid;
        sh_unary[tid]=logits[size_t(row_cur)*logits_stride+uint(sid)];
    }
    device const float *gate_p=gate+size_t(p)*gate_stride;
    const uint n_pred=(p==1)?1u:16u;
    if(p==1){
        const int pid=tokens[0];
        const uint blk=tid>>5,el=tid&31;
        const device block_q8_0 &b=sel_prev[size_t(uint(pid))*8+blk];
        sh_cond[0][tid]=(float(b.qs[el])*float(b.d))*gate_p[tid];
    }else{
        const uint j=tid>>4,lane16=tid&15;
        const int pid=candidates[(row_cur-1)*16+j];
        device const block_q8_0 *prow=sel_prev+size_t(uint(pid))*8;
        for(uint k=lane16;k<256;k+=16){
            const device block_q8_0 &b=prow[k>>5];
            sh_cond[j][k]=(float(b.qs[k&31])*float(b.d))*gate_p[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for(uint pair=0;pair<2;++pair){
        const uint succ_i=sg*2+pair;
        const int sid=sh_succ_id[succ_i];
        const float unary=sh_unary[succ_i];
        device const block_q8_0 *srow=sel_next+size_t(uint(sid))*8;
        float sv[8];
        FOR_UNROLL(uint b=0;b<8;++b){
            sv[b]=float(srow[b].qs[slane])*float(srow[b].d);
        }
        for(uint j=0;j<n_pred;++j){
            float partial=0.0f;
            FOR_UNROLL(uint b=0;b<8;++b){
                partial+=sv[b]*sh_cond[j][b*32+slane];
            }
            float score=simd_sum(partial)+unary;
            if(softcap>0.0f){
                score=softcap*precise::tanh(score/softcap);
            }
            if(slane==0){
                if(n_pred==1){
                    for(uint jj=0;jj<16;++jj)out_row[16+jj*16+succ_i]=score;
                }else{
                    out_row[16+j*16+succ_i]=score;
                }
            }
        }
    }
    if(tid<16){
        out_row[tid]=float(sh_succ_id[tid]);
    }
    for(uint i=272+tid;i<n_embd;i+=256){
        out_row[i]=0.0f;
    }
}
#pragma STDC FP_CONTRACT DEFAULT
