#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous F16 buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams] F16
    device half4 * k_dst = (device half4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(half));
    device half4 * v_dst = (device half4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(half));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 half4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i = 4*tiitg; i < args.ne_12_2*per_head; i += 4*ntg.x) {
            const int64_t i2 = i/per_head;
            const int64_t i0 = i%per_head;
            const int      n  = (int) min((int64_t) 4, per_head - i0);

            device half4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

            if (row >= 0) {
                device const half4 * src4 = (device const half4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                for (int j = 0; j < n; ++j) {
                    dst4[j] = src4[j];
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i = 4*tiitg; i < args.ne_12_2*per_head; i += 4*ntg.x) {
            const int64_t i2 = i/per_head;
            const int64_t i0 = i%per_head;
            const int      n  = (int) min((int64_t) 4, per_head - i0);

            device half4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

            if (row >= 0) {
                device const half4 * src4 = (device const half4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                for (int j = 0; j < n; ++j) {
                    dst4[j] = src4[j];
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
        }
    }
}

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device const char * k_src = k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
        device const char * v_src = v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        if (i1 >= icp) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

kernel void phone_unpack_archive_q6(device uchar *storage,constant uint *cfg,
        uint row [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_threadgroup]]){
    const uint cells=cfg[0],width=cfg[1];
    device const int *flags=(device const int *)(storage+cfg[2]);
    if(!flags[(row%cells)/4])return;
    threadgroup uchar encoded[840];
    device uchar *data=storage+row*width*2;
    for(uint j=lane;j<(width/256)*210;j+=128)encoded[j]=data[j];
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    for(uint j=lane;j<width;j+=128){
        const uint p=j%256,n=p/128,band=(p%128)/32,k=p%32;
        threadgroup const uchar *blk=encoded+(j/256)*210;
        const uchar byte=blk[64*n+32*(band%2)+k];
        int v=int((band<2?byte&15:byte>>4) | (((blk[128+32*n+k]>>(2*band))&3)<<4))-32;
        const ushort dbits=ushort(blk[208])|(ushort(blk[209])<<8);
        float scale=float(as_type<half>(dbits))*float(as_type<char>(blk[192+8*n+2*band+k/16]));
        ((device half*)data)[j]=half(scale*float(v));
    }
}

kernel void phone_copy_archive_q8(device uint *storage, constant uint *cfg, device const uint *archive,
                                   uint tid [[thread_position_in_grid]]) {
    uint row=tid/32, lane=tid%32, cells=cfg[0], words=cfg[1]/4;
    if(row>=2*cells)return;
    uint cell=row%cells, flag=storage[cfg[2]/4+cell/4];
    if(!flag)return;
    uint source=((flag-1)*8+(row/cells)*4+cell%4)*words;
    for(uint i=lane;i<words;i+=32)storage[row*words+i]=archive[source+i];
}
kernel void phone_read_archive_prefix_q6(device uchar *storage,constant uint *cfg,device const uchar *archive,
        uint row [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_threadgroup]]){
    const uint cells=cfg[0],width=cfg[1];
    const int entry=((device const int *)(storage+cfg[2]))[(row%cells)/4];
    if(!entry)return;
    const uint row_bytes=(width/256)*210;
    device const uchar *src=archive+((ulong(entry-1)*8)+(row/cells)*4+row%4)*row_bytes;
    device half *out=(device half*)storage+row*width;
    for(uint j=lane;j<width;j+=128){
        const uint p=j%256,n=p/128,band=(p%128)/32,k=p%32;
        device const uchar *blk=src+(j/256)*210;
        const uchar byte=blk[64*n+32*(band%2)+k];
        const int v=int((band<2?byte&15:byte>>4)|(((blk[128+32*n+k]>>(2*band))&3)<<4))-32;
        const ushort dbits=ushort(blk[208])|(ushort(blk[209])<<8);
        const float scale=float(as_type<half>(dbits))*float(as_type<char>(blk[192+8*n+2*band+k/16]));
        out[j]=half(scale*float(v));
    }
}

template<ushort FixedRows, ushort Groups = 4>
kernel void phone_archive_index_calc(
        device const char *queries [[buffer(0)]],device const half *keys [[buffer(1)]],
        device const float *weights [[buffer(2)]],device float *out [[buffer(3)]],
        constant uint *dims [[buffer(4)]],uint group [[threadgroup_position_in_grid]],
        ushort thread_id [[thread_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]){
    const uint count=dims[0],nt=FixedRows?FixedRows:dims[1],base=8*Groups*group+8*sg;
    threadgroup half qt[(FixedRows?((4*FixedRows+7)/8)*8:24)*128];
    threadgroup float dots[Groups*64];
    const uint bands=(4*nt+7)/8;
    for(uint j=thread_id;j<bands*8*32;j+=32*Groups){
        uint h=j/32;
        half4 value=0;
        if(h<4*nt){
            device const float4 *row=(device const float4 *)(queries+(h/4)*dims[3]+(h%4)*dims[2]);
            value=half4(row[j%32]);
        }
        ((threadgroup half4 *)qt)[j]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(base>=count)return;
    uint begin=min(base,count-8);
    simdgroup_half8x8 key_matrices[16];
    for(ushort k=0;k<16;++k)simdgroup_load(key_matrices[k],keys+begin*128+8*k,128,0,true);
    for(ushort band=0;band<bands;++band){
        simdgroup_float8x8 accum=make_filled_simdgroup_matrix<float,8>(0.f);
        for(ushort k=0;k<16;++k){
            simdgroup_half8x8 q;
            simdgroup_load(q,qt+band*1024+8*k,128,0,false);
            simdgroup_multiply_accumulate(accum,q,key_matrices[k],accum);
        }
        threadgroup float *block=dots+sg*64;
        simdgroup_store(accum,block,8,0,false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<16){
            uint t=2*band+lane/8,i=base+lane%8;
            if(t<nt && i<count){
                uint col=i-begin;
                float score=0;
                for(ushort h=0;h<4;++h)score+=max(block[(lane/8*4+h)*8+col],0.f)*weights[t*4+h];
                out[t*count+i]=score;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

typedef decltype(phone_archive_index_calc<0>) phone_archive_index_t;
template [[host_name("phone_archive_index")]] kernel phone_archive_index_t phone_archive_index_calc<0>;
template [[host_name("phone_archive_index4")]] kernel phone_archive_index_t phone_archive_index_calc<4>;
template [[host_name("phone_archive_index8")]] kernel phone_archive_index_t phone_archive_index_calc<8>;

template [[host_name("phone_archive_wide_index1")]] kernel phone_archive_index_t phone_archive_index_calc<1,8>;
template [[host_name("phone_archive_wide_index4")]] kernel phone_archive_index_t phone_archive_index_calc<4,8>;

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            device const kd4x4_t * kr = (device const kd4x4_t *) (k + (i_kv_0 + ik)*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;

kernel void phone_archive_gather(device const int *sorted,device const half4 *live_k,
        device const half4 *live_v,device const int *members,device const int *tails,
        device const half *visible,device const half4 *archive,device half *result,
        constant uint *cfg,uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    const uint row=4*group.x+sg,t=group.y,cells=cfg[0],old=cfg[1],budget=cfg[2],width=cfg[5];
    if(row>=cells)return;
    int cell=-1;
    device const half4 *k=nullptr,*v=nullptr;
    if(row<4*budget){
        uint id=sorted[t*budget+row/4];
        if(id<old && cfg[7]){
            const uint row_bytes=(width/256)*210;
            device const uchar *key=(device const uchar*)archive+(8*id+row%4)*row_bytes;
            device half *sample=result+t*cfg[6];
            if(lane==0)sample[2*cells*width+row]=half(0);
            for(ushort plane=0;plane<2;++plane){
                device const uchar *src=key+plane*4*row_bytes;
                device half *out=sample+(plane*cells+row)*width;
                for(uint j=lane;j<width;j+=32){
                    const uint p=j%256,n=p/128,band=(p%128)/32,k=p%32;
                    device const uchar *blk=src+(j/256)*210;
                    uchar byte=blk[64*n+32*(band%2)+k];
                    int quant=int((band<2?byte&15:byte>>4)|(((blk[128+32*n+k]>>(2*band))&3)<<4))-32;
                    ushort bits=ushort(blk[208])|(ushort(blk[209])<<8);
                    float scale=float(as_type<half>(bits))*float(as_type<char>(blk[192+8*n+2*band+k/16]));
                    out[j]=half(scale*float(quant));
                }
            }
            return;
        }else if(id<old){
            k=archive+(8*id+row%4)*(width/4);v=k+width;
        }else if(id-old<cfg[4] && visible[t*cfg[4]+id-old]==0){
            cell=members[(id-old)*4+row%4];
        }
    }else if(row<4*budget+3)cell=tails[t*3+2-(row-4*budget)];
    if(cell>=0 && uint(cell)<cfg[3]){k=live_k+uint(cell)*(width/4);v=live_v+uint(cell)*(width/4);}
    device half *sample=result+t*cfg[6];
    if(lane==0)sample[2*cells*width+row]=k?half(0):half(-INFINITY);
    if(k){
        device half4 *dst=(device half4 *)sample+row*(width/4);
        for(uint i=lane;i<width/4;i+=32){dst[i]=k[i];dst[cells*(width/4)+i]=v[i];}
    }
}

struct phone_rba_moments_cfg {
    uint tiles;
    uint score_stride;
};
kernel void phone_rba_moments(device const float *scores,device const int *position,device float *out,
                              constant phone_rba_moments_cfg &cfg,uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]){
    const uint tile=tg.x,row=tg.y;
    const uint count=uint(position[row])/4;
    device const float *row_scores=scores+row*cfg.score_stride;
    float2 sums=0;
    for(uint j=tile*1024+tid;j<min((tile+1)*1024,count);j+=256){
        const float x=row_scores[j];sums+=float2(x,x*x);
    }
    sums=simd_sum(sums);
    threadgroup float2 subtotals[8];
    if(lane==0)subtotals[simd]=sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(simd==0){
        const float2 full=simd_sum(lane<8?subtotals[lane]:float2(0));
        if(lane==0){
            device float *row_out=out+row*(2*cfg.tiles);
            row_out[tile]=full.x;row_out[cfg.tiles+tile]=full.y;
        }
    }
}
struct phone_rba_bonus_cfg {
    uint cols;
    float bias;
};
kernel void phone_rba_bonus(device const float *raw,device const float *sums,device const uint *bits,
                            device const int *position,device float *out,constant phone_rba_bonus_cfg &cfg,uint id [[thread_position_in_grid]]){
    if(id>=cfg.cols)return;
    const uint count=uint(position[0])/4;
    if(id>=count){out[id]=-INFINITY;return;}
    const float mean=sums[0]/float(count);
    const float sigma=sqrt(max(0.f,sums[1]/float(count)-mean*mean));
    out[id]=raw[id]+((bits[id/32]>>(id%32))&1u)*(cfg.bias*sigma);
}

#include <metal_simdgroup_matrix>

kernel void phone_pack_live_selector(device const uchar *keys,device uchar *packed,constant uint2 &cfg,
        uint row [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]){
    const device uchar *src=keys+row*cfg.x;
    float vals[4],peak=0.f;
    for(uint j=0;j<4;++j){
        vals[j]=cfg.y?((const device float*)src)[lane+32*j]:float(((const device half*)src)[lane+32*j]);
        peak=max(peak,abs(vals[j]));
    }
    peak=simd_max(peak);
    half scale=half(peak>0.f?max(peak/127.f,0x1p-24f):1.f);
    for(uint j=0;j<4;++j)packed[row*132+lane+32*j]=as_type<uchar>(char(clamp(rint(vals[j]/float(scale)),-127.f,127.f)));
    if(lane==0){
        *((device half*)(packed+row*132+128))=scale;
        packed[row*132+130]=0;packed[row*132+131]=0;
    }
}

template<bool native_bfloat,bool four_queries,bool stage_keys=false,bool shuffle_keys=false,bool append_live=false,bool three_queries=false,bool full_single=false>
kernel void phone_archive_score_q8_impl(device const float *q,device const uchar *keys,device const int *plan,
        device const uchar *live,device float *output,constant uint *cfg,
        uint2 group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]){
    const uint block=(group.x*cfg[7]+sg)*8,token=full_single?0:group.y*cfg[8];
    if(block>=cfg[1])return;
    if (append_live) {
        const uint column=block+lane;
        if (lane<8 && column>=cfg[0] && column<cfg[1]) {
            const device float *scores=(const device float *)live;
            for (uint i=0;i<cfg[8];++i) {
                output[(token+i)*cfg[1]+column]=scores[(token+i)*cfg[9]+column-cfg[0]];
            }
        }
        if (block>=cfg[0])return;
    }
    const bool candidates=!full_single && cfg[4]!=0;
    const device int *row_plan=candidates?(plan+token*cfg[5]):plan;
    // Each SIMD group consumes eight consecutive 132-byte Q8 records.
    // Read those records in contiguous words before the matrix multiplies.
    threadgroup uint tile_words[stage_keys?8*264:1];
    threadgroup uint *tile=tile_words+(stage_keys?sg*264:0);
    if(stage_keys){
        const uint words=min(8u,cfg[0]-block)*33;
        const device uint *source=(const device uint *)(keys+block*132);
        for(uint w=lane;w<words;w+=32)tile[w]=source[w];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(candidates && block+8>uint(row_plan[1]) && lane<8 && block+lane>=uint(row_plan[1]) && block+lane<cfg[1])
        output[token*cfg[1]+block+lane]=-INFINITY;
    if(candidates && block>=uint(row_plan[1]))return;
    const uint B=candidates?uint(row_plan[1]):cfg[0],qid=lane/4,r=(qid&4)+((lane/2)%4),c=(qid&2)*2+(lane%2)*2;
    const device uchar *rows[2];
    float scales[2];
    bool archived[2];
    for(uint j=0;j<2;++j){
        uint slot=block+c+j;
        uint id=slot<B?(candidates?uint(row_plan[slot+2]):slot):0;
        archived[j]=full_single || id<cfg[0];
        rows[j]=archived[j]?keys+id*132:keys;
        if(stage_keys){
            scales[j]=slot<B?float(*((const threadgroup half*)(tile+(c+j)*33+32))):0.f;
        }else scales[j]=archived[j]?float(*((const device half*)(rows[j]+128))):0.f;
    }
    auto restore_key=[&](uint j,char code){
        float value=scales[j]*float(code);
#if defined(GGML_METAL_HAS_BF16)
        if(native_bfloat)return float(bfloat(value));
#endif
        uint bits=as_type<uint>(value);bits+=0x7fff+((bits>>16)&1);
        return as_type<float>(bits&0xffff0000);
    };
    auto read_key=[&](uint j,uint col){
        if(!archived[j])return 0.f;
        char code=stage_keys?((const threadgroup char*)tile)[(c+j)*132+col]:as_type<char>(rows[j][col]);
        return restore_key(j,code);
    };
const bool query_valid=(r<4 || (!full_single && cfg[8]>=2)) && token+r/4<cfg[10];
const bool extra_query_valid=(!three_queries || r<4) && token+2+r/4<cfg[10];
const uint qoffset=(token+r/4)*cfg[2]+(r%4)*cfg[3];
simdgroup_float8x8 first(0.f),second(0.f),ma,mb;
simdgroup_float8x8 first_extra(0.f),second_extra(0.f),ma_extra;
uint lower_word=0,upper_word=0;
for(uint step=0;step<8;step++){
 uint kk=step*8;
 // Four lanes fetch sixteen adjacent bytes per key. Both following MMA
 // steps draw their register fragments from the same pair of packed words.
 if(shuffle_keys && !(step&1) && block+lane/4<B){
     const device uint *p=(const device uint *)(keys+(block+lane/4)*132+kk);
     lower_word=p[lane%4];upper_word=p[16+lane%4];
 }
 for(uint j=0;j<2;j++){
  ma.thread_elements()[j]=query_valid?q[qoffset+kk+c+j]:0.f;
  if(four_queries)ma_extra.thread_elements()[j]=extra_query_valid?q[qoffset+2*cfg[2]+kk+c+j]:0.f;
  if(shuffle_keys){
      const uint word=simd_shuffle(lower_word,ushort(4*(c+j)+((kk+r)/4)%4));
      const char code=as_type<char>(uchar(word>>(8*(r%4))));
      mb.thread_elements()[j]=block+c+j<B?restore_key(j,code):0.f;
  }else mb.thread_elements()[j]=block+c+j<B?read_key(j,kk+r):0.f;
 }
 simdgroup_multiply_accumulate(first,ma,mb,first);
 if(four_queries)simdgroup_multiply_accumulate(first_extra,ma_extra,mb,first_extra);
 for(uint j=0;j<2;j++){
  ma.thread_elements()[j]=query_valid?q[qoffset+64+kk+c+j]:0.f;
  if(four_queries)ma_extra.thread_elements()[j]=extra_query_valid?q[qoffset+2*cfg[2]+64+kk+c+j]:0.f;
  if(shuffle_keys){
      const uint word=simd_shuffle(upper_word,ushort(4*(c+j)+((kk+r)/4)%4));
      const char code=as_type<char>(uchar(word>>(8*(r%4))));
      mb.thread_elements()[j]=block+c+j<B?restore_key(j,code):0.f;
  }else mb.thread_elements()[j]=block+c+j<B?read_key(j,64+kk+r):0.f;
 }
 simdgroup_multiply_accumulate(second,ma,mb,second);
 if(four_queries)simdgroup_multiply_accumulate(second_extra,ma_extra,mb,second_extra);
}
for(uint j=0;j<2;j++){
 float v=max(first.thread_elements()[j]+second.thread_elements()[j],0.f);
 uint base=(lane/8)*8+(lane%2);
 float a=simd_shuffle(v,base),b=simd_shuffle(v,base+2),cc=simd_shuffle(v,base+4),d=simd_shuffle(v,base+6);
 float total=((a+b)+cc)+d;
 if(full_single){
     if(r==0 && block+c+j<B)output[block+c+j]=total/11.313708498984761f;
 }else if(query_valid && (r==0 || (cfg[8]>=2 && r==4)) && block+c+j<B){
     const uint id=candidates?uint(row_plan[2+block+c+j]):block+c+j;
     output[(token+r/4)*cfg[1]+block+c+j]=id<cfg[0]?total/11.313708498984761f:((const device float*)live)[token*cfg[9]+id-cfg[0]];
 }
 if(four_queries){
     const float x=max(first_extra.thread_elements()[j]+second_extra.thread_elements()[j],0.f);
     const float a2=simd_shuffle(x,base),b2=simd_shuffle(x,base+2),c2=simd_shuffle(x,base+4),d2=simd_shuffle(x,base+6);
     if(extra_query_valid && (r==0 || r==4) && block+c+j<B)output[(token+2+r/4)*cfg[1]+block+c+j]=(((a2+b2)+c2)+d2)/11.313708498984761f;
 }
}
}
typedef decltype(phone_archive_score_q8_impl<false,false>) phone_archive_score_kernel;
template [[host_name("phone_archive_score_q8")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<false,false>;
template [[host_name("phone_archive_score_q8_append")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<false,false,false,false,true>;
template [[host_name("phone_archive_score_q8_append_four")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<false,true,false,false,true>;
template [[host_name("phone_archive_score_q8_four")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<false,true>;
template [[host_name("phone_archive_score_q8_three")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<false,true,false,false,false,true>;
template [[host_name("phone_archive_score_q8_staged")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<false,false,true>;
template [[host_name("phone_archive_score_q8_words")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<false,false,false,true>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("phone_archive_score_q8_bfloat")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<true,false>;
template [[host_name("phone_archive_score_q8_bfloat_full_single")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<true,false,false,false,false,false,true>;
template [[host_name("phone_archive_score_q8_bfloat_four")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<true,true>;
template [[host_name("phone_archive_score_q8_bfloat_three")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<true,true,false,false,false,true>;
template [[host_name("phone_archive_score_q8_bfloat_staged")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<true,false,true>;
template [[host_name("phone_archive_score_q8_bfloat_words")]] kernel phone_archive_score_kernel phone_archive_score_q8_impl<true,false,false,true>;
#endif
kernel void phone_rba_active_ids(device const int *plan,device const int *ranks,device int *active,
                                 constant uint &plan_stride,uint2 tid [[thread_position_in_grid]]){
    const uint col=tid.x,row=tid.y;
    active[row*512+col]=plan[row*plan_stride+2+ranks[row*512+col]];
}

kernel void phone_rba_score_residents(device const int *plan,device const half4 *archive,device const uchar *live,
                                     device const uchar *query,device const float *weights,device float *scores,
                                     constant uint4 &shape,uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]){
    const uint count=uint(plan[1]),base=group*32;
    if(base>=count)return;
    threadgroup half4 keys[32*32],queries[8*32];
    threadgroup float products[4*64];
    for(uint i=tid;i<32*32;i+=128){
        uint r=base+i/32,part=i%32;
        half4 key(0);
        if(r<count){
            uint id=uint(plan[2+r]);
            if(id<shape.x)key=archive[id*32+part];
            else{
                device const uchar *p=live+(id-shape.x)*shape.y;
                key=shape.z?half4(((device const float4*)p)[part]):((device const half4*)p)[part];
            }
        }
        keys[i]=key;
    }
    queries[tid]=half4(((device const float4*)(query+(tid/32)*shape.w))[tid%32]);
    queries[tid+128]=half4(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 accum=make_filled_simdgroup_matrix<float,8>(0.f);
    for(ushort k=0;k<16;++k){
        simdgroup_half8x8 a,b;
        simdgroup_load(a,(threadgroup const half*)queries+8*k,128,0,false);
        simdgroup_load(b,(threadgroup const half*)keys+sg*8*128+8*k,128,0,true);
        simdgroup_multiply_accumulate(accum,a,b,accum);
    }
    threadgroup float *dot=products+sg*64;
    simdgroup_store(accum,dot,8,0,false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if(lane<8 && base+sg*8+lane<count){
        float result=0;
        for(ushort h=0;h<4;++h)result+=max(dot[8*h+lane],0.f)*weights[h];
        scores[base+sg*8+lane]=result;
    }
}

kernel void phone_rba_candidate_keys(device const int *plan,device const half4 *archive,
                                    device const uchar *live,device half4 *out,constant uint4 &shape,
                                    constant uint &max_rows,uint tid [[thread_position_in_grid]]){
    const uint row=tid/32,lane=tid%32;
    if(row>=max_rows)return;
    half4 key=half4(0);
    if(row<uint(plan[1])){
        const uint id=uint(plan[row+2]);
        if(id<shape.x)key=archive[id*32+lane];
        else if(id-shape.x<shape.y){
            const device uchar *src=live+(id-shape.x)*shape.z;
            key=shape.w?half4(((const device float4*)src)[lane]):((const device half4*)src)[lane];
        }
    }
    out[tid]=key;
}

kernel void phone_order_pools(device const uint *ids,device uint *ordered,constant uint &cols,
        uint row [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_threadgroup]]){
    threadgroup uint data[512];
    uint first=lane,second=lane+256;
    data[first]=first<cols?ids[row*cols+first]:0xffffffffu;
    data[second]=second<cols?ids[row*cols+second]:0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint size=2;size<=512;size*=2)for(uint jump=size/2;jump;jump/=2){
        uint i=2*(lane/jump)*jump+lane%jump;
        uint a=data[i],b=data[i+jump];
        data[i]=(i&size)?max(a,b):min(a,b);
        data[i+jump]=(i&size)?min(a,b):max(a,b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(first<cols)ordered[row*cols+first]=data[first];
    if(second<cols)ordered[row*cols+second]=data[second];
}

kernel void phone_tile_winner_ids(device const uint *winner,device const uint *local_ids,
        device uint *out,constant uint *cfg,uint2 id [[thread_position_in_grid]]){
    const uint k=cfg[0],tiles=cfg[1],tile_width=cfg[2];
    if(id.x>=k)return;
    uint i=winner[id.y*k+id.x];
    out[id.y*k+id.x]=(i/k)*tile_width+local_ids[id.y*k*tiles+i];
}
