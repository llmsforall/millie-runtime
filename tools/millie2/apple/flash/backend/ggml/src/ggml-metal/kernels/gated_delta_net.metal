#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

#if 1
template<short WIDTH>
inline float phone_state_sum(float value){
    if(WIDTH==32)return simd_sum(value);
    for(ushort stride=WIDTH/2;stride>0;stride/=2)value+=simd_shuffle_xor(value,stride);
    return value;
}

// Match the full SIMD reduction: round each original four-element lane
// contribution, then add neighbors at spacings 1, 2, 4, 8, and 16.
template<short WIDTH>
inline float phone_ordered_stripe_sum(thread float (&values)[32/WIDTH]){
    constexpr ushort stripes=32/WIDTH;
    FOR_UNROLL(ushort i=0;i<stripes;++i){volatile float rounded=values[i];values[i]=rounded;}
    for(ushort gap=1;gap<stripes;gap*=2)
        for(ushort i=0;i<stripes;i+=2*gap)values[i]+=values[i+gap];
    float combined=values[0];
    for(ushort gap=1;gap<WIDTH;gap*=2)combined+=simd_shuffle_xor(combined,gap);
    return combined;
}
template<int ROWS> struct phone_row_vector;
template<> struct phone_row_vector<2> { using type=float2; };
template<> struct phone_row_vector<4> { using type=float4; };

template<short WIDTH,typename T>
inline T phone_stripe_row_sum(thread T (&v)[32/WIDTH]){
    constexpr ushort stripes=32/WIDTH;
    for(ushort j=0;j<stripes;j++){volatile T rounded=v[j];v[j]=rounded;}
    for(ushort gap=1;gap<stripes;gap*=2)for(ushort j=0;j<stripes;j+=2*gap)v[j]+=v[j+gap];
    T total=v[0];
    for(ushort gap=1;gap<WIDTH;gap*=2)total+=simd_shuffle_xor(total,gap);
    return total;
}
template<short NSG,short WIDTH=32,bool VECTORIZED=false,bool RANK_OUTPUT=false,short ROWS=1,short STEPS=0,bool STAGED=false,bool RESIDUAL=false,int CHECKPOINT=0,bool PACK_REPLAY=false,int SCHEDULE=0>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device float * saved_delta,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    constexpr short CHANNELS=NSG*(32/WIDTH);
    const uint tx=tpitg.x%WIDTH;
    const uint ty=(32*tpitg.y+tpitg.x)/WIDTH;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = ROWS*(tgpig.x*(ntg.y*32/WIDTH) + ty); // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[CHANNELS];

    FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
        const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    if constexpr((SCHEDULE>=7 && SCHEDULE<=13) && (WIDTH==16 || WIDTH==8)){
        constexpr ushort stripes=32/WIDTH;
        float4 state[ROWS][stripes];
        FOR_UNROLL(ushort r=0;r<ROWS;++r)FOR_UNROLL(ushort h=0;h<stripes;++h)state[r][h]=((device const float4 *)(s_ptr+r*S_v))[tx*stripes+h];
        const uint vector_size=args.ne21*S_v,element=i21*S_v+i20;
        bool valid[ROWS]={};
        if constexpr(RESIDUAL){
            const uint prior=((device const uint *)n_rep)[1];
            device const uint *tag=(device const uint *)(saved_delta+4*vector_size);
            for(ushort r=0;r<ROWS;r++)valid[r]=prior && tag[element+r]==prior;
        }
        bool complete=false;
        if constexpr(SCHEDULE==9 || SCHEDULE==10 || SCHEDULE==12){
            bool all=true;
            FOR_UNROLL(ushort r=0;r<ROWS;++r)all=all && valid[r];
            complete=simd_all(all);
        }
        const int replay=FC_gated_delta_net_rep ? ((device const int *)n_rep)[i23] : 0;
        if(FC_gated_delta_net_rep && args.keep && !replay){
            FOR_UNROLL(ushort r=0;r<ROWS;++r)FOR_UNROLL(ushort h=0;h<stripes;++h)((device float4 *)(state_out+state_out_base+r*S_v))[tx*stripes+h]=state[r][h];
        }
        for(int t=-replay;t<args.ne22;++t){
            const int step=t+replay;bool old=t<0;
            const device char *gb=pgb+i23*args.nb83+i21*args.nb81+(old?step:0)*args.nb82;
            const device float4 *key=old?(device const float4 *)(pk+i23*args.nb63+i11*args.nb61+step*args.nb62):
                                           (device const float4 *)(k_ptr+t*args.ns12);
            const device float *values=old?(device const float *)(pv+i23*args.nb73+i21*args.nb71+step*args.nb72):v_ptr+t*args.ns22;
            const float decay=exp(old?*(device const float *)gb:g_ptr[t*args.ne21]);
            const float beta=old?*(device const float *)(gb+args.n_pend*args.nb82):b_ptr[t*args.ne21];
            float4 keys[stripes],query[stripes];
            FOR_UNROLL(ushort h=0;h<stripes;++h){
                keys[h]=key[tx*stripes+h];
                if(!old)query[h]=((device const float4 *)(q_ptr+t*args.ns02))[tx*stripes+h];
            }
            if constexpr(SCHEDULE==9 || SCHEDULE==10 || SCHEDULE==12){
                // All SIMD lanes follow the same branch before bypassing their reductions.
                if(old && complete){
                    for(ushort r=0;r<ROWS;r++){
                        const float delta=saved_delta[step*vector_size+element+r];
                        for(ushort h=0;h<stripes;h++){
                            state[r][h]*=decay;state[r][h]+=keys[h]*delta;
                            if(t==-1 && args.keep)((device float4 *)(state_out+state_out_base+r*S_v))[tx*stripes+h]=state[r][h];
                        }
                    }
                    continue;
                }
            }
            if constexpr(SCHEDULE>=10){
                using row_pack=typename phone_row_vector<ROWS>::type;
                row_pack dots[stripes]={};
                FOR_UNROLL(ushort h=0;h<stripes;++h){
                    FOR_UNROLL(ushort r=0;r<ROWS;++r)state[r][h]*=decay;
                    FOR_UNROLL(ushort j=0;j<4;++j){
                        row_pack column;
                        FOR_UNROLL(ushort r=0;r<ROWS;++r)column[r]=state[r][h][j];
                        dots[h]+=column*keys[h][j];
                    }
                }
                row_pack delta=(*(device const row_pack *)(values+i20)-phone_stripe_row_sum<WIDTH>(dots))*beta;
                if constexpr(RESIDUAL){
                    if(old){
                        FOR_UNROLL(ushort r=0;r<ROWS;++r)if(valid[r])delta[r]=saved_delta[step*vector_size+element+r];
                    }else if(!tx)*(device row_pack *)(saved_delta+t*vector_size+element)=delta;
                }
                FOR_UNROLL(ushort h=0;h<stripes;++h)
                    FOR_UNROLL(ushort r=0;r<ROWS;++r)state[r][h]+=keys[h]*delta[r];
                if(!old){
                    row_pack score[stripes]={};
                    FOR_UNROLL(ushort h=0;h<stripes;++h)FOR_UNROLL(ushort j=0;j<4;++j){
                        row_pack column;
                        FOR_UNROLL(ushort r=0;r<ROWS;++r)column[r]=state[r][h][j];
                        score[h]+=column*query[h][j];
                    }
                    row_pack y=phone_stripe_row_sum<WIDTH>(score)*scale;
                    if(!tx)*(device row_pack *)(dst_attn+t*args.ne21*S_v)=y;
                }
            }else{
                FOR_UNROLL(ushort r=0;r<ROWS;++r){
                    const bool reuse=RESIDUAL && old && valid[r];
                    float dots[stripes]={};
                    FOR_UNROLL(ushort h=0;h<stripes;++h){
                        state[r][h]*=decay;
                        if(!reuse){FOR_UNROLL(ushort j=0;j<4;++j)dots[h]+=state[r][h][j]*keys[h][j];}
                    }
                    // Different 16-lane teams share one SIMD group. Each reduction
                    // needs all lanes in its team active; visits use one control path.
                    float delta=(values[i20+r]-phone_ordered_stripe_sum<WIDTH>(dots))*beta;
                    if constexpr(RESIDUAL){
                        if(reuse)delta=saved_delta[step*vector_size+element+r];
                        if(!old && !tx)saved_delta[t*vector_size+element+r]=delta;
                    }
                    FOR_UNROLL(ushort h=0;h<stripes;++h)state[r][h]+=keys[h]*delta;
                    if(!old){
                        float score[stripes]={};
                        FOR_UNROLL(ushort h=0;h<stripes;++h)FOR_UNROLL(ushort j=0;j<4;++j)score[h]+=state[r][h][j]*query[h][j];
                        float y=phone_ordered_stripe_sum<WIDTH>(score);
                        if(!tx)dst_attn[t*args.ne21*S_v+r]=y*scale;
                    }
                }
            }
            const int slot=args.ne22-1-t;
            const bool snap=!old && K>1 && slot<K;
            if(snap || (old && t==-1 && args.keep)){
                device float4 *saved=(device float4 *)(state_out+state_out_base+(snap?uint(slot)*slot_stride:0));
                FOR_UNROLL(ushort r=0;r<ROWS;++r)FOR_UNROLL(ushort h=0;h<stripes;++h)saved[r*S_v/4+tx*stripes+h]=state[r][h];
            }
        }
        if(K==1 && !(FC_gated_delta_net_rep && args.keep)){
            device float4 *saved=(device float4 *)(state_out+state_out_base);
            FOR_UNROLL(ushort r=0;r<ROWS;++r)FOR_UNROLL(ushort h=0;h<stripes;++h)saved[r*S_v/4+tx*stripes+h]=state[r][h];
        }
        if constexpr(RESIDUAL){
            if(!tx)for(ushort r=0;r<ROWS;r++)((device uint *)(saved_delta+4*vector_size))[element+r]=((device const uint *)n_rep)[2];
        }
        return;
    }
    if constexpr(SCHEDULE==6 && (WIDTH==16 || WIDTH==8)){
        constexpr ushort stripes=32/WIDTH;
        float4 state[stripes];
        FOR_UNROLL(ushort h=0;h<stripes;++h)state[h]=((device const float4 *)s_ptr)[tx*stripes+h];
        const int replay=FC_gated_delta_net_rep ? ((device const int *)n_rep)[i23] : 0;
        if(FC_gated_delta_net_rep && args.keep && !replay){
            FOR_UNROLL(ushort h=0;h<stripes;++h)((device float4 *)(state_out+state_out_base))[tx*stripes+h]=state[h];
        }
        for(int t=-replay;t<args.ne22;++t){
            const int step=t+replay;bool old=t<0;
            const device char *gb=pgb+i23*args.nb83+i21*args.nb81+(old?step:0)*args.nb82;
            const device float4 *key=old?(device const float4 *)(pk+i23*args.nb63+i11*args.nb61+step*args.nb62):
                                           (device const float4 *)(k_ptr+t*args.ns12);
            const device float *values=old?(device const float *)(pv+i23*args.nb73+i21*args.nb71+step*args.nb72):v_ptr+t*args.ns22;
            const float decay=exp(old?*(device const float *)gb:g_ptr[t*args.ne21]);
            const float beta=old?*(device const float *)(gb+args.n_pend*args.nb82):b_ptr[t*args.ne21];
            float4 keys[stripes];float dots[stripes]={};
            FOR_UNROLL(ushort h=0;h<stripes;++h){
                keys[h]=key[tx*stripes+h];state[h]*=decay;
                FOR_UNROLL(ushort j=0;j<4;++j)dots[h]+=state[h][j]*keys[h][j];
            }
            dots[0]=phone_ordered_stripe_sum<WIDTH>(dots);
            const float delta=(values[i20]-dots[0])*beta;
            FOR_UNROLL(ushort h=0;h<stripes;++h)state[h]+=keys[h]*delta;
            if(!old){
                float scores[stripes]={};
                FOR_UNROLL(ushort h=0;h<stripes;++h){
                    const float4 query=((device const float4 *)(q_ptr+t*args.ns02))[tx*stripes+h];
                    FOR_UNROLL(ushort j=0;j<4;++j)scores[h]+=state[h][j]*query[j];
                }
                scores[0]=phone_ordered_stripe_sum<WIDTH>(scores);
                const float y=scores[0];
                if(!tx)dst_attn[t*args.ne21*S_v]=y*scale;
            }
            const int slot=args.ne22-1-t;
            const bool snap=!old && K>1 && slot<K;
            if(snap || (old && t==-1 && args.keep)){
                device float4 *saved=(device float4 *)(state_out+state_out_base+(snap?uint(slot)*slot_stride:0));
                FOR_UNROLL(ushort h=0;h<stripes;++h)saved[tx*stripes+h]=state[h];
            }
        }
        if(K==1 && !(FC_gated_delta_net_rep && args.keep)){
            device float4 *saved=(device float4 *)(state_out+state_out_base);
            FOR_UNROLL(ushort h=0;h<stripes;++h)saved[tx*stripes+h]=state[h];
        }
        return;
    }
    threadgroup float4 stage_key[STAGED ? 9*32 : 1],stage_query[STAGED ? 4*32 : 1];
    threadgroup float stage_decay[STAGED ? 9 : 1],stage_beta[STAGED ? 9 : 1];
    if constexpr(STAGED){
        const int replay=FC_gated_delta_net_rep ? ((device const int *)n_rep)[i23] : 0;
        for(int a=int(ty);a<replay+STEPS;a+=ntg.y){
            if(a<replay){
                const device char *gb=pgb+i23*args.nb83+i21*args.nb81+a*args.nb82;
                stage_key[32*a+tx]=((device const float4 *)(pk+i23*args.nb63+i11*args.nb61+a*args.nb62))[tx];
                if(!tx){stage_decay[a]=exp(*(device const float *)gb);stage_beta[a]=*(device const float *)(gb+args.n_pend*args.nb82);}
            }else{
                const int t=a-replay;
                stage_key[32*a+tx]=((device const float4 *)(k_ptr+t*args.ns12))[tx];
                stage_query[32*t+tx]=((device const float4 *)(q_ptr+t*args.ns02))[tx];
                if(!tx){stage_decay[a]=exp(g_ptr[t*args.ne21]);stage_beta[a]=b_ptr[t*args.ne21];}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 state=((device const float4 *)s_ptr)[tx];
        for(int a=0;a<replay;++a){
            const float4 key=stage_key[a*32+tx];
            const float v=((device const float *)(pv+i23*args.nb73+i21*args.nb71+a*args.nb72))[i20];
            state*=stage_decay[a];
            float sk=0;FOR_UNROLL(ushort j=0;j<4;++j)sk+=state[j]*key[j];
            const float delta=(v-simd_sum(sk))*stage_beta[a];
            state+=key*delta;
        }
        if(FC_gated_delta_net_rep && args.keep)((device float4 *)(state_out+state_out_base))[tx]=state;
        FOR_UNROLL(short t=0;t<STEPS;++t){
            const int a=t+replay;const float4 key=stage_key[32*a+tx],query=stage_query[32*t+tx];
            state*=stage_decay[a];
            float sk=0;FOR_UNROLL(ushort j=0;j<4;++j)sk+=state[j]*key[j];
            const float delta=(v_ptr[t*args.ns22+i20]-simd_sum(sk))*stage_beta[a];state+=key*delta;
            float y=0;FOR_UNROLL(ushort j=0;j<4;++j)y+=state[j]*query[j];
            y=simd_sum(y);if(!tx)dst_attn[t*args.ne21*S_v]=y*scale;
            const int slot=int(STEPS)-1-int(t);
            if(K>1 && slot<int(K))((device float4 *)(state_out+uint(slot)*slot_stride+state_out_base))[tx]=state;
        }
        if(K==1 && !(FC_gated_delta_net_rep && args.keep))((device float4 *)(state_out+state_out_base))[tx]=state;
        return;
    }
    if(ROWS>1){
        float4 state[ROWS];
        FOR_UNROLL(short r=0;r<ROWS;++r)state[r]=((device const float4 *)(s_ptr+r*S_v))[tx];
        const short replay=FC_gated_delta_net_rep?((device const int *)n_rep)[i23]:0;
        if(FC_gated_delta_net_rep && args.keep && replay==0)
            for(short r=0;r<ROWS;++r)((device float4 *)(state_out+state_out_base+r*S_v))[tx]=state[r];
        for(short t=-replay;t<args.ne22;++t){
            bool old=t<0;short step=t+replay;
            device const char *gb=pgb+i23*args.nb83+i21*args.nb81+(old?step:0)*args.nb82;
            float4 key=old?((device const float4 *)(pk+i23*args.nb63+i11*args.nb61+step*args.nb62))[tx]:
                ((device const float4 *)(k_ptr+t*args.ns12))[tx];
            float4 query=old?float4(0):((device const float4 *)(q_ptr+t*args.ns02))[tx];
            float decay=exp(old?*(device const float *)gb:g_ptr[t*args.ne21]);
            float beta=old?*(device const float *)(gb+args.n_pend*args.nb82):b_ptr[t*args.ne21];
            device const float *value=old?(device const float *)(pv+i23*args.nb73+i21*args.nb71+step*args.nb72):v_ptr+t*args.ns22;
            if constexpr (SCHEDULE==3 && ROWS==2) {
                state[0] *= decay;
                state[1] *= decay;
                float2 sk = 0;
                FOR_UNROLL (ushort j=0; j<4; ++j) {
                    sk += float2(state[0][j], state[1][j]) * key[j];
                }
                const float2 delta = (float2(value[i20], value[i20+1]) - simd_sum(sk)) * beta;
                state[0] += key * delta.x;
                state[1] += key * delta.y;
                if (!old) {
                    float2 y = 0;
                    FOR_UNROLL (ushort j=0; j<4; ++j) {
                        y += float2(state[0][j], state[1][j]) * query[j];
                    }
                    y = simd_sum(y) * scale;
                    if (tx==0) {
                        dst_attn[t*args.ne21*S_v] = y.x;
                        dst_attn[t*args.ne21*S_v+1] = y.y;
                    }
                }
                const short slot = args.ne22-1-t;
                const bool snapshot = !old && K>1 && slot<K;
                if (snapshot || (FC_gated_delta_net_rep && args.keep && t==-1)) {
                    device float * saved = (device float *)state_out + state_out_base + (snapshot ? uint(slot)*slot_stride : 0);
                    ((device float4 *)saved)[tx] = state[0];
                    ((device float4 *)(saved+S_v))[tx] = state[1];
                }
                continue;
            }
            FOR_UNROLL(short r=0;r<ROWS;++r){
                state[r]*=decay;float sk=0;
                FOR_UNROLL(short j=0;j<4;++j)sk+=state[r][j]*key[j];
                state[r]+=key*((value[i20+r]-simd_sum(sk))*beta);
                if(!old){
                    float y=0;FOR_UNROLL(short j=0;j<4;++j)y+=state[r][j]*query[j];y=simd_sum(y);
                    if(!tx)dst_attn[t*args.ne21*S_v+r]=y*scale;
                    short slot=args.ne22-1-t;
                    if(K>1 && slot<K)((device float4 *)(state_out+uint(slot)*slot_stride+state_out_base+r*S_v))[tx]=state[r];
                }
                if(FC_gated_delta_net_rep && args.keep && t==-1)
                    ((device float4 *)(state_out+state_out_base+r*S_v))[tx]=state[r];
            }
        }
        FOR_UNROLL(short r=0;r<ROWS;++r){
            device float4 *out=(device float4 *)(state_out+state_out_base+r*S_v);
            if(K==1 && !(FC_gated_delta_net_rep && args.keep))out[tx]=state[r];
        }
        return;
    }
    if (VECTORIZED && WIDTH==32 && NSG==4 && G==1) {
        float4 state=((device const float4 *)s_ptr)[tx];
        const uint element=i21*S_v+i20,vector_size=args.ne21*S_v;
        bool cached=false;
        if constexpr(RESIDUAL){
            const device uint *ticket=(device const uint *)n_rep;
            const device uint *tags=(device const uint *)(saved_delta+4*vector_size);
            cached=ticket[1]!=0 && tags[element]==ticket[1];
        }
        device float4 *held=nullptr;
        if constexpr(CHECKPOINT)held=(device float4 *)(saved_delta+5*vector_size)+(state_in_base/4+tx);
        if(FC_gated_delta_net_rep){
            int count=((device const int *)n_rep)[i23],start=0;
            if constexpr(CHECKPOINT){
                if(cached && count>=CHECKPOINT){state=*held;start=CHECKPOINT;}
            }
            if constexpr(PACK_REPLAY){
                if(cached && count==4){
                    float2 coefficient=0;
                    if(tx<4){
                        device const char *gb=pgb+i23*args.nb83+i21*args.nb81+tx*args.nb82;
                        coefficient=float2(exp(*(device const float *)gb),saved_delta[tx*vector_size+element]);
                    }
                    float4 key[4];
                    FOR_UNROLL(short t=0;t<4;++t)
                        key[t]=((device const float4 *)(pk+i23*args.nb63+i11*args.nb61+t*args.nb62))[tx];
                    FOR_UNROLL(short t=0;t<4;++t){
                        float2 ab=simd_shuffle(coefficient,ushort(t));
                        state*=ab.x;
                        state+=key[t]*ab.y;
                    }
                    start=4;
                }
            }
            for(int t=start;t<count;++t){
                float4 key=((device const float4 *)(pk+i23*args.nb63+i11*args.nb61+t*args.nb62))[tx];
                float value=((device const float *)(pv+i23*args.nb73+i21*args.nb71+t*args.nb72))[i20];
                device const char *gb=pgb+i23*args.nb83+i21*args.nb81+t*args.nb82;
                state*=exp(*(device const float *)gb);
                float delta;
                if(RESIDUAL && cached)delta=saved_delta[t*vector_size+element];
                else{
                    float sk=0;for(ushort j=0;j<4;++j)sk+=state[j]*key[j];
                    delta=(value-simd_sum(sk))*(*(device const float *)(gb+args.n_pend*args.nb82));
                }
                state+=key*delta;
            }
            if(args.keep)((device float4 *)(state_out+state_out_base))[tx]=state;
        }
        if constexpr(SCHEDULE){
            float4 local_y=0;float pending=0;
            FOR_UNROLL(short t=0;t<4;++t){
                float4 key=((device const float4 *)(k_ptr+t*args.ns12))[tx];
                float4 query=((device const float4 *)(q_ptr+t*args.ns02))[tx];
                state*=exp(g_ptr[t*args.ne21]);
                float sk=0;FOR_UNROLL(ushort j=0;j<4;++j)sk+=state[j]*key[j];
                if constexpr(SCHEDULE==2){
                    if(t>0){
                        float2 pair=simd_sum(float2(sk,pending));sk=pair.x;
                        if(!tx)dst_attn[(t-1)*args.ne21*S_v]=pair.y*scale;
                    }else sk=simd_sum(sk);
                }else sk=simd_sum(sk);
                float delta=(v_ptr[t*args.ns22+i20]-sk)*b_ptr[t*args.ne21];
                state+=key*delta;
                float y=0;FOR_UNROLL(ushort j=0;j<4;++j)y+=state[j]*query[j];
                if constexpr(SCHEDULE==2)pending=y;else local_y[t]=y;
                if(K>1 && 3-t<K)((device float4 *)(state_out+uint(3-t)*slot_stride+state_out_base))[tx]=state;
            }
            if constexpr(SCHEDULE==2){
                float y=simd_sum(pending);if(!tx)dst_attn[3*args.ne21*S_v]=y*scale;
            }else{
                float4 y=simd_sum(local_y);
                if(tx<4)dst_attn[tx*args.ne21*S_v]=y[tx]*scale;
            }
            if(K==1 && !(FC_gated_delta_net_rep && args.keep))((device float4 *)(state_out+state_out_base))[tx]=state;
            return;
        }
        const short steps=STEPS?STEPS:args.ne22;
        for(short t=0;t<steps;++t){
            float4 key=((device const float4 *)(k_ptr+t*args.ns12))[tx];
            float4 query=((device const float4 *)(q_ptr+t*args.ns02))[tx];
            state*=exp(g_ptr[t*args.ne21]);
            float delta,y;
            if(RANK_OUTPUT){
                float sk=simd_sum(dot(state,key));
                float sq=simd_sum(dot(state,query));
                float kq=simd_sum(dot(key,query));
                delta=(v_ptr[t*args.ns22+i20]-sk)*b_ptr[t*args.ne21];
                y=fma(delta,kq,sq);
                state+=key*delta;
            }else{
                float sk=0;
                for(ushort j=0;j<4;++j)sk+=state[j]*key[j];
                delta=(v_ptr[t*args.ns22+i20]-simd_sum(sk))*b_ptr[t*args.ne21];
                state+=key*delta;
                y=0;
                for(ushort j=0;j<4;++j)y+=state[j]*query[j];
                y=simd_sum(y);
            }
            if constexpr(CHECKPOINT){if(t==CHECKPOINT-1)*held=state;}
            if constexpr(RESIDUAL){if(!tx)saved_delta[t*vector_size+element]=delta;}
            if(tx==0)dst_attn[t*args.ne21*S_v]=y*scale;
            int slot=int(args.ne22)-1-int(t);
            if(K>1 && slot<int(K))((device float4 *)(state_out+uint(slot)*slot_stride+state_out_base))[tx]=state;
        }
        if(K==1 && !(FC_gated_delta_net_rep && args.keep))((device float4 *)(state_out+state_out_base))[tx]=state;
        if constexpr(RESIDUAL){if(!tx)((device uint *)(saved_delta+4*vector_size))[element]=((device const uint *)n_rep)[2];}
        return;
    }

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
                    const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
                    const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = phone_state_sum<WIDTH>(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
                const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
                const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
                dst_state[is] = ls[j];
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
                const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
                const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = phone_state_sum<WIDTH>(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
            const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = phone_state_sum<WIDTH>(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
                    const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
            const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;
template [[host_name("kernel_gated_delta_net_f32_4_dual_fast_replay")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,2,4,false,true,0,false,9>;
template [[host_name("kernel_gated_delta_net_f32_4_zipped_replay")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,2,4,false,true,0,false,10>;
template [[host_name("kernel_gated_delta_net_f32_4_zipped16")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,2,0,false,false,0,false,11>;
template [[host_name("kernel_gated_delta_net_f32_4_zipped8")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,8,true,false,2,0,false,false,0,false,11>;
template [[host_name("kernel_gated_delta_net_f32_4_quad_replay")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,4,4,false,true,0,false,12>;
template [[host_name("kernel_gated_delta_net_f32_4_quad16")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,4,0,false,false,0,false,13>;
template [[host_name("kernel_gated_delta_net_f32_4_quad8")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,8,true,false,4,0,false,false,0,false,13>;
template [[host_name("kernel_gated_delta_net_f32_4_dual_replay")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,2,4,false,true,0,false,8>;
template [[host_name("kernel_gated_delta_net_f32_4_slice8")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,8,true,false,1,0,false,false,0,false,6>;
template [[host_name("kernel_gated_delta_net_f32_4_slice16")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,1,0,false,false,0,false,6>;
template [[host_name("kernel_gated_delta_net_f32_4_schedule1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4,false,false,0,false,1>;
template [[host_name("kernel_gated_delta_net_f32_4_schedule2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4,false,false,0,false,2>;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;
template [[host_name("kernel_gated_delta_net_f32_4_rows2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,false,false,2>;
template [[host_name("kernel_gated_delta_net_f32_4_rows4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,false,false,4>;
template [[host_name("kernel_gated_delta_net_f32_4_staged1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,1,true>;
template [[host_name("kernel_gated_delta_net_f32_4_staged4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4,true>;
template [[host_name("kernel_gated_delta_net_f32_4_packed_replay")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4,false,true,0,true>;
template [[host_name("kernel_gated_delta_net_f32_4_checkpoint2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4,false,true,2>;
template [[host_name("kernel_gated_delta_net_f32_4_checkpoint4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4,false,true,4>;
template [[host_name("kernel_gated_delta_net_f32_4_residual")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4,false,true>;
template [[host_name("kernel_gated_delta_net_f32_4_fixed1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,1>;
template [[host_name("kernel_gated_delta_net_f32_4_fixed4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,1,4>;
template [[host_name("kernel_gated_delta_net_f32_4_vec")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true>;
template [[host_name("kernel_gated_delta_net_f32_4_rank")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,true>;
template [[host_name("kernel_gated_delta_net_f32_4_lanes8")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,8>;
template [[host_name("kernel_gated_delta_net_f32_4_lanes16")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    constexpr short CHANNELS=NSG*(32/WIDTH);
    const uint tx=tpitg.x%WIDTH;
    const uint ty=(32*tpitg.y+tpitg.x)/WIDTH;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = ROWS*(tgpig.x*(ntg.y*32/WIDTH) + ty);

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
        const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < CHANNELS; j++) {
        const short is = (WIDTH==32?tx*NSG+j:((j/4)*WIDTH+tx)*4+j%4);
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

template [[host_name("kernel_gated_delta_net_f32_4_pair_rows")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,32,true,false,2,0,false,false,0,false,3>;

template [[host_name("kernel_gated_delta_net_f32_4_dual8")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,8,true,false,2,0,false,false,0,false,7>;
template [[host_name("kernel_gated_delta_net_f32_4_dual16")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4,16,true,false,2,0,false,false,0,false,7>;

// Division-free Chunkwise Parallel WY Gated Delta Net (CHUNK = 16) using hardware FP32 simdgroup_float8x8 MMA.
// Bank-conflict-free +4 padded strides (132, 36, 20) and 14.4 KiB threadgroup SRAM (< 16 KiB -> 2x threadgroup occupancy/core).
// Grid: (128 / 32 = 4, ne21 = H_v, ne23 = n_seqs), Threadgroup: (32, 4, 1) = 4 simdgroups.
kernel void kernel_gated_delta_net_f32_4_chunk16(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]]) {
    constexpr int S_V    = 128;
    constexpr int CHUNK  = 16;
    constexpr int STR_K  = 132; // 128 + 4 (4 mod 32 -> bank-conflict free on transpose loads)
    constexpr int STR_Q  = 36;  //  32 + 4 (4 mod 32 -> bank-conflict free on transpose loads)
    constexpr int STR_C  = 20;  //  16 + 4 (20 mod 32 -> bank-conflict free on transpose loads)

    const uint tx  = tpitg.x;           // 0..31
    const uint sg  = tpitg.y;           // 0..3
    const uint tid = sg * 32 + tx;      // 0..127

    const uint i23    = tgpig.z;        // seq
    const uint i21    = tgpig.y;        // head (0..H_v-1)
    const uint r_base = tgpig.x * 32;   // 0, 32, 64, 96

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt(128.0f);

    const uint state_head_off = (i23 * args.ne21 + i21) * (S_V * S_V);
    device const float * s_base = (device const float *)s + state_head_off + r_base * S_V;

    const uint attn_size = args.ne22 * args.ne21 * S_V * args.ne23;
    const bool fused = args.nb_out > 0;
    device float * state_out = fused ? (device float *)dst_fuse : ((device float *)dst + attn_size);
    device float * sout_base = state_out + state_head_off + r_base * S_V;

    device float * dst_attn_base = (device float *)dst + (i23 * args.ne22 * args.ne21 + i21) * S_V + r_base;

    device const float * q_ptr = (device const float *)(q + i23 * args.nb03 + i01 * args.nb01);
    device const float * k_ptr = (device const float *)(k + i23 * args.nb13 + i11 * args.nb11);
    device const float * v_ptr = (device const float *)(v + i23 * args.nb23 + i21 * args.nb21);
    device const float * b_ptr = (device const float *)b + (i23 * args.ne22 * args.ne21 + i21);
    device const float * g_ptr = (device const float *)g + (i23 * args.ne22 * args.ne21 + i21);

    threadgroup float sh_K[CHUNK * STR_K];    // 8,448 B
    threadgroup float sh_A[CHUNK * STR_C];    // 1,280 B
    threadgroup float sh_D[32    * STR_C];    // 2,560 B (aliased with sh_Q [16 * 36 = 2,304 B] in Step 5)
    threadgroup float * sh_Q = sh_D;
    threadgroup float sh_diag[64];
    threadgroup float sh_gsum[CHUNK + 1];
    threadgroup float sh_exp_g[CHUNK];
    threadgroup float sh_exp_end[CHUNK];
    threadgroup float sh_beta[CHUNK];
    if (tid < 64) {
        sh_diag[tid] = 0.0f;
    }

    simdgroup_float8x8 S_reg[16];

    const int replay_cnt = FC_gated_delta_net_rep ? ((device const int32_t *)n_rep)[i23] : 0;
    if (FC_gated_delta_net_rep && replay_cnt > 0) {
        device const char * pk_ptr  = pk  + i23 * args.nb63 + i11 * args.nb61;
        device const char * pv_ptr  = pv  + i23 * args.nb73 + i21 * args.nb71;
        device const char * pgb_ptr = pgb + i23 * args.nb83 + i21 * args.nb81;

        // Each simdgroup sg owns 8 rows (r_base + sg*8 .. r_base + sg*8 + 7), processed in registers.
        float4 s_rows[8];
        FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
            s_rows[dr] = ((device const float4 *)(s_base + (sg * 8 + dr) * S_V))[tx];
        }
        for (int tr = 0; tr < replay_cnt; ++tr) {
            const float4 kt = ((device const float4 *)(pk_ptr + tr * args.nb62))[tx];
            const float decay = exp(*(device const float *)(pgb_ptr + tr * args.nb82));
            const float beta_t = *(device const float *)(pgb_ptr + (args.n_pend + tr) * args.nb82);
            device const float * vt = (device const float *)(pv_ptr + tr * args.nb72);
            FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
                s_rows[dr] *= decay;
                const float sk = simd_sum(dot(s_rows[dr], kt));
                const float d = (vt[r_base + sg * 8 + dr] - sk) * beta_t;
                s_rows[dr] += kt * d;
            }
        }
        // Stage 2x 16 rows through sh_K [16, STR_K] into S_reg[0..15]
        if (sg < 2) {
            FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
                ((threadgroup float4 *)(sh_K + (sg * 8 + dr) * STR_K))[tx] = s_rows[dr];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
                simdgroup_load(S_reg[blk], sh_K + (sg * 8) * STR_K + blk * 8, STR_K, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2) {
            FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
                ((threadgroup float4 *)(sh_K + ((sg - 2) * 8 + dr) * STR_K))[tx] = s_rows[dr];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2) {
            FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
                simdgroup_load(S_reg[blk], sh_K + ((sg - 2) * 8) * STR_K + blk * 8, STR_K, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        device const float * s_sg = s_base + (sg * 8) * S_V;
        FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
            simdgroup_load(S_reg[blk], s_sg + blk * 8, S_V, ulong2(0, 0), false);
        }
    }

    const uint kk_r = (sg >> 1) * 8; // 0 or 8 (row block of 16x16)
    const uint kk_c = (sg &  1) * 8; // 0 or 8 (col block of 16x16)

    int t0 = 0;
    for (; t0 + CHUNK <= args.ne22; t0 += CHUNK) {
        // Step 1: Load K[16, 128] into sh_K[16, STR_K] (512 float4s across 128 threads = 4 float4s/thread).
        FOR_UNROLL (short u = 0; u < 4; ++u) {
            const uint idx4 = tid + u * 128;
            const uint tok  = idx4 >> 5;
            const uint c4   = idx4 & 31;
            ((threadgroup float4 *)(sh_K + tok * STR_K))[c4] =
                ((device const float4 *)(k_ptr + (t0 + tok) * args.ns12))[c4];
        }
        if (sg == 0) {
            const float gv = (tx < CHUNK) ? g_ptr[(t0 + tx) * args.ne21] : 0.0f;
            if (tx < CHUNK) sh_beta[tx] = b_ptr[(t0 + tx) * args.ne21];
            const float psum = simd_prefix_inclusive_sum(gv);
            const float psum_end = simd_shuffle(psum, ushort(CHUNK - 1));
            if (tx == 0) sh_gsum[0] = 0.0f;
            if (tx < CHUNK) {
                sh_gsum[tx + 1] = psum;
                sh_exp_g[tx]    = exp(psum);
                sh_exp_end[tx]  = exp(psum_end - psum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: Compute K*K^T [16, 16] (1 8x8 tile per sg, skipping upper tile sg==1!) and P = M_sub * K^T [32, 16] (2 8x8 tiles/sg).
        simdgroup_float8x8 acc_KK = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc_PK0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc_PK1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

        FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
            simdgroup_float8x8 k_T0, k_T1;
            simdgroup_load(k_T0, sh_K + 0 * STR_K + blk * 8, STR_K, ulong2(0, 0), true);
            simdgroup_load(k_T1, sh_K + 8 * STR_K + blk * 8, STR_K, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_PK0, S_reg[blk], k_T0, acc_PK0);
            simdgroup_multiply_accumulate(acc_PK1, S_reg[blk], k_T1, acc_PK1);
            if (sg != 1) {
                simdgroup_float8x8 k_row;
                simdgroup_load(k_row, sh_K + kk_r * STR_K + blk * 8, STR_K, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc_KK, k_row, (kk_c == 0) ? k_T0 : k_T1, acc_KK);
            }
        }
        if (sg != 1) {
            simdgroup_store(acc_KK, sh_A + kk_r * STR_C + kk_c, STR_C, ulong2(0, 0), false);
        }
        simdgroup_store(acc_PK0, sh_D + (sg * 8) * STR_C + 0, STR_C, ulong2(0, 0), false);
        simdgroup_store(acc_PK1, sh_D + (sg * 8) * STR_C + 8, STR_C, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: Invert 16x16 T = (I + L)^{-1} in-place in sh_A on sg 0 while all 128 threads form RHS [32, 16] in sh_D.
        // Within sg 0, lane tx owns column tx of T and only reads its own prior writes sh_A[m * STR_C + tx], so zero barriers are needed.
        if (sg == 0) {
            for (int i = 0; i < CHUNK; ++i) {
                const float kkt_im = (tx < CHUNK) ? sh_A[i * STR_C + tx] : 0.0f;
                const float l_im = (tx < uint(i))
                    ? (sh_beta[i] * exp(sh_gsum[i + 1] - sh_gsum[tx + 1]) * kkt_im)
                    : 0.0f;
                float t_ij = (tx == uint(i)) ? 1.0f : 0.0f;
                for (int m = 0; m < i; ++m) {
                    const float lim = simd_shuffle(l_im, ushort(m));
                    if (tx < CHUNK) t_ij = fma(-lim, sh_A[m * STR_C + tx], t_ij);
                }
                if (tx < CHUNK) sh_A[i * STR_C + tx] = t_ij;
            }
        }
        FOR_UNROLL (short u = 0; u < 4; ++u) {
            const uint idx = tid + u * 128; // 0..511
            const uint dr  = idx >> 4;      // 0..31
            const uint tok = idx & 15;      // 0..15
            const float v_ir = v_ptr[(t0 + tok) * args.ns22 + r_base + dr];
            const float p_ri = sh_D[dr * STR_C + tok];
            sh_D[dr * STR_C + tok] = sh_beta[tok] * (v_ir - sh_exp_g[tok] * p_ri);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: D_sub^T = RHS * T^T [32, 16] (2 8x8 tiles per sg, kept in acc_D0, acc_D1).
        simdgroup_float8x8 acc_D0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc_D1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short mb = 0; mb < 2; ++mb) {
            simdgroup_float8x8 rhs_tile, t_T0, t_T1;
            simdgroup_load(rhs_tile, sh_D + (sg * 8) * STR_C + mb * 8, STR_C, ulong2(0, 0), false);
            simdgroup_load(t_T0, sh_A + 0 * STR_C + mb * 8, STR_C, ulong2(0, 0), true);
            simdgroup_load(t_T1, sh_A + 8 * STR_C + mb * 8, STR_C, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_D0, rhs_tile, t_T0, acc_D0);
            simdgroup_multiply_accumulate(acc_D1, rhs_tile, t_T1, acc_D1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 5: Stream Q[16, 128] in 4x32-col strips into sh_Q[16, STR_Q] -> Q*K^T (1 tile/sg, skip sg==1) & M_sub*Q^T (2 tiles/sg).
        simdgroup_float8x8 acc_AQK = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc_MQ0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc_MQ1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

        FOR_UNROLL (short strip = 0; strip < 4; ++strip) {
            const uint c_off = uint(strip) * 32;
            // 16 * 8 = 128 float4s -> 1 float4 load per thread!
            {
                const uint tok = tid >> 3;
                const uint c4  = tid & 7;
                ((threadgroup float4 *)(sh_Q + tok * STR_Q))[c4] =
                    ((device const float4 *)(q_ptr + (t0 + tok) * args.ns02 + c_off))[c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short kb = 0; kb < 4; ++kb) {
                simdgroup_float8x8 q_T0, q_T1;
                simdgroup_load(q_T0, sh_Q + 0 * STR_Q + kb * 8, STR_Q, ulong2(0, 0), true);
                simdgroup_load(q_T1, sh_Q + 8 * STR_Q + kb * 8, STR_Q, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_MQ0, S_reg[strip * 4 + kb], q_T0, acc_MQ0);
                simdgroup_multiply_accumulate(acc_MQ1, S_reg[strip * 4 + kb], q_T1, acc_MQ1);
                if (sg != 1) {
                    simdgroup_float8x8 q_row, k_colT;
                    simdgroup_load(q_row, sh_Q + kk_r * STR_Q + kb * 8, STR_Q, ulong2(0, 0), false);
                    simdgroup_load(k_colT, sh_K + kk_c * STR_K + c_off + kb * 8, STR_K, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_AQK, q_row, k_colT, acc_AQK);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg != 1) {
            simdgroup_store(acc_AQK, sh_A + kk_r * STR_C + kk_c, STR_C, ulong2(0, 0), false);
        }
        simdgroup_store(acc_MQ0, sh_D + (sg * 8) * STR_C + 0, STR_C, ulong2(0, 0), false);
        simdgroup_store(acc_MQ1, sh_D + (sg * 8) * STR_C + 8, STR_C, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply causal decay mask to sh_A [16, 16] (256 floats) and decay to sh_D [32, 16] (512 floats).
        FOR_UNROLL (short u = 0; u < 2; ++u) {
            const uint idx = tid + u * 128; // 0..255
            const uint r0  = idx >> 4;
            const uint c0  = idx & 15;
            sh_A[r0 * STR_C + c0] = (r0 >= c0) ? (sh_A[r0 * STR_C + c0] * exp(sh_gsum[r0 + 1] - sh_gsum[c0 + 1])) : 0.0f;
        }
        FOR_UNROLL (short u = 0; u < 4; ++u) {
            const uint idx = tid + u * 128; // 0..511
            const uint dr  = idx >> 4;
            const uint tok = idx & 15;
            sh_D[dr * STR_C + tok] *= sh_exp_g[tok];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Y_sub^T = scale * (MQ_decayed + D_sub^T * A_QK^T)
        simdgroup_load(acc_MQ0, sh_D + (sg * 8) * STR_C + 0, STR_C, ulong2(0, 0), false);
        simdgroup_load(acc_MQ1, sh_D + (sg * 8) * STR_C + 8, STR_C, ulong2(0, 0), false);
        {
            simdgroup_float8x8 a_T00, a_T10, a_T11;
            simdgroup_load(a_T00, sh_A + 0 * STR_C + 0, STR_C, ulong2(0, 0), true);
            simdgroup_load(a_T10, sh_A + 8 * STR_C + 0, STR_C, ulong2(0, 0), true);
            simdgroup_load(a_T11, sh_A + 8 * STR_C + 8, STR_C, ulong2(0, 0), true);
            // Note: A_QK upper block (rows 0..7, cols 8..15) is 0, so a_T01 is 0!
            simdgroup_multiply_accumulate(acc_MQ0, acc_D0, a_T00, acc_MQ0);
            simdgroup_multiply_accumulate(acc_MQ1, acc_D0, a_T10, acc_MQ1);
            simdgroup_multiply_accumulate(acc_MQ1, acc_D1, a_T11, acc_MQ1);
        }
        simdgroup_store(acc_MQ0, sh_D + (sg * 8) * STR_C + 0, STR_C, ulong2(0, 0), false);
        simdgroup_store(acc_MQ1, sh_D + (sg * 8) * STR_C + 8, STR_C, ulong2(0, 0), false);

        if (tid < 8) {
            sh_diag[tid * 9] = sh_exp_g[CHUNK - 1];
        }
        FOR_UNROLL (short u = 0; u < 4; ++u) {
            const uint idx4 = tid + u * 128;
            const uint tok  = idx4 >> 5;
            const uint c4   = idx4 & 31;
            ((threadgroup float4 *)(sh_K + tok * STR_K))[c4] *= sh_exp_end[tok];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short u = 0; u < 4; ++u) {
            const uint idx = tid + u * 128; // 0..511
            const uint tok = idx >> 5;      // 0..15
            const uint dr  = idx & 31;      // 0..31
            dst_attn_base[(t0 + tok) * args.ne21 * S_V + dr] = sh_D[dr * STR_C + tok] * scale;
        }

        // Step 6: S_reg = gamma_end * S_reg + D_sub^T * K_end
        simdgroup_float8x8 diag_end;
        simdgroup_load(diag_end, sh_diag, 8, ulong2(0, 0), false);
        FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
            simdgroup_float8x8 s_scaled, kend0, kend1;
            simdgroup_multiply(s_scaled, diag_end, S_reg[blk]);
            simdgroup_load(kend0, sh_K + 0 * STR_K + blk * 8, STR_K, ulong2(0, 0), false);
            simdgroup_load(kend1, sh_K + 8 * STR_K + blk * 8, STR_K, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(s_scaled, acc_D0, kend0, s_scaled);
            simdgroup_multiply_accumulate(s_scaled, acc_D1, kend1, s_scaled);
            S_reg[blk] = s_scaled;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t0 < args.ne22) {
        // Stage S_reg[0..15] into register float4 rows via sh_K in 2 passes (16 rows each) for < 16 tail tokens.
        float4 s_rows[8];
        if (sg < 2) {
            FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
                simdgroup_store(S_reg[blk], sh_K + (sg * 8) * STR_K + blk * 8, STR_K, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
                s_rows[dr] = ((threadgroup float4 *)(sh_K + (sg * 8 + dr) * STR_K))[tx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2) {
            FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
                simdgroup_store(S_reg[blk], sh_K + ((sg - 2) * 8) * STR_K + blk * 8, STR_K, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2) {
            FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
                s_rows[dr] = ((threadgroup float4 *)(sh_K + ((sg - 2) * 8 + dr) * STR_K))[tx];
            }
        }

        for (int t = t0; t < args.ne22; ++t) {
            const float4 kt = ((device const float4 *)(k_ptr + t * args.ns12))[tx];
            const float4 qt = ((device const float4 *)(q_ptr + t * args.ns02))[tx];
            const float decay = exp(g_ptr[t * args.ne21]);
            const float beta_t = b_ptr[t * args.ne21];
            device const float * vt = v_ptr + t * args.ns22;
            FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
                s_rows[dr] *= decay;
                const float sk = simd_sum(dot(s_rows[dr], kt));
                const float d = (vt[r_base + sg * 8 + dr] - sk) * beta_t;
                s_rows[dr] += kt * d;
                const float y = simd_sum(dot(s_rows[dr], qt));
                if (tx == 0) {
                    dst_attn_base[t * args.ne21 * S_V + sg * 8 + dr] = y * scale;
                }
            }
        }
        FOR_UNROLL (short dr = 0; dr < 8; ++dr) {
            ((device float4 *)(sout_base + (sg * 8 + dr) * S_V))[tx] = s_rows[dr];
        }
    } else {
        device float * sout_sg = sout_base + (sg * 8) * S_V;
        FOR_UNROLL (short blk = 0; blk < 16; ++blk) {
            simdgroup_store(S_reg[blk], sout_sg + blk * 8, S_V, ulong2(0, 0), false);
        }
    }
}
