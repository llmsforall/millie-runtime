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
