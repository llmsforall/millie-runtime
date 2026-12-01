float bf(float x){uint b=floatBitsToUint(x);return uintBitsToFloat((b+32767u+((b>>16)&1u))&0xffff0000u);}
float hf(float x){uint b=floatBitsToUint(x),s=b&0x80000000u,m=b&0x7fffffffu;if(m<0x38800000u){float q=roundEven(abs(x)*16777216.0)/16777216.0;return s==0?q:-q;}uint r=(m+4095u+((m>>13)&1u))&0xffffe000u;return uintBitsToFloat(s|r);}
float sigmoid(float x){return 1.0/(1.0+exp(-x));}
