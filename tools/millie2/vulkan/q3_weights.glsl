// Q3CB1358G128_Q8S32: one FP16 scale per 128 values, reconstructed
// from the shared FP16 multiplier and signed 8-bit scale.
float q3_scale(uint superblock,uint group){
 uint bits=byte_at(superblock)|(byte_at(superblock+1)*256u);
 int code=int(byte_at(superblock+2+group));
 if(code>=128)code-=256;
 return hf(unpackHalf2x16(bits).x*float(code));
}
float q3_value(uint code,float scale){
 int magnitude=int((2234585944u>>(4*code))&15u);
 float value=float(code<4?-magnitude:magnitude)*scale;
 return hf(value);
}
float q3_weight(uint codes,uint index,float scale){
 uint bits=word_at(codes+3*(index/8));
 return q3_value((bits>>(3*(index%8)))&7u,scale);
}
#ifdef MILLIE_Q3_DOT
float q3_dot(uint base,uint row,uint cols,uint input_base,uint lane){
 float sum=0;
 for(uint g=lane/4;g<cols/128;g+=8){
  uint group=row*(cols/128)+g,superblock=base+(group/32)*1570;
  float scale=q3_scale(superblock,group%32);
  uint codes=superblock+34+(group%32)*48+(lane%4)*12;
  uint input_index=input_base+g*128+(lane%4)*32;
  float dot=0;
  for(uint octet=0;octet<4;octet++){
   uint bits=word_at(codes+3*octet);
   for(uint j=0;j<8;j++)dot+=q3_value((bits>>(3*j))&7u,scale)*x[input_index+8*octet+j];
  }
  sum+=dot;
 }
 return sum;
}
#endif
