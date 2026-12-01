#include <hexagon_types.h>
#include <hlx_hexagon_protos.h>
void millie_hlx_add_probe(void *a,void *b,void *c) {
    HLX_Vector x=Q6_L_tmp_mem_A(a),y=Q6_L_tmp_mem_A(b);
    Q6_mem_Ku16_new_AL(c,Q6_Lh_add_LhLh(x,y));
}
