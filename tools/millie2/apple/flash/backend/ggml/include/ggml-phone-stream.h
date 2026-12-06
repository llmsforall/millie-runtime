#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
struct phone_archive_io_record {
    int32_t physical;
    int32_t row;
};
#ifdef __cplusplus
extern "C" {
#endif
bool phone_archive_io_load(void **queue,void **file,int fd,const struct phone_archive_io_record *records,
                          size_t count,size_t row_bytes,size_t plane_bytes,bool interleaved);
void phone_archive_io_release(void *object);
#ifdef __cplusplus
}
#endif
struct phone_stream_bridge {
    int layer, destination;
    void * state;
    void (*nominate)(void *,const float *);
    void (*observe)(void *,const float *);
    void (*predict_rows)(void *,const float *,int);
    void (*rows)(void *,const float *,int32_t *,int,int);
    int (*ready)(void *);
    void (*publish)(void *,const float *,int32_t *);
    int (*complete_rows)(void *,int32_t *,int);
    void (*wait_reads)(void *);
    int (*down_ready)(void *,int);
    void *(*all_reads)(void *,int gate);
    int (*incoming_count)(void *);
};
