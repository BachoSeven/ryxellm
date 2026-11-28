#define _POSIX_C_SOURCE 200809L
#include "quant.h"
#include "pool.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
typedef struct {pool *p; uint8_t *q; uint16_t *d; block_q8 *a; float *y; int nb,rows,n,scan;} job;
static volatile unsigned sink;
static int tile128=8;
static void run(void *ctx,int tid,int nt){(void)tid;(void)nt;job*j=ctx;int lo,hi;size_t qs=(size_t)j->nb*64,ds=(size_t)j->nb/4*8;
while(pool_next_guided(j->p,j->rows/16,4,1,&lo,&hi))for(int g=lo;g<hi;g++){
uint8_t*q=j->q+(size_t)g*2*qs;uint16_t*d=j->d+(size_t)g*2*ds;
if(j->scan) gemm16_ptq1_0_tiled4(j->nb,q,d,q+qs,d+ds,j->a,j->nb,j->y+g*16,j->rows,tile128);
else gemm16_ptq1_0(j->nb,q,d,q+qs,d+ds,j->a,j->nb,4,j->y+g*16,j->rows);
}}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char **argv){if(argc>1)tile128=atoi(argv[1]);if(tile128<1)return 2;puts("width,rows,banks,threads,mode,n,sample,ms,GBps");int widths[]={5120,6144,17408};
for(int wi=0;wi<3;wi++)for(int big=0;big<2;big++){
int K=widths[wi],rows=big?5120:256,nb=K/32;size_t qb=(size_t)rows*K/4,db=(size_t)rows*K/128*2,bytes=qb+db;int banks=big?(int)((96ul*1024*1024+bytes-1)/bytes):1;
uint8_t*q=malloc(qb*banks);uint16_t*d=malloc(db*banks);float*y=calloc(rows*4,sizeof(float));block_q8*a=calloc(nb*4,sizeof(block_q8));if(!q||!d||!y||!a)return 2;
memset(q,0x24,qb*banks);for(size_t i=0;i<db*banks/2;i++)d[i]=0x3400;for(int b=0;b<nb*4;b++){a[b].d=0.01f;for(int k=0;k<32;k++){a[b].qs[k]=(k*17+b)%255-127;a[b].sigma+=a[b].qs[k];}}
for(int nt=1;nt<=10;nt+=9){pool*p=pool_create(nt,1);if(!p)return 3;job j={p,q,d,a,y,nb,rows,1,0};
for(int mode=0;mode<3;mode++)for(int n=4;n<=4;n++){j.scan=mode==1;j.n=n;for(int sample=-1;sample<6;sample++){double start=now();int reps=big?2:32;for(int rep=0;rep<reps;rep++)for(int bank=0;bank<banks;bank++){j.q=q+(size_t)bank*qb;j.d=d+(size_t)bank*db/2;pool_run(p,run,&j);sink+=(unsigned)(y[0]!=0);}double sec=now()-start;if(sample>=0)printf("%d,%d,%d,%d,%s,%d,%d,%.4f,%.3f\n",K,rows,banks,nt,mode==1?"candidate":mode==0?"control-before":"control-after",n,sample,sec*1000/reps,(double)bytes*banks*reps/sec/1e9);}}
pool_destroy(p);}free(q);free(d);free(y);free(a);}fprintf(stderr,"checksum=%u\n",sink);return 0;}
