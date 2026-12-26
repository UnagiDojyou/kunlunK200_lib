#include <kunlun/k200.h>
#include "native-q4-reference.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
using namespace native_q4_bench;
static void verify(bool b){if(!b){std::fprintf(stderr,"Q4_DEFAULTS_FAIL\n");std::exit(2);}}
static std::vector<unsigned char> get(const void*p,size_t n){std::vector<unsigned char>v(n);kunlun::check(kunlun::copy(v.data(),p,n,kunlun::device_to_host));kunlun::check(kunlun::wait());return v;}
int main(int argc,char**argv){
    kunlun::OptionScope sweep;
int pd=argc>1?atoi(argv[1]):0;verify(pd==0||pd==1);
 // This test covers MAC/DMA stream and N-major defaults on the legacy common
 // layout. V7 changes the M=1 path and is tested separately.
 kunlun::WeightConfig config;
 config.profile = kunlun::WeightProfile::ref;
 for(auto shape:{std::array<int,3>{4096,4096,1},{2048,2048,1},{4096,4096,128},{512,512,1},{512,512,32}}){
  int k=shape[0],n=shape[1],m=shape[2];Weights raw(k,n);auto x=input(k,m,0);kunlun::CommonQ4Weight w(pd,kunlun::Q4Plan(config,k,n,nullptr));w.upload(raw.q4.data(),raw.q4.size());kunlun::Buffer dx(pd,x.size()*4),dy(pd,(size_t)m*n*4);
  kunlun::check(kunlun::copy(dx.data(),x.data(),x.size()*4,kunlun::host_to_device));kunlun::check(kunlun::wait());std::vector<unsigned char>gold;
  for(const char *mode:{"0","1","unset","invalid"}){
   for(auto key : {kunlun::ExecutionOption::q4_mac_dma, kunlun::ExecutionOption::q4_nmajor, kunlun::ExecutionOption::q4_gemm_owners})
       kunlun::OptionScope::set(key, !strcmp(mode,"unset") ? nullptr : mode);
   kunlun::CommonQ4Workspace ws;kunlun::common_q4_matmul(ws,pd,dy.data(),w,dx.data(),m,kunlun::InputType::f32);auto y=get(dy.data(),(size_t)m*n*4);if(gold.empty())gold=y;else verify(gold==y);
   auto stats=ws.mac_statistics();bool on=!strcmp(mode,"1")||!strcmp(mode,"unset");bool supported=m==1&&(k==4096||k==2048);
   verify(stats.stream_sd_calls==(size_t)(on&&supported));verify(stats.baseline_sd_calls==(size_t)(m==1&&!(on&&supported)));
   printf("Q4_DEFAULTS pd=%d K=%d N=%d M=%d mode=%s bitwise=1 stream=%zu baseline=%zu shape_fallbacks=%zu\n",pd,k,n,m,mode,stats.stream_sd_calls,stats.baseline_sd_calls,stats.shape_fallbacks);
  }
 }
 // Layout selection is fixed at construction. Changing the wave flags afterward
 // must not reinterpret the handle or abort a forward call.
 config.profile = kunlun::WeightProfile::v7;
 config.wave60 = false;
 {
  const int k=4096,n=512;
  const kunlun::Q4Plan plan(config,k,n,nullptr);
  size_t pay=plan.bytes();
  config.wave102 = false;
  kunlun::CommonQ4Weight w(pd,plan);
  verify(w.info().payload_bytes == pay && w.effective() == kunlun::Q4Layout::pending);
  auto g0=w.generation();
  config.profile = kunlun::WeightProfile::ref;
  Weights raw(k,n);w.upload(raw.q4.data(),raw.q4.size());
  verify(w.v7_wave102()&&w.v7_ready()&&w.generation()!=g0);
  auto x=input(k,1,0);kunlun::Buffer dx(pd,x.size()*4),dy(pd,(size_t)n*4);
  kunlun::check(kunlun::copy(dx.data(),x.data(),x.size()*4,kunlun::host_to_device));kunlun::check(kunlun::wait());
  kunlun::CommonQ4Workspace ws;kunlun::common_q4_matmul(ws,pd,dy.data(),w,dx.data(),1,kunlun::InputType::f32);
  std::vector<float> y(n);kunlun::check(kunlun::copy(y.data(),dy.data(),(size_t)n*4,kunlun::device_to_host));kunlun::check(kunlun::wait());
  for(float v:y)verify(std::isfinite(v));
  printf("Q4_SNAPSHOT pd=%d K=%d N=%d wave102=1 generation_changed=1 payload=%zu\n",pd,k,n,pay);
 }
 printf("Q4_DEFAULTS_PASS\n");
}
