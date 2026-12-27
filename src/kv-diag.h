#pragma once

#include <cstdint>

namespace kunlun {
extern "C" int k200_kv_max_diag_enabled() __attribute__((weak));
extern "C" void k200_kv_max_diag(const char *,int,uint64_t,uint64_t,uint64_t) __attribute__((weak));
namespace detail __attribute__((visibility("hidden"))) {
uint64_t kv_diag_clock();
struct KVDiag {
 const char *name;
 int id;
 uint64_t bytes;
 uint64_t start=k200_kv_max_diag_enabled&&k200_kv_max_diag&&k200_kv_max_diag_enabled()?kv_diag_clock():0;
 void result(const char *tag){name=tag;}
 ~KVDiag(){if(start)k200_kv_max_diag(name,id,start,kv_diag_clock(),bytes);}
};
} // namespace detail
} // namespace kunlun
