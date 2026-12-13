// Dedicated Q6_K implementation. Q4 kernels, ABI and activation leases are unchanged.
namespace {
bool q6_overlap(const void *a, size_t as, const void *b, size_t bs) {
    auto aa=(uintptr_t)a, bb=(uintptr_t)b;
    require(aa<=UINTPTR_MAX-as && bb<=UINTPTR_MAX-bs);
    return aa<bb+bs && bb<aa+as;
}
std::vector<unsigned char> q6_pack(const void *raw, size_t bytes, const Q6KInfo &a) {
    require(raw && bytes==(size_t)a.n*(a.k/256)*210);
    std::vector<unsigned char> pack(a.payload_bytes,0);
    const int groups=a.k/16;
    for (int row=0;row<a.n;++row) {
        for (int block=0;block<a.k/256;++block) {
            auto *b=(const unsigned char*)raw+((size_t)row*(a.k/256)+block)*210;
            unsigned h=b[208]|b[209]<<8;
            int exponent=(h>>10)&31;
            require(exponent!=31);
            float d=std::ldexp(float((h&1023)+(exponent?1024:0)),exponent?exponent-25:-24);
            if(h&32768)d=-d;
            for (int subgroup=0;subgroup<16;++subgroup) {
                int g=block*16+subgroup;
                // A product of an FP16 value and signed INT8 is exact in FP32.
                float scale=d*(int8_t)b[192+subgroup];
                size_t ix=((size_t)(row/32)*groups+g)*32+row%32;
                std::memcpy(pack.data()+a.scale_offset+ix*4,&scale,4);
                for (int j=0;j<16;++j) {
                    int p=subgroup*16+j, half=p/128, l=p%32, lane=p%128/32;
                    int lo=half*64+l+(lane%2)*32;
                    int q=((lane<2?b[lo]&15:b[lo]>>4)|(((b[128+half*32+l]>>(lane*2))&3)<<4))-32;
                    pack[((size_t)(row/32)*groups+g)*512+j*32+row%32]=(unsigned char)(int8_t)q;
                }
            }
        }
    }
    return pack;
}
}
bool q6_k_supported(int k, int n) {
    return k>=256 && k<=4096 && k%256==0 && n>=32 && n<=32000 && n%32==0;
}
size_t q6_k_size(int k, int n) {
    return q6_k_supported(k,n)?aligned((size_t)k*n)+(size_t)(k/16)*n*4:0;
}
struct Q6KWeight::Impl {
    Q6KInfo info;
    Q6KStatistics stats{};
    std::unique_ptr<Buffer> owned;
    void *storage;
    bool ready=false;
    std::unique_ptr<Buffer> w8_data, w8_scales, w8_sdnn_shard;
    bool w8_ready=false;
    bool w8_sdnn_ready=false;
};
Q6KWeight::Q6KWeight(int id, int k, int n, void *storage, size_t bytes): impl_(new Impl{}) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    require(id>=0 && id<2 && q6_k_supported(k,n));
    auto &s=*impl_;
    s.info={1,id,k,n,aligned((size_t)k*n),q6_k_size(k,n)};
    if (!storage) {
        s.owned.reset(new Buffer(id,s.info.payload_bytes));
        storage=s.owned->data();bytes=s.info.payload_bytes;
    }
    require((uintptr_t)storage%256==0 && bytes>=s.info.payload_bytes);
    s.storage=storage;
}
Q6KWeight::~Q6KWeight() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    select(impl_->info.device);check(xpu_wait());delete impl_;
}
Q6KInfo Q6KWeight::info() const { return impl_->info; }
void *Q6KWeight::data() const { return impl_->storage; }
Q6KStatistics Q6KWeight::statistics() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);return impl_->stats;
}
void Q6KWeight::upload(const void *raw, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto &s=*impl_;s.ready=false;
    auto begin=std::chrono::steady_clock::now();
    auto pack=q6_pack(raw,bytes,s.info);
    s.stats.pack_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    select(s.info.device);check(xpu_wait());begin=std::chrono::steady_clock::now();
    check(xpu_memcpy(s.storage,pack.data(),pack.size(),XPU_HOST_TO_DEVICE));check(xpu_wait());
    s.stats.upload_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    ++s.stats.uploads;s.stats.upload_bytes+=pack.size();s.ready=true;
    s.w8_ready = false;
    if (w8_pp_enabled() && s.info.k % 256 == 0) {
        const int n = s.info.n, k = s.info.k, blocks = k / 256;
        std::vector<int8_t> w8((size_t)n * k);
        std::vector<float> ws(n, 0.0f);
        std::vector<float> row_f(k);
        for (int row = 0; row < n; ++row) {
            float rmax = 0.0f;
            for (int block = 0; block < blocks; ++block) {
                const auto * b = (const unsigned char *)raw + ((size_t)row * blocks + block) * 210;
                unsigned h = b[208] | ((unsigned)b[209] << 8);
                int exponent = (h >> 10) & 31;
                float d = (exponent == 0 && (h & 1023) == 0) ? 0.0f :
                    std::ldexp(float((h & 1023) + (exponent ? 1024 : 0)), exponent ? exponent - 25 : -24);
                if (h & 32768) d = -d;
                for (int subgroup = 0; subgroup < 16; ++subgroup) {
                    float scale = d * (int8_t)b[192 + subgroup];
                    for (int j = 0; j < 16; ++j) {
                        int p = subgroup * 16 + j, half = p / 128, l = p % 32, lane = (p % 128) / 32;
                        int lo = half * 64 + l + (lane % 2) * 32;
                        int q = ((lane < 2 ? (b[lo] & 15) : (b[lo] >> 4)) | (((b[128 + half * 32 + l] >> (lane * 2)) & 3) << 4)) - 32;
                        float v = q * scale;
                        row_f[block * 256 + p] = v;
                        float av = v < 0 ? -v : v;
                        if (av > rmax) rmax = av;
                    }
                }
            }
            float sc = rmax > 0.0f ? (rmax / 127.0f) : 0.0f;
            float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
            ws[row] = sc;
            int8_t * dst_q = w8.data() + (size_t)row * k;
            for (int j = 0; j < k; ++j) {
                float v = row_f[j] * inv;
                int qv = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                dst_q[j] = (int8_t)qv;
            }
        }
        select(s.info.device);
        s.w8_data.reset(new Buffer(s.info.device, aligned(w8.size())));
        s.w8_scales.reset(new Buffer(s.info.device, aligned(ws.size() * sizeof(float))));
        check(xpu_memcpy(s.w8_data->data(), w8.data(), w8.size(), XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(s.w8_scales->data(), ws.data(), ws.size() * sizeof(float), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        s.w8_ready = true;
        s.w8_sdnn_ready = false;
        if (k == 4096 && (n % 128) == 0 && (s.info.device == 0 || s.info.device == 1)) {
            const int half = n / 2;
            const int nt = half / 64;
            const int row0 = s.info.device * half;
            const size_t half_bytes = (size_t)nt * 131072ULL;
            std::vector<int8_t> pack_sdnn((size_t)half * k);
            for (int t = 0; t < nt; ++t) {
                for (int h = 0; h < 2; ++h) {
                    int8_t * dst_h = pack_sdnn.data() + h * half_bytes + (size_t)t * 131072ULL;
                    for (int ch = 0; ch < 2; ++ch) {
                        for (int b = 0; b < 64; ++b) {
                            const int kb = ch * 64 + b;
                            for (int bank = 0; bank < 16; ++bank) {
                                const int r0 = row0 + t * 64 + h * 32 + bank;
                                const int r1 = r0 + 16;
                                const int8_t * sr0 = w8.data() + (size_t)r0 * k + kb * 32;
                                const int8_t * sr1 = w8.data() + (size_t)r1 * k + kb * 32;
                                int8_t * db = dst_h + (size_t)ch * 65536 + (size_t)bank * 4096 + (size_t)b * 64;
                                std::memcpy(db + 0,  sr0 + 0,  16);
                                std::memcpy(db + 16, sr1 + 0,  16);
                                std::memcpy(db + 32, sr0 + 16, 16);
                                std::memcpy(db + 48, sr1 + 16, 16);
                            }
                        }
                    }
                }
            }
            s.w8_sdnn_shard.reset(new Buffer(s.info.device, aligned(pack_sdnn.size())));
            check(xpu_memcpy(s.w8_sdnn_shard->data(), pack_sdnn.data(), pack_sdnn.size(), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
            s.w8_sdnn_ready = true;
        }
    }
}
struct Q6KWorkspace::Impl {
    int id=-1;
    Kernel::Impl programs[8];
    xdnn::Context * w8_vendor = nullptr;
    std::unique_ptr<Buffer> quant,scales,partial,shard_output,w8_tmp,w8_d127;
    Q6KStatistics stats{};
    size_t legacy_calls=0;
};
Q6KWorkspace::Q6KWorkspace(): impl_(new Impl{}) {}
Q6KWorkspace::~Q6KWorkspace() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (impl_->id>=0) {
        select(impl_->id);check(xpu_wait());
        for(auto &p:impl_->programs)if(p.code)check(xpu_free(p.code));
    }
    if (impl_->w8_vendor) { select(impl_->id); xdnn::destroy_context(impl_->w8_vendor); impl_->w8_vendor = nullptr; }
    delete impl_;
}
Q6KStatistics Q6KWorkspace::statistics() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto stats=impl_->stats;
    for(auto *b:{impl_->quant.get(),impl_->scales.get(),impl_->partial.get(),impl_->shard_output.get()})if(b)stats.workspace_bytes+=b->size();
    return stats;
}
size_t Q6KWorkspace::legacy_calls() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return impl_->legacy_calls;
}
void q6_k_matmul(Q6KWorkspace &workspace, int id, void *y, const Q6KWeight &weight,
                 const void *x, int m, InputType type) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto &s=*workspace.impl_;auto a=weight.info();
    require(a.abi_version==1 && weight.impl_->ready && a.device==id && q6_k_supported(a.k,a.n));
    require(m>0 && m<=512 && (type==InputType::f32 || type==InputType::f16));
    // q6_k_matmul_w8_fast
    if (w8_pp_enabled() && weight.impl_->w8_ready && type == InputType::f32 && m <= 512) {
        s.id = id;
        select(id);
        if (!s.w8_vendor) { s.w8_vendor = xdnn::create_context(); require(s.w8_vendor); s.w8_vendor->set_ncluster(4); }
        if (!s.w8_d127) {
            s.w8_d127.reset(new Buffer(id, 256));
            float raw[16]; for (int i = 0; i < 16; ++i) raw[i] = 127.0f;
            check(xpu_memcpy(s.w8_d127->data(), raw, sizeof(raw), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
        }
        native_reserve(s.quant, id, aligned((size_t)2 * m * a.k));
        native_reserve(s.scales, id, aligned((size_t)m * 4 + 256));
        native_reserve(s.w8_tmp, id, aligned((size_t)2 * m * a.n * 4));
        load_kernel(s.programs[4], "kunlun-quant-2pass-i8", id, false);
        load_kernel(s.programs[5], "kunlun-combine-2pass", id, false);
        void * q = s.quant->data(), * sc = s.scales->data(), * tmp = s.w8_tmp->data();
        const int8_t * wp = (const int8_t *)weight.impl_->w8_data->data();
        const void * ws = (const float *)weight.impl_->w8_scales->data();
        const float * d127 = (const float *)s.w8_d127->data();
        int m_val = m, n_val = a.n, k_val = a.k;
        native_launch(s.programs[4], {native_arg(q), native_arg(sc), native_arg(x), native_arg(m_val), native_arg(k_val)}, 16);
        check(xdnn::fc<int8_t, int8_t, float, int8_t>(s.w8_vendor, (const int8_t *)q, wp, (float *)tmp, 2 * m, a.n, a.k, false, true, d127, d127, nullptr));
        native_launch(s.programs[5], {native_arg(y), native_arg(tmp), native_arg(sc), native_arg(ws), native_arg(m_val), native_arg(n_val), native_arg(n_val)}, 16);
        check(xpu_wait());
        ++s.stats.calls; ++matmuls[id];
        return;
    }
    int dtype=type==InputType::f16;
    require(id>=0 && id<2 && y && x && (uintptr_t)y%64==0 && (uintptr_t)x%(dtype?2:4)==0);
    size_t xb=(size_t)a.k*m*(dtype?2:4),yb=(size_t)a.n*m*4;
    require(!q6_overlap(x,xb,y,yb) && !q6_overlap(x,xb,weight.data(),a.payload_bytes) && !q6_overlap(y,yb,weight.data(),a.payload_bytes));
    if(s.id<0)s.id=id;
    require(s.id==id);select(id);
    native_reserve(s.quant,id,(size_t)(a.k/16)*1024);
    native_reserve(s.scales,id,(a.k/16)*4);
    const char *legacy_flag=std::getenv("KUNLUN_Q6_K_LEGACY");
    bool legacy=legacy_flag && std::strcmp(legacy_flag,"1")==0;
    if(legacy)native_reserve(s.partial,id,(size_t)(a.k/16)*a.n*4);
    else s.partial.reset();
    load_kernel(s.programs[0],"kunlun-q6-quant",id,false);
    if(legacy){load_kernel(s.programs[1],"kunlun-q6-sdnn",id,true);load_kernel(s.programs[2],"kunlun-q6-join",id,false);}
    else load_kernel(s.programs[3],"kunlun-q6-onchip",id,true);
    void *q=s.quant->data(),*scales=s.scales->data();
    const void *w=weight.data(),*ws=(const char*)w+a.scale_offset;
    for (int row=0;row<m;++row) {
        const void *input=(const char*)x+(size_t)row*a.k*(dtype?2:4);
        void *output=(char*)y+(size_t)row*a.n*4;
        native_launch(s.programs[0],{native_arg(q),native_arg(scales),native_arg(input),native_arg(a.k),native_arg(dtype)},16);
        void *target=legacy?s.partial->data():output;
        native_launch(s.programs[legacy?1:3],{native_arg(target),native_arg(w),native_arg(q),native_arg(a.k),native_arg(a.n),native_arg(ws),native_arg(scales)},8);
        if(legacy)native_launch(s.programs[2],{native_arg(output),native_arg(target),native_arg(a.k),native_arg(a.n)},16);
        // Default-stream order completes every consumer before buffer reuse/free.
        check(xpu_wait());++s.stats.calls;if(legacy)++s.legacy_calls;
    }
}


namespace {
int q6_pair_launch(Kernel::Impl & program, std::initializer_list<NativeArgument> args, int cores) {
    size_t offset = 0;
    for (const auto & arg : args) {
        const int status = xpu_launch_argument_set(arg.value, arg.size, offset);
        if (status) return status;
        offset += arg.size;
    }
    const int status = xpu_launch_config(4, cores);
    return status ? status : xpu_launch_async(program.fn);
}
}

int q6_k_matmul_pair(Q6KWorkspace & ws0, Q6KWorkspace & ws1, void * y,
        const Q6KWeight & w0, const Q6KWeight & w1, const void * x0, const void * x1,
        Q6KPairTiming * timing) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    constexpr int k = 4096;
    constexpr int n = 32000;
    constexpr int half = n/2;
    constexpr int dtype = 0;
    constexpr size_t bytes = half*sizeof(float);
    constexpr size_t xb = k*sizeof(float);
    const char * legacy = std::getenv("KUNLUN_Q6_K_LEGACY");
    if (&ws0 == &ws1 || !y || !x0 || !x1 || (uintptr_t)y%256 ||
            (uintptr_t)x0%4 || (uintptr_t)x1%4 || (legacy && std::strcmp(legacy,"1") == 0)) return 0;
    Q6KWorkspace::Impl * work[2] = {ws0.impl_, ws1.impl_};
    const Q6KWeight * weights[2] = {&w0, &w1};
    const void * inputs[2] = {x0,x1};
    for (int pd=0; pd<2; ++pd) {
        const auto & w = *weights[pd];
        const auto a = w.info();
        if (!w.impl_->ready || a.abi_version != 1 || a.device != pd || a.k != k || a.n != n ||
                (work[pd]->id >= 0 && work[pd]->id != pd) ||
                q6_overlap(inputs[pd],xb,w.data(),a.payload_bytes)) return 0;
    }
    if (q6_overlap(y,2*bytes,w0.data(),w0.info().payload_bytes) || q6_overlap(y,2*bytes,x0,xb)) return 0;

    const auto timestamp = [&]() -> uint64_t {
        if (!timing) return 0;
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    if (timing) { *timing = {}; timing->begin_ns = timestamp(); }
    if (w8_pp_enabled() && w0.impl_->w8_sdnn_ready && w1.impl_->w8_sdnn_ready && dtype == 0 && k == 4096) {
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            s.id = pd;
            select(pd);
            native_reserve(s.quant, pd, aligned((size_t)k + 256));
            native_reserve(s.scales, pd, aligned((size_t)(k / 32) * 4 + 256));
            if (pd == 1) native_reserve(s.shard_output, pd, bytes);
            load_kernel(s.programs[6], "kunlun-m1-quant-q8", pd, false);
            load_kernel(s.programs[7], "kunlun-lmhead-w8-m1", pd, true);
        }
        if (timing) timing->prepared_ns = timestamp();
        void * remote_output = work[1]->shard_output->data();
        int k_val = k, n_half = half;
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            const auto & w = *weights[pd]->impl_;
            select(pd);
            void * aq = s.quant->data(), * as = s.scales->data();
            void * out = pd == 0 ? y : remote_output;
            const void * x = inputs[pd];
            const void * wp = w.w8_sdnn_shard->data();
            const void * ws = (const float *)w.w8_scales->data() + (size_t)pd * half;
            // 1. 64-core Q8_0 quant (6.5 us)
            size_t off = 0;
            for (const void * p : {(const void *)&aq, (const void *)&as, (const void *)&x}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&k_val, 4, off));
            check(xpu_launch_config(4, 16));
            check(xpu_launch_async(s.programs[6].fn));
            // 2. 4-SDNN W8xQ8_0 lm_head GEMV (0.425 ms!)
            off = 0;
            for (const void * p : {(const void *)&out, (const void *)&wp, (const void *)&ws,
                                   (const void *)&aq, (const void *)&as}) {
                check(xpu_launch_argument_set(p, 8, off)); off += 8;
            }
            check(xpu_launch_argument_set(&n_half, 4, off));
            check(xpu_launch_config(4, 8));
            check(xpu_launch_async(s.programs[7].fn));
        }
        for (int pd = 0; pd < 2; ++pd) { select(pd); check(xpu_wait()); }
        select(0);
        void * target = (char *)y + bytes;
        kv_max_invalidate(0, target, bytes);
        check(xpu_memcpy_peer(0, target, 1, remote_output, bytes));
        check(xpu_wait());
        ++work[0]->stats.calls; ++work[1]->stats.calls;
        return 1;
    }
    if (w8_pp_enabled() && w0.impl_->w8_ready && w1.impl_->w8_ready) {
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            s.id = pd;
            select(pd);
            if (!s.w8_vendor) { s.w8_vendor = xdnn::create_context(); require(s.w8_vendor); s.w8_vendor->set_ncluster(4); }
            if (!s.w8_d127) {
                s.w8_d127.reset(new Buffer(pd, 256));
                float raw[16]; for (int i = 0; i < 16; ++i) raw[i] = 127.0f;
                check(xpu_memcpy(s.w8_d127->data(), raw, sizeof(raw), XPU_HOST_TO_DEVICE));
                check(xpu_wait());
            }
            native_reserve(s.quant, pd, aligned((size_t)2 * k));
            native_reserve(s.scales, pd, 256);
            native_reserve(s.w8_tmp, pd, aligned((size_t)2 * half * 4));
            if (pd == 1) native_reserve(s.shard_output, pd, bytes);
            load_kernel(s.programs[4], "kunlun-quant-2pass-i8", pd, false);
            load_kernel(s.programs[5], "kunlun-combine-2pass", pd, false);
        }
        if (timing) timing->prepared_ns = timestamp();
        void * remote_output = work[1]->shard_output->data();
        int m_one = 1, n_half = half, k_val = k;
        for (int pd = 0; pd < 2; ++pd) {
            auto & s = *work[pd];
            const auto & w = *weights[pd]->impl_;
            select(pd);
            void * q = s.quant->data(), * sc = s.scales->data(), * tmp = s.w8_tmp->data();
            void * out = pd == 0 ? y : remote_output;
            const void * x = inputs[pd];
            const int8_t * wp = (const int8_t *)w.w8_data->data() + (size_t)pd * half * k;
            const void * ws = (const float *)w.w8_scales->data() + (size_t)pd * half;
            const float * d127 = (const float *)s.w8_d127->data();
            check(q6_pair_launch(s.programs[4], {native_arg(q), native_arg(sc), native_arg(x), native_arg(m_one), native_arg(k_val)}, 16));
            check(xdnn::fc<int8_t, int8_t, float, int8_t>(s.w8_vendor, (const int8_t *)q, wp, (float *)tmp, 2, half, k, false, true, d127, d127, nullptr));
            check(q6_pair_launch(s.programs[5], {native_arg(out), native_arg(tmp), native_arg(sc), native_arg(ws), native_arg(m_one), native_arg(n_half), native_arg(n_half)}, 16));
        }
        for (int pd = 0; pd < 2; ++pd) { select(pd); check(xpu_wait()); }
        select(0);
        void * target = (char *)y + bytes;
        kv_max_invalidate(0, target, bytes);
        check(xpu_memcpy_peer(0, target, 1, remote_output, bytes));
        check(xpu_wait());
        ++work[0]->stats.calls; ++work[1]->stats.calls;
        return 1;
    }
    for (int pd=0; pd<2; ++pd) {
        auto & s = *work[pd];
        s.id = pd;
        select(pd);
        native_reserve(s.quant,pd,(size_t)(k/16)*1024);
        native_reserve(s.scales,pd,(k/16)*4);
        if (pd == 1) native_reserve(s.shard_output,pd,bytes);
        load_kernel(s.programs[0],"kunlun-q6-quant",pd,false);
        load_kernel(s.programs[3],"kunlun-q6-onchip",pd,true);
    }
    if (timing) timing->prepared_ns = timestamp();
    void * remote_output = work[1]->shard_output->data();
    int error = 0;
    for (int pd=0; pd<2; ++pd) {
        auto & s = *work[pd];
        const auto & w = *weights[pd];
        const auto * weight = (const char *) w.data() + (size_t) pd*half*k;
        const auto * scale = (const char *) w.data() + w.info().scale_offset + (size_t) pd*half*(k/16)*sizeof(float);
        const void * x = inputs[pd];
        void * out = pd == 0 ? y : remote_output;
        void * q = s.quant->data();
        void * as = s.scales->data();
        select(pd);
        const uint64_t quant_begin = timestamp();
        error = q6_pair_launch(s.programs[0],{native_arg(q),native_arg(as),native_arg(x),native_arg(k),native_arg(dtype)},16);
        if (timing) timing->quant_enqueue_ns[pd] = timestamp() - quant_begin;
        if (error) break;
        const uint64_t sdnn_begin = timestamp();
        error = q6_pair_launch(s.programs[3],{native_arg(out),native_arg(weight),native_arg(q),native_arg(k),
                                            native_arg(half),native_arg(scale),native_arg(as)},8);
        if (timing) { timing->submit_ns[pd] = timestamp(); timing->sdnn_enqueue_ns[pd] = timing->submit_ns[pd] - sdnn_begin; }
        if (error) break;
    }
    // Drain both devices even if one of the two launches returns an error.
    int drain_error = 0;
    for (int pd=0; pd<2; ++pd) {
        select(pd);
        const uint64_t begin = timestamp();
        const int status = xpu_wait();
        if (timing) { timing->complete_ns[pd] = timestamp(); timing->wait_ns[pd] = timing->complete_ns[pd] - begin; }
        if (status) drain_error = status;
    }
    // A failed wait leaves ownership unknown. Use the existing fatal runtime contract.
    check(drain_error);
    if (error) return -1;

    select(0);
    void * target = (char *) y + bytes;
    kv_max_invalidate(0,target,bytes);
    if (timing) timing->peer_begin_ns = timestamp();
    const int copy_status = xpu_memcpy_peer(0,target,1,remote_output,bytes);
    const int wait_status = xpu_wait();
    if (timing) timing->peer_end_ns = timestamp();
    if (copy_status || wait_status) {
        select(1);
        const int source_wait = xpu_wait();
        check(wait_status);
        check(source_wait);
        return -1;
    }
    ++peer_copies;
    peer_bytes += bytes;
    ++work[0]->stats.calls;
    ++work[1]->stats.calls;
    return 1;
}
