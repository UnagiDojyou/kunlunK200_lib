#include "q4-internal.h"
#include "llama7b-internal.h"

namespace kunlun {

// One instance per PD in the two-device graph executor.
struct __attribute__((visibility("hidden"))) TPV7Prefill::Impl {
    // Two 22 MiB weights, at most 512 rows of 5568 int8s and a 4 KiB scale page.
    // Round the activation region up to a 128 KiB boundary.
    static constexpr size_t aq_offset = 44ULL << 20;
    static constexpr size_t aq_bytes = 512ULL * 5568;
    static constexpr size_t scale_page = 4096;
    static constexpr size_t alignment = 128ULL << 10;
    static constexpr size_t buf_bytes = aq_offset + ((aq_bytes + scale_page + alignment - 1) & ~(alignment - 1));
    static constexpr size_t scale_offset = buf_bytes - scale_page;
    static_assert(scale_offset >= aq_offset + aq_bytes && scale_page >= 512 * sizeof(float), "TP PP buffer too small");
    int id=-1;
    Kernel::Impl gemm{}, gu{}, gemm4{}, gu4{}, quant{}, dq{};
    std::unique_ptr<Buffer> buf, eye, tags, kt, bt, desc;
    XPUStream stream_cdnn=nullptr;
    Kernel::Impl k_dq_pair{};
    std::unique_ptr<Buffer> w8_pair_lut;
    uint64_t next_generation=0;
    void ensure_pair_dq() {
        if (w8_pair_lut) return;
        if (!k_dq_pair.code) load_kernel(k_dq_pair, "kunlun-v7-wave60-dequant-ppw8-pair", id, false);
        std::unique_ptr<Buffer> lut(new Buffer(id, 9 * 256 * sizeof(uint32_t)));
        // Signed Q4 pairs. Each entry contains the two slopes (upper
        // halfword) and the rounded intercepts with a low-byte bias.
        std::vector<uint32_t> table(9 * 256);
        for (int row = 0; row < 9; ++row) {
            const int r = row == 8 ? 12 : row;
            auto rounded = [r](int q) {
                const int a = std::abs(q * r);
                const int v = (a + 3 + ((a >> 3) & 1)) >> 3;
                return q < 0 ? -v : v;
            };
            for (int x = 0; x < 256; ++x) {
                const int lo = ((x & 15) ^ 8) - 8, hi = ((x >> 4) ^ 8) - 8;
                const uint32_t slope = uint32_t(lo + hi * 256);
                const uint32_t bias = uint32_t(128 + rounded(lo) + 256 * rounded(hi));
                table[row * 256 + x] = (slope << 16) | (bias & 65535u);
            }
        }
        check(xpu_memcpy(lut->data(), table.data(), table.size() * sizeof(uint32_t), XPU_HOST_TO_DEVICE));
        check(xpu_wait());
        w8_pair_lut = std::move(lut);
    }

    Kernel::Impl fa{},rope{},convert{},ew_add{};
    std::shared_ptr<NativeL3> l3;
    std::unique_ptr<Buffer> prefill_hbm;
    std::unique_ptr<Buffer> f_wqkv,f_wwo,f_wg,f_wu,f_wdn;
    std::unique_ptr<Buffer> f_res,f_local,f_peer,f_dn1,f_qhmd,f_khsd,f_vhtd,f_as,f_descs;
    // Keep converted non-W4 matrices across prompts when capacity allows.
    // Each allocation is local to one layer and owned by this workspace.
    struct PackedLayer {
        std::unique_ptr<Buffer> bytes;
        size_t size = 0;
        uint64_t gen[7]{};
        void * address[7]{};
    } packed[64];
    bool resident = false;
    bool full_ready=false;
    std::vector<unsigned char> last_hdescs;
    struct HDescKey {
        const void * workspace = nullptr;
        int M = 0, n_layers = 0;
        unsigned flags = 0;
        float attn_scale = 0.f;
        uint64_t sig[64 * 8]{};
        bool operator==(const HDescKey & o) const {
            return workspace == o.workspace && M == o.M && n_layers == o.n_layers && flags == o.flags && attn_scale == o.attn_scale &&
                   std::memcmp(sig, o.sig, (size_t)n_layers * 8 * sizeof(uint64_t)) == 0;
        }
    };
    HDescKey last_hkey{};
    bool has_hkey = false;

    // Persistent worker thread for PD1 prefill execution (eliminates std::thread spawn/join overhead)
    struct Worker {
        std::thread th;
        std::atomic<uint64_t> seq{0}, done{0};
        std::atomic<bool> stop{false};
        std::function<void()> fn;
        bool started = false;
        void ensure() {
            if (started) return;
            started = true;
            th = std::thread([this]() {
                uint64_t next = 1;
                for (;;) {
                    int spins = 0;
                    while (seq.load(std::memory_order_acquire) < next) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        if (++spins > 200000) {
                            std::this_thread::sleep_for(std::chrono::microseconds(100));
                        }
                    }
                    fn();
                    done.store(next, std::memory_order_release);
                    ++next;
                }
            });
        }
        void run(std::function<void()> f) {
            ensure();
            fn = std::move(f);
            seq.store(seq.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        }
        void join() {
            uint64_t target = seq.load(std::memory_order_relaxed);
            while (done.load(std::memory_order_acquire) < target) {}
        }
        ~Worker() {
            if (!started) return;
            stop.store(true, std::memory_order_release);
            if (th.joinable()) th.join();
        }
    } worker;
    std::unique_ptr<Buffer> ct,st,ek,eb,mask,ones,scales;
    uint64_t generations[64]{};
    unsigned used=0;
    void *permuted(const CommonQ4Weight *w){
        unsigned j=0;
        for(;j<used;++j)if(generations[j]==w->generation())break;
        if(j==used){
            if(j==64){check(xpu_wait());used=0;j=0;}
            float h[2048],v[2048];
            check(xpu_memcpy(h,w->w8_scales_data(),8192,XPU_DEVICE_TO_HOST));
            for(int i=0;i<2048;i++)v[(i&~127)+((i&1)<<6)+((i&127)>>1)]=h[i];
            check(xpu_memcpy((char*)scales->data()+j*8192,v,8192,XPU_HOST_TO_DEVICE));
            generations[used++]=w->generation();
        }
        return (char*)scales->data()+j*8192;
    }
    struct Slot { unsigned char data[256]; };
    std::vector<Slot> cache;
    ~Impl() {
        if(id<0) return;
        std::lock_guard<std::recursive_mutex> guard(mutex);
        select(id); check(xpu_wait());
        if(stream_cdnn){check(xpu_wait(stream_cdnn));check(xpu_stream_destroy(stream_cdnn));}
        for(auto *k:{&k_dq_pair,&gemm,&gu,&gemm4,&gu4,&quant,&dq,&fa,&rope,&convert,&ew_add}) if(k->code) xpu_free(k->code);
    }
    void init(int d) {
        std::lock_guard<std::recursive_mutex> guard(mutex);
        select(d); id=d;
        load_kernel(gemm,"kunlun-w8-pp-gemm",d,true);
        load_kernel(gu,"kunlun-w8-pp-gu-swiglu",d,true);
        load_kernel(gemm4,"kunlun-w4-pp-gemm",d,true);
        load_kernel(gu4,"kunlun-w4-pp-gu-swiglu",d,true);
        load_kernel(quant,"kunlun-pp-rms-quant",d,true);
        load_kernel(dq,"kunlun-v7-wave60-dequant-ppw8",d,true);
        load_kernel(fa,"kunlun-pp-flash-attn",d,true);
        load_kernel(rope,"kunlun-tp-rope-kv-f16",d,true);
        load_kernel(convert,"kunlun-pp-neox-to-norm-f16",d,false);
        auto table=[&](const void *v,size_t bytes){
            std::unique_ptr<Buffer> p(new Buffer(d,bytes));
            check(xpu_memcpy(p->data(),v,bytes,XPU_HOST_TO_DEVICE));return p;
        };
        ensure_pair_dq();
        check(xpu_stream_create(&stream_cdnn));
        for(int j=0;j<2 && pp_same_queue(d);++j){
            check(xpu_stream_destroy(stream_cdnn));
            check(xpu_stream_create(&stream_cdnn));
        }
        scales.reset(new Buffer(d,64*8192));
        std::vector<float> c(512*64),sn(512*64),a(8192),bexp(8192),diag(256);
        std::vector<int16_t> o(8192,32767);
        for(int i=0;i<512*64;i++){
            float x=(i/64)*std::pow(10000.f,-2.f*(i%64)/128.f);
            c[i]=std::cos(x);sn[i]=std::sin(x);
        }
        for(int i=0;i<511;++i){
            double x=-i/32.,y=std::exp(x),m=(y-std::exp(x-1./32.))*32;
            for(int j=0;j<16;j++){a[16*i+j]=m;bexp[16*i+j]=y-m*x;}
        }
        for(int i=0;i<256;i++)diag[i]=i/16<=i%16?0.f:-1e9f;
        ct=table(c.data(),131072);st=table(sn.data(),131072);
        ek=table(a.data(),32768);eb=table(bexp.data(),32768);
        mask=table(diag.data(),1024);ones=table(o.data(),16384);
        // Two padded 5632x4096 matrices, quantized input and per-row scales.
        buf.reset(new Buffer(d,buf_bytes));
        eye.reset(new Buffer(d,17408));
        tags.reset(new Buffer(d,2048*64));
        kt.reset(new Buffer(d,32768)); bt.reset(new Buffer(d,32768));
        desc.reset(new Buffer(d,256*320));
        std::vector<int8_t> e(17408);
        for(int i=0;i<32;++i) {
            e[i*32+i]=1;
            for(int r=0;r<16;r++) e[1024+i*512+r*32+i]=1;
        }
        check(xpu_memcpy(eye->data(),e.data(),17408,XPU_HOST_TO_DEVICE));
        std::vector<float> t(2048*16),k(512*16),b(512*16);
        for(int i=0;i<2048*16;i++)t[i]=i/16;
        for(int i=0;i<512;++i){
            double x=i/32., y=std::tanh(x), m=(std::tanh(x+1./32.)-y)*32;
            for(int j=0;j<16;++j){k[i*16+j]=m;b[i*16+j]=y-m*x;}
        }
        check(xpu_memcpy(tags->data(),t.data(),t.size()*4,XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(kt->data(),k.data(),32768,XPU_HOST_TO_DEVICE));
        check(xpu_memcpy(bt->data(),b.data(),32768,XPU_HOST_TO_DEVICE));
        check(xpu_wait());
    }
    void ensure_full(int d) {
        if (id < 0) init(d);
        if (full_ready) return;
        std::lock_guard<std::recursive_mutex> guard(mutex);
        select(d);
        ensure_pair_dq();
        if (!stream_cdnn) {
            check(xpu_stream_create(&stream_cdnn));
            for (int j = 0; j < 2 && pp_same_queue(d); ++j) {
                check(xpu_stream_destroy(stream_cdnn));
                stream_cdnn = nullptr;
                check(xpu_stream_create(&stream_cdnn));
            }
        }
        load_kernel(ew_add, "kunlun-elementwise", d, false);
        l3 = native_l3[d].lock();
        if (!l3) { l3 = std::make_shared<NativeL3>(d); native_l3[d] = l3; }
        f_wqkv.reset(new Buffer(d, 24ULL << 20));
        f_wwo.reset(new Buffer(d, 8ULL << 20));
        f_wg.reset(new Buffer(d, 22ULL << 20));
        f_wu.reset(new Buffer(d, 22ULL << 20));
        f_wdn.reset(new Buffer(d, 22ULL << 20));
        {
            std::vector<int8_t> z(22ULL << 20, 0);
            check(xpu_memcpy(f_wdn->data(), z.data(), z.size(), XPU_HOST_TO_DEVICE));
        }
        f_res.reset(new Buffer(d, 8ULL << 20));
        f_local.reset(new Buffer(d, 8ULL << 20));
        f_peer.reset(new Buffer(d, 8ULL << 20));
        f_dn1.reset(new Buffer(d, 8ULL << 20));
        f_qhmd.reset(new Buffer(d, 4ULL << 20));
        f_khsd.reset(new Buffer(d, 4ULL << 20));
        f_vhtd.reset(new Buffer(d, 4ULL << 20));
        f_as.reset(new Buffer(d, 8192));
        f_descs.reset(new Buffer(d, 64ULL * 8ULL * 256ULL));
        check(xpu_wait());
        full_ready = true;
    }
    template<class T> void *descriptor(const T &h) {
        static_assert(sizeof(T)<=256,"TP PP descriptor too large");
        size_t i=0;
        for(;i<cache.size();i++)if(!std::memcmp(&h,cache[i].data,sizeof(h)))break;
        if(i==cache.size()){
            if(i==320){check(xpu_wait());cache.clear();i=0;}
            cache.emplace_back();
            std::memcpy(cache.back().data,&h,sizeof(h));
            check(xpu_memcpy((char*)desc->data()+256*i,&h,sizeof(h),XPU_HOST_TO_DEVICE));
        }
        return (char*)desc->data()+256*i;
    }
};
TPV7Prefill::TPV7Prefill():impl_(new Impl{}){}
TPV7Prefill::~TPV7Prefill(){delete impl_;}
void TPV7Prefill::prepare(int d) { if(impl_->id<0) impl_->init(d); }
void *TPV7Prefill::receive(int d) {
    prepare(d);
    impl_->next_generation=0;
    return impl_->buf->data();
}
void TPV7Prefill::run(int d,void *y,const void *x,int m,const CommonQ4Weight &w,const CommonQ4Weight *up){
    auto &s=*impl_;
    require(s.id>=0);
    require(s.id==d && w.v7_wave60() && w.info().device==d && (m==128||m==256||m==512));
    check(xpu_set_device(d));
    const int k=w.info().k,n=w.info().n;
    require(up ? (k==4096 && n==5504 && up->v7_wave60() && up->info().device==d && up->info().k==k && up->info().n==n)
               : ((k==4096 && n==2048) || ((k==5504||k==2048) && n==4096)));
    const int tile=k==5504?1856:2048, pad=k==5504?5568:k, np=up?5632:n;
    const int nk=((np/64)<<16)|(k/16)|(up?1:0), tk=((tile/32)<<16)|(pad/tile), zero=0;
    char *base=(char*)s.buf->data();
    void *w0=base, *w1=base+(22<<20);
    void *aq=base+Impl::aq_offset, *as=base+Impl::scale_offset, *nil=nullptr;
    const float eps=0;
    const int tail = (s.stream_cdnn) ? (up?12:k==5504?6:0) : 0;
    auto unpack=[&](void *dst,const CommonQ4Weight &a,int end=0) {
        native_launch(s.dq,{native_arg(dst),native_arg(a.data()),native_arg(s.eye->data()),
            native_arg(nk),native_arg(tk),native_arg(end)},8);
    };
    const int split = tail ? ((np/256)*(k/32)+59)/60-tail : 0;
    if(tail){
        const int start=split<<16;
        native_launch_stream(s.k_dq_pair,{native_arg(up?w1:w0),native_arg(up?up->data():w.data()),
            native_arg(s.w8_pair_lut->data()),native_arg(nk),native_arg(tk),native_arg(start)},16,s.stream_cdnn);
    }
    if(k==2048 && s.next_generation && s.next_generation==w.generation()) w0=base+(36<<20);
    else unpack(w0,w,up?0:split);
    s.next_generation=0;
    if(up) unpack(w1,*up,split);
    native_launch(s.quant,{native_arg(aq),native_arg(as),native_arg(nil),native_arg(nil),native_arg(x),
            native_arg(nil),native_arg(nil),native_arg(nil),native_arg(nil),native_arg(nil),
            native_arg(m),native_arg(k),native_arg(pad),native_arg(k),native_arg(k),native_arg(eps),native_arg(zero)},8);
    if(tail)check(xpu_wait(s.stream_cdnn));
    if(up) {
        W8PPGuDescHost h{};
        h.Y=(uintptr_t)y; h.X=(uintptr_t)aq; h.act_s=(uintptr_t)as;
        h.W_g=(uintptr_t)w0; h.W_u=(uintptr_t)w1;
        h.ws_g=(uintptr_t)w.v7_ws_cl_data(); h.ws_u=(uintptr_t)up->v7_ws_cl_data();
        h.tags=(uintptr_t)s.tags->data(); h.sig_ktbl=(uintptr_t)s.kt->data(); h.sig_btbl=(uintptr_t)s.bt->data();
        h.M=m; h.N=np; h.K=k; h.ldy=n; h.load_lut=1;
        void *desc=s.descriptor(h);
        native_launch(s.gu,{native_arg(desc),native_arg(m)},8);
    } else {
        // Keep each activation tile below the 2 MiB L1W limit.
        const int step=k==5504?256:512;
        for(int i=0;i<m;i+=step){
            const int rows=std::min(step,m-i);
            W8PPGemmDescHost h{};
            h.Y[0]=(uintptr_t)((float*)y+i*n); h.X=(uintptr_t)((char*)aq+i*pad);
            h.W[0]=(uintptr_t)w0; h.ws[0]=(uintptr_t)w.w8_scales_data();
            h.act_s=(uintptr_t)((float*)as+i); h.tags=(uintptr_t)s.tags->data();
            h.M=rows; h.N=n; h.K_sub=pad; h.k_tile=tile; h.k_stride_x=pad;
            h.w_tile_stride_kt=pad/tile; h.ldy=n; h.nmat=1;
            void *desc=s.descriptor(h);
            native_launch(s.gemm,{native_arg(desc),native_arg(rows)},8);
        }
    }
    check(xpu_wait());
    m1_note_sdnn_clobber(d);
}
void TPV7Prefill::attention(int d,void *out,const void *x,int m,const CommonQ4Weight **w,
                            void *kc,void *vc,float scale,const CommonQ4Weight *wo) {
    auto &s=*impl_;
    require(d==s.id && (m==128||m==256||m==512));
    check(xpu_set_device(d));
    auto addr=[&](int mb){return (uintptr_t)s.buf->data()+((size_t)mb<<20);};
    void *aq=(char*)s.buf->data()+Impl::aq_offset,*as=(char*)s.buf->data()+Impl::scale_offset,*nil=nullptr;
    int k=4096,zero=0,two=2;
    float eps=0.f;
    native_launch(s.quant,{native_arg(aq),native_arg(as),native_arg(nil),native_arg(nil),native_arg(x),
            native_arg(nil),native_arg(nil),native_arg(nil),native_arg(nil),native_arg(nil),
            native_arg(m),native_arg(k),native_arg(k),native_arg(k),native_arg(k),native_arg(eps),native_arg(zero)},8);
    const int part=(s.stream_cdnn) ? 11 : 0;
    if(part) {
        const int start=part<<16,nk=(32<<16)|256,tk=(64<<16)|2;
        void *dst=(void*)addr(16);
        native_launch_stream(s.k_dq_pair,{native_arg(dst),native_arg(w[2]->data()),native_arg(s.w8_pair_lut->data()),
                         native_arg(nk),native_arg(tk),native_arg(start)},16,s.stream_cdnn);
    }
    W8PPGemmDescHost g{};
    g.M=m;g.N=2048;g.K_sub=4096;g.k_tile=2048;g.k_stride_x=4096;g.w_tile_stride_kt=2;g.ldy=2048;g.nmat=3;
    g.X=(uintptr_t)aq;g.act_s=(uintptr_t)as;g.tags=(uintptr_t)s.tags->data();
    for(int i=0;i<3;i++){
        require(w[i]->v7_wave60() && w[i]->info().device==d && w[i]->info().n==2048 && w[i]->info().k==4096);
        const int nk=(32<<16)|256,tk=(64<<16)|2|(i<2?int(1u<<31):0);
        g.W[i]=addr(i*8);g.Y[i]=addr(24+i*4);
        g.ws[i]=(uintptr_t)(i<2?s.permuted(w[i]):w[i]->w8_scales_data());
        native_launch(s.dq,{native_arg(g.W[i]),native_arg(w[i]->data()),native_arg(s.eye->data()),
                 native_arg(nk),native_arg(tk),native_arg(i==2?part:0)},8);
    }
    if(part)check(xpu_wait(s.stream_cdnn));
    // Reserve [36,44) MiB for WO. The 3 QKV outputs occupy [24,36).
    s.next_generation=0;
    if(s.stream_cdnn && wo && wo->v7_wave60() && wo->info().device==d &&
       wo->info().k==2048 && wo->info().n==4096){
        int nk=(64<<16)|128,tk=(64<<16)|1;
        void *dst=(void*)addr(36);
        native_launch_stream(s.k_dq_pair,{native_arg(dst),native_arg(wo->data()),native_arg(s.w8_pair_lut->data()),
                         native_arg(nk),native_arg(tk),native_arg(zero)},16,s.stream_cdnn);
        s.next_generation=wo->generation();
    }
    void *gd=s.descriptor(g);
    native_launch(s.gemm,{native_arg(gd),native_arg(m)},8);
    // Reuse QKV weight scratch once the GEMM has consumed it. K and Q
    // keep the 32-head block stride expected by the common FA kernel.
    PPRopeKVF16DescHost r{};
    r.Q_in=g.Y[0];r.K_in=g.Y[1];r.V_in=g.Y[2];r.cos_tab=(uintptr_t)s.ct->data();r.sin_tab=(uintptr_t)s.st->data();
    r.Q_hmd=addr(0);r.K_hsd=addr(4);r.V_htd=addr(8);r.V_cache=(uintptr_t)vc;
    r.M=m;r.S_cap=512;r.ld_qkv=2048;
    void *rd=s.descriptor(r);
    native_launch(s.rope,{native_arg(rd)},8);
    native_launch(s.convert,{native_arg(kc),native_arg(r.K_hsd),native_arg(zero),native_arg(zero),native_arg(m),native_arg(two)},16);
    PPFlashAttnDescHost f{};
    f.Q_hmd=r.Q_hmd;f.K_hsd=r.K_hsd;f.V_htd=r.V_htd;f.O_out=(uintptr_t)out;f.P_scratch=addr(10);
    f.exp_ktbl=(uintptr_t)s.ek->data();f.exp_btbl=(uintptr_t)s.eb->data();
    f.diag_mask=(uintptr_t)s.mask->data();f.ones_i16=(uintptr_t)s.ones->data();
    f.M=m;f.H=16;f.S_cap=512;f.attn_scale=scale;
    void *fd=s.descriptor(f);
    native_launch(s.fa,{native_arg(fd)},8);
    check(xpu_wait());
    if(s.next_generation)check(xpu_wait(s.stream_cdnn));
    m1_note_sdnn_clobber(d);m1_note_kv_invalidation(d);
}

void tp_pp_prefill_execute(TPV7Prefill & pp0, TPV7Prefill & pp1, TPPPrefillRunSpec & spec) {
    const int M = spec.M, n_layers = spec.n_layers;
    require((M == 128 || M == 256 || M == 512) && n_layers > 0 && n_layers <= 64);
    require(spec.pos0 == 0 && spec.slot0 == 0);
    require(spec.embd_f32[0] && spec.embd_f32[1] && spec.layers[0] && spec.layers[1]);

    TPV7Prefill::Impl * ws[2] = { pp0.impl_, pp1.impl_ };
    // Decode and generic Flash can leave too little contiguous L3 for the
    // full prefill workspace. Both descriptor generation and execution must
    // use the same allocation, even if the shared L3 pool moved or shrank.
    constexpr size_t workspace_bytes = 14ULL << 20;
    char * workspace[2];
    for (int d = 0; d < 2; ++d) {
        auto & s = *ws[d];
        s.ensure_full(d);
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if (s.l3->reserve(workspace_bytes)) {
            workspace[d] = static_cast<char *>(s.l3->pointer);
        } else {
            select(d);
            native_reserve(s.prefill_hbm, d, workspace_bytes);
            workspace[d] = static_cast<char *>(s.prefill_hbm->data());
            if (kunlun::device_config().trace >= 1) {
                std::fprintf(stderr, "KUNLUN TP prefill PD%d: workspace=HBM bytes=%zu M=%d\n", d, workspace_bytes, M);
            }
        }
    }

    const bool dn256 = (M > 256);
    constexpr int cd_q = 18, cd_k = 3, cd_wo = 16;
    const int cd_g  = M == 512 ? 24 : 23;
    const int cd_dn = M == 512 ? 19 : 18;
    const bool ovl_p2p  = true;
    const bool fp16_p2p = true;
    const bool dn_k2    = (M > 256) && fp16_p2p;
    const bool prof = (kunlun::device_config().trace >= 2);

    // Fast signature check avoids rebuilding & memcmp-ing 131 KB of descriptors on steady-state calls!
    const unsigned desc_flags = (dn256 ? 1u : 0u) | (fp16_p2p ? 2u : 0u) | (dn_k2 ? 4u : 0u);
    for (int d = 0; d < 2; ++d) {
        auto & s = *ws[d];
        TPV7Prefill::Impl::HDescKey key{};
        key.workspace = workspace[d];
        key.M = M; key.n_layers = n_layers; key.flags = desc_flags; key.attn_scale = spec.attn_scale;
        for (int l = 0; l < n_layers; ++l) {
            const auto & L = spec.layers[d][l];
            key.sig[l * 8] = (uintptr_t)L.v_cache ^ ((uint64_t)L.attn_only << 62) ^ ((uint64_t)L.swap_glu << 61);
            int j = 1;
            for (auto * w : {L.wq, L.wk, L.wv, L.wwo, L.wg, L.wu, L.wd}) {
                key.sig[l * 8 + j++] = w ? w->generation() : 0;
            }
        }
        if (s.has_hkey && s.last_hkey == key) continue;
        if (kunlun::device_config().trace) {
            int gu4 = 0, dn4 = 0;
            for (int l = 0; l < n_layers; ++l) {
                const auto & L = spec.layers[d][l];
                gu4 += !L.attn_only && L.wg && L.wg->split_pp4();
                dn4 += !L.attn_only && L.wd && L.wd->split_pp4();
            }
            std::fprintf(stderr, "KUNLUN TP prefill PD%d M=%d PP4 GU=%d Down=%d\n", d, M, gu4, dn4);
        }
        std::lock_guard<std::recursive_mutex> descriptor_lock(mutex);
        select(d);
        s.resident = false;
        for (int l = 0; l < n_layers; ++l) {
            const auto & L = spec.layers[d][l];
            if (!L.attn_only && L.wg && L.wg->split_pp4()) s.resident = true;
        }
        if (s.resident) {
            try {
                for (int l = 0; l < n_layers; ++l) {
                    const auto & L = spec.layers[d][l];
                    size_t bytes = 32ULL << 20;
                    if (!L.attn_only && !L.wg->split_pp4()) bytes += 2ULL * 5632 * 4096;
                    if (!L.attn_only && !L.wd->split_pp4()) bytes += 4096ULL * 5568;
                    auto & entry = s.packed[l];
                    if (entry.size < bytes) {
                        entry.bytes.reset(new Buffer(d, bytes));
                        entry.size = bytes;
                        std::memset(entry.gen, 0, sizeof(entry.gen));
                    }
                }
            } catch (const std::runtime_error & e) {
                if (std::strcmp(e.what(), "Kunlun insufficient HBM")) throw;
                for (auto & entry : s.packed) entry = {};
                s.resident = false;
            }
            if (kunlun::device_config().trace) std::fprintf(stderr, "KUNLUN PP4 prefill PD%d cached=%d\n", d, int(s.resident));
        }
        char * l3c = workspace[d];
        auto l3p = [&](size_t off) -> uint64_t { return (uint64_t)(uintptr_t)(l3c + off); };
        const uint64_t l3_xq8    = l3p(0);
        const uint64_t l3_q      = l3p(2ULL << 20);
        const uint64_t l3_k      = l3p(6ULL << 20);
        const uint64_t l3_v      = l3p(10ULL << 20);
        const uint64_t l3_fa_o   = l3p(2ULL << 20);
        const uint64_t l3_fa_p   = l3p(6ULL << 20);
        const uint64_t l3_wo_q8  = l3p(0);
        const uint64_t l3_gu_out = l3p(2883584ULL); // 2.75 MiB..13.50 MiB
        const uint64_t l3_ffn_q8 = l3p(0);          // 0..2.72 MiB
        const uint64_t l3_dn0    = l3p(3ULL << 20); // 3.00 MiB..7.00 MiB (FP16) or 3..11 MiB (FP32)
        const uint64_t l3_dn1    = l3p(7ULL << 20); // 7.00 MiB..11.00 MiB (FP16)
        const uint64_t as_ptr    = (uint64_t)(uintptr_t)s.f_as->data();
        const uint64_t wq_ptr    = (uint64_t)(uintptr_t)s.f_wqkv->data();
        const uint64_t wk_ptr    = wq_ptr + (8ULL << 20);
        const uint64_t wv_ptr    = wq_ptr + (16ULL << 20);
        const uint64_t wwo_ptr   = (uint64_t)(uintptr_t)s.f_wwo->data();
        const uint64_t wg_ptr    = (uint64_t)(uintptr_t)s.f_wg->data();
        const uint64_t wu_ptr    = (uint64_t)(uintptr_t)s.f_wu->data();
        const uint64_t wdn_ptr   = (uint64_t)(uintptr_t)s.f_wdn->data();
        const uint64_t local_ptr = (uint64_t)(uintptr_t)s.f_local->data();
        const uint64_t dn1_ptr   = (uint64_t)(uintptr_t)s.f_dn1->data();
        const uint64_t qhmd_ptr  = (uint64_t)(uintptr_t)s.f_qhmd->data();
        const uint64_t khsd_ptr  = (uint64_t)(uintptr_t)s.f_khsd->data();
        const uint64_t vhtd_ptr  = l3p(0); // 0..2 MiB in L3 SRAM (free during RoPE & FA!)

        std::vector<unsigned char> hdescs((size_t)n_layers * 8 * 256, 0);
        for (int l = 0; l < n_layers; ++l) {
            const auto & L = spec.layers[d][l];
            require(L.wq && L.wk && L.wv && L.wwo &&
                    L.wq->v7_wave60() && L.wk->v7_wave60() && L.wv->v7_wave60() && L.wwo->v7_wave60());
            unsigned char * base = hdescs.data() + (size_t)l * 8 * 256;

            auto & cache = s.packed[l];
            size_t used = 0;
            auto matrix = [&](int idx, const CommonQ4Weight * w, uint64_t fallback, bool neox = false) -> uint64_t {
                if (!s.resident) return fallback;
                const auto info = w->info();
                const bool gu = info.n == 5504;
                const int np = gu ? 5632 : info.n;
                const int tile = info.k == 5504 ? 1856 : 2048;
                const int pad = info.k == 5504 ? 5568 : info.k;
                void * dst = (char *)cache.bytes->data() + used;
                used += (size_t)np * pad;
                require(used <= cache.size);
                if (cache.gen[idx] != w->generation() || cache.address[idx] != dst) {
                    const int nk = ((np / 64) << 16) | (info.k / 16) | int(gu);
                    const int tk = (neox ? (int)(1u << 31) : 0) | ((tile / 32) << 16) | (pad / tile);
                    const int wr = 0;
                    native_launch(s.dq, {native_arg(dst), native_arg(w->data()), native_arg(s.eye->data()),
                        native_arg(nk), native_arg(tk), native_arg(wr)}, 8);
                    cache.gen[idx] = w->generation();
                    cache.address[idx] = dst;
                }
                return (uintptr_t)dst;
            };

            // 0: QKV GEMM (nmat=3)
            W8PPGemmDescHost qkv{};
            qkv.Y[0] = l3_q; qkv.Y[1] = l3_k; qkv.Y[2] = l3_v;
            qkv.X = l3_xq8; qkv.act_s = as_ptr; qkv.tags = (uint64_t)(uintptr_t)s.tags->data();
            qkv.W[0] = matrix(0, L.wq, wq_ptr, true);
            qkv.W[1] = matrix(1, L.wk, wk_ptr, true);
            qkv.W[2] = matrix(2, L.wv, wv_ptr);
            qkv.ws[0] = (uint64_t)(uintptr_t)s.permuted(L.wq);
            qkv.ws[1] = (uint64_t)(uintptr_t)s.permuted(L.wk);
            qkv.ws[2] = (uint64_t)(uintptr_t)L.wv->w8_scales_data();
            qkv.M = M; qkv.N = 2048; qkv.K_sub = 4096; qkv.k_tile = 2048;
            qkv.k_off = 0; qkv.k_stride_x = 4096; qkv.kt_start = 0; qkv.w_tile_stride_kt = 2;
            qkv.ldy = 2048; qkv.nmat = 3;
            std::memcpy(base + 0 * 256, &qkv, sizeof(qkv));

            // 1: RoPE + V_cache
            PPRopeKVF16DescHost rp{};
            rp.Q_in = l3_q; rp.K_in = l3_k; rp.V_in = l3_v;
            rp.cos_tab = (uint64_t)(uintptr_t)s.ct->data();
            rp.sin_tab = (uint64_t)(uintptr_t)s.st->data();
            rp.Q_hmd = qhmd_ptr; rp.K_hsd = khsd_ptr; rp.V_htd = vhtd_ptr;
            rp.K_cache = 0ULL; rp.V_cache = (uint64_t)(uintptr_t)L.v_cache;
            rp.M = M; rp.S_cap = 512; rp.pos0 = 0; rp.slot0 = 0; rp.ld_qkv = 2048;
            std::memcpy(base + 1 * 256, &rp, sizeof(rp));

            // 2: Flash Attention (H=16)
            PPFlashAttnDescHost fa{};
            fa.Q_hmd = qhmd_ptr; fa.K_hsd = khsd_ptr; fa.V_htd = vhtd_ptr;
            fa.O_out = l3_fa_o; fa.P_scratch = l3_fa_p;
            fa.exp_ktbl = (uint64_t)(uintptr_t)s.ek->data();
            fa.exp_btbl = (uint64_t)(uintptr_t)s.eb->data();
            fa.diag_mask = (uint64_t)(uintptr_t)s.mask->data();
            fa.ones_i16 = (uint64_t)(uintptr_t)s.ones->data();
            fa.H = 16; fa.M = M; fa.pos0 = 0; fa.S_cap = 512; fa.attn_scale = spec.attn_scale;
            std::memcpy(base + 2 * 256, &fa, sizeof(fa));

            // 3: WO GEMM (4096x2048) — FP16 partial when followed by FFN!
            const bool wo_fp16 = fp16_p2p && !L.attn_only;
            W8PPGemmDescHost wo{};
            wo.Y[0] = local_ptr; wo.X = l3_wo_q8; wo.W[0] = matrix(3, L.wwo, wwo_ptr);
            wo.act_s = as_ptr; wo.ws[0] = (uint64_t)(uintptr_t)L.wwo->w8_scales_data();
            wo.tags = (uint64_t)(uintptr_t)s.tags->data();
            wo.M = M; wo.N = 4096; wo.K_sub = 2048; wo.k_tile = 2048;
            wo.k_off = 0; wo.k_stride_x = 2048; wo.kt_start = 0; wo.w_tile_stride_kt = 1;
            wo.ldy = wo_fp16 ? -4096 : 4096; wo.nmat = 1;
            std::memcpy(base + 3 * 256, &wo, sizeof(wo));

            if (!L.attn_only) {
                require(L.wg && L.wu && L.wd && L.wg->v7_wave60() && L.wu->v7_wave60() && L.wd->v7_wave60());
                const CommonQ4Weight * w_gate = L.swap_glu ? L.wu : L.wg;
                const CommonQ4Weight * w_up   = L.swap_glu ? L.wg : L.wu;
                // 4: GU + SwiGLU (5504->5632 x 4096)
                W8PPGuDescHost gu{};
                const auto * g4 = w_gate->split_pp4();
                const auto * u4 = w_up->split_pp4();
                const auto * d4 = L.wd->split_pp4();
                require(bool(g4) == bool(u4));
                gu.Y = l3_gu_out; gu.X = l3_xq8;
                gu.W_g = g4 ? (uintptr_t)g4->data() : matrix(4, w_gate, wg_ptr);
                gu.W_u = u4 ? (uintptr_t)u4->data() : matrix(5, w_up, wu_ptr);
                gu.act_s = as_ptr;
                gu.ws_g = (uintptr_t)(g4 ? g4->w8_scales_data() : w_gate->v7_ws_cl_data());
                gu.ws_u = (uintptr_t)(u4 ? u4->w8_scales_data() : w_up->v7_ws_cl_data());
                gu.sig_ktbl = (uint64_t)(uintptr_t)s.kt->data();
                gu.sig_btbl = (uint64_t)(uintptr_t)s.bt->data();
                gu.tags = (uint64_t)(uintptr_t)s.tags->data();
                gu.M = M; gu.N = 5632; gu.K = 4096; gu.ldy = 5504; gu.load_lut = 1;
                std::memcpy(base + 4 * 256, &gu, sizeof(gu));

                // 5 (+ 6): Down GEMM (4096 x 5504 -> pad 5568, k_tile 1856, n_k 3)
                const bool use_k2  = dn_k2 && (l + 1 < n_layers);
                const bool dn_fp16 = fp16_p2p && (l + 1 < n_layers) && (M <= 256 || dn256 || use_k2);
                W8PPGemmDescHost dn0{};
                dn0.X = l3_ffn_q8; dn0.W[0] = d4 ? (uintptr_t)d4->data() : matrix(6, L.wd, wdn_ptr); dn0.act_s = as_ptr;
                dn0.ws[0] = (uintptr_t)(d4 ? d4 : L.wd)->w8_scales_data();
                dn0.tags = (uint64_t)(uintptr_t)s.tags->data();
                dn0.N = 4096; dn0.k_tile = 1856; dn0.k_stride_x = 5568; dn0.w_tile_stride_kt = 3;
                dn0.ldy = dn_fp16 ? -4096 : 4096; dn0.nmat = 1;
                if (M <= 256) {
                    dn0.Y[0] = local_ptr; dn0.M = M; dn0.K_sub = 5568; dn0.k_off = 0; dn0.kt_start = 0;
                    std::memcpy(base + 5 * 256, &dn0, sizeof(dn0));
                } else if (use_k2) {
                    dn0.Y[0] = l3_dn0; dn0.M = M; dn0.K_sub = 3712; dn0.k_off = 0; dn0.kt_start = 0;
                    W8PPGemmDescHost dn1 = dn0;
                    dn1.Y[0] = l3_dn1; dn1.K_sub = 1856; dn1.k_off = 3712; dn1.kt_start = 2;
                    std::memcpy(base + 5 * 256, &dn0, sizeof(dn0));
                    std::memcpy(base + 6 * 256, &dn1, sizeof(dn1));
                } else if (!dn256) {
                    dn0.Y[0] = l3_dn0; dn0.M = M; dn0.K_sub = 3712; dn0.k_off = 0; dn0.kt_start = 0;
                    W8PPGemmDescHost dn1 = dn0;
                    dn1.Y[0] = dn1_ptr; dn1.K_sub = 1856; dn1.k_off = 3712; dn1.kt_start = 2;
                    std::memcpy(base + 5 * 256, &dn0, sizeof(dn0));
                    std::memcpy(base + 6 * 256, &dn1, sizeof(dn1));
                } else {
                    dn0.Y[0] = local_ptr; dn0.M = 256; dn0.K_sub = 5568; dn0.k_off = 0; dn0.kt_start = 0;
                    W8PPGemmDescHost dn1 = dn0;
                    dn1.Y[0] = local_ptr + 256ULL * 4096ULL * (dn_fp16 ? 2ULL : 4ULL);
                    dn1.X = l3_ffn_q8 + 256ULL * 5568ULL;
                    dn1.act_s = as_ptr + 256ULL * 4ULL;
                    std::memcpy(base + 5 * 256, &dn0, sizeof(dn0));
                    std::memcpy(base + 6 * 256, &dn1, sizeof(dn1));
                }
            }
        }
        if (s.last_hdescs.size() != hdescs.size() || std::memcmp(s.last_hdescs.data(), hdescs.data(), hdescs.size()) != 0) {
            check(xpu_memcpy(s.f_descs->data(), hdescs.data(), hdescs.size(), XPU_HOST_TO_DEVICE));
            check(xpu_wait());
            s.last_hdescs = std::move(hdescs);
        }
        if (s.resident) check(xpu_wait());
        s.last_hkey = key;
        s.has_hkey = true;
    }

    const size_t p2p_bytes     = (size_t)M * 4096ULL * 4ULL;
    const size_t p2p_bytes_f16 = (size_t)M * 4096ULL * 2ULL;
    void * local_bufs[2] = { ws[0]->f_local->data(), ws[1]->f_local->data() };
    void * peer_bufs[2]  = { ws[0]->f_peer->data(),  ws[1]->f_peer->data()  };

    std::atomic<int> b0{0}, b1{0};
    auto barrier = [&](int d, int step) {
        if (d == 0) {
            b0.store(step, std::memory_order_release);
            while (b1.load(std::memory_order_acquire) < step) {}
        } else {
            b1.store(step, std::memory_order_release);
            while (b0.load(std::memory_order_acquire) < step) {}
        }
    };

    double pt[16]{};
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };

    auto run_pd = [&](int d) {
        auto & s = *ws[d];
        check(xpu_set_device(d));
        char * l3c = workspace[d];
        void * l3_xq8    = l3c;
        void * l3_fa_o   = l3c + (2ULL << 20);
        void * l3_wo_q8  = l3c;
        void * l3_gu_out = l3c + 2883584ULL;
        void * l3_ffn_q8 = l3c;
        void * l3_dn0    = l3c + (3ULL << 20);
        void * l3_dn1    = l3c + (7ULL << 20);
        void * as_ptr    = s.f_as->data();
        void * ss_ptr    = (char *)as_ptr + 4096;
        void * wq_ptr    = s.f_wqkv->data();
        void * wk_ptr    = (char *)wq_ptr + (8ULL << 20);
        void * wv_ptr    = (char *)wq_ptr + (16ULL << 20);
        void * wwo_ptr   = s.f_wwo->data();
        void * wg_ptr    = s.f_wg->data();
        void * wu_ptr    = s.f_wu->data();
        void * wdn_ptr   = s.f_wdn->data();
        void * res_ptr   = s.f_res->data();
        void * local_ptr = s.f_local->data();
        void * peer_ptr  = s.f_peer->data();
        void * dn1_ptr   = s.f_dn1->data();
        void * khsd_ptr  = s.f_khsd->data();
        const void * p1_ord = (d == 0) ? local_ptr : peer_ptr;
        const void * p2_ord = (d == 0) ? peer_ptr  : local_ptr;
        const void * nil = nullptr;
        const int zero = 0, one = 1, two = 2, three = 3, four = 4, k4k = 4096, k2k = 2048, k5504 = 5504, k5568 = 5568;
        const float zeps = 0.0f;

        auto dq_sdnn = [&](void * dst, const CommonQ4Weight * w, int np, int k, int tile, int pad, bool neox, bool contig_cl, int w0, int w1) {
            if (s.resident) return;
            const int nk = ((np / 64) << 16) | (k / 16) | (contig_cl ? 1 : 0);
            const int tk = (neox ? (int)(1u << 31) : 0) | ((tile / 32) << 16) | (pad / tile);
            const int wr = (w0 << 16) | w1;
            native_launch(s.dq, {native_arg(dst), native_arg(w->data()), native_arg(s.eye->data()),
                native_arg(nk), native_arg(tk), native_arg(wr)}, 8);
        };
        auto dq_cdnn = [&](void * dst, const CommonQ4Weight * w, int np, int k, int tile, int pad, bool neox, bool contig_cl, int w0, int w1) {
            if (s.resident) return;
            const int nk = ((np / 64) << 16) | (k / 16) | (contig_cl ? 1 : 0);
            const int tk = (neox ? (int)(1u << 31) : 0) | ((tile / 32) << 16) | (pad / tile);
            const int wr = (w0 << 16) | w1;
            native_launch_stream(s.k_dq_pair, {native_arg(dst), native_arg(w->data()), native_arg(s.w8_pair_lut->data()),
                native_arg(nk), native_arg(tk), native_arg(wr)}, 16, s.stream_cdnn);
        };

        auto wait_cdnn_to_sdnn = [&](int) {
            check(xpu_wait(s.stream_cdnn));
        };

        int bstep = 0;
        double tp = (prof && d == 0) ? now_ms() : 0.0;
        auto pmark = [&](int slot) {
            if (!prof || d != 0) return;
            check(xpu_wait());
            double t1 = now_ms();
            pt[slot] += (t1 - tp);
            tp = t1;
        };

        for (int l = 0; l < n_layers; ++l) {
            const auto & L = spec.layers[d][l];
            char * dbase = (char *)s.f_descs->data() + (size_t)l * 8 * 256;
            void * d_qkv = dbase + 0 * 256;
            void * d_rp  = dbase + 1 * 256;
            void * d_fa  = dbase + 2 * 256;
            void * d_wo  = dbase + 3 * 256;
            void * d_gu  = dbase + 4 * 256;
            void * d_dn0 = dbase + 5 * 256;
            void * d_dn1 = dbase + 6 * 256;

            // 1. Attn Add + RMSNorm + Quant(4k) -> l3_xq8 (on l==0, overlap embd on stream_cdnn || dq_sdnn(QKV[0])!)
            const bool async_embd = (l == 0 && spec.embd_kern[d] && spec.embd_w[d] && spec.embd_ids[d]);
            if (async_embd) {
                require(common_q4_get_rows_async(
                    *spec.embd_kern[d], d, const_cast<void *>(spec.embd_f32[d]), spec.embd_bytes,
                    *spec.embd_w[d], spec.embd_ids[d], spec.embd_ids_bytes, M, s.stream_cdnn));
            }
            if (l == 0 || !ovl_p2p) {
                const int q_start = (l > 0) ? cd_q : 0;
                const int k_start = (l > 0) ? cd_k : 0;
                if (q_start < 18) dq_sdnn(wq_ptr, L.wq, 2048, 4096, 2048, 4096, true,  false, q_start, 0);
                if (k_start < 18) dq_sdnn(wk_ptr, L.wk, 2048, 4096, 2048, 4096, true,  false, k_start, 0);
                dq_sdnn(wv_ptr, L.wv, 2048, 4096, 2048, 4096, false, false, 0, 0);
            }
            if (async_embd) wait_cdnn_to_sdnn(4);
            {
                const void * r_in = (l == 0) ? spec.embd_f32[d] : res_ptr;
                const void * p1   = (l == 0) ? nullptr : p1_ord;
                const void * p2   = (l == 0) ? nullptr : p2_ord;
                void * r_out      = (l == 0) ? nullptr : res_ptr;
                const int r1_mode = (l > 0 && fp16_p2p && (M <= 256 || dn256 || dn_k2)) ? three : one;
                native_launch(s.quant, {
                    native_arg(l3_xq8), native_arg(as_ptr), native_arg(r_out), native_arg(nil),
                    native_arg(r_in), native_arg(p1), native_arg(p2), native_arg(nil), native_arg(L.attn_norm_w),
                    native_arg(ss_ptr), native_arg(M), native_arg(k4k), native_arg(k4k), native_arg(k4k), native_arg(k4k),
                    native_arg(L.attn_eps), native_arg(r1_mode)
                }, 8);
            }
            pmark(0); // rms1+dq_qkv_sd
            if (!s.resident && l > 0 && (cd_q > 0 || cd_k > 0)) wait_cdnn_to_sdnn(0);
            if (prof && d == 0) { double t1 = now_ms(); pt[1] += (t1 - tp); tp = t1; } // wait_qkv_cd

            // 2+3. Launch WO[l] prefix on CDNN || QKV[l] + RoPE[l] + FA[l] + Quant(O) + SDNN WO[l] suffix back-to-back with ZERO host sync bubble!
            if (cd_wo > 0) dq_cdnn(wwo_ptr, L.wwo, 4096, 2048, 2048, 2048, false, false, 0, cd_wo < 18 ? cd_wo : 0);
            native_launch(s.gemm, {native_arg(d_qkv), native_arg(M)}, 8);
            pmark(2); // qkv
            native_launch(s.rope, {native_arg(d_rp)}, 8);
            pmark(3); // rope
            native_launch(s.fa, {native_arg(d_fa)}, 8);
            pmark(5); // fa
            native_launch(s.quant, {
                native_arg(l3_wo_q8), native_arg(as_ptr), native_arg(nil), native_arg(nil),
                native_arg(l3_fa_o), native_arg(nil), native_arg(nil), native_arg(nil), native_arg(nil),
                native_arg(ss_ptr), native_arg(M), native_arg(k2k), native_arg(k2k), native_arg(k2k), native_arg(k2k),
                native_arg(zeps), native_arg(zero)
            }, 8);
            if (cd_wo < 18) dq_sdnn(wwo_ptr, L.wwo, 4096, 2048, 2048, 2048, false, false, cd_wo, 0);
            pmark(4); // q_o + dq_wo_sd
            if (!s.resident && cd_wo > 0) wait_cdnn_to_sdnn(1);
            if (prof && d == 0) { double t1 = now_ms(); pt[14] += (t1 - tp); tp = t1; } // wait_wo_cd

            // Launch W_g[l] prefix on CDNN || WO[l] + (dq_sdnn(W_g,W_u) || P2P1) + FFN_RMS on SDNN!
            const CommonQ4Weight * w_gate = (!L.attn_only) ? (L.swap_glu ? L.wu : L.wg) : nullptr;
            const CommonQ4Weight * w_up   = (!L.attn_only) ? (L.swap_glu ? L.wg : L.wu) : nullptr;
            const bool gu4 = w_gate && w_gate->split_pp4();
            const bool dn4 = !L.attn_only && L.wd->split_pp4();
            if (!L.attn_only && !gu4 && cd_g > 0) {
                dq_cdnn(wg_ptr, w_gate, 5632, 4096, 2048, 4096, false, true, 0, cd_g < 47 ? cd_g : 0);
            }
            native_launch(s.gemm, {native_arg(d_wo), native_arg(M)}, 8);
            check(xpu_wait());
            pmark(6); // wo

            // RoPE[l] is guaranteed finished now; khsd_ptr is untouched until RoPE[l+1]!
            // Queue K_cache neox2norm on stream_cdnn (behind W_g[l] for l<31, or overlapped with P2P1 for attn_only)!
            native_launch_stream(s.convert, {
                native_arg(L.k_cache), native_arg(khsd_ptr), native_arg(zero), native_arg(zero), native_arg(M), native_arg(two)
            }, 16, s.stream_cdnn);

            // 4. Full-duplex P2P #1 (WO AllReduce) OVERLAPPED with SDNN W_g/W_u dequant!
            const size_t p2p1_sz = (fp16_p2p && !L.attn_only) ? p2p_bytes_f16 : p2p_bytes;
            barrier(d, ++bstep);
            if (!L.attn_only && !gu4 && ovl_p2p) {
                if (cd_g < 47) dq_sdnn(wg_ptr, w_gate, 5632, 4096, 2048, 4096, false, true, cd_g, 0);
                dq_sdnn(wu_ptr, w_up, 5632, 4096, 2048, 4096, false, true, 0, 0);
            }
            if (d == 0) check(xpu_memcpy_peer(0, peer_bufs[0], 1, local_bufs[1], p2p1_sz));
            else        check(xpu_memcpy_peer(1, peer_bufs[1], 0, local_bufs[0], p2p1_sz));
            barrier(d, ++bstep);
            if (prof && d == 0) { double t1 = now_ms(); pt[7] += (t1 - tp); tp = t1; } // p2p1

            if (L.attn_only) {
                wait_cdnn_to_sdnn(1);
                spec.tail_wo_local[d] = local_ptr;
                spec.tail_wo_peer[d]  = peer_ptr;
                spec.tail_res[d]      = (l == 0) ? (void *)spec.embd_f32[d] : res_ptr;
                break;
            }

            // 5. FFN Add + RMSNorm + Quant(4k) -> res_buf, l3_xq8 (queued behind dq_sdnn(W_g,W_u)!)
            if (!gu4 && !ovl_p2p) {
                if (cd_g < 47) dq_sdnn(wg_ptr, w_gate, 5632, 4096, 2048, 4096, false, true, cd_g, 0);
                dq_sdnn(wu_ptr, w_up, 5632, 4096, 2048, 4096, false, true, 0, 0);
            }
            {
                const void * r_in = (l == 0) ? spec.embd_f32[d] : res_ptr;
                const int r2_mode = fp16_p2p ? three : one;
                native_launch(s.quant, {
                    native_arg(l3_xq8), native_arg(as_ptr), native_arg(res_ptr), native_arg(nil),
                    native_arg(r_in), native_arg(p1_ord), native_arg(p2_ord), native_arg(nil), native_arg(L.ffn_norm_w),
                    native_arg(ss_ptr), native_arg(M), native_arg(k4k), native_arg(k4k), native_arg(k4k), native_arg(k4k),
                    native_arg(L.ffn_eps), native_arg(r2_mode)
                }, 8);
            }
            pmark(8); // dq_gu_sd+rms2
            wait_cdnn_to_sdnn(2);
            if (prof && d == 0) { double t1 = now_ms(); pt[9] += (t1 - tp); tp = t1; } // wait_gu_cd

            // 6. Launch W_down[l] prefix on CDNN || GU+SwiGLU[l] + Quant(FFN)[l] + SDNN W_down suffix!
            if (!dn4 && cd_dn > 0) dq_cdnn(wdn_ptr, L.wd, 4096, 5504, 1856, 5568, false, false, 0, cd_dn < 46 ? cd_dn : 0);
            native_launch(gu4 ? s.gu4 : s.gu, {native_arg(d_gu), native_arg(M)}, 8);
            native_launch(s.quant, {
                native_arg(l3_ffn_q8), native_arg(as_ptr), native_arg(nil), native_arg(nil),
                native_arg(l3_gu_out), native_arg(nil), native_arg(nil), native_arg(nil), native_arg(nil),
                native_arg(ss_ptr), native_arg(M), native_arg(k5504), native_arg(k5568), native_arg(k5504), native_arg(k5504),
                native_arg(zeps), native_arg(zero)
            }, 8);
            pmark(10); // gu+qffn
            if (!dn4 && cd_dn < 46) dq_sdnn(wdn_ptr, L.wd, 4096, 5504, 1856, 5568, false, false, cd_dn, 0);
            pmark(11); // dq_dn_sd
            if (!s.resident && !dn4 && cd_dn > 0) wait_cdnn_to_sdnn(3);
            if (prof && d == 0) { double t1 = now_ms(); pt[15] += (t1 - tp); tp = t1; } // wait_dn_cd

            // 7. Launch Q[l+1] (+ K[l+1] prefix) on CDNN || Down[l] on SDNN!
            if (l + 1 < n_layers) {
                const auto & LN = spec.layers[d][l + 1];
                if (cd_q > 0) dq_cdnn(wq_ptr, LN.wq, 2048, 4096, 2048, 4096, true, false, 0, cd_q < 18 ? cd_q : 0);
                if (cd_k > 0) dq_cdnn(wk_ptr, LN.wk, 2048, 4096, 2048, 4096, true, false, 0, cd_k < 18 ? cd_k : 0);
            }
            if (M <= 256) {
                native_launch(dn4 ? s.gemm4 : s.gemm, {native_arg(d_dn0), native_arg(M)}, 8);
            } else if (dn_k2 && (l + 1 < n_layers)) {
                native_launch(dn4 ? s.gemm4 : s.gemm, {native_arg(d_dn0), native_arg(M)}, 8);
                native_launch(dn4 ? s.gemm4 : s.gemm, {native_arg(d_dn1), native_arg(M)}, 8);
                native_launch(s.quant, {
                    native_arg(nil), native_arg(nil), native_arg(local_ptr), native_arg(nil),
                    native_arg(l3_dn0), native_arg(l3_dn1), native_arg(nil), native_arg(nil), native_arg(nil),
                    native_arg(ss_ptr), native_arg(M), native_arg(k4k), native_arg(k4k), native_arg(k4k), native_arg(k4k),
                    native_arg(zeps), native_arg(four)
                }, 8);
            } else if (!dn256) {
                native_launch(dn4 ? s.gemm4 : s.gemm, {native_arg(d_dn0), native_arg(M)}, 8);
                native_launch(dn4 ? s.gemm4 : s.gemm, {native_arg(d_dn1), native_arg(M)}, 8);
                const int elems = M * 4096;
                native_launch(s.ew_add, {
                    native_arg(local_ptr), native_arg(l3_dn0), native_arg(dn1_ptr),
                    native_arg(elems), native_arg(k4k), native_arg(elems), native_arg(zero), native_arg(zeps)
                }, 16);
            } else {
                const int m256 = 256;
                native_launch(dn4 ? s.gemm4 : s.gemm, {native_arg(d_dn0), native_arg(m256)}, 8);
                native_launch(dn4 ? s.gemm4 : s.gemm, {native_arg(d_dn1), native_arg(m256)}, 8);
            }
            check(xpu_wait());
            pmark(12); // dn

            // 8. Full-duplex P2P #2 (Down AllReduce) OVERLAPPED with SDNN Q+K+V[l+1] dequant!
            const size_t p2p2_sz = (fp16_p2p && (l + 1 < n_layers) && (M <= 256 || dn256 || dn_k2)) ? p2p_bytes_f16 : p2p_bytes;
            barrier(d, ++bstep);
            if (l + 1 < n_layers && ovl_p2p) {
                const auto & LN = spec.layers[d][l + 1];
                if (cd_q < 18) dq_sdnn(wq_ptr, LN.wq, 2048, 4096, 2048, 4096, true,  false, cd_q, 0);
                if (cd_k < 18) dq_sdnn(wk_ptr, LN.wk, 2048, 4096, 2048, 4096, true,  false, cd_k, 0);
                dq_sdnn(wv_ptr, LN.wv, 2048, 4096, 2048, 4096, false, false, 0, 0);
            }
            if (d == 0) check(xpu_memcpy_peer(0, peer_bufs[0], 1, local_bufs[1], p2p2_sz));
            else        check(xpu_memcpy_peer(1, peer_bufs[1], 0, local_bufs[0], p2p2_sz));
            barrier(d, ++bstep);
            if (prof && d == 0) { double t1 = now_ms(); pt[13] += (t1 - tp); tp = t1; } // p2p2
        }

        // Epilogue (when last layer was full-M, e.g. evalppl!)
        if (!spec.layers[d][n_layers - 1].attn_only) {
            if (spec.final_norm_w[d] && spec.final_norm_out[d]) {
                native_launch(s.quant, {
                    native_arg(nil), native_arg(nil), native_arg(spec.last_res_out[d]), native_arg(spec.final_norm_out[d]),
                    native_arg(res_ptr), native_arg(p1_ord), native_arg(p2_ord), native_arg(nil), native_arg(spec.final_norm_w[d]),
                    native_arg(ss_ptr), native_arg(M), native_arg(k4k), native_arg(k4k), native_arg(k4k), native_arg(k4k),
                    native_arg(spec.final_eps), native_arg(two)
                }, 8);
            }
            check(xpu_wait());
            check(xpu_wait(s.stream_cdnn));
        }
        m1_note_sdnn_clobber(d);
        m1_note_kv_invalidation(d);
    };

    double t_all0 = prof ? now_ms() : 0.0;
    ws[1]->worker.run([&]() { run_pd(1); });
    run_pd(0);
    ws[1]->worker.join();
    if (prof) {
        double tot = now_ms() - t_all0;
        std::fprintf(stderr,
            "[TP_PP_PROF M=%d L=%d] tot=%.2fms (%.1f tok/s) | rms1=%.1f wqkv=%.1f qkv=%.1f rope=%.1f dqwo=%.1f wwo=%.1f fa=%.1f wo=%.1f p2p1=%.1f rms2=%.1f wgu=%.1f gu=%.1f dqdn=%.1f wdn=%.1f dn=%.1f p2p2=%.1f\n",
            M, n_layers, tot, M * 1000.0 / tot,
            pt[0], pt[1], pt[2], pt[3], pt[4], pt[14], pt[5], pt[6], pt[7], pt[8], pt[9], pt[10], pt[11], pt[15], pt[12], pt[13]);
    }
}

} // namespace kunlun
