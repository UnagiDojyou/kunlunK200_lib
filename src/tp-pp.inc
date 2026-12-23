// One instance per PD in the two-device graph executor.
struct TPV7Prefill::Impl {
    int id=-1;
    Kernel::Impl gemm{}, gu{}, quant{}, dq{};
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

    Kernel::Impl fa{},rope{},convert{};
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
        for(auto *k:{&k_dq_pair,&gemm,&gu,&quant,&dq,&fa,&rope,&convert}) if(k->code) xpu_free(k->code);
    }
    void init(int d) {
        std::lock_guard<std::recursive_mutex> guard(mutex);
        select(d); id=d;
        load_kernel(gemm,"kunlun-w8-pp-gemm",d,true);
        load_kernel(gu,"kunlun-w8-pp-gu-swiglu",d,true);
        load_kernel(quant,"kunlun-pp-rms-quant",d,true);
        load_kernel(dq,"kunlun-v7-wave60-dequant-ppw8",d,true);
        load_kernel(fa,"kunlun-pp-flash-attn",d,true);
        load_kernel(rope,"kunlun-tp-rope-kv-f16",d,true);
        load_kernel(convert,"kunlun-pp-neox-to-norm-f16",d,false);
        auto table=[&](const void *v,size_t bytes){
            std::unique_ptr<Buffer> p(new Buffer(d,bytes));
            check(xpu_memcpy(p->data(),v,bytes,XPU_HOST_TO_DEVICE));return p;
        };
        if(std::getenv("KUNLUN_TP_LOOKAHEAD")){
            ensure_pair_dq();
            check(xpu_stream_create(&stream_cdnn));
            for(int j=0;j<2 && pp_same_queue(d);++j){
                check(xpu_stream_destroy(stream_cdnn));
                check(xpu_stream_create(&stream_cdnn));
            }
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
        buf.reset(new Buffer(d,47ULL<<20));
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
    void *aq=base+(44<<20), *as=base+(47<<20)-4096, *nil=nullptr;
    const float eps=0;
    const int tail = (s.stream_cdnn && std::getenv("KUNLUN_TP_HYBRID")) ? (up?12:k==5504?6:0) : 0;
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
    void *aq=(void*)addr(44),*as=(void*)(addr(47)-4096),*nil=nullptr;
    int k=4096,zero=0,two=2;
    float eps=0.f;
    native_launch(s.quant,{native_arg(aq),native_arg(as),native_arg(nil),native_arg(nil),native_arg(x),
            native_arg(nil),native_arg(nil),native_arg(nil),native_arg(nil),native_arg(nil),
            native_arg(m),native_arg(k),native_arg(k),native_arg(k),native_arg(k),native_arg(eps),native_arg(zero)},8);
    const int part=(s.stream_cdnn && std::getenv("KUNLUN_TP_HYBRID")) ? 11 : 0;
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
