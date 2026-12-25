static bool common_q4_get_rows_prepare(
    Kernel::Impl &parent, const CommonQ4Weight &weight, const CommonQ4Weight::Impl &wimpl,
    int id, void *output, size_t output_bytes, const int32_t *indices, size_t index_bytes, int rows,
    const void *&weights, const void *&scales, Kernel::Impl *&p)
{
    auto a=weight.info();
    if(a.abi_version!=1 || a.quant_type!=2 || a.layout!=1 || a.scale_order!=1 || !wimpl.ready || wimpl.pp_w8_ready || a.device!=id || id<0 || id>1 || a.k%64 || rows<1 || rows>512)return false;
    size_t ybytes=(size_t)rows*a.k*4, ibytes=(size_t)rows*4;
    if(!output || !indices || (uintptr_t)output%64 || (uintptr_t)indices%4 || output_bytes<ybytes || index_bytes<ibytes)return false;
    auto overlap=[](const void *a,size_t an,const void *b,size_t bn){auto x=(uintptr_t)a,y=(uintptr_t)b;require(x<=UINTPTR_MAX-an && y<=UINTPTR_MAX-bn);return x<y+bn && y<x+an;};
    if(overlap(output,ybytes,indices,ibytes) || overlap(output,ybytes,weight.data(),a.payload_bytes) || overlap(indices,ibytes,weight.data(),a.payload_bytes))return false;
    // The gather kernel reads the Micro32Bank/KMajor layout. V7 weights must be
    // converted back to that layout on first use; wave60/wave102 share this path.
    const void *legacy=common_legacy_storage(wimpl);
    const size_t legacy_bytes=common_q4::describe(a.k,a.n,common_q4::Layout::Micro32Bank,common_q4::ScaleOrder::KMajor).payload_bytes;
    if(overlap(output,ybytes,legacy,legacy_bytes) || overlap(indices,ibytes,legacy,legacy_bytes))return false;
    require(parent.id<0 || parent.id==id);parent.id=id;select(id);
    if(!parent.get_rows)parent.get_rows=new Kernel::Impl{};
    auto &k=*parent.get_rows;require(k.id<0 || k.id==id);
    load_kernel(k,"kunlun-get-rows",id);
    if(!k.scratch){k.scratch_size=256;k.scratch=allocate(id,k.scratch_size);require(k.scratch);}
    weights=legacy;scales=(const char*)legacy+a.scale_offset;p=&k;
    return true;
}

bool common_q4_get_rows(Kernel &kernel,int id,void *output,size_t output_bytes,const CommonQ4Weight &weight,const int32_t *indices,size_t index_bytes,int rows) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    const void *weights=nullptr,*scales=nullptr;Kernel::Impl *p=nullptr;
    if(!common_q4_get_rows_prepare(*kernel.impl_,weight,*weight.impl_,id,output,output_bytes,indices,index_bytes,rows,weights,scales,p))return false;
    auto a=weight.info();
    int chunk=rows>=128 && a.k%256==0?256:64;
    if(const char *mode=execution_option("KUNLUN_GET_ROWS_TILE")) {
        if(!std::strcmp(mode,"64"))chunk=64;
        else if(!std::strcmp(mode,"256") && a.k%256==0)chunk=256;
    }
    void *status=p->scratch;
    native_launch(*p,{native_arg(output),native_arg(weights),native_arg(scales),native_arg(indices),native_arg(status),native_arg(a.k),native_arg(a.kp),native_arg(a.np),native_arg(a.n),native_arg(rows),native_arg(chunk)},16);
    check(xpu_wait());
    int flags[64];check(copy(flags,status,sizeof(flags),device_to_host));check(xpu_wait());
    for(int flag:flags)if(flag)return false;
    return true;
}

bool common_q4_get_rows_async(Kernel &kernel,int id,void *output,size_t output_bytes,const CommonQ4Weight &weight,const int32_t *indices,size_t index_bytes,int rows,void *stream) {
    const void *weights=nullptr,*scales=nullptr;Kernel::Impl *p=nullptr;
    {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if(!common_q4_get_rows_prepare(*kernel.impl_,weight,*weight.impl_,id,output,output_bytes,indices,index_bytes,rows,weights,scales,p))return false;
    }
    check(xpu_set_device(id));
    const auto a=weight.info();
    if(!stream) {
        std::vector<int32_t> host((size_t)rows);
        check(copy(host.data(),indices,(size_t)rows*4,device_to_host));
        check(xpu_wait());
        for(int32_t index:host)if(index<0 || index>=a.n)return false;
    }
    void *status=p->scratch;
    int chunk=rows>=128 && a.k%256==0?256:64;
    if(stream) native_launch_stream(*p,{native_arg(output),native_arg(weights),native_arg(scales),native_arg(indices),native_arg(status),native_arg(a.k),native_arg(a.kp),native_arg(a.np),native_arg(a.n),native_arg(rows),native_arg(chunk)},16,(XPUStream)stream);
    else native_launch(*p,{native_arg(output),native_arg(weights),native_arg(scales),native_arg(indices),native_arg(status),native_arg(a.k),native_arg(a.kp),native_arg(a.np),native_arg(a.n),native_arg(rows),native_arg(chunk)},16);
    return true;
}

