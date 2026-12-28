# Third-party components

The existing MIT license covers repository-authored source. Vendor SDK components have their own terms and are installed separately. The current tree does not include vendor SDK archives or shared libraries (historical upstream blobs remain only in Git history from base commit `5ead5bb10ab6d747e0f33b739826f111e42ec06a`).

## Tested KL1 XDNN

Kunlunxin XDNN for Ubuntu x86_64, package date 20220919. Set `XDNN` to its external directory, containing `include/` and `so/`.

| Component | Bytes | SHA256 |
|---|---:|---|
| Original `xdnn-ubuntu_x86_64.tar.gz` (20220919) | 16434613 | `d5ba7b20a1217dd78c7f438aec7ad74c83400c9b241f0b1f725b3037ed72a922` |
| `so/libxpuapi.so` | 60728800 | `e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5` |

This library exports the KL1 `xdnn::fc` and vintage INT8/INT16 entry points used by the original benchmarks. Do not silently substitute a different ABI.

## XRE and XTDK

The current library is tested with XRE 4.33.0 and native x86 XTDK 2.7.98.2. The XTDK archive name includes LLVM15, but the device compiler in this package reports clang 10.0.1; the kernel build uses that package's resource headers and builtins together.

* [XRE 4.33](https://klx-sdk-release-public.su.bcebos.com/xre/release/4.33.0.1/xre-ubuntu_2004_x86_64.tar.gz): SHA256 `fef220c80fae1a6cc5cb4df5509c345686e29820fac65a46686ad8eb7d8697f5`.
* [Native XTDK 2.7.98.2](https://klx-sdk-release-public.su.bcebos.com/xtdk_llvm15/release_paddle/2.7.98.2/xtdk-llvm15-ubuntu1604_x86_64.tar.gz).

The kernel module is built from the separate `UnagiDojyou/kunlunK200_Driver` repository with Ubuntu 26.04 compatibility changes. The DKMS module bundled in the XRE archive is not the validated driver. No SDK, model license, or vendor binary is relicensed under this repository's MIT license.
