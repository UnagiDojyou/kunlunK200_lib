# Hardware Precautions

The card is a Baidu Kunlun K200 (PCI `1d22:3684`, KL1, two dies, 8 GiB HBM each). Confirm the PCI ID before installing software; R200 and P800 are later architectures and are incompatible. See [glossary](glossary.md) for terminology.

## Power (EPS-12V)

- **Use an EPS-12V (CPU 8-pin) cable, never a GPU PCIe 8-pin cable.** EPS-12V is 4x12 V and 4xGND; PCIe 8-pin is 3x12 V and 5xGND with swapped rows relative to the latch. Forcing a GPU cable or using a keying-only adapter shorts 12 V to ground.
- Use a single-piece 8-pin EPS housing (split 4+4 CPU connectors often fail to seat inside the shrouded socket). Do not file the shroud.
- External 8-pin power is required for PCIe enumeration; the slot's 75 W feed alone will not bring the card up.
- If the card shares a PSU rail with a high-draw GPU, a 12 V sag at power-on can prevent enumeration.

## BIOS and Host OS Settings

- **Above 4G decoding:** Enable so the 64-bit PCIe BAR can be assigned (especially when another GPU is installed).
- **Secure Boot:** Disable, because `kunlun.ko` is an unsigned out-of-tree kernel module.
- **IOMMU:** Add `iommu=pt` to the kernel command line (`setup/install.sh` writes this to GRUB; reboot afterward).
- **Hugepages:** Reserve `1024 x 2 MiB` hugepages (`vm.nr_hugepages = 1024`, 2 GiB total).
- **Validated host:** Ubuntu Server 26.04.1 x86_64, kernel 7.0.0-38-generic, with `kunlun.ko` from the separate `kunlun_k200` fork.

## Cooling

- The passive stock heatsink is insufficient under sustained GEMM or LLM workloads (~150 W load; ~40 C / ~40 W idle with active airflow). Attach a blower fan (for example, using the duct model in [cooling/k200_shroud.scad](../cooling/k200_shroud.scad) on the two M2 holes spaced 36 mm apart at the 8-pin end).
- `kunlun.ko` does not expose a standard hwmon temperature sensor. [cooling/k200-fancontrol](../cooling/k200-fancontrol) polls `xpu_smi -m` and drives a motherboard PWM header (config in [cooling/k200-fancontrol.conf](../cooling/k200-fancontrol.conf), systemd unit in [cooling/k200-fancontrol.service](../cooling/k200-fancontrol.service)). Motherboards using an IT8688E Super I/O require the out-of-tree `it87` module.
- Always run sustained workloads under `k200-thermal-guard`, which enforces a persistent 80 C stop latch (`THERMAL_ABORT`).

## Boot and Enumeration Failures

- **Card missing from `lspci`:** Reseat the EPS-12V plug, confirm it is EPS (not PCIe GPU 8-pin), enable Above 4G decoding, and check 12 V rail stability.
- **`lspci` shows `1d22:3684` but `/dev/xpu*` is missing:** Check whether `kunlun.ko` is loaded or whether the initial `modprobe` returned error `810`. See [troubleshooting](troubleshooting.md).