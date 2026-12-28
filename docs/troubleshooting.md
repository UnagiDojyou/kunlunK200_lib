# Troubleshooting

## 714

An illegal launch faults the die. Further launches return 713 and the die shows state `E` in `xpu_smi`. Stop all K200 jobs and confirm with the host operator before running recovery (it uses `sudo` to reset and reload `kunlun.ko`):

```bash
bash setup/recover.sh
```

That runs `soft_rst 0` (device id 0, not 1), then `rmmod` and `modprobe`. The first `modprobe` often returns **810**. The script waits 8 seconds and retries. The PLL returns to 900 MHz across the reload.

Do not keep poking 1300 MHz. That word (`0x69C1`) faulted on the first INT8 warmup.

## The card does not enumerate

See [hardware](hardware.md). EPS seated, Above 4G on, and the 12 V rail not sagging under another GPU. Secure Boot off or the module will not load.

## modprobe 810

Wait and retry once. Repeating `rmmod` while `/proc/modules` says `Unloading` is how the module gets stuck. Reboot instead of looping.

## Smoke test fails `fc`

`LD_LIBRARY_PATH` (or the binary RPATH) must include `$XRE/lib64` (XRE 4.33.0) and `$XDNN/so` (KL1 XDNN 20220919). A shell that puts an incompatible `libxpurt.so` ahead of XRE 4.33.0 will fail or fault.

## Fans ignore the curve

Run `k200-fancontrol --status`. If there is no `it8688` hwmon node, install the out-of-tree `it87` module. `PWM=` in `/etc/k200-fancontrol.conf` must match the header the blower is plugged into. BIOS Smart Fan takes the header back unless the daemon keeps rewriting the enable bit.

## Thermal stop latch (`THERMAL_ABORT`)

If `k200-thermal-guard` hits 80 C and writes `THERMAL_ABORT` inside `K200_TEST_LOG_DIR`, do not bypass it and do not use `setup/recover.sh` (which is for device faults, not thermal trips). Investigate cooling and confirm both dies are back at safe idle temperature before clearing the latch.

## Do not

- OTA or OTP the card firmware.
- Install XRE 5 or any XPU2 / R200 / P800 runtime or binary on K200.
- Launch a `.xpu` kernel compiled with `-mcpu=xpu2`.
- Treat 1300 MHz as a valid clock setting.
