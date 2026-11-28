# Low-Memory Setup Guide for Jetson Orin (8 GB)

This guide reproduces the minimal-overhead Linux configuration used to serve
large quantized models (such as `Ternary-Bonsai-2.5-27B` in `PTQ1_0` + `Q4_0`
MTP) on an 8 GB **Jetson Orin Nano Super** running JetPack 6 (`L4T R36.5.2`,
kernel `5.15.199-tegra`).

With these settings applied, an idle 8 GB Jetson Orin Nano Super reports:

- `MemTotal`: **`7,668 MiB`** (`7,852,044 KiB`, up `+60.7 MiB` from default `7,607 MiB`)
- `MemAvailable`: **`~7,330 MiB`** (`7.16 GiB`, `~205 MiB` OS used, `12` running services)
- `nvmap` kernel page pool: **disabled and drained (`0` pages)** instead of retaining up to `950.9 MiB` after GPU runs
- `zram` swap: **single `/dev/zram0` (`3.7 GiB`, `6` streams)** instead of `6` devices (`36` streams)

> [!CAUTION]
> **Do not edit `/etc/modprobe.d/` to disable `nvmap` page pools or blacklist
> Tegra platform drivers** (`tegra_aconnect`, `tegra210_adma`,
> `tegra_pcie_edma`, camera/ISP mailboxes, or audio drivers) on a headless
> Jetson without serial console access. Tegra drivers share boot-time clock and
> power-domain dependencies; early-boot module options or blacklists can prevent
> the board from booting or bring down Wi-Fi. Use the post-boot systemd unit
> below instead.

## Where the 8,192 MiB of physical DRAM goes

| Region | Size | Notes |
|---|---:|---|
| Pre-Linux firmware carveouts (MB1/BPMP/OP-TEE/PSC/DCE/UEFI) | `~250 MiB` | Fixed in QSPI BCT before Linux boots; not reclaimable from Linux |
| Kernel `vmemmap` (`struct page` array) | `126 MiB` | Required for 4 KiB-page Linux (`64 B` per page) |
| Kernel image (`code` + `rodata` + `rwdata` + `bss`) | `35 MiB` | Fixed |
| `swiotlb` bounce buffer (default `64 MiB` → `4 MiB`) | `4 MiB` | **`+60.7 MiB` reclaimed** via `swiotlb=2048` |
| Other boot reservations (DT/page tables/UEFI runtime) | `~109 MiB` | Fixed |
| **Linux `MemTotal`** | **`7,668 MiB`** | Includes `48 MiB` CMA (`~41 MiB` actively used by drivers) |

## 1. Boot headless and trim background services

Switch the default target to non-graphical multi-user mode and disable desktop
and unused background services:

```sh
sudo systemctl set-default multi-user.target
sudo systemctl disable --now nvweston.service nvmemwarning.service nvs-service.service 2>/dev/null || true
```

If desktop packages, containers, or printing/Bluetooth services are installed
(for example `gdm3`, `docker`, `containerd`, `snapd`, `cups`, `bluetooth`,
`ModemManager`, `avahi-daemon`, `nvargus-daemon`), disable any you do not use.

### Disable in-memory journald retention

Prevent `systemd-journald` from holding ring-buffer memory in `/run/log/journal`:

```sh
sudo mkdir -p /etc/systemd/journald.conf.d
sudo tee /etc/systemd/journald.conf.d/99-low-mem.conf >/dev/null <<'EOF'
[Journal]
Storage=none
EOF
sudo systemctl restart systemd-journald
```

### Optional: replace NetworkManager with `systemd-networkd` + `wpa_supplicant`

Replacing `NetworkManager` and `systemd-resolved` with `systemd-networkd` and a
single `wpa_supplicant@<iface>` instance trims another `~20–30 MiB` and reduces
the running system to ~12 services (`dbus`, `getty`, `nv-tee-supplicant`,
`nvfancontrol`, `nvphs`, `polkit`, `serial-getty`, `ssh`, `systemd-journald`,
`systemd-networkd`, `systemd-udevd`, `wpa_supplicant@wlP1p1s0`).

> [!WARNING]
> Only disable `NetworkManager` if you have configured
> `/etc/wpa_supplicant/wpa_supplicant-<iface>.conf`, `/etc/resolv.conf`, and
> `/etc/systemd/network/20-<iface>.network` (for example `[Match]\nName=wlP1p1s0\n\n[Network]\nDHCP=yes`)
> and have physical or serial console access in case Wi-Fi does not reconnect.

## 2. Disable and drain the Tegra `nvmap` page pool after boot (`+~951 MiB`)

By default on JetPack 6, Tegra's `nvmap` kernel driver retains freed GPU pages
in an internal page pool sized at 1/8 of RAM (`243,434` pages = **`950.9 MiB`**
on an 8 GB Orin Nano). Pages sitting in `nvmap`'s pool are **not** counted in
`/proc/meminfo`'s `MemAvailable`, so after one CUDA process exits, subsequent
`flare run` launches lose nearly 1 GiB of usable cache budget.

Install a post-boot oneshot systemd service that disables the pool and drains
any existing pages (`shrink_page_pools` takes a **page count**, not a boolean,
so pass a large count like `999999`):

```sh
sudo tee /etc/systemd/system/nvmap-no-pool.service >/dev/null <<'EOF'
[Unit]
Description=Disable and drain Tegra nvmap page pool after boot
After=local-fs.target systemd-modules-load.service

[Service]
Type=oneshot
ExecStart=/bin/sh -c "for i in 1 2 3 4 5; do [ -w /sys/module/nvmap/parameters/enable_page_pools ] && break; sleep 1; done; echo N > /sys/module/nvmap/parameters/enable_page_pools && echo 999999 > /sys/module/nvmap/parameters/shrink_page_pools"
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now nvmap-no-pool.service
sudo systemd-analyze verify /etc/systemd/system/nvmap-no-pool.service
```

*(Note: use `After=local-fs.target systemd-modules-load.service` rather than
`After=multi-user.target`; combining `After=multi-user.target` with
`WantedBy=multi-user.target` creates a systemd ordering cycle that silently
drops the unit at boot.)*

## 3. Collapse JetPack's per-CPU `zram` devices into one `/dev/zram0` (`~19 MiB` saved under swap)

JetPack's `/etc/systemd/nvzramconfig.sh` creates one `zram` device per CPU core
(`6` devices on Orin Nano, each allocating `6` per-CPU `lzo-rle` compression
streams = `36` streams ≈ `22.4 MiB` once swap is touched). Collapsing to one
device keeps the same `3.7 GiB` swap size with only `6` streams (`~3.7 MiB`):

```sh
sudo cp -n /etc/systemd/nvzramconfig.sh /etc/systemd/nvzramconfig.sh.bak
sudo sed -i 's/^NRDEVICES=.*/NRDEVICES=1/' /etc/systemd/nvzramconfig.sh
```

Verify the diff shows only `NRDEVICES=1` changed:

```sh
diff -u /etc/systemd/nvzramconfig.sh.bak /etc/systemd/nvzramconfig.sh
```

This takes effect on the next reboot.

## 4. Shrink `swiotlb` and bound `cma` in `/boot/extlinux/extlinux.conf` (`+60.7 MiB` `MemTotal`)

On Orin, SD/MMC (`sdhci-tegra`), PCIe/Wi-Fi (`tegra194-pcie`), USB
(`tegra-xusb`), and `host1x` all sit behind ARM SMMUv2, so Linux's default
`64 MiB` software I/O TLB (`32,768` 2 KiB slabs) sits unused (`io_tlb_used = 0`).
Reducing it to `swiotlb=2048` (`4 MiB`) reclaims **`60.7 MiB`** directly into
`MemTotal` while keeping a `4 MiB` bounce buffer for safety. Setting `cma=48M`
overrides the device tree's `256 MiB` CMA region down to `48 MiB` (the tightest
`16 MiB`-aligned size above the `~41 MiB` actively used by drivers).

Back up `/boot/extlinux/extlinux.conf` first and always keep a `LABEL backup`
entry with the original `APPEND` line:

```sh
sudo cp -n /boot/extlinux/extlinux.conf /boot/extlinux/extlinux.conf.bak
```

On the `LABEL primary` `APPEND` line in `/boot/extlinux/extlinux.conf`, append:

```text
cma=48M swiotlb=2048
```

And append a fallback `LABEL backup` block at the bottom of
`/boot/extlinux/extlinux.conf` containing the unmodified original `APPEND` line
(without `swiotlb=2048`).

## 5. Set `vm.min_free_kbytes`

Keep the kernel's minimum free reserve at `16 MiB`:

```sh
echo "vm.min_free_kbytes = 16384" | sudo tee /etc/sysctl.d/99-flare-memory.conf
sudo sysctl -p /etc/sysctl.d/99-flare-memory.conf
```

## 6. Reboot and verify

Reboot the Jetson:

```sh
sudo reboot
```

After reboot, verify every setting in one check:

```sh
sudo sh -c '
echo "=== MemTotal / MemAvailable / CMA ==="
grep -E "^(MemTotal|MemFree|MemAvailable|CmaTotal|CmaFree|SwapTotal):" /proc/meminfo
echo "=== swiotlb (expect 2048 slabs, 0 used) ==="
echo "nslabs=$(cat /sys/kernel/debug/swiotlb/io_tlb_nslabs) used=$(cat /sys/kernel/debug/swiotlb/io_tlb_used)"
echo "=== nvmap page pool (expect N and 0) ==="
echo "enable_page_pools=$(cat /sys/module/nvmap/parameters/enable_page_pools) avail_pages=$(cat /sys/kernel/debug/nvmap/pagepool/page_pool_available_pages)"
echo "=== zram (expect single /dev/zram0, 6 streams) ==="
zramctl
echo "=== running services ==="
systemctl list-units --type=service --state=running --no-pager
'
```

## 7. Clocks and pre-launch cache drop

Before launching `flare`, pin GPU and EMC clocks to MAXN Super while leaving
the CPU on `schedutil` (so the CPU stays cool and yields SoC power budget to
the GPU while Helios's adaptive `Predictive` parker sleeps between GPU rounds),
and drop Linux page caches:

```sh
sudo nvpmodel -m 2
sudo jetson_clocks
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  echo schedutil | sudo tee "$g" >/dev/null
done
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
```

Then launch `flare` with an explicit `--memory-limit` (for example
`--memory-limit -64M` for safety margin, or `--memory-limit 1.0` to allow
allocation up to the OS floor with cold OS pages spilling into `/dev/zram0`):

```sh
flare run /path/to/ga10b-tp1-CORE \
  --host 0.0.0.0 \
  --port 8000 \
  --memory-limit 1.0 \
  --mtp-draft-tokens 4
```
