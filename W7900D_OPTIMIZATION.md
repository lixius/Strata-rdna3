# Strata-rdna3 · W7900D 48GB (`gfx1100`) 全栈重构优化分支

本 Fork 基于 [`nicejunjie/Strata-rdna3`](https://github.com/nicejunjie/Strata-rdna3)，针对 **AMD Radeon PRO W7900D 48GB（RDNA3 / `gfx1100`）+ Qwen4-35B-A3B（原生 1M 上下文）** 完成了调度/显存层、HIP 算子层与 DFlash2 投机解码层三层联合重构，在保证精度可靠的同时大幅释放全 8-bit `Q8_0` 与 `UD-Q4_K_M` 性能。

---

## 核心重构内容（9 个文件）

### 1. 调度与显存管理层（48GB Full-Resident 自动规划器 + 页缓存主动释放）
- **文件**：`src/program/generate.cpp`、`include/strata/core/expert_source.hpp`、`src/core/expert_source.cpp`
- **优化点**：
  - 自动检测 48GB 显存是否足以同时容纳 **全部 10,240 个 MoE 专家 + 完整 `--max-context` KV Cache + 独立自有预填充工作区**；
  - 命中后自动关闭 `--kv-grow` VMM 供体抢占与预填充借槽（`lent = 0`、`refill = 0.0 ms`、`streamed = 0`）；
  - 跳过 19～32 GiB 的重复主机 RAM 专家 Arena，并在专家灌入 VRAM 后调用 `FileExpertSource::release_page_cache()`（`madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)`）归还 Linux Page Cache，**在 55 GiB 内存容器内直接解锁 `Q8_0` 的全内存 `--ple-io ram`**（宿主机内存从 `56.3 GiB` 降至 `23.4 GiB`）；
  - 若 `--max-context` 设得极大超出 48GB 静态容积，会自动退回上游的 `--kv-grow` / `--kv-resident` 流式机制；亦可通过 `STRATA_AUTO_FULL_RESIDENT=0` 手动关闭。

### 2. RDNA3 HIP 算子层（`Q8_0` FP16 WMMA 融合预填充 + 持久化融合解码核）
- **文件**：`src/prefill/moe_fused_iq.cu`、`src/kernels/cuda/iq_kernels.cu`
- **优化点**：
  - 修复 `native_h11p_kernel` 与 `native_h11_kernel` 对 32-value 小块 `T_Q8_0` 的超级块假设（`SB = (GU && WT != T_Q8_0) || kq_sb(WT)`），将 `T_Q8_0` 与 `T_Q6_K` 完整接入 RDNA3 FP16 WMMA 融合预填充路径，彻底消除慢速 `mul_mat_q<8>` + `copy16_group_kernel` + Host Grouping，**MoE 预填充提速 2.81×（`531 ms → 189 ms`）**；
  - 将 `Q8_0` 解码接入单次发射持久化内核 `q4f_launch<8, 8>`（显式调度 16-bit 对齐安全的 `V=0` `S27<8>` 路径），把每层 3 次发射合并为 1 次，且与未融合路径 **100.0% 逐位一致**。
  - 若需要与 INT32 `mul_mat_q<8>` 做到 100% 逐 bit 精确对拍，可设置 `STRATA_PF_F16=0`。

### 3. DFlash2 投机解码层（3 级零显存自适应草稿头 + 零原子融合 + 零 LDS TopK）
- **文件**：`include/strata/core/dflash2.hpp`、`src/core/dflash2.cpp`、`include/strata/kernels/dflash2.hpp`、`src/kernels/cuda/dflash2.cu`
- **优化点**：
  - 基于 Qwen4 248K 词表的语言分段规律，实现 `98,304 → 151,552 → 248,320` **3 级零额外显存自适应草稿头**（$O(1)$ 追踪最大 token ID，零显存开销、目标模型全词表严格校验无损），草稿头 `native_mmvq` 耗时从 `0.648 ms` 砍至 **`0.331 ms`（-48.9%）**；
  - 零原子融合 `gemm_rp_conv_res_kernel` + `rms_quant_1024_kernel`（消除中间全局显存往返，规避 L2 `atomicAdd` 争用）；
  - 将 `topk_part_kernel` / `topk_merge_kernel` 从 16 KB LDS 重写为 68 B LDS 单遍寄存器 Wave32 归约；
  - 将滑动窗口边界 `floor_` 移入 `d_meta_[18]`，消除非 HIP Graph 的 Eager 退化路径。
  - DFlash2 单轮起草耗时从 `1.921 ms` 降至 **`1.599 ms`（-16.8%）**。

### 4. 可选原生 `Q4_0` DFlash2 算子（`tools/dflash2_pack.py --q4`）
- **文件**：`tools/dflash2_pack.py`、`include/strata/kernels/dflash2.hpp`、`src/core/dflash2.cpp`、`src/kernels/cuda/dflash2.cu`
- **优化点**：新增 18 字节 `Q4_0` 草稿打包格式与 `gfx1100` `int2` 半带宽加载 + 零进位位运算解包核（覆盖 `gemm8`、`gemm_r`、`gemm_rp`、`gemm_rp_conv_res_kernel`）。
- **W7900D 实测**：显存从 `547 MiB` 降至 **`420 MiB` (-127 MiB / -23.2%)**，单轮草稿延迟 `1.608 → 1.483 ms`（**-7.8%**，GEMM 算子快 18%～21%），贪心对拍 **4/4 (100% 逐位无损)**；因 54% 起草耗时在共享主输出头/注意力/TopK 上，6 项跨领域均速与 `Q8_0` 基本持平（`UD-Q4_K_M`: `227.5` vs `230.1 t/s`；`Q8_0`: `201.7` vs `204.4 t/s`），建议 **48GB 卡默认用 `Q8_0`，显存吃紧卡（24GB/32GB）用 `--q4`**。

---

## W7900D 48GB + ROCm 10.1 实测性能（100% Needle 通过）

### A. 单路吞吐与原生 1M 上下文 / Host-RAM KV 流式实测
| 配置 | 实测上下文 / 长度 | Prefill | Decode | 峰值 VRAM / RAM | Needle 校验 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0` + DFlash2** (128K / 64K) | 4K / 32K / 64K (49K) | **6,073 / 6,629 / 6,499 t/s** | **242.1 / 189.4 / 178.0 t/s** | **39.3 GiB / 23.4 GiB** | **100% PASS** |
| **`Q8_0` + `--kv int8`** (256K 全驻) | 234,777 tok (~235K) | **5,721.6 t/s** | **178.1 t/s** | **40.8 GiB / 21.8 GiB** | **PASS** |
| **`Q8_0` + `--kv q4_0`** (**1M 全驻!**) | 146,579 tok (~147K) | **4,632.2 t/s** | **185.9 t/s** | **45.1 GiB / 21.8 GiB** | **PASS** |
| **`Q8_0` + `--kv-resident 20480`** (**1M 流式!**) | 73K / 146,579 tok | **6,309 / 6,029 t/s** | **184.5 / 169.3 t/s** | **40.8 GiB / 21.0 GiB** | **PASS (2/2)** |
| **`UD-Q4_K_M` + `--kv int8`** (**1M 全驻!**) | **480,675 tok (~481K!)** | **5,181.0 t/s** (92.8s) | **189.4 t/s** (293K: `224.6`) | **36.7 GiB / 12.3 GiB** | **PASS** |

### B. 真并发扩展实测（`--batch 0/2/4/8`，128K/槽，INT8 KV，每槽精确 `+1,584 MiB`）
| 配置 | 并发路数 (`c`) | 单路 Decode | **系统聚合 Decode** | 峰值 VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `UD-Q4_K_M` · `--batch 8` (128K) | `c=1` (自动DFlash2) / `c=4` / **`c=8`** | **212.5** / 57.8 / **34.7 t/s** | 213.3 / 212.7 / **`251.9 t/s`** | **38.5 GiB** (零驱逐) |
| `Q8_0` · `--batch 4` (128K) | `c=1` (自动DFlash2) / `c=2` / **`c=4`** | **185.6** / 77.5 / **52.6 t/s** | 186.3 / 146.0 / **`194.0 t/s`** | **45.4 GiB** (零驱逐) |
| `Q8_0` · `--batch 4` (32K) | `c=1` / `c=4` | **186.3** / **52.7 t/s** | 187.0 / **`193.3 t/s`** | **39.9 GiB** (零驱逐) |

---

## 快速编译与一键部署

```bash
# 1. 克隆本 Fork
git clone https://github.com/lixius/Strata-rdna3.git
cd Strata-rdna3

# 2. 编译（支持 AMD Radeon Cloud PyTorch·Latest ROCm 10.1 或系统 /opt/rocm）
./scripts/build_and_serve_w7900d.sh build

# 3. 启动 Q8_0 + RadixArk DFlash2 高精度满血服务（默认端口 8082）
./scripts/build_and_serve_w7900d.sh serve-q8

# 或启动 UD-Q4_K_M + RadixArk DFlash2 极速服务
./scripts/build_and_serve_w7900d.sh serve-q4
```

### 同步上游更新
```bash
git remote add upstream https://github.com/nicejunjie/Strata-rdna3.git 2>/dev/null || true
git fetch upstream
git rebase upstream/main
```
