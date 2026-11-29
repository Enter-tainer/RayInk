<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rayink-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/rayink-banner-light.svg" />
    <img src="docs/assets/rayink-banner-light.svg" alt="RayInk" width="100%" />
  </picture>
</p>

<p align="center">
  <em>用普通用户数据在标准蓝光光盘上刻绘全彩衍射光栅图案。</em>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/assets/art_target.png" width="46%" alt="目标原图" />
  <img src="docs/assets/art_preview.png" width="46%" alt="整盘模拟刻录效果图" />
</p>
<p align="center">
  <em>左：目标 sRGB 原图。右：独立验收器仅从最终用户数据镜像重新编码并模拟刻录得到的整盘效果（BD-RE，369,568 簇）。</em>
</p>

<p align="center">
  <img src="docs/assets/art_photo.jpg" width="72%" alt="BD-RE 实盘刻录效果实拍" />
</p>
<p align="center">
  <em>同一镜像裸写刻录到 BD-RE 后的实拍效果，展示了固定视角下入射面两侧的两个明亮衍射扇区。</em>
</p>

RayInk 给定目标图片与光盘几何参数，生成一份标准蓝光**用户数据镜像**（每簇 64 KiB，从 LBA 0 开始）。普通蓝光光驱按标准物理链路（EDC → 扰码 → LDC/BIS 纠错 → 交织 → 帧同步 + DC 控制位 → 17PP 调制 → NRZI）将其写入 BD-R / BD-RE 后，记录标记沿切向排成相位可控的衍射光栅。不同周期的光栅在**同一视角**下分别衍射红、绿、蓝与紫外“暗”光，通过逐道面积混色还原全彩 sRGB 图像。

---

## 核心特性

- **纯普通用户数据刻录**：无需改写光驱固件或专用硬件，将生成的 `.img` 从 LBA 0 裸写即可。
- **高色域与高对比度**：默认模式（`K = 0.60`，基色 620 / 535 / 458 nm + 313 nm 紫外暗图样）覆盖 **99.96% sRGB** 色度三角形，白 : 暗亮度对比度 **31.5 : 1**。
- **DC 锁与光驱鲁棒性**：通过镜像对称码字与交替裕量锁定光驱的贪心 DC 控制位（`--gm 3`），谱线幅度达到理想二值光栅（`2/π`）的 ~94.8%，在 8 种块末判据光驱变体下逐位一致（在含峰值/平方和在内的全部 16 种变体下差异仅 `~10⁻⁶`）。
- **切向相位分集抗散斑**：默认 `--radial free --block-jitter 1 --block-group 4`（已获 BD-RE 实盘验证），在阳光等点光源下呈现均匀细颗粒，不依赖跨轨道相位对齐，也不依赖猜测光驱的具体 DC 算法。
- **高性能 Rust 引擎 + 可选 CUDA 加速**：
  - 25 GB 整盘生成（381,856 簇）：16 核 CPU 无损约 **45–53 分钟**（常驻内存约 350 MB，开启 `--bis-suffix` 稳态可提速 **~2.7×**），启用可选 CUDA 生成（`--gpu`，可附加 `--gpu-bis-suffix`）稳态可提速 **~3.1×–4.7×**。
  - 独立整盘验收模拟器（仅读最终用户数据镜像）：CPU 约 **18.1 分钟**，启用可选 CUDA 加速约 **4.2 分钟（4.3×）**。
- **诊断与微调辅助工具**：内置径向诊断测试卡（`rayink card`）、基于 [DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio) 几何校准结果的残余扭转微调（`rayink twist`）以及 RAW 校色色卡（`rayink calchart` + `tools/fit_profile.py`）。

---

## 快速开始

### 环境依赖

- **Rust** 工具链（`cargo`，stable）
- **Python 3.10+**（`numpy`、`pillow`）
- **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** — **必需**，用于对目标盘片批次做螺旋线几何校准（也可用于 BD-RE 裸写刻录）
- *（可选）* NVIDIA CUDA Toolkit（`nvcc`），用于 GPU 加速生成与验收

### 1. 构建与安装

```bash
# 编译 Rust 核心（CLI 与动态库）
cargo build --release --manifest-path core/Cargo.toml

# 创建虚拟环境并安装 RayInk
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

在 Linux/macOS 上也可直接使用 `make venv build`。

### 2. 使用 DiscImageStudio 完成盘片几何校准（生成二维图案前必做）

RayInk 本身**不提供**独立的完整螺旋线几何校准流程。请勿使用 RayInk 的标称默认参数或直接套用其他盘片批次的示例参数来生成二维图案——二维构图对螺旋线几何极度敏感（`r₀` 偏差仅 `1 µm` 就会令外圈扭转约 1.8 圈）。

1. 先使用 **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** 对你的目标盘片批次完成几何校准（或为其对应压模/批次选择并核验匹配的预设）。
2. 从 DiscImageStudio 获取校准后的几何参数：
   - `innerRadiusMm`、`outerRadiusMm`、`totalSectors`
   - *（可选）* 三次道间距多项式系数：`pitchLinear`、`pitchQuadratic`、`pitchCubic`
3. 将其按 `<IN>,<OUT>,<SECTORS>`（或 `<IN>,<OUT>,<SECTORS>,<C1>,<C2>,<C3>`）格式传给 RayInk 的 `--inner-outer` 参数。

完整的校准与盘片布局说明请阅读 [`docs/burning-guide.md`](docs/burning-guide.md)。

### 3. 指定几何参数预览并生成镜像

在预览与生成二维图案时，请显式传入第 2 步校准得到的 `--inner-outer` 几何参数及对应的 `--media`（`bd-r` 或 `bd-re`）：

```bash
# （可选）查看并校准默认调色板
rayink palette

# 生成前快速预览：构图裁切、黑位/色域预测、固定视角扇区色散与整数簇暗弧参考线
rayink preview --image pic.png --out out/preview.png \
    --media bd-re \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# 生成 BD-R 整盘镜像（未格式化、无备用区，LBA 0 = PSN 0x100000）
rayink generate --image pic.png --out out/art.img \
    --media bd-r \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# 生成 BD-RE 镜像（默认备用区，LBA 0 = PSN 0x120000）
rayink generate --image pic.png --out out/art.img \
    --media bd-re \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]
```

请将 `<IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]` 替换为你第 2 步实际校准出的参数（例如某个特定已标定批次的 `24.6025323062103,58.246001370414724,12219392`）。

### 4. 验收与裸写刻盘

```bash
# 独立模拟刻录并输出预览图 out/art.img.preview.png
rayink verify --job out/art.img.job.json

# 使用可选 CUDA 验收加速（构建方法见 cuda/README.md）
rayink verify --job out/art.img.job.json --gpu
```

刻录时请将 `out/art.img` **从 LBA 0 裸写**（不要套文件系统），并确保光盘的 `LBA 0 ↔ PSN` 映射与生成时的 `--media` 一致。首次实盘刻录前请阅读 [`docs/burning-guide.md`](docs/burning-guide.md)。

---

## 命令速览

| 命令 | 用途 |
|---|---|
| `rayink preview` | 生成前秒级预览盘面构图、黑位与色域预测、整数簇暗弧位置及固定视角色散效果 |
| `rayink generate` | 将图片（`--image`）或内置测试卡（`--testcard` / `--radial-testcard`）生成为用户数据镜像 `.img` |
| `rayink verify` | 独立重编码验证 `.img`，抽检 16 种光驱变体并生成模拟刻录预览图 |
| `rayink palette` | 校准并打印当前调色板参数（幅度、色域覆盖率、对比度） |
| `rayink card` | 生成多环带径向诊断测试卡（含 5 条几何索引环；支持 `--kind default` 或 `red`） |
| `rayink calchart` | 生成 47 环带校色色卡（已知面积分数色块 + ColorChecker 经典色块） |
| `rayink twist` | 根据实盘测试卡索引环的辐条转角拟合修正螺旋线几何参数 |

---

## 文档导航

- [**实盘刻录与几何标定指南**](docs/burning-guide.md) — [DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio) 几何校准前置流程、指定 `--inner-outer` 生成镜像、BD-R / BD-RE 裸写要求、可选 `rayink twist` 微调与观看建议。
- [**核心原理解析**](docs/how-it-works.md) — 蓝光通道可控位、DC 锁、维特比网格、切向相位分集与散斑抑制、面积混色。
- [**反射式光栅校色指南**](docs/color-calibration.md) — 线性面积混色模型、视角/光源容差表与 RAW 拍摄拟合流程。
- [**蓝光物理格式参考**](docs/bd-format.md) — 公开专利出处、逐字摘录与程序化不变量校验。
- [**性能基准与 CUDA 加速**](docs/performance.md) — CPU 求解器优化、分段计时（`RAYINK_PROF=1`）与 CUDA 验收说明（`cuda/README.md`）。

---

## 已知局限与诚实声明

RayInk 的编码链路与默认参数已通过全盘仿真及多次实盘刻录测试验证，目前存在以下已知边界：

1. **仅支持单层盘（已测 HTL BD-R 与 BD-RE）**：当前仅支持单层（25 GB）蓝光光盘；实盘测试覆盖 **HTL BD-R** 与 **BD-RE**，**尚未测试 LTH BD-R**。
2. **严格要求裸写与 `LBA 0 ↔ PSN` 一致**：扰码种子与 BIS 地址依赖 PSN，若刻录软件套了文件系统或备用区布局不符，所有光栅会直接退化为随机噪声。
3. **二维图案对螺旋线几何极度敏感**：`r₀ / 道间距` 与 `通道位长 / 道间距` 需准到 `~10⁻⁷`（`r₀` 偏 1 µm 会令外圈扭转 1.8 圈）。本项目本身不提供独立的完整几何标定流程，生成二维图案前**必须**先使用 **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** 完成盘片几何校准并通过 `--inner-outer` 传入参数（`rayink twist` 仅用于小幅残余扭转微调）；整圈环带测试卡不受此影响。
4. **视角依赖与方位角漂移**：切向光栅满足 `λ = K · Λ · cos(d)`。固定视角下仅在入射面两侧的两个相对扇区呈现设计色，偏离扇区中线后色相会向蓝端平滑漂移；需旋转光盘观看全图。
5. **整数簇周长半径处的细暗弧**：在 `r ≈ 34.22、45.63、57.04 mm`（周长恰为 3、4、5 个簇长）处，不可控的 LDC 校验帧会排成约 0.06 mm 宽的极细暗弧，这是蓝光 ECC 物理结构的固有现象，正常观察距离下几乎不可见。

---

## 开发与测试

```bash
# 运行完整自动化测试套件（Rust vs Python 参考实现逐位对拍、16 变体鲁棒性、几何、光学、测试卡）
pytest

# 代码格式与静态检查
cargo fmt --manifest-path core/Cargo.toml --check
ruff check rayink tests tools
```

---

## 致谢

- 感谢 [@zzh1996](https://github.com/zzh1996) 慷慨提供 AI 推理模型资源支持，协助完成了本项目的部分研发与验证工作。
- 感谢公开蓝光物理格式专利文献（US 6,496,541、US 7,065,030、US 7,321,320、US 7,542,393、US 7,555,698、US 7,607,074、US 7,836,375、US 2010/0214898）及 BDA 白皮书。
- 感谢 [redumper](https://github.com/superg/redumper) 在真盘扇区上对蓝光扰码与 EDC 的开源验证。
- 感谢 **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)**——本项目正是受其启发而发起，且绝大部分实盘几何参数与标定预设均直接源自 DiscImageStudio 的标定流程与 BD-RE 裸写支持。
- 感谢参与实盘刻录与光学测试的合作者。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
