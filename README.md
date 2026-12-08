# 3D High-Resolution Seismic Fault & Fracture Prediction (`v4+` & `v5`)

面向宽频高分辨率叠后三维地震（济阳坳陷/陆相页岩油工区）的**开箱即用三维断层与多尺度裂缝智能预测部署包**，支持任意标准三维 SEG-Y 自动网格识别、无缝分块推理与 GeoScope/Petrel 兼容导出。

## 一、核心输出产品

| 产品 | 组成原理 | 推荐场景 |
| :--- | :--- | :--- |
| **`v4plus`** *(工程断缝漏溢预警体)* | `FMI 产状先验 3D Attention-ResUNet (v4)` × `物理 3D OSV` 无参互补融合 | 专攻**高陡错断型断缝带**、水平井钻前断层避障与恶性漏溢风险预警 |
| **`v5`** *(储层多尺度裂缝甜点体)* | `宽频双峰 3D Attention-ResUNet (v3)` × `物理 3D OSV` × `3D 多尺度构造曲率 (Curv-MS)` | 兼顾**错断微断层 + 无错断挠曲微缝**，专攻页岩储层天然裂缝密集带评价 |
| **`dl_25hz`** *(可选)* | 常规 25 Hz 单峰雷克子波 3D Attention-ResUNet | 专供老式常规窄频（主频 ~25 Hz）地震体 |

*(注：导出 SEG-Y 数值范围为 `[0.0, 1.0]` 连续概率，自动继承源 SEG-Y 的道头字节位、坐标、采样率及浮点编码格式。)*

---

## 二、在新电脑上的环境安装（5 分钟完成）

推荐配备 **NVIDIA 显卡（显存 ≥ 8 GB）**、**内存 ≥ 16 GB**、Python `3.10–3.12`。

```bash
# 1. 下载代码与预训练权重
git clone https://github.com/GeoHydrocarbon/Fault-prediction-from-seismic.git
cd Fault-prediction-from-seismic

# 2. 创建并激活环境
conda create -n fault_v4_v5 python=3.11 -y
conda activate fault_v4_v5

# 3. 安装 CUDA 版 PyTorch（请按另一台电脑 nvidia-smi 的 CUDA 版本选择，如 cu124 / cu121 / cu118）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 4. 安装其余 2 个依赖（内置纯二进制高速 SEG-Y 读写，无需额外编译 segyio！）
pip install -r requirements.txt
```

> **离线/无外网电脑提示**：在有网电脑执行 `pip download torch numpy scipy -d wheelhouse`，把 `wheelhouse/` 和本仓库一起拷过去，执行 `pip install --no-index --find-links=wheelhouse torch numpy scipy` 即可离线安装。

---

## 三、一行命令运行推理

### 1. 标准用法：只需输入原始三维地震体（自动补跑 GPU 保断滤波 + OSV + 曲率 + DL）
```bash
python predict_fault_v4_v5.py ^
    --raw_sgy "D:\seismic\高分辨率数据.sgy" ^
    --out_dir "D:\seismic\fault_out" ^
    --products v4plus v5
```

### 2. 若已有现成的保断增强滤波体（传 `--fef_sgy` 可省去第一步滤波时间）
```bash
python predict_fault_v4_v5.py ^
    --raw_sgy "D:\seismic\高分辨率数据.sgy" ^
    --fef_sgy "D:\seismic\高分辨率断裂增强滤波.sgy" ^
    --out_dir "D:\seismic\fault_out" ^
    --il_range 7000 7500 --xl_range 3260 3810 ^
    --products v4plus v5
```

### 3. 极速预览模式（大工区快速出图：关闭 TTA 并跳过 OSV，速度提升 ~8 倍）
```bash
python predict_fault_v4_v5.py ^
    --raw_sgy "D:\seismic\高分辨率数据.sgy" ^
    --out_dir "D:\seismic\fault_fast" ^
    --products v4plus v5 --fast_no_osv --no_tta
```

### 4. 常规窄频（~25 Hz）老地震体专用命令
```bash
python predict_fault_v4_v5.py ^
    --raw_sgy "D:\seismic\常规地震.sgy" ^
    --out_dir "D:\seismic\fault_25hz" ^
    --products dl_25hz
```

---

## 四、目录结构

```text
.
├── predict_fault_v4_v5.py          # 唯一主程序入口（自动识别任意 SEG-Y 网格/道头）
├── requirements.txt                # 仅 torch, numpy, scipy, segyio
├── README.md                       # 使用说明
├── .gitignore                      # 自动屏蔽大体积 .sgy / .dlis 数据文件
├── core/
│   ├── model_resunet3d.py          # 3D Attention-ResUNet + 4xTTA 滑动窗无缝拼接
│   ├── physics_ops.py              # GPU FESOF 保断滤波 + Marr-PCA + 3D OSV + 3D 多尺度曲率
│   └── segy_io_utils.py            # 通用 3D SEG-Y 自动探测与标准回写
└── models/
    ├── jiyang_fault_resunet3d_v4_prior_best.pt   # v4+ 核心权重 (18.95 MB)
    ├── jiyang_fault_resunet3d_best.pt            # v5 核心权重 (18.95 MB)
    └── ablation_25hz_ricker_best.pt              # 25 Hz 常规地震权重 (18.95 MB)
```

---

## 五、常见问题排查

- **自动识别不到线道号报错**：手动指定字节位即可，如 GeoScope/Petrel 常见 `--il_byte 189 --xl_byte 193` 或 `--il_byte 9 --xl_byte 21`。
- **超大工区显存/内存紧张**：建议用 `--il_range` / `--xl_range` 按 `500 × 500` 道左右分块运行（每块全流程约占用 `6–8 GB` 内存与 `<6 GB` 显存）。
- **Petrel / GeoScope 渲染建议**：导入后数值在 `[0, 1]`，建议将三维透明曲线（Opacity）设为 `0.25` 以下全透明、`0.35–0.85` 线性不透明，即可呈现极锐利的三维断缝网络。
