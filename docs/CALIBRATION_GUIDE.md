# FilmDesk 实测色彩标定指南（以 Canon 5D2 + Fuji C400 为例）

要将翻拍系统从「经验调色」升级为「可量化误差（CIEDE2000 $\Delta E_{00}$）的实测扫描仪」，需要用**胶片相机亲自拍摄标准色卡并正常冲洗**，再在固定翻拍条件下数字化拟合。

> **为什么不能直接用 5D2 拍反射色卡？**
> 直接用数码相机拍色卡只能标定 5D2 自身，无法覆盖胶片乳剂感光、C-41 显影、三层染料形成与透射光谱积分的完整物理过程。

---

## 1. 一卷 36 张 Fuji C400 极简标定拍摄清单

用你的胶片相机在**自然日光（或固定标准光源）**下拍摄一卷用于标定：

| 格位 | 拍摄内容 | 目的 |
| :---: | :--- | :--- |
| 1–2 | 盖镜头盖（完全未曝光的空白画格） | 实测同卷真实片基与底雾 $B_c$ |
| 3–11 | 18% 标准灰卡，$-4\text{ EV}$ 到 $+4\text{ EV}$（步进 $1\text{ EV}$） | 检查各通道感光非线性与动态范围 |
| 12–14 | **ColorChecker Classic 24 色卡**（正常曝光、$-1\text{ EV}$、$+1\text{ EV}$） | **核心训练色卡 + 独立曝光验证色卡** |
| 15–20 | 日光自然风景、肤色人像、纯红/纯绿/纯蓝大面积物体 | 验证日常观感与大面积纯色抗漂移 |
| 21–24 | 夕阳 / 暖色钨丝灯室内 / 蓝调时刻 | 验证关闭高光中和后的环境色保留 |

---

## 2. 固定翻拍条件（至关重要）

翻拍同一卷时，请全程锁定以下条件并在必要时先拍空白灯板平场：
- 同一块灯板、固定亮度与色温；
- 5D2 固定 **ISO 100**、同一光圈（如 f/8）、固定基准快门；
- 同一支微距镜头与相同放大倍率；
- 若启用平场校正，整卷保持平场状态一致。

先用 FilmDesk 正常翻拍并生成各画格的 **16-bit / 32-bit 线性母版 TIFF**（`mosaic.tif` 或 `mosaic_hdr_linear.tif`）。

---

## 3. 运行标定拟合与独立评测 CLI

### 3.1 拟合标定配置文件（`.filmdesk_calib.json`）

记录色卡在线性母版中的 4 个角点像素坐标（顺时针：**左上、右上、右下、左下**，对应 ColorChecker 第 1 块深肤色左上角到第 24 块纯黑右下角），运行：

```bash
cd engine
PYTHONPATH=. .venv/bin/python main.py calibrate \
  --base /path/to/blank_frame/mosaic.tif \
  --chart /path/to/chart_0ev/mosaic.tif \
  --corners "120,80;1480,82;1475,980;118,976" \
  --val-chart /path/to/chart_plus1ev/mosaic.tif \
  --val-corners "125,84;1485,86;1480,984;122,980" \
  --model poly2 \
  --film "Fujifilm C400" \
  --camera "Canon EOS 5D Mark II" \
  --light "CRI95 White LED Backlight" \
  --out ./c400_5d2.filmdesk_calib.json
```

命令会自动输出：
- `c400_5d2.filmdesk_calib.json`：包含实测片基 $B_c$、拟合模型权重、交叉验证正则项以及训练/验证 $\Delta E_{00}$ 指标；
- `c400_5d2_report.md`：包含 24 块色块逐一 $\Delta E_{00}$、中性灰 6 块均差、肤色 2 块均差与 P95/最大值报告。

### 3.2 在独立色卡帧上复核误差

```bash
cd engine
PYTHONPATH=. .venv/bin/python main.py evaluate \
  --calib ./c400_5d2.filmdesk_calib.json \
  --chart /path/to/chart_minus1ev/mosaic.tif \
  --corners "120,80;1480,82;1475,980;118,976"
```

### 3.3 使用实测标定配置直接出片

在 Python / `density_engine.grade_with_density_engine(..., calibration_profile="c400_5d2.filmdesk_calib.json")` 中传入该文件，引擎将跳过经验扫描仪矩阵与逐帧自动白平衡猜测，直接按实测标定模型输出 16-bit sRGB TIFF，并将标定文件哈希与 $\Delta E_{00}$ 摘要写入伴随的 `*_recipe.json`。

---

## 4. 欢迎把你的实测标定分享给社区

个人力量有限，很难买齐并实拍市面上所有机身、灯板与胶卷组合。如果你按上述步骤跑出了一份真实胶卷的 `.filmdesk_calib.json` 与 `*_report.md`，非常诚恳地欢迎你提交 PR 或开 Issue 分享出来（只需提交几 KB 的 JSON 与 Markdown 报告，无需上传大体积原片），并顺手附上：

- 胶卷型号、感光度与冲洗工艺（如 Fujifilm C400 / Kodak Portra 400 / Vision3 250D，C-41 或 ECN-2）；
- 翻拍相机、微距镜头与灯板光源型号（若启用了平场校正或窄带 RGB 光源也请一并注明）；
- 独立验证色卡的 $\Delta E_{00}$ 摘要结果。

具体提交方式见 [CONTRIBUTING.md](../CONTRIBUTING.md)，每一份实测数据都会在项目中完整署名致谢！
