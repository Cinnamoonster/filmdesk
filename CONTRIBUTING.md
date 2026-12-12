# 参与贡献 FilmDesk Studio (Contributing Guide)

欢迎所有胶片摄影师、色彩科学爱好者、计算机视觉与 Tauri/Python 开发者参与共建！
当前最紧缺、价值最高的三类贡献方向如下：

---

## 1. 适配新相机机身（Sony / Nikon / Canon R / Fujifilm / Panasonic / Olympus）

FilmDesk 使用 `libgphoto2` 进行 USB 联机取景与快门包围。要新增一台认证机身，只需要 3 步：

1. **导出只读脱敏体检报告**：连接相机并关闭 macOS「照片」「图像捕捉」等占用程序后运行：
   ```bash
   cd engine
   PYTHONPATH=. .venv/bin/python main.py probe
   ```
   （该命令已通过白名单自动剥离机身序列号与机主版权信息，可直接粘贴到 Issue 或 PR。）
2. **在 `engine/filmdesk_engine/config.py` 添加机身配置**：
   - 填写传感器物理宽度 `sensor_width_mm`、RAW 扩展名（如 `.ARW` / `.NEF` / `.CR3` / `.RAF` / `.ORF`）及标称像素裁剪尺寸（如需）。
3. **检查 `engine/filmdesk_engine/camera/gphoto.py` 的快门与取景字段映射**：
   - 确认 `shutterspeed`、`capturetarget`、`output` / LiveView 开关在你的机身上的字段名与取值；
   - 严守安全铁律：**绝不调用 `file_delete`，绝不在快门状态未确认时静默重拍**。

---

## 2. 新增胶卷预设（Film Stock Presets）

所有 16 款内置胶卷预设集中在 [`engine/filmdesk_engine/color/darktable.py`](engine/filmdesk_engine/color/darktable.py) 的 `FILM_STOCK_PRESETS` 字典中，并自动同步至物理密度引擎、Apple XDR 导出与前端品牌筛选器：

- `brand` 支持：`"fuji"` / `"kodak"` / `"cine"` / `"bw"` / `"auto"`
- 关键参数：`film_stock`（`1` 彩负 / `0` 黑白）、`gamma`、`fog_sub`、`sat_mult`、`wb_high_bias`、`wb_low_bias`
- 特别欢迎补充：**Kodak Vision3 50D / 250D / 500T、Ektachrome E100、Lomography 400/800、Harman Phoenix 200、Ilford Delta 100/400、Fomapan** 等卷种！

---

## 3. 提交「相机翻拍 RAW + 商用扫描仪同图配对」标定扫描仪内核

我们在 [`engine/filmdesk_engine/color/density_engine.py`](engine/filmdesk_engine/color/density_engine.py) 中通过 **比尔-朗伯对数密度域 3×3 解串扰矩阵 + RA-4 S 型曲线** 模拟商业扫描仪（`noritsu_hs1800` / `frontier_sp3000` / `flextight_x5`）。

如果你手头有同一格底片的：
- **相机线性翻拍原片（或 FilmDesk 拼接出的 `mosaic_hdr_linear.tif`）**，以及
- **冲印店实扫 TIFF/JPG（Noritsu HS-1800 / Frontier SP-3000 / Hasselblad Flextight X5 / Imacon / Kodak Pakon）**

欢迎开 Issue 分享下载链接或直接提交拟合后的矩阵参数 PR！

---

## 提交 PR 前的本地检查

```bash
# 1. 后端无硬件单元测试（全部通过）
cd engine
PYTHONPATH=. .venv/bin/pytest -q

# 2. 前端 TypeScript 与生产构建（零报错）
cd ../app
npm run build
```

> 请勿在测试中访问真实 USB 相机，也不要把本地照片目录或 `.venv` / `node_modules` 提交进 Git。
