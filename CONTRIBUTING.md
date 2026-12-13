# 参与贡献 FilmDesk Studio (Contributing Guide)

欢迎所有胶片摄影师、色彩科学爱好者、计算机视觉与 Tauri/Python 开发者参与共建！

坦诚地说，目前 FilmDesk 在 **RAW 线性采集、平场校正、HDR 融合、刚体拼接与全参数锁整卷** 等前端采集环节已经比较扎实，但后半段的**真实色彩科学标定**靠个人精力和手头有限的机身/胶卷/灯板远远不够：仓库里现有的 16 款胶卷预设与 3 款扫描仪预设本质上仍是经验风格参数，还没有建立起覆盖常见卷种的、经过实测色卡与 CIEDE2000（$\Delta E_{00}$）定量验证的开源标定库。

如果你愿意顺手拍几格色卡、分享一组翻拍与机扫对照图，或者帮我们一起拟合更严谨的物理模型，哪怕只是一卷胶片、一台相机的数据，对整个项目都会是极大的帮助！

---

## 1. 实测胶片色彩标定与色卡数据（最需要社区帮忙）

我们已经在引擎中内置了完整的零额外依赖标定与定量评测工具（[`engine/filmdesk_engine/color/calibration.py`](engine/filmdesk_engine/color/calibration.py) 与 ISO/CIE 11664-6 CIEDE2000 评测 [`colorimetry.py`](engine/filmdesk_engine/color/colorimetry.py)），详细拍摄与操作步骤见 **[实测色彩标定指南](docs/CALIBRATION_GUIDE.md)**。

你可以用以下任意一种方式帮忙（任选其一即可，非常感谢）：

### 方式 A：直接提交你拟合好的标定配置（`.filmdesk_calib.json` + 评测报告）
1. 用胶片相机在日光或固定光源下，拍摄同卷的**空白未曝光片基** + **ColorChecker Classic 24 色卡**（建议多拍一张 $\pm 1\text{ EV}$ 作为独立验证帧）；
2. 固定翻拍机位（同一灯板、镜头、ISO、光圈、基准快门），用 FilmDesk 导出 16/32-bit 线性母版 TIFF；
3. 运行内置 CLI 生成标定文件与 $\Delta E_{00}$ 报告：
   ```bash
   cd engine
   PYTHONPATH=. .venv/bin/python main.py calibrate \
     --base /path/to/blank_base.tif \
     --chart /path/to/chart_0ev.tif \
     --corners "x0,y0;x1,y1;x2,y2;x3,y3" \
     --val-chart /path/to/chart_plus1ev.tif \
     --val-corners "x0,y0;x1,y1;x2,y2;x3,y3" \
     --model poly2 \
     --film "Fujifilm C400" \
     --camera "你的翻拍相机型号" \
     --light "你的灯板型号/CRI" \
     --out calibrations/fuji_c400_yourcamera.filmdesk_calib.json
   ```
4. 将生成的 `.filmdesk_calib.json` 与 `*_report.md` 提交 PR（文件仅几 KB，**请勿**把大体积 TIFF/RAW 提交到 Git 仓库），并在 PR 中注明胶卷批号/冲洗方式（C-41 / ECN-2）、翻拍相机、镜头与灯板信息。

### 方式 B：分享原始线性翻拍样片（由社区一起帮忙拟合）
如果你手头有色卡胶片或**同一格底片的「相机线性翻拍原片 + 冲印店实扫（Noritsu HS-1800 / Frontier SP-3000 / Flextight X5）」配对数据**，但不方便自己跑脚本，也非常欢迎开一个 Issue 附上只读网盘/下载链接和拍摄参数说明，我们来一起做几何配准、拟合与独立 $\Delta E_{00}$ 验证，并在文档与致谢中完整署名。

### 方式 C：探索物理光谱模型与窄带 RGB 光源
如果你对以下方向有兴趣或已有实验经验，欢迎直接参与讨论或提交实验分支：
- 参考 [`agx-emulsion` / `spektrafilm`](https://github.com/andreavolpato/agx-emulsion) 基于胶片 Datasheet 建立更贴近真实乳剂与 RA-4 相纸的物理模型；
- 参考 [`jackw01/scanlight`](https://github.com/jackw01/scanlight) 与 Trumpy & Flueckiger (2015) 在固定翻拍台上对比**白光灯板 vs 窄带 RGB 分时光源**对染料解串扰与 $\Delta E_{00}$ 的实际改善（详见 [docs/REFERENCES.md](docs/REFERENCES.md)）。

---

## 2. 适配新相机机身（Sony / Nikon / Canon R / Fujifilm / Panasonic / Olympus）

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

## 3. 补充经验胶卷风格预设（Empirical Film Style Presets）

内置的 16 款经验胶卷风格预设集中在 [`engine/filmdesk_engine/color/darktable.py`](engine/filmdesk_engine/color/darktable.py) 的 `FILM_STOCK_PRESETS` 字典中，方便没有标定色卡时作为快速起手风格：

- `brand` 支持：`"fuji"` / `"kodak"` / `"cine"` / `"bw"` / `"auto"`
- 关键参数：`film_stock`（`1` 彩负 / `0` 黑白）、`gamma`、`fog_sub`、`sat_mult`、`wb_high_bias`、`wb_low_bias`
- 欢迎补充：**Kodak Vision3 50D / 250D / 500T、Lomography 400/800、Harman Phoenix 200、Ilford Delta 100/400、Fomapan** 等卷种的起点风格参数（并注明为经验起点预设）。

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

> 请勿在测试中访问真实 USB 相机，也不要把本地照片目录、大体积 RAW/TIFF 或 `.venv` / `node_modules` 提交进 Git。
