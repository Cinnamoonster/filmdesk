import React, { useState } from "react";
import {
  ArrowLeft,
  ExternalLink,
  FastForward,
  FolderOpen,
  Layers,
  Monitor,
  Palette,
  Sparkles,
  Wand2,
} from "lucide-react";
import type { DarktableStatus, EnginePacket, FilmStockPreset } from "../types";

interface StitchPanelProps {
  packet: EnginePacket | null;
  darktable: DarktableStatus | null;
  presets: FilmStockPreset[];
  previewUrl: string | null;
  onBackToCapture: () => void;
  onNextFrame: () => void;
  onLinearStitch: () => void;
  onHdrStitch: (peakNits: number) => void;
  onJoinTiff: () => void;
  onOpenFolder: (path: string) => void;
  onSelectPreset: (presetId: string) => void;
  onToggleAutoGrade: (enabled: boolean) => void;
  onGradePreset: (presetId: string, format: "tiff16" | "jpeg") => void;
  onToggleAutoDarktable: (enabled: boolean) => void;
  onOpenDarktable: (styleXmp?: string) => void;
  onExportDarktable: (styleXmp: string) => void;
  onExportXdr: (peakNits: number, negative: boolean) => void;
  onSyncDeferredRaws: () => void;
  onImportDeferredRaws: () => void;
}

const FALLBACK_PRESETS: FilmStockPreset[] = [
  {
    id: "auto_color",
    label: "彩色负片 · 自动中性（推荐默认）",
    short_label: "自动中性彩负",
    description: "自动测算片基橙罩与白平衡，还原自然中性色彩。",
    is_bw: false,
  },
];

export const StitchPanel: React.FC<StitchPanelProps> = ({
  packet,
  darktable,
  presets,
  previewUrl,
  onBackToCapture,
  onNextFrame,
  onLinearStitch,
  onHdrStitch,
  onJoinTiff,
  onOpenFolder,
  onSelectPreset,
  onToggleAutoGrade,
  onGradePreset,
  onToggleAutoDarktable,
  onOpenDarktable,
  onExportDarktable,
  onExportXdr,
  onSyncDeferredRaws,
  onImportDeferredRaws,
}) => {
  const [styleXmp, setStyleXmp] = useState("");
  const [peakNits, setPeakNits] = useState(1000);
  const [isNegative, setIsNegative] = useState(true);
  const [brandFilter, setBrandFilter] = useState<"all" | "fuji" | "kodak" | "cine" | "bw">("all");
  if (!packet) return null;

  const total = packet.plan?.points?.length ?? 0;
  const isFree = packet.scan_mode === "free";
  const complete = isFree ? packet.index >= 2 : total > 0 && packet.index >= total;
  const isDemo = packet.mode === "demo";
  const lock = Boolean(packet.busy || packet.joining);
  const activeMosaic = packet.last_hdr_mosaic || packet.last_mosaic;
  const hasMosaic = Boolean(activeMosaic);
  const isHdrMaster = Boolean(packet.last_hdr_mosaic);
  const hasBrackets = (packet.bracket_count ?? 1) > 1 || packet.history.some((h) => (h.brackets?.length ?? 0) > 1);
  const presetList = presets.length > 0 ? presets : FALLBACK_PRESETS;
  const currentPresetId = packet.darktable_preset || "auto_color";
  const currentPreset = presetList.find((p) => p.id === currentPresetId) || presetList[0];
  const filteredPresets = presetList.filter((p) => {
    if (brandFilter === "all") return true;
    if (brandFilter === "bw") return p.is_bw || p.brand === "bw";
    return p.brand === brandFilter;
  });

  return (
    <div className="studio-grid">
      {/* Left Hero Column: Full-Height Darkroom Positive Lightbox */}
      <section className="studio-lightbox">
        <div className="spread">
          <div className="row" style={{ gap: 8 }}>
            <button className="ghost" style={{ padding: "4px 9px", fontSize: 12 }} onClick={onBackToCapture}>
              <ArrowLeft size={14} />
              返回采集台
            </button>
            <strong style={{ fontSize: 15 }}>暗房正片检视灯箱</strong>
            {hasMosaic && (
              <span className={`badge ${isHdrMaster ? "" : "ok"}`}>
                {isHdrMaster ? "32-bit Float HDR 母版" : "16-bit Linear 母版"}
              </span>
            )}
            {packet.last_dmin_rgb && (
              <span className="badge muted mono">
                片基 Dmin: {packet.last_dmin_rgb.map((v) => v.toFixed(2)).join(" / ")}
              </span>
            )}
          </div>

          <div className="row" style={{ gap: 6 }}>
            {packet.last_graded && (
              <button
                className="primary"
                style={{ padding: "5px 10px", fontSize: 12 }}
                onClick={() => onOpenFolder(packet.last_graded!)}
              >
                <ExternalLink size={13} />
                打开去色罩成片
              </button>
            )}
            {packet.last_xdr_png && (
              <button
                className="accent"
                style={{ padding: "5px 10px", fontSize: 12 }}
                onClick={() => onOpenFolder(packet.last_xdr_png!)}
              >
                <Monitor size={13} />
                点亮 XDR PNG
              </button>
            )}
            <button
              className="ghost"
              style={{ padding: "5px 9px", fontSize: 12 }}
              onClick={() => onOpenFolder(packet.where)}
              title={packet.where}
            >
              <FolderOpen size={13} />
              目录
            </button>
            {packet.index >= 2 && !lock && (
              <button
                style={{ padding: "5px 10px", fontSize: 12 }}
                onClick={onNextFrame}
                title="保留当前视野宽与包围设置，立即连扫同卷下一格"
              >
                <FastForward size={13} />
                拍同卷下一格
              </button>
            )}
          </div>
        </div>

        {packet.stitch_progress && (
          <div className={`note-box ${packet.joining ? "" : "ok"}`} style={{ marginTop: 10 }}>
            <div className="row" style={{ flexWrap: "nowrap" }}>
              {packet.joining && <span className="pulse-indicator" />}
              <span>{packet.stitch_progress}</span>
            </div>
          </div>
        )}

        <div className="studio-lightbox-canvas">
          {previewUrl ? (
            <img src={previewUrl} alt="去橙罩正片成片预览" />
          ) : (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 12,
                padding: 32,
                textAlign: "center",
                maxWidth: 460,
              }}
            >
              <Sparkles size={38} style={{ opacity: 0.65, color: "var(--accent)" }} />
              <div style={{ fontSize: 16, fontWeight: 700 }}>
                {packet.joining
                  ? "正在后台执行线性解码、SIFT 刚体平差与无缝融合…"
                  : complete
                  ? `已就绪（共 ${packet.index} 格 RAW），一键生成无缝正片与 XDR`
                  : "完成至少 2 格 RAW 实拍后即可在此拼接与去色罩出片"}
              </div>
              <div className="muted">
                FilmDesk 将自动校正手推微旋角，生成 16/32-bit 线性无损母版，并自动调用 Darktable negadoctor 去除胶片橙色片基。
              </div>
              {!isDemo && complete && !lock && (
                <button
                  className={hasBrackets ? "accent" : "primary"}
                  style={{ padding: "9px 18px", fontSize: 13.5, marginTop: 4 }}
                  onClick={() => (hasBrackets ? onHdrStitch(peakNits) : onLinearStitch())}
                >
                  <Wand2 size={15} />
                  {hasBrackets
                    ? `一键 HDR 32-bit 融合拼接 + 去色罩 + ${peakNits} nit XDR`
                    : "一键 16-bit 线性拼接 + 全自动去色罩出片"}
                </button>
              )}
            </div>
          )}
        </div>

        {activeMosaic && (
          <div className="spread muted mono" style={{ fontSize: 11.5 }}>
            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              母版：{activeMosaic}
            </span>
            {packet.last_graded && (
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                成片：{packet.last_graded.split("/").pop()}
              </span>
            )}
          </div>
        )}
      </section>

      {/* Right Mastering Inspector Column */}
      <aside className="studio-inspector">
        {/* Step A: Rigid Stitching */}
        <div className="card">
          <div className="spread" style={{ marginBottom: 6 }}>
            <strong>A · 16/32-bit 刚体旋正拼接</strong>
            <span className="badge muted">{packet.index} 格原片</span>
          </div>
          <div className="muted" style={{ marginBottom: 10 }}>
            SIFT + Kabsch 全局最小二乘刚体平差 + Lanczos4 流式羽化融合。
          </div>
          {(packet.pending_raw_count ?? 0) > 0 && (
            <div className="note-box" style={{ marginBottom: 10, fontSize: 12 }}>
              <div>
                本组尚有 <strong className="mono">{packet.pending_raw_count}</strong> 个 CR2 原片暂存 CF 卡（连接相机点下方拼接会自动先批量回传，或用读卡器秒拷）：
              </div>
              <div className="form-grid" style={{ marginTop: 6 }}>
                <button
                  type="button"
                  disabled={lock || packet.mode !== "usb"}
                  style={{ fontSize: 11.5, padding: "5px 8px" }}
                  onClick={onSyncDeferredRaws}
                >
                  USB 批量拉取 CR2
                </button>
                <button
                  type="button"
                  disabled={lock}
                  style={{ fontSize: 11.5, padding: "5px 8px" }}
                  onClick={onImportDeferredRaws}
                >
                  读卡器目录导入…
                </button>
              </div>
            </div>
          )}
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <button
              className={hasBrackets ? "accent" : "primary"}
              style={{ width: "100%", padding: "8px 12px" }}
              disabled={isDemo || !complete || lock}
              onClick={() => onHdrStitch(peakNits)}
            >
              <Monitor size={14} />
              HDR 线性融合 + 32-bit 拼接 & XDR
            </button>
            <div className="form-grid">
              <button
                className={!hasBrackets ? "primary" : ""}
                disabled={isDemo || !complete || lock}
                onClick={onLinearStitch}
              >
                <Sparkles size={14} />
                16-bit 线性拼接
              </button>
              <button disabled={isDemo || !complete || lock} onClick={onJoinTiff}>
                <Layers size={14} />
                拼接自备 TIFF
              </button>
            </div>
          </div>
        </div>

        {/* Step B: Darktable Film Stock Presets */}
        <div className="card">
          <div className="spread" style={{ marginBottom: 6 }}>
            <div className="row" style={{ gap: 6 }}>
              <Palette size={15} />
              <strong>B · 胶卷去色罩出片（negadoctor）</strong>
            </div>
            <span className={`badge ${darktable?.cli ? "ok" : "muted"}`}>
              {darktable?.cli ? "后台引擎就绪" : "未装 Darktable"}
            </span>
          </div>

          {!darktable?.cli && (
            <div className="note-box" style={{ marginBottom: 8 }}>
              运行 <code className="mono">{darktable?.install_hint || "brew install --cask darktable"}</code> 安装后即可零手动后台出片。
            </div>
          )}

          <div className="brand-filter-bar" style={{ marginBottom: 7 }}>
            {(
              [
                ["all", "全部"],
                ["fuji", "富士 Fuji"],
                ["kodak", "柯达 Kodak"],
                ["cine", "电影卷"],
                ["bw", "黑白"],
              ] as const
            ).map(([key, text]) => (
              <button
                key={key}
                type="button"
                className={`brand-pill ${brandFilter === key ? "active" : ""}`}
                onClick={() => setBrandFilter(key)}
              >
                {text}
              </button>
            ))}
          </div>

          <div className="preset-grid" style={{ marginBottom: 8 }}>
            {filteredPresets.map((p) => (
              <button
                key={p.id}
                type="button"
                disabled={lock}
                className={`preset-card ${p.id === currentPresetId ? "active" : ""}`}
                onClick={() => onSelectPreset(p.id)}
              >
                <strong>{p.short_label}</strong>
                <span className="muted" style={{ fontSize: 11 }}>
                  {p.subtitle || (p.is_bw ? "黑白银盐密度" : "C-41 彩负去橙罩")}
                </span>
              </button>
            ))}
          </div>

          {currentPreset?.description && (
            <div className="muted" style={{ marginBottom: 8, fontSize: 11.5 }}>
              {currentPreset.description}
            </div>
          )}

          <label className="row muted" style={{ marginBottom: 9, cursor: "pointer", fontSize: 12 }}>
            <input
              type="checkbox"
              checked={packet.auto_grade_darktable ?? true}
              disabled={!darktable?.cli}
              onChange={(e) => onToggleAutoGrade(e.target.checked)}
            />
            拼接后自动套用所选胶卷预设后台出片
          </label>

          <div className="form-grid">
            <button
              className="accent"
              disabled={!hasMosaic || !darktable?.cli || lock}
              onClick={() => onGradePreset(currentPresetId, "tiff16")}
            >
              <Wand2 size={14} />
              出片 16-bit TIFF
            </button>
            <button
              disabled={!hasMosaic || !darktable?.cli || lock}
              onClick={() => onGradePreset(currentPresetId, "jpeg")}
            >
              <Sparkles size={14} />
              出片 95% JPG
            </button>
          </div>

          <details style={{ marginTop: 9 }}>
            <summary className="muted" style={{ cursor: "pointer", fontSize: 11.5 }}>
              高级：打开 Darktable 界面精修或套用自定义 .xmp
            </summary>
            <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 7 }}>
              <label className="row muted" style={{ cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={Boolean(packet.auto_open_darktable)}
                  disabled={!darktable?.gui}
                  onChange={(e) => onToggleAutoDarktable(e.target.checked)}
                />
                拼接完自动唤起 Darktable GUI
              </label>
              <input
                type="text"
                placeholder="自定义 .xmp 风格文件路径（可选）"
                value={styleXmp}
                onChange={(e) => setStyleXmp(e.target.value)}
                style={{ fontSize: 12 }}
              />
              <div className="form-grid">
                <button
                  disabled={!hasMosaic || !darktable?.gui || lock}
                  onClick={() => onOpenDarktable(styleXmp.trim() || undefined)}
                  style={{ fontSize: 12 }}
                >
                  <ExternalLink size={13} />
                  打开 Darktable
                </button>
                <button
                  disabled={!hasMosaic || !darktable?.cli || !styleXmp.trim() || lock}
                  onClick={() => onExportDarktable(styleXmp.trim())}
                  style={{ fontSize: 12 }}
                >
                  <Wand2 size={13} />
                  套用 XMP 导出
                </button>
              </div>
            </div>
          </details>
        </div>

        {/* Step C: Apple XDR True HDR Output */}
        <div className="card">
          <div className="spread" style={{ marginBottom: 6 }}>
            <div className="row" style={{ gap: 6 }}>
              <Monitor size={15} />
              <strong>C · Apple XDR 真 HDR 交付</strong>
            </div>
            <span className="badge ok">Rec.2020 PQ</span>
          </div>

          <div className="muted" style={{ marginBottom: 8 }}>
            输出标准 W3C cICP 9/16/0/1 16-bit PQ PNG（及 10-bit AVIF），自动同步上方所选胶卷色彩风格（当前：{currentPreset?.short_label || "自动中性"}），在 XDR 屏幕直接激发高光峰值尼特。
          </div>

          <div className="spread" style={{ marginBottom: 8 }}>
            <label className="row muted">
              峰值亮度
              <select
                value={peakNits}
                onChange={(e) => setPeakNits(Number(e.target.value))}
                style={{ fontSize: 12, padding: "4px 7px" }}
              >
                <option value={600}>600 nit（温和）</option>
                <option value={1000}>1000 nit（XDR 标准）</option>
                <option value={1600}>1600 nit（XDR 极限）</option>
              </select>
            </label>
            <label className="row muted" style={{ cursor: "pointer" }}>
              <input type="checkbox" checked={isNegative} onChange={(e) => setIsNegative(e.target.checked)} />
              负片反转
            </label>
          </div>

          <button
            className="primary"
            style={{ width: "100%" }}
            disabled={!hasMosaic || lock}
            onClick={() => onExportXdr(peakNits, isNegative)}
          >
            <Sparkles size={14} />
            生成 / 更新 {peakNits} nit XDR 文件
          </button>

          {(packet.last_xdr_png || packet.last_xdr_avif) && (
            <div className="form-grid" style={{ marginTop: 7 }}>
              {packet.last_xdr_png && (
                <button className="accent" style={{ fontSize: 12 }} onClick={() => onOpenFolder(packet.last_xdr_png!)}>
                  <ExternalLink size={13} />
                  打开 XDR PNG
                </button>
              )}
              {packet.last_xdr_avif && (
                <button style={{ fontSize: 12 }} onClick={() => onOpenFolder(packet.last_xdr_avif!)}>
                  <ExternalLink size={13} />
                  打开 XDR AVIF
                </button>
              )}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
};
