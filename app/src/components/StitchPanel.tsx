import React, { useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  ArrowLeft,
  ExternalLink,
  FastForward,
  FlipHorizontal2,
  FolderOpen,
  Layers,
  Lock,
  Monitor,
  Palette,
  Sparkles,
  Unlock,
  Wand2,
} from "lucide-react";
import type { DarktableStatus, EnginePacket, FilmStockPreset, GradeAdjustments, ScannerProfile } from "../types";

interface StitchPanelProps {
  packet: EnginePacket | null;
  darktable: DarktableStatus | null;
  presets: FilmStockPreset[];
  scannerProfiles: ScannerProfile[];
  previewUrl: string | null;
  onBackToCapture: () => void;
  onNextFrame: () => void;
  onLinearStitch: () => void;
  onHdrStitch: (peakNits: number) => void;
  onJoinTiff: () => void;
  onOpenFolder: (path: string) => void;
  onSelectScannerProfile: (profileId: string) => void;
  onToggleFlipHorizontal: (enabled: boolean) => void;
  onPreviewChange: (action: GradeAdjustments | "reset" | boolean) => Promise<void>;
  onLockRollDmin: (mode?: "dmin" | "full") => void;
  onClearRollDmin: () => void;
  onToggleNeutralizeHighlights: (enabled: boolean) => void;
  onSelectCalibrationProfile: (path: string | null) => void;
  onOpenChartWizard: () => void;
  onUpdateSpectralPrior: (patch: {
    enabled?: boolean;
    backlight_id?: string;
    camera_id?: string | null;
    strength?: number;
  }) => Promise<void>;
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
    label: "彩色负片 · 诺日士中性（推荐默认）",
    short_label: "诺日士标准中性",
    description: "对齐诺日士 HS-1800 冲印扫描仪色彩曲线，高光白净通透、暗部保留柔润层次。",
    is_bw: false,
  },
];

const FALLBACK_SCANNERS: ScannerProfile[] = [
  {
    id: "noritsu_hs1800",
    label: "诺日士 Noritsu HS-1800",
    short_label: "诺日士 HS-1800",
    subtitle: "宽容中性 · 清透写实",
    description: "对标冲印店主力 Noritsu HS-1800：宽动态、克制中性白点、干净颗粒。",
  },
  {
    id: "frontier_sp3000",
    label: "富士 Frontier SP-3000",
    short_label: "富士 SP-3000",
    subtitle: "暖阳高光 · 青绿暗部",
    description: "模拟富士 SP-3000：暖金高光与微青暗部层次，并附轻度色度颗粒平滑。",
  },
  {
    id: "flextight_x5",
    label: "哈苏 Flextight X5",
    short_label: "哈苏 X5 归档",
    subtitle: "平直宽容 · 精修母版",
    description: "模拟 Hasselblad Flextight X5 归档风格：平直高宽容度，适合后期精修。",
  },
];

export const StitchPanel: React.FC<StitchPanelProps> = ({
  packet,
  darktable,
  presets,
  scannerProfiles,
  previewUrl,
  onBackToCapture,
  onNextFrame,
  onLinearStitch,
  onHdrStitch,
  onJoinTiff,
  onOpenFolder,
  onSelectScannerProfile,
  onToggleFlipHorizontal,
  onPreviewChange,
  onLockRollDmin,
  onClearRollDmin,
  onToggleNeutralizeHighlights,
  onSelectCalibrationProfile,
  onOpenChartWizard,
  onUpdateSpectralPrior,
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
  const [draft, setDraft] = useState<GradeAdjustments | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const rendering = React.useRef(false);
  const queued = React.useRef<GradeAdjustments | null>(null);
  React.useEffect(() => () => { queued.current = null; }, [packet?.session_id]);
  if (!packet) return null;

  const controls = draft ?? {
    exposure_ev: packet.exposure_ev ?? 0,
    warmth: packet.warmth ?? 0,
    tint: packet.tint ?? 0,
  };

  // At most one request in flight. A drag replaces the queued values until release.
  const changePreview = async (action: GradeAdjustments | "reset" | boolean) => {
    if (typeof action === "object") {
      setDraft(action);
      if (rendering.current) {
        queued.current = action;
        return;
      }
    }
    rendering.current = true;
    setPreviewing(true);
    try {
      await onPreviewChange(action);
      while (queued.current) {
        const next = queued.current;
        queued.current = null;
        await onPreviewChange(next);
      }
    } finally {
      rendering.current = false;
      setDraft(null);
      setPreviewing(false);
    }
  };

  const total = packet.plan?.points?.length ?? 0;
  const isFree = packet.scan_mode === "free";
  const complete = isFree ? packet.index >= 2 : total > 0 && packet.index >= total;
  const isDemo = packet.mode === "demo";
  const busy = Boolean(packet.busy || packet.joining);
  const lock = busy || previewing;
  const activeMosaic = packet.last_hdr_mosaic || packet.last_mosaic;
  const hasMosaic = Boolean(activeMosaic);
  const isHdrMaster = Boolean(packet.last_hdr_mosaic);
  const hasBrackets = (packet.bracket_count ?? 1) > 1 || packet.history.some((h) => (h.brackets?.length ?? 0) > 1);
  const presetList = presets.length > 0 ? presets : FALLBACK_PRESETS;
  const scannerList = scannerProfiles.length > 0 ? scannerProfiles : FALLBACK_SCANNERS;
  const currentPresetId = packet.darktable_preset || "auto_color";
  const currentPreset = presetList.find((p) => p.id === currentPresetId) || presetList[0];
  const currentScannerId = packet.scanner_profile || "noritsu_hs1800";
  const currentScanner = scannerList.find((s) => s.id === currentScannerId) || scannerList[0];
  const lockedDmin = packet.locked_dmin_rgb && packet.locked_dmin_rgb.length === 3 ? packet.locked_dmin_rgb : null;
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
                FilmDesk 将自动校正手推微旋角，生成 16/32-bit 线性无损归档母版，并通过内置密度域反相引擎直出正片（亦保留 Darktable GUI 手动精修出口）。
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

        {/* Step B: Physical Density-Domain Scanner & Film Stock Presets */}
        <div className="card">
          <div className="spread" style={{ marginBottom: 6 }}>
            <div className="row" style={{ gap: 6 }}>
              <Palette size={15} />
              <strong>B · 物理密度域去色罩出片</strong>
            </div>
            <span className="badge ok">密度引擎就绪</span>
          </div>

          <div className="muted" style={{ fontSize: 11.5, marginBottom: 6 }}>
            扫描仪风格预设（对数密度域 3×3 经验解串扰矩阵 + 特征曲线）：
          </div>
          <div className="brand-filter-bar" style={{ marginBottom: 6 }}>
            {scannerList.map((s) => (
              <button
                key={s.id}
                type="button"
                disabled={lock}
                className={`brand-pill ${currentScannerId === s.id ? "active" : ""}`}
                onClick={() => onSelectScannerProfile(s.id)}
                title={s.description}
              >
                {s.short_label}
              </button>
            ))}
          </div>
          <div className="muted" style={{ fontSize: 11, marginBottom: 8 }}>
            {currentScanner.description}
          </div>

          {/* Roll-Lock Recipe / Dmin + Highlight Neutralize + Flip + Auto Crop */}
          <div
            className="note-box"
            style={{
              marginBottom: 9,
              padding: "7px 9px",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div className="spread" style={{ gap: 6, flexWrap: "wrap" }}>
              <span style={{ fontSize: 11.5 }}>
                {lockedDmin ? (
                  <>
                    <Lock size={12} style={{ verticalAlign: -2, marginRight: 4 }} />
                    {packet.roll_lock_mode === "full" ? "整卷全参数已锁：" : "仅锁片基 Dmin："}
                    <code className="mono">{lockedDmin.map((v) => v.toFixed(3)).join(" / ")}</code>
                  </>
                ) : (
                  <span className="muted">整卷模式：未锁定（当前为逐帧自动估算）</span>
                )}
              </span>
              {lockedDmin ? (
                <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                  {packet.roll_lock_mode === "dmin" && (
                    <button
                      type="button"
                      disabled={lock || !hasMosaic}
                      style={{ padding: "2px 7px", fontSize: 11 }}
                      onClick={() => onLockRollDmin("full")}
                      title="保留当前实测片基 Dmin，用当前代表画格锁定黑位、斜率、白点与 XDR 锚点"
                    >
                      <Lock size={11} />
                      保留实测片基，用当前画格锁全参数
                    </button>
                  )}
                  <button
                    type="button"
                    className="ghost"
                    disabled={lock}
                    style={{ padding: "2px 7px", fontSize: 11 }}
                    onClick={onClearRollDmin}
                  >
                    <Unlock size={11} />
                    解锁
                  </button>
                </div>
              ) : (
                <div className="row" style={{ gap: 4 }}>
                  <button
                    type="button"
                    disabled={lock || !hasMosaic}
                    style={{ padding: "2px 7px", fontSize: 11 }}
                    onClick={() => onLockRollDmin("full")}
                    title="固定当前整套分析参数（片基+黑位+斜率+白点+XDR锚点），同卷相同灰块零漂移"
                  >
                    <Lock size={11} />
                    全参数锁整卷
                  </button>
                  <button
                    type="button"
                    className="ghost"
                    disabled={lock || (!hasMosaic && !packet.last_dmin_rgb)}
                    style={{ padding: "2px 6px", fontSize: 11 }}
                    onClick={() => onLockRollDmin("dmin")}
                    title="仅锁定片基 Dmin，仍保留逐帧自动黑白场"
                  >
                    仅锁片基
                  </button>
                </div>
              )}
            </div>
            {lockedDmin && (packet.locked_dmin_source || packet.locked_roll_recipe) && (
              <div className="muted mono" style={{ fontSize: 10.5 }}>
                片基来源：{packet.locked_dmin_source || "未记录"}
                {packet.roll_lock_mode === "full" &&
                typeof packet.locked_roll_recipe?.tone_source === "string" &&
                packet.locked_roll_recipe.tone_source
                  ? ` · 阶调参考：${packet.locked_roll_recipe.tone_source}`
                  : ""}
                {packet.roll_lock_exposure?.shutter ? ` · 快门 ${packet.roll_lock_exposure.shutter}` : ""}
              </div>
            )}
            {packet.roll_lock_warning && (
              <div style={{ fontSize: 11, color: "#f59e0b" }}>
                ⚠ {packet.roll_lock_warning}
              </div>
            )}
            <label className="row muted" style={{ cursor: "pointer", fontSize: 11.5 }}>
              <input
                type="checkbox"
                checked={packet.neutralize_highlights ?? true}
                disabled={lock || packet.roll_lock_mode === "full" || Boolean(packet.calibration_profile_path)}
                onChange={(e) => onToggleNeutralizeHighlights(e.target.checked)}
              />
              自动中和高光色偏（取消勾选固定斜率为 1；配合实测片基可更好保留环境色）
            </label>
            <div
              style={{
                borderTop: "1px solid var(--border)",
                paddingTop: 6,
                marginTop: 2,
                display: "flex",
                flexDirection: "column",
                gap: 5,
              }}
            >
              <div className="spread" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="muted" style={{ fontSize: 11.5 }}>
                  色彩引擎模式：
                  <strong style={{ color: "var(--accent)", marginLeft: 4 }}>
                    {packet.calibration_profile_path
                      ? "③ 实测色卡标定 (calibrated)"
                      : packet.spectral_prior_enabled
                      ? "② 相机光谱先验 (theoretical_prior)"
                      : "① 经验风格 (density)"}
                  </strong>
                </span>
                <div className="row" style={{ gap: 4 }}>
                  <button
                    type="button"
                    className={!packet.calibration_profile_path && !packet.spectral_prior_enabled ? "accent" : "ghost"}
                    disabled={lock}
                    style={{ padding: "2px 6px", fontSize: 11 }}
                    onClick={async () => {
                      if (packet.calibration_profile_path) onSelectCalibrationProfile(null);
                      if (packet.spectral_prior_enabled) await onUpdateSpectralPrior({ enabled: false });
                    }}
                  >
                    经验风格
                  </button>
                  <button
                    type="button"
                    className={!packet.calibration_profile_path && packet.spectral_prior_enabled ? "accent" : "ghost"}
                    disabled={lock}
                    style={{ padding: "2px 6px", fontSize: 11 }}
                    title="使用内置 52 款相机实测 SSF + CIE 灯板光谱推导理论解串扰矩阵（非实拍标定）"
                    onClick={async () => {
                      if (packet.calibration_profile_path) onSelectCalibrationProfile(null);
                      await onUpdateSpectralPrior({ enabled: true });
                    }}
                  >
                    光谱先验
                  </button>
                  <button
                    type="button"
                    className={packet.calibration_profile_path ? "accent" : "ghost"}
                    disabled={lock}
                    style={{ padding: "2px 6px", fontSize: 11 }}
                    onClick={onOpenChartWizard}
                  >
                    4角色卡标定
                  </button>
                </div>
              </div>

              {!packet.calibration_profile_path && packet.spectral_prior_enabled && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div className="spread muted" style={{ fontSize: 11 }}>
                    <span>
                      理论物理先验（{packet.optical_diagnostics?.camera_label || packet.spectral_prior_camera_id || "未匹配机身"} ×{" "}
                      {packet.spectral_prior_backlight || "LED-B5"}）
                    </span>
                    <span className="mono">{Math.round((packet.spectral_prior_strength ?? 0.35) * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    disabled={lock}
                    value={packet.spectral_prior_strength ?? 0.35}
                    onChange={(e) => onUpdateSpectralPrior({ strength: Number(e.target.value) })}
                  />
                  <div className="muted" style={{ fontSize: 10.5 }}>
                    注：理论先验仅反映传感器+灯板光谱特性，不代表某卷胶片的实拍标定精度。
                  </div>
                </div>
              )}

              <div className="spread" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="muted" style={{ fontSize: 11 }}>
                  {packet.calibration_profile_path ? (
                    <span className="mono">
                      已载入：
                      {packet.calibration_profile_summary?.metadata?.film_stock ||
                        packet.calibration_profile_path.split("/").pop()}
                      {packet.calibration_profile_summary?.model ? ` · ${packet.calibration_profile_summary.model}` : ""}
                    </span>
                  ) : (
                    "或直接加载已有的 .filmdesk_calib.json 标定文件"
                  )}
                </span>
                {packet.calibration_profile_path ? (
                  <button
                    type="button"
                    className="ghost"
                    disabled={lock}
                    style={{ padding: "2px 7px", fontSize: 11 }}
                    onClick={() => onSelectCalibrationProfile(null)}
                  >
                    清除标定
                  </button>
                ) : (
                  <button
                    type="button"
                    className="ghost"
                    disabled={lock}
                    style={{ padding: "2px 7px", fontSize: 11 }}
                    onClick={async () => {
                      try {
                        const picked = await open({
                          multiple: false,
                          directory: false,
                          filters: [{ name: "FilmDesk Calibration", extensions: ["json"] }],
                        });
                        if (typeof picked === "string" && picked) {
                          onSelectCalibrationProfile(picked);
                        }
                      } catch {
                        const manual = window.prompt("请输入 .filmdesk_calib.json 文件路径：");
                        if (manual && manual.trim()) onSelectCalibrationProfile(manual.trim());
                      }
                    }}
                  >
                    加载 .filmdesk_calib.json
                  </button>
                )}
              </div>
              {packet.calibration_profile_path && packet.calibration_dmin_status && (
                <div className="muted mono" style={{ fontSize: 10.5, lineHeight: 1.55 }}>
                  <div>
                    标定片基 B：{packet.calibration_dmin_status.calibration_dmin.map((v) => v.toFixed(3)).join(" / ")}
                    {" · "}本卷片基 B：
                    {packet.calibration_dmin_status.current_roll_dmin
                      ? packet.calibration_dmin_status.current_roll_dmin.map((v) => v.toFixed(3)).join(" / ")
                      : "未实测"}
                  </div>
                  <div>
                    实际采用 B_eff：{packet.calibration_dmin_status.effective_dmin.map((v) => v.toFixed(3)).join(" / ")}（
                    {packet.calibration_dmin_status.dmin_policy === "linear_gain_normalized"
                      ? `线性通量归一 ×${packet.calibration_dmin_status.linear_gain_factor.toFixed(3)}`
                      : packet.calibration_dmin_status.dmin_policy === "calibration_dmin_preserved_mismatch_warning"
                      ? "通道比偏移，已保留标定片基"
                      : "沿用标定默认片基"}
                    ）
                  </div>
                  {packet.calibration_dmin_status.warning && (
                    <div style={{ color: "#f59e0b", fontFamily: "inherit" }}>
                      ⚠ {packet.calibration_dmin_status.warning}
                    </div>
                  )}
                </div>
              )}
              {packet.calibration_profile_warning && (
                <div style={{ fontSize: 11, color: "#f59e0b" }}>
                  ⚠ {packet.calibration_profile_warning}
                </div>
              )}
              {packet.preview_stale && (
                <div style={{ fontSize: 11, color: "#f59e0b" }}>
                  ⚠ 当前预览尚未按最新色彩模式更新，请点击重新预览或导出。
                </div>
              )}
            </div>
            <label className="row muted" style={{ cursor: "pointer", fontSize: 11.5 }}>
              <input
                type="checkbox"
                checked={Boolean(packet.flip_horizontal)}
                disabled={lock}
                onChange={(e) => onToggleFlipHorizontal(e.target.checked)}
              />
              <FlipHorizontal2 size={12} />
              药膜面翻拍 · 导出正片与 XDR 时自动水平镜像回正
            </label>
            <label className="row muted" style={{ cursor: "pointer", fontSize: 11.5 }}>
              <input
                type="checkbox"
                checked={Boolean(packet.auto_crop)}
                disabled={lock}
                onChange={(e) => changePreview(e.target.checked)}
              />
              自动紧贴画框裁切（去除片夹黑边）
            </label>
          </div>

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

          <div className="note-box" style={{ marginBottom: 9, display: "grid", gap: 5 }}>
            <div className="spread">
              <strong>暗房微调</strong>
              <span className="muted">{previewing ? "预览中…" : hasMosaic ? "实时预览" : "拼接后可预览"}</span>
              <button
                type="button"
                className="ghost"
                disabled={lock}
                style={{ padding: "2px 8px", fontSize: 11 }}
                onClick={() => changePreview("reset")}
              >
                重置
              </button>
            </div>
            {([
              ["exposure_ev", "曝光", 1.5],
              ["warmth", "色温 · 冷 ↔ 暖", 1],
              ["tint", "色调 · 绿 ↔ 品红", 1],
            ] as const).map(([key, label, limit]) => (
              <label
                key={key}
                style={{ display: "grid", gridTemplateColumns: "98px 1fr 68px", alignItems: "center", gap: 6, fontSize: 12 }}
              >
                {label}
                <input
                  type="range"
                  min={-limit}
                  max={limit}
                  step={0.01}
                  value={controls[key]}
                  aria-label={label}
                  disabled={!hasMosaic || busy || (previewing && !draft)}
                  style={{ width: "100%", minWidth: 0, margin: 0, accentColor: "var(--accent)" }}
                  onChange={(e) => changePreview({ ...controls, [key]: e.target.valueAsNumber })}
                />
                <span className="mono" style={{ textAlign: "right" }}>
                  {controls[key] > 0 ? "+" : ""}{controls[key].toFixed(2)}{key === "exposure_ev" ? " EV" : ""}
                </span>
              </label>
            ))}
          </div>

          <label className="row muted" style={{ marginBottom: 9, cursor: "pointer", fontSize: 12 }}>
            <input
              type="checkbox"
              checked={packet.auto_grade_darktable ?? true}
              onChange={(e) => onToggleAutoGrade(e.target.checked)}
            />
            拼接后自动套用所选扫描仪内核与胶卷预设出片
          </label>

          <div className="form-grid">
            <button
              className="accent"
              disabled={!hasMosaic || lock}
              onClick={() => onGradePreset(currentPresetId, "tiff16")}
            >
              <Wand2 size={14} />
              出片 16-bit TIFF
            </button>
            <button
              disabled={!hasMosaic || lock}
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
