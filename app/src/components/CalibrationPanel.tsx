import React from "react";
import { ArrowRight, CheckCircle2, Lock, Ruler, ShieldAlert, ShieldCheck, SunMedium, Unlock, Zap } from "lucide-react";
import type { ColorPriorsInfo, EnginePacket } from "../types";

interface CalibrationPanelProps {
  packet: EnginePacket | null;
  priors: ColorPriorsInfo | null;
  onDetectPerfs: () => void;
  onShootCalibRaw: () => void;
  onFlatField: (clear: boolean) => Promise<void>;
  onLockRollBase: () => Promise<void>;
  onClearRollLock: () => Promise<void>;
  onToggleRollGuard: (enabled: boolean) => Promise<void>;
  onUpdateSpectralPrior: (patch: {
    enabled?: boolean;
    backlight_id?: string;
    camera_id?: string | null;
    strength?: number;
  }) => Promise<void>;
  onApplyWidth: (widthMm: number) => void;
  onApplyShutter: (shutter: string) => void;
  onProceedCapture: () => void;
}

export const CalibrationPanel: React.FC<CalibrationPanelProps> = ({
  packet,
  priors,
  onDetectPerfs,
  onShootCalibRaw,
  onFlatField,
  onLockRollBase,
  onClearRollLock,
  onToggleRollGuard,
  onUpdateSpectralPrior,
  onApplyWidth,
  onApplyShutter,
  onProceedCapture,
}) => {
  const [savingFlat, setSavingFlat] = React.useState(false);
  const [lockingBase, setLockingBase] = React.useState(false);

  const updateFlat = async (clear: boolean) => {
    if (clear && !window.confirm(`确认清除平场母版？\n${packet?.flat_field_path}`)) return;
    setSavingFlat(true);
    try {
      await onFlatField(clear);
    } finally {
      setSavingFlat(false);
    }
  };

  const lockBaseNow = async () => {
    setLockingBase(true);
    try {
      await onLockRollBase();
    } finally {
      setLockingBase(false);
    }
  };

  const index = packet?.index ?? 0;
  const lock = Boolean(savingFlat || lockingBase || packet?.busy || packet?.joining);
  const isUsb = packet?.mode === "usb";
  const cal = packet?.cal;
  const channels = packet?.stats?.channels;
  const rec = packet?.stats?.recommendation;
  const hasLockedBase = Boolean(packet?.locked_dmin_rgb && packet.locked_dmin_rgb.length === 3);
  const guardEnabled = packet?.roll_capture_guard ?? true;
  const diag = packet?.optical_diagnostics ?? priors?.diagnostics ?? null;
  const currentBacklight = packet?.spectral_prior_backlight || priors?.backlight_id || "LED-B5";
  const matchedCamId = packet?.spectral_prior_camera_id || diag?.matched_camera_id || priors?.matched_camera_id || "";
  const bound = packet?.roll_lock_exposure;

  return (
    <div className="card">
      <div className="spread" style={{ marginBottom: 10 }}>
        <div>
          <strong>① 固定三步翻拍工作流：拍光源 → 拍片基 → 锁参数开拍</strong>
          <div className="muted">
            严格按「1. 空白灯板平场 → 2. 本卷空白片头定快门并锁片基 → 3. 启用防漂移护栏」准备，整卷 36 张零漂移连扫。
          </div>
        </div>
        <div className="row" style={{ flexShrink: 0 }}>
          <button disabled={index > 0 || lock} onClick={onDetectPerfs}>
            <Ruler size={14} />
            检测齿孔定标
          </button>
          <button disabled={!isUsb || index > 0 || lock} onClick={onShootCalibRaw}>
            <SunMedium size={14} />
            拍校准 RAW（不占格）
          </button>
          {cal && index === 0 && (
            <button
              className="accent"
              disabled={lock}
              onClick={() => onApplyWidth(Number(cal.width_mm.toFixed(2)))}
            >
              <CheckCircle2 size={14} />
              采用 {cal.width_mm.toFixed(2)} mm
            </button>
          )}
          <button className="primary" onClick={onProceedCapture}>
            进入推片采集
            <ArrowRight size={14} />
          </button>
        </div>
      </div>

      {/* Step 1: Light Source / Flat-Field */}
      <div className="note-box" style={{ marginBottom: 8 }}>
        <div className="spread" style={{ flexWrap: "wrap", gap: 6 }}>
          <div className="row" style={{ gap: 8 }}>
            <strong style={{ fontSize: 12.5 }}>步骤 1 · 拍空白光源（平场校准）</strong>
            <span className={`badge ${packet?.flat_field_active ? "ok" : "muted"}`} title={packet?.flat_field_path}>
              {packet?.flat_field_active ? "✓ 平场已就绪（倍率不变可一直复用）" : "未设置平场"}
            </span>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <button disabled={!packet || lock || packet.auto} onClick={() => updateFlat(false)}>
              {savingFlat ? "处理中…" : "用最新校准 RAW 生成平场"}
            </button>
            <button className="ghost" disabled={lock || !packet?.flat_field_active} onClick={() => updateFlat(true)}>
              清除平场
            </button>
          </div>
        </div>
        <div className="muted" style={{ marginTop: 4, fontSize: 11.5 }}>
          移除底片和片夹，固定光圈与倍率，对空白灯板拍 1 张校准 RAW 并点击生成。HDR 融合后自动在 float32 域乘算平场增益。
        </div>
      </div>

      {/* Step 2: Unexposed Film Base + Base Shutter */}
      <div className="note-box" style={{ marginBottom: 8 }}>
        <div className="spread" style={{ flexWrap: "wrap", gap: 6 }}>
          <div className="row" style={{ gap: 8 }}>
            <strong style={{ fontSize: 12.5 }}>步骤 2 · 拍本卷空白片头（定基准快门 + 实测片基 B）</strong>
            <span className={`badge ${hasLockedBase ? "ok" : "muted"}`}>
              {hasLockedBase
                ? `✓ 已锁片基 (${packet!.locked_dmin_rgb!.map((v) => v.toFixed(3)).join(" / ")})`
                : "待测本卷片基"}
            </span>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <button disabled={lock || (!isUsb && !hasLockedBase)} onClick={lockBaseNow}>
              <Lock size={12} />
              {lockingBase ? "采样中…" : "将最新空白片头锁为本卷片基"}
            </button>
            {hasLockedBase && (
              <button className="ghost" disabled={lock} onClick={() => onClearRollLock()}>
                <Unlock size={12} />
                解除锁卷
              </button>
            )}
          </div>
        </div>
        <div className="muted" style={{ marginTop: 4, fontSize: 11.5 }}>
          将冲洗好的胶片移至未曝光透明橙色片头，先拍 1 张校准 RAW 定好本卷基准快门（全程不再改动），再点击锁定片基。后续「全参数锁整卷」将自动保留此处实测片基。
        </div>
      </div>

      {/* Step 3: Optical Setup + Anti-Drift Guard */}
      <div className="note-box" style={{ marginBottom: 8 }}>
        <div className="spread" style={{ flexWrap: "wrap", gap: 8 }}>
          <div className="row" style={{ gap: 8 }}>
            <strong style={{ fontSize: 12.5 }}>步骤 3 · 光学光谱配置 & 拍摄防漂移护栏</strong>
            <span className={`badge ${matchedCamId ? "ok" : "muted"}`}>
              {matchedCamId ? `✓ SSF 命中：${diag?.camera_label || matchedCamId}` : "未匹配内置相机 SSF"}
            </span>
          </div>
          <label className="row" style={{ cursor: "pointer", fontSize: 12 }}>
            <input
              type="checkbox"
              checked={guardEnabled}
              disabled={lock}
              onChange={(e) => onToggleRollGuard(e.target.checked)}
            />
            {guardEnabled ? <ShieldCheck size={14} color="var(--ok)" /> : <ShieldAlert size={14} color="#f59e0b" />}
            <span>拍摄期防漂移硬拦截（锁卷后禁止修改快门/ISO/光圈，拨盘漂移自动急停）</span>
          </label>
        </div>

        <div className="row" style={{ gap: 10, marginTop: 8, flexWrap: "wrap", alignItems: "center" }}>
          <label className="row muted" style={{ fontSize: 12, gap: 6 }}>
            <span>翻拍灯板光谱：</span>
            <select
              value={currentBacklight}
              disabled={lock}
              onChange={(e) => onUpdateSpectralPrior({ backlight_id: e.target.value })}
              style={{ fontSize: 12, padding: "3px 6px" }}
            >
              {(priors?.illuminants || [
                { id: "LED-B5", label: "CIE LED-B5 (日光荧光粉 LED ~6598K, Ra ≈ 80.3)" },
                { id: "LED-B3", label: "CIE LED-B3 (中性白 LED ~4103K)" },
                { id: "LED-B1", label: "CIE LED-B1 (暖白 LED ~2733K)" },
                { id: "LED-RGB1", label: "CIE LED-RGB1 (单次三峰 RGB LED ~2840K, Ra ≈ 57.4)" },
                { id: "D65", label: "CIE D65 标准日光 (6504K)" },
                { id: "A", label: "CIE A 钨丝灯 (2856K)" },
              ]).map((ill) => (
                <option key={ill.id} value={ill.id}>
                  {ill.id} · {ill.label}
                </option>
              ))}
            </select>
          </label>
          {priors?.cameras && priors.cameras.length > 0 && (
            <label className="row muted" style={{ fontSize: 12, gap: 6 }}>
              <span>相机 SSF：</span>
              <select
                value={matchedCamId}
                disabled={lock}
                onChange={(e) => onUpdateSpectralPrior({ camera_id: e.target.value || null })}
                style={{ fontSize: 12, padding: "3px 6px", maxWidth: 230 }}
              >
                <option value="">自动识别（当前机身）</option>
                {priors.cameras.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.manufacturer} {c.model}
                  </option>
                ))}
              </select>
            </label>
          )}
          {diag?.base_blue_transmission_loss_ev != null && (
            <span className="badge mono" style={{ fontSize: 11 }} title="相对空灯板的理论片基蓝光透射损失 log2(B_empty / B_film)">
              空灯板蓝光损失：-{diag.base_blue_transmission_loss_ev.toFixed(2)} EV
            </span>
          )}
          {diag?.blue_vs_max_channel_ev != null && (
            <span className="badge mono" style={{ fontSize: 11 }} title="穿片后最强通道与蓝通道比值 log2(max(RGB_film) / B_film)">
              穿片强/蓝比：{diag.blue_vs_max_channel_ev.toFixed(2)} EV
            </span>
          )}
          {diag?.blue_vs_red_ev != null && (
            <span className="badge mono" style={{ fontSize: 11 }} title="穿片后红通道与蓝通道比值 log2(R_film / B_film)">
              穿片红/蓝比：{diag.blue_vs_red_ev.toFixed(2)} EV
            </span>
          )}
        </div>

        {diag?.advice && (
          <div className="muted" style={{ marginTop: 5, fontSize: 11.5 }}>
            {diag.advice}
          </div>
        )}

        {bound && (bound.shutter || bound.iso || bound.aperture) && (
          <div className="muted mono" style={{ marginTop: 5, fontSize: 11 }}>
            已锁定整卷翻拍基准（重启自动保持）：快门 {bound.shutter || "未读"} · ISO {bound.iso || "未读"} · 光圈{" "}
            {bound.aperture || "未读"} · 平场 {bound.flat_field_active ? `开 (${(bound.flat_field_sha256 || "").slice(0, 8)})` : "关"}
          </div>
        )}

        {packet?.roll_lock_warning && (
          <div style={{ marginTop: 6, fontSize: 12, color: "#f59e0b", fontWeight: 600 }}>
            ⚠ {packet.roll_lock_warning}
          </div>
        )}
      </div>

      {cal && (
        <div className="row" style={{ alignItems: "flex-start", gap: 14, marginTop: 8 }}>
          {cal.preview && (
            <img
              src={`data:image/jpeg;base64,${cal.preview}`}
              alt="齿孔标定结果"
              style={{ width: 240, borderRadius: 8, border: "1px solid var(--border)" }}
            />
          )}
          <div className="mono" style={{ fontSize: 12.5, display: "flex", flexDirection: "column", gap: 3 }}>
            <div>来源：{cal.src === "raw" ? "校准 RAW" : cal.src === "jpeg" ? "校准 JPEG" : "实时预览"}</div>
            <div>检出孔数：{cal.centers.length} 个 · 单节距：{cal.px_pitch.toFixed(2)} px</div>
            <div>片边倾角：{cal.tilt.toFixed(2)}°</div>
            <div style={{ color: "var(--ok)", fontWeight: 700 }}>
              实测视野宽：{cal.width_mm.toFixed(2)} mm（放大率约 {cal.mag.toFixed(3)}×）
            </div>
          </div>
        </div>
      )}

      {channels && (
        <div style={{ marginTop: 12 }}>
          <div className="spread">
            <strong style={{ fontSize: 13 }}>
              原生 Bayer RAW 逐通道统计（{packet?.stats?.width} × {packet?.stats?.height}
              {rec?.exif_exposure_sec
                ? ` · CR2 EXIF 实测 ${rec.exif_shutter || packet?.stats?.measured_shutter}s (${rec.exif_exposure_sec}s)`
                : packet?.stats?.measured_shutter
                ? ` · 测光快门 ${packet.stats.measured_shutter}`
                : ""}
              ）
            </strong>
            <div className="row" style={{ gap: 8 }}>
              {rec?.mode === "hdr" && rec.single_safe_shutter && (
                <span className="badge mono" style={{ fontSize: 11 }}>
                  单张零削波档：{rec.single_safe_shutter}s → HDR 0EV 提亮 +{rec.hdr_boost_ev ?? 0} EV
                </span>
              )}
              {rec && Math.abs(rec.delta_ev) >= 0.22 && index === 0 && (
                <button
                  className="accent"
                  style={{ padding: "4px 10px", fontSize: 12 }}
                  disabled={lock}
                  onClick={() => onApplyShutter(rec.recommended_shutter)}
                >
                  <Zap size={13} />
                  一键切至{rec.mode === "hdr" ? " 0EV 基准" : "建议快门"} {rec.recommended_shutter}s（
                  {rec.delta_ev > 0 ? "+" : ""}
                  {rec.delta_ev.toFixed(1)} EV）
                </button>
              )}
            </div>
          </div>

          {(rec?.message || packet?.stats?.exposure_advice) && (
            <div
              className={`note-box ${rec?.status === "overexposed" ? "danger" : rec?.status === "ok" ? "ok" : ""}`}
              style={{ marginTop: 8 }}
            >
              {rec?.message || packet?.stats?.exposure_advice}
            </div>
          )}

          {rec?.brackets_preview && rec.brackets_preview.length > 0 && (
            <div className="kv-grid" style={{ marginTop: 8 }}>
              {rec.brackets_preview.map((b) => (
                <div
                  key={`${b.ev}:${b.shutter}`}
                  className="kv-item"
                  style={Math.abs(b.ev) < 0.01 ? { borderColor: "var(--accent)" } : undefined}
                >
                  <div className="spread mono">
                    <strong>{b.ev > 0 ? `+${b.ev}` : b.ev} EV</strong>
                    <span className="badge">{b.shutter} s</span>
                  </div>
                  <div className="muted" style={{ marginTop: 3, fontSize: 11.5 }}>
                    {b.role}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="kv-grid" style={{ marginTop: 8 }}>
            {Object.entries(channels).map(([ch, stat]) => {
              const highClip = stat.clip_pct > 0.15;
              return (
                <div key={ch} className="kv-item" style={highClip ? { borderColor: "var(--danger)" } : undefined}>
                  <div className="spread">
                    <strong className="mono">{ch} 通道</strong>
                    <span className={`badge ${highClip ? "danger" : "ok"}`}>P99.9 {stat.p999.toFixed(1)}%</span>
                  </div>
                  <div className="muted mono" style={{ marginTop: 4, fontSize: 11.5 }}>
                    {stat.p92 != null && (
                      <>
                        P92：{stat.p92.toFixed(1)}% · P50：{(stat.p50 ?? 0).toFixed(1)}%
                        <br />
                      </>
                    )}
                    触顶：{stat.clip_pct.toFixed(3)}%（≥98%：{stat.near_pct.toFixed(2)}%）
                    <br />
                    黑/白：{stat.black} / {stat.white}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
