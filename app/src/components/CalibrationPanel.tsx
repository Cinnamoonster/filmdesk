import React from "react";
import { ArrowRight, CheckCircle2, Ruler, SunMedium, Zap } from "lucide-react";
import type { EnginePacket } from "../types";

interface CalibrationPanelProps {
  packet: EnginePacket | null;
  onDetectPerfs: () => void;
  onShootCalibRaw: () => void;
  onFlatField: (clear: boolean) => Promise<void>;
  onApplyWidth: (widthMm: number) => void;
  onApplyShutter: (shutter: string) => void;
  onProceedCapture: () => void;
}

export const CalibrationPanel: React.FC<CalibrationPanelProps> = ({
  packet,
  onDetectPerfs,
  onShootCalibRaw,
  onFlatField,
  onApplyWidth,
  onApplyShutter,
  onProceedCapture,
}) => {
  const [savingFlat, setSavingFlat] = React.useState(false);
  const updateFlat = async (clear: boolean) => {
    if (clear && !window.confirm(`确认清除平场母版？\n${packet?.flat_field_path}`)) return;
    setSavingFlat(true);
    try {
      await onFlatField(clear);
    } finally {
      setSavingFlat(false);
    }
  };
  const index = packet?.index ?? 0;
  const lock = Boolean(savingFlat || packet?.busy || packet?.joining);
  const isUsb = packet?.mode === "usb";
  const cal = packet?.cal;
  const channels = packet?.stats?.channels;
  const rec = packet?.stats?.recommendation;

  return (
    <div className="card">
      <div className="spread" style={{ marginBottom: 10 }}>
        <div>
          <strong>① 视野倍率定标 & 14-bit RAW 精确测光</strong>
          <div className="muted">
            微距倍率不变时仅需测一次齿孔视野宽；将画面移至包含本格最薄暗部（或片基边缘）处拍 1 张校准 RAW 即可一步锁定曝光。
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

      <div className="note-box" style={{ marginBottom: 8 }}>
        <div className="spread" style={{ flexWrap: "wrap" }}>
          <span className={`badge ${packet?.flat_field_active ? "ok" : "muted"}`} title={packet?.flat_field_path}>
            {packet?.flat_field_active ? "平场暗角校正已启用" : "未设置平场"}
          </span>
          <div className="row">
            <button disabled={!packet || lock || packet.auto} onClick={() => updateFlat(false)}>
              {savingFlat ? "处理中…" : "将最新测光原片设为平场暗角母版"}
            </button>
            <button className="ghost" disabled={lock || !packet?.flat_field_active} onClick={() => updateFlat(true)}>
              清除平场
            </button>
          </div>
        </div>
        <div className="muted" style={{ marginTop: 5 }}>
          移除底片和片夹，保持倍率与光圈不变，对空白灯板拍一张校准 RAW。平场用于此工作区后续的线性和 HDR 拼接。
        </div>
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
