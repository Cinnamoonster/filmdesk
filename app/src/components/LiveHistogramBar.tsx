import React from "react";
import { AlertTriangle, CheckCircle2, SunMedium, Zap } from "lucide-react";
import type { ExposureRecommendation, LiveExposureInfo } from "../types";

interface LiveHistogramBarProps {
  exposure: LiveExposureInfo | null | undefined;
  recommendation?: ExposureRecommendation | null;
  isUsb: boolean;
  canShootCalib: boolean;
  onShootCalibRaw: () => void;
  onApplyShutter: (shutter: string) => void;
}

function buildAreaPath(values: number[], w: number, h: number): string {
  if (!values || values.length === 0) return "";
  const n = values.length;
  const step = w / Math.max(1, n - 1);
  let d = `M 0 ${h}`;
  for (let i = 0; i < n; i++) {
    const x = (i * step).toFixed(1);
    const y = (h - Math.max(0, Math.min(1, values[i])) * (h - 2)).toFixed(1);
    d += ` L ${x} ${y}`;
  }
  d += ` L ${w} ${h} Z`;
  return d;
}

export const LiveHistogramBar: React.FC<LiveHistogramBarProps> = ({
  exposure,
  recommendation,
  isUsb,
  canShootCalib,
  onShootCalibRaw,
  onApplyShutter,
}) => {
  if (!exposure) return null;

  const w = 256;
  const h = 54;
  const isClip = exposure.level === "clip";
  const isBright = exposure.level === "bright";
  const isDark = exposure.level === "dark";
  const bCount = exposure.bracket_count ?? 1;
  const bStep = exposure.bracket_step_ev ?? 2.0;
  const isHdr = bCount > 1;

  const statusColor = isClip
    ? "#ff6b57"
    : isBright
    ? "#f0b44c"
    : isDark
    ? "#6aa8ff"
    : "#2ea67a";

  const previewBrackets = recommendation?.brackets_preview ?? [];

  return (
    <div
      style={{
        marginTop: 10,
        paddingTop: 10,
        borderTop: "1px solid rgba(255,255,255,0.12)",
        display: "grid",
        gridTemplateColumns: "230px minmax(0, 1fr)",
        gap: 12,
        alignItems: "center",
      }}
    >
      {/* RGB 64-bin live histogram */}
      <div
        style={{
          background: "#050908",
          border: `1px solid ${isClip ? "rgba(255,107,87,0.75)" : "rgba(255,255,255,0.14)"}`,
          borderRadius: 8,
          padding: "4px 6px",
        }}
      >
        <div className="spread mono" style={{ fontSize: 10, opacity: 0.85, marginBottom: 2 }}>
          <span>{isHdr ? `HDR ${bCount}×±${bStep}EV` : "单张 ETTR"}</span>
          <span style={{ color: statusColor }}>
            R:{exposure.clip_pct.R}% G:{exposure.clip_pct.G}% B:{exposure.clip_pct.B}%
          </span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 48, display: "block" }}>
          {/* Grid quarters */}
          {[0.25, 0.5, 0.75].map((f) => (
            <line
              key={f}
              x1={w * f}
              y1={0}
              x2={w * f}
              y2={h}
              stroke="rgba(255,255,255,0.08)"
              strokeWidth="1"
            />
          ))}
          <path d={buildAreaPath(exposure.hist.R, w, h)} fill="rgba(255, 82, 82, 0.42)" stroke="#ff5252" strokeWidth="1" />
          <path d={buildAreaPath(exposure.hist.G, w, h)} fill="rgba(72, 214, 132, 0.36)" stroke="#48d684" strokeWidth="1" />
          <path d={buildAreaPath(exposure.hist.B, w, h)} fill="rgba(86, 162, 255, 0.40)" stroke="#56a2ff" strokeWidth="1" />
          {/* Rightmost highlight clipping marker */}
          {exposure.max_clip_pct >= 0.3 && (
            <rect x={w - 4} y={0} width={4} height={h} fill={isClip ? "#ff4d4d" : "#f0b44c"} opacity={0.85} />
          )}
        </svg>
      </div>

      {/* Live exposure advice + one-click RAW calibration & shutter fix */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6, minWidth: 0 }}>
        <div className="row" style={{ gap: 6, flexWrap: "nowrap", alignItems: "flex-start" }}>
          {isClip || isBright ? (
            <AlertTriangle size={15} style={{ color: statusColor, flexShrink: 0, marginTop: 2 }} />
          ) : (
            <CheckCircle2 size={15} style={{ color: statusColor, flexShrink: 0, marginTop: 2 }} />
          )}
          <span style={{ fontSize: 12, color: "#e8efec", lineHeight: 1.4 }}>
            {recommendation ? recommendation.message : exposure.advice}
            {isUsb && !recommendation && (
              <span style={{ opacity: 0.68 }}>
                {" "}（提示：5D2 菜单请开启「曝光模拟」，并以校准 RAW 通道为准）
              </span>
            )}
          </span>
        </div>

        {previewBrackets.length > 0 && (
          <div className="row mono" style={{ gap: 6, flexWrap: "wrap", fontSize: 11 }}>
            {previewBrackets.map((b) => (
              <span
                key={`${b.ev}:${b.shutter}`}
                className="badge"
                style={{
                  borderColor: Math.abs(b.ev) < 0.01 ? "var(--accent)" : undefined,
                  opacity: 0.92,
                }}
              >
                {b.ev > 0 ? `+${b.ev}` : b.ev}EV · {b.shutter}s · {b.role}
              </span>
            ))}
          </div>
        )}

        <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
          {isUsb && canShootCalib && (
            <button
              type="button"
              style={{ padding: "4px 10px", fontSize: 12 }}
              onClick={onShootCalibRaw}
              title="拍 1 张校准 RAW 精确测出 14-bit 三通道高光，并根据单张或 HDR 包围档位推荐最佳 0EV 基准快门"
            >
              <SunMedium size={13} />
              拍校准 RAW 测曝光
            </button>
          )}
          {recommendation && Math.abs(recommendation.delta_ev) >= 0.22 && canShootCalib && (
            <button
              type="button"
              className="accent"
              style={{ padding: "4px 10px", fontSize: 12 }}
              onClick={() => onApplyShutter(recommendation.recommended_shutter)}
            >
              <Zap size={13} />
              一键切至{recommendation.mode === "hdr" ? " 0EV 基准" : "建议快门"} {recommendation.recommended_shutter}（
              {recommendation.delta_ev > 0 ? "+" : ""}
              {recommendation.delta_ev.toFixed(1)} EV）
            </button>
          )}
          {recommendation && recommendation.status === "ok" && (
            <span className="badge ok" style={{ fontSize: 11 }}>
              {recommendation.mode === "hdr" ? "HDR 0EV 已锁定" : "单张测光已锁定"}：{recommendation.current_shutter}s
            </span>
          )}
          {recommendation?.exif_exposure_sec && (
            <span className="badge ok mono" style={{ fontSize: 11 }} title="直接从 CR2 原始文件头读取的快门帘真实曝光时长">
              CR2 EXIF 实测：{recommendation.exif_shutter || recommendation.measured_shutter}s (
              {recommendation.exif_exposure_sec}s)
              {recommendation.exif_iso ? ` · ISO ${recommendation.exif_iso}` : ""}
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
