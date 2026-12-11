import React from "react";
import { Camera, Contrast, Crosshair, MoveDown, MoveLeft, MoveRight, MoveUp, Play, Target } from "lucide-react";
import type { EnginePacket } from "../types";
import { LiveHistogramBar } from "./LiveHistogramBar";

interface LiveViewportProps {
  packet: EnginePacket | null;
  frameUrl: string | null;
  invert: boolean;
  showGuide: boolean;
  onToggleInvert: () => void;
  onToggleGuide: () => void;
  onNudge: (args: { goto?: boolean; x?: number; y?: number }) => void;
  onConnectUsb: () => void;
  onSwitchDemo: () => void;
  onShootCalibRaw: () => void;
  onApplyShutter: (shutter: string) => void;
}

const FOCUS_LABELS = ["左上", "右上", "中心", "左下", "右下"];

export const LiveViewport: React.FC<LiveViewportProps> = ({
  packet,
  frameUrl,
  invert,
  showGuide,
  onToggleInvert,
  onToggleGuide,
  onNudge,
  onConnectUsb,
  onSwitchDemo,
  onShootCalibRaw,
  onApplyShutter,
}) => {
  const isIdle = !packet || packet.mode === "idle";
  const isDemo = packet?.mode === "demo";
  const index = packet?.index ?? 0;
  const plan = packet?.plan;
  const delta = packet?.delta;
  const near = Boolean(packet?.near);
  const busy = Boolean(packet?.busy);
  const lock = Boolean(packet?.busy || packet?.joining);

  const vw = packet?.size?.[0] || 1024;
  const vh = packet?.size?.[1] || 680;
  const frameAspect = `${vw} / ${vh}`;
  const mx = plan ? (plan.pad * vw) / plan.mm : vw * 0.055;
  const my = plan ? (plan.ym * vh) / (plan.height_mm || plan.mm / (vw / vh)) : vh * 0.08;

  const showTargetHud = index > 0 && Boolean(delta) && !busy;
  const maxErrMm = packet?.thresholds?.max_pos_err_mm ?? 0.9;
  const pxPerMm = plan ? vw / plan.mm : 56;
  const targetRadiusPx = Math.max(18, Math.min(120, maxErrMm * pxPerMm));
  const dotDx = delta ? Math.max(-vw * 0.42, Math.min(vw * 0.42, delta[0] * pxPerMm)) : 0;
  const dotDy = delta ? Math.max(-vh * 0.42, Math.min(vh * 0.42, delta[1] * pxPerMm)) : 0;
  const arrowAngle = delta ? (Math.atan2(delta[1], delta[0]) * 180) / Math.PI : 0;

  return (
    <div className="viewport-card">
      <div className="spread">
        <div className="row" style={{ gap: 10, flexWrap: "nowrap" }}>
          <span className="mono" style={{ fontSize: 12.5, whiteSpace: "nowrap" }}>
            {packet?.size ? (
              <>
                LIVE · {packet.size[0]} × {packet.size[1]} · {packet.fps.toFixed(1)} fps
              </>
            ) : busy ? (
              "正在曝光与回传…"
            ) : (
              "等待实时取景流…"
            )}
          </span>
          <span className="muted" style={{ fontSize: 11.5, opacity: 0.72 }}>
            快捷键：Enter 拍 · A 自动 · Space 急停 · I 反相 · G 辅助线
          </span>
        </div>
        <div className="row" style={{ flexWrap: "nowrap", gap: 6 }}>
          <button
            style={{ padding: "4px 9px", fontSize: 12, whiteSpace: "nowrap" }}
            className={invert ? "accent" : ""}
            onClick={onToggleInvert}
            title="快捷键 I（仅视觉反相预览，不影响 RAW 原片）"
          >
            <Contrast size={13} />
            反相 (I)
          </button>
          <button
            style={{ padding: "4px 9px", fontSize: 12, whiteSpace: "nowrap" }}
            className={showGuide ? "primary" : ""}
            onClick={onToggleGuide}
            title="快捷键 G"
          >
            <Crosshair size={13} />
            标线 (G)
          </button>
        </div>
      </div>

      <div className={`viewer-frame ${invert ? "negative" : ""}`} style={{ aspectRatio: frameAspect }}>
        {isIdle ? (
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              gap: 12,
              height: "100%",
              padding: 24,
              textAlign: "center",
              color: "#d4e2dc",
            }}
          >
            <Camera size={40} style={{ opacity: 0.7 }} />
            <div style={{ fontSize: 17, fontWeight: 700 }}>未接入 USB 相机实时画面</div>
            <div style={{ fontSize: 13, color: "#8fa69e", maxWidth: 440 }}>
              请将 EOS 5D Mark II 拨至 <strong>M 档</strong>、开启菜单「实时显示拍摄 + 曝光模拟」、将「自动关闭电源」设为关闭，并用 USB 数据线连接电脑。
            </div>
            <div className="row" style={{ marginTop: 4 }}>
              <button className="primary" onClick={onConnectUsb}>
                <Camera size={15} />
                连接 USB 相机
              </button>
              <button className="ghost" style={{ borderColor: "#3a524c" }} onClick={onSwitchDemo}>
                <Play size={14} />
                无相机模拟演示
              </button>
            </div>
          </div>
        ) : frameUrl ? (
          <>
            <img src={frameUrl} alt="实时取景预览" />
            {isDemo && (
              <div
                style={{
                  position: "absolute",
                  top: 10,
                  left: 10,
                  background: "rgba(229, 133, 66, 0.92)",
                  color: "#fff",
                  fontSize: 11.5,
                  fontWeight: 700,
                  padding: "3px 10px",
                  borderRadius: 6,
                  pointerEvents: "none",
                }}
              >
                DEMO 模拟测试画面（非真机）
              </div>
            )}
          </>
        ) : (
          <div style={{ display: "grid", placeItems: "center", height: "100%", color: "#8fa69e" }}>
            正在接收相机实时取景流…
          </div>
        )}

        {!isIdle && (
          <svg viewBox={`0 0 ${vw} ${vh}`} preserveAspectRatio="none">
            {showGuide && (
              <g>
                <path
                  d={`M${vw / 2} ${vh / 2 - 35}v70M${vw / 2 - 35} ${vh / 2}h70`}
                  stroke="#ffffff"
                  strokeWidth="2.2"
                  strokeOpacity="0.85"
                />
                {index === 0 && (
                  <rect
                    x={Math.max(8, Math.min(vw * 0.44, mx))}
                    y={Math.max(8, Math.min(vh * 0.44, my))}
                    width={Math.max(60, vw - 2 * Math.max(8, Math.min(vw * 0.44, mx)))}
                    height={Math.max(60, vh - 2 * Math.max(8, Math.min(vh * 0.44, my)))}
                    stroke="#ffffff"
                    strokeWidth="2"
                    strokeOpacity="0.82"
                    fill="none"
                    strokeDasharray="9 7"
                  />
                )}
              </g>
            )}
            {showTargetHud && packet?.scan_mode === "free" ? (
              <g>
                {near ? (
                  <rect
                    x={6}
                    y={6}
                    width={vw - 12}
                    height={vh - 12}
                    fill="none"
                    stroke="#2fb383"
                    strokeWidth="6"
                    strokeOpacity="0.9"
                  />
                ) : (
                  <g transform={`rotate(${arrowAngle} ${vw / 2} ${vh / 2})`}>
                    <circle
                      cx={vw / 2}
                      cy={vh / 2}
                      r="34"
                      fill="#0d1b18"
                      fillOpacity="0.74"
                      stroke="#e58542"
                      strokeWidth="2"
                    />
                    <path
                      d={`M${vw / 2 - 16} ${vh / 2 - 6}h17v-8l18 14-18 14v-8h-17Z`}
                      fill="#ffc982"
                    />
                  </g>
                )}
              </g>
            ) : (
              showTargetHud && (
                <g>
                  <circle
                    cx={vw / 2}
                    cy={vh / 2}
                    r={targetRadiusPx}
                    fill={near ? "rgba(47, 179, 131, 0.22)" : "rgba(13, 27, 24, 0.35)"}
                    stroke={near ? "#2fb383" : "#e58542"}
                    strokeWidth={near ? "3.5" : "2.2"}
                    strokeDasharray={near ? undefined : "7 5"}
                  />
                  {!near && (
                    <>
                      <line
                        x1={vw / 2}
                        y1={vh / 2}
                        x2={vw / 2 + dotDx}
                        y2={vh / 2 + dotDy}
                        stroke="#ffc982"
                        strokeWidth="2.5"
                        strokeOpacity="0.85"
                      />
                      <circle
                        cx={vw / 2 + dotDx}
                        cy={vh / 2 + dotDy}
                        r="11"
                        fill="#e58542"
                        stroke="#ffffff"
                        strokeWidth="2.5"
                      />
                      <g transform={`rotate(${arrowAngle} ${vw / 2} ${vh / 2})`}>
                        <path
                          d={`M${vw / 2 - 14} ${vh / 2 - 5}h15v-7l16 12-16 12v-7h-15Z`}
                          fill="#ffc982"
                          fillOpacity="0.92"
                        />
                      </g>
                    </>
                  )}
                </g>
              )
            )}
          </svg>
        )}

        {/* High-visibility On-Viewport Exposure Shield during single or multi-shot HDR bracket */}
        {busy && (
          <div className="viewport-busy-overlay">
            <div className="viewport-busy-pill">
              <span className="pulse-indicator" />
              <span>{packet?.note || "正在曝光与回传原片，请保持片夹绝对静止…"}</span>
            </div>
          </div>
        )}
      </div>

      <div className="spread" style={{ fontSize: 12 }}>
        <span style={{ opacity: 0.78 }}>五区对焦锐度评分</span>
        <div className="row mono" style={{ gap: 6 }}>
          {(packet?.focus || []).map((val, idx) => (
            <span key={idx} style={{ background: "rgba(255,255,255,0.08)", padding: "1.5px 7px", borderRadius: 6 }}>
              {FOCUS_LABELS[idx]} {val.toFixed(1)}
            </span>
          ))}
        </div>
      </div>

      {!isIdle && (
        <LiveHistogramBar
          exposure={packet?.live_exposure}
          recommendation={packet?.stats?.recommendation}
          isUsb={packet?.mode === "usb"}
          canShootCalib={index === 0 && !lock}
          onShootCalibRaw={onShootCalibRaw}
          onApplyShutter={onApplyShutter}
        />
      )}

      {isDemo && (
        <div className="row" style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid rgba(255,255,255,0.1)" }}>
          <button
            className="primary"
            style={{ padding: "4px 10px", fontSize: 12 }}
            disabled={lock || !packet?.plan?.points?.[index]}
            onClick={() => onNudge({ goto: true })}
          >
            <Target size={13} />
            模拟推到下一目标
          </button>
          <button style={{ padding: "4px 8px" }} disabled={lock} onClick={() => onNudge({ x: -1 })}>
            <MoveLeft size={13} />
          </button>
          <button style={{ padding: "4px 8px" }} disabled={lock} onClick={() => onNudge({ x: 1 })}>
            <MoveRight size={13} />
          </button>
          <button style={{ padding: "4px 8px" }} disabled={lock} onClick={() => onNudge({ y: -1 })}>
            <MoveUp size={13} />
          </button>
          <button style={{ padding: "4px 8px" }} disabled={lock} onClick={() => onNudge({ y: 1 })}>
            <MoveDown size={13} />
          </button>
          <span style={{ fontSize: 11.5, opacity: 0.72 }}>每步 1 mm（手推模拟）</span>
        </div>
      )}
    </div>
  );
};
