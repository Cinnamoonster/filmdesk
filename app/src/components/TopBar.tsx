import React from "react";
import { Activity, Battery, Camera, Check, Moon, Play, Sun, Usb } from "lucide-react";
import type { CameraDevice, ConflictProcess, EnginePacket } from "../types";

export type WorkspaceTab = "calib" | "capture" | "stitch";

interface TopBarProps {
  packet: EnginePacket | null;
  connected: boolean;
  theme: "dark" | "light";
  activeTab: WorkspaceTab;
  devices: CameraDevice[];
  conflicts: ConflictProcess[];
  onChangeTab: (tab: WorkspaceTab) => void;
  onToggleTheme: () => void;
  onSwitchDemo: () => void;
  onConnectUsb: (port?: string) => void;
  onOpenProbe: () => void;
  onReleaseUsb: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  packet,
  connected,
  theme,
  activeTab,
  devices,
  conflicts,
  onChangeTab,
  onToggleTheme,
  onSwitchDemo,
  onConnectUsb,
  onOpenProbe,
  onReleaseUsb,
}) => {
  const isUsb = packet?.mode === "usb";
  const isDemo = packet?.mode === "demo";
  const lock = Boolean(packet?.busy || packet?.joining);
  const modelName = packet?.model?.model || (isUsb ? "USB 相机" : "未连接");
  const certified = packet?.model?.certified;
  const battery = packet?.model?.fields?.batterylevel?.value;
  const shutter = packet?.model?.fields?.shutterspeed?.value;

  const rec = packet?.stats?.recommendation;
  const meterLocked = rec?.status === "ok";
  const index = packet?.index ?? 0;
  const total = packet?.plan?.points?.length ?? 0;
  const isFree = packet?.scan_mode === "free";
  const covPct = packet?.coverage?.coverage_pct ?? 0;
  const captureComplete = isFree ? Boolean(packet?.coverage?.complete) : total > 0 && index >= total;
  const hasMosaic = Boolean(packet?.last_hdr_mosaic || packet?.last_mosaic);

  const step1Meta = meterLocked
    ? `已锁 ${rec?.current_shutter}s`
    : shutter
    ? `${shutter}s`
    : "待测光";

  const step2Meta =
    index === 0
      ? "待首拍"
      : isFree
      ? `${index} 格 · ${covPct.toFixed(0)}%`
      : `${index}/${total}`;

  const step3Meta = packet?.joining
    ? "处理中…"
    : packet?.last_graded || packet?.last_xdr_png
    ? "已出片"
    : hasMosaic
    ? "已拼接"
    : index >= 2
    ? "可拼接"
    : "待采集";

  return (
    <header className="topbar">
      {/* Left: Brand & Hardware Telemetry */}
      <div className="brand">
        <h1>
          FilmDesk <span className="brand-accent">Studio</span>
        </h1>
        {!connected ? (
          <span className="badge danger">引擎离线</span>
        ) : isUsb ? (
          <span className={`badge ${certified ? "ok" : ""}`}>
            <Usb size={12} />
            {modelName}
            {battery ? (
              <span className="mono" style={{ display: "inline-flex", alignItems: "center", gap: 3, opacity: 0.9 }}>
                · <Battery size={12} /> {battery}
              </span>
            ) : null}
          </span>
        ) : isDemo ? (
          <span className="badge">
            <Play size={12} />
            模拟演示
          </span>
        ) : (
          <span className="badge muted">未连接相机</span>
        )}
        {!isUsb && conflicts.length > 0 && (
          <button
            className="danger"
            style={{ padding: "2px 9px", fontSize: 11.5, borderRadius: 999 }}
            onClick={onReleaseUsb}
            disabled={!connected || lock}
            title={`检测到 ${conflicts.map((c) => c.name).join(", ")} 占用 USB，点击释放 macOS 系统 PTP 守护进程`}
          >
            释放占用 ({conflicts[0].matched})
          </button>
        )}
      </div>

      {/* Center: 3-Stage Guided Darkroom Pipeline */}
      <nav className="workflow-stepper" aria-label="翻拍工作流阶段">
        <button
          type="button"
          className={`step-pill ${activeTab === "calib" ? "active" : ""} ${meterLocked ? "done" : ""}`}
          onClick={() => onChangeTab("calib")}
        >
          <span className="step-num">{meterLocked ? <Check size={11} /> : "1"}</span>
          <span>定标与测光</span>
          <span className="step-meta mono">{step1Meta}</span>
        </button>

        <button
          type="button"
          className={`step-pill ${activeTab === "capture" ? "active" : ""} ${captureComplete ? "done" : ""}`}
          onClick={() => onChangeTab("capture")}
        >
          <span className="step-num">{captureComplete ? <Check size={11} /> : "2"}</span>
          <span>推片采集</span>
          <span className="step-meta mono">{step2Meta}</span>
        </button>

        <button
          type="button"
          className={`step-pill ${activeTab === "stitch" ? "active" : ""} ${hasMosaic ? "done" : ""} ${
            captureComplete && !hasMosaic && activeTab !== "stitch" ? "highlight" : ""
          }`}
          onClick={() => onChangeTab("stitch")}
        >
          <span className="step-num">{hasMosaic ? <Check size={11} /> : "3"}</span>
          <span>拼接 · 调色 · XDR</span>
          <span className="step-meta mono">{step3Meta}</span>
        </button>
      </nav>

      {/* Right: Connection & Probe Tools */}
      <div className="topbar-right">
        <button
          onClick={onOpenProbe}
          disabled={!connected || lock}
          style={{ padding: "5px 10px", fontSize: 12 }}
          title="在线只读硬件与取景帧率体检（无需断开相机、不触发快门）"
        >
          <Activity size={14} />
          体检
        </button>

        <button
          onClick={onSwitchDemo}
          disabled={!connected || lock}
          className={isDemo ? "accent" : ""}
          style={{ padding: "5px 10px", fontSize: 12 }}
        >
          模拟
        </button>

        {devices.length > 1 ? (
          <select
            disabled={!connected || lock}
            defaultValue=""
            style={{ fontSize: 12, padding: "5px 8px" }}
            onChange={(e) => {
              if (e.target.value) onConnectUsb(e.target.value);
            }}
          >
            <option value="" disabled>
              选择相机 ({devices.length})
            </option>
            {devices.map((d) => (
              <option key={d.port} value={d.port}>
                {d.model} {d.certified ? "[已认证]" : "[实验性]"}
              </option>
            ))}
          </select>
        ) : (
          <button
            onClick={() => onConnectUsb(devices[0]?.port)}
            disabled={!connected || lock}
            className={isUsb ? "primary" : ""}
            style={{ padding: "5px 11px", fontSize: 12 }}
          >
            <Camera size={14} />
            {isUsb ? "重连 USB" : "连接相机"}
          </button>
        )}

        <button
          className="ghost"
          style={{ padding: "5px 7px" }}
          onClick={onToggleTheme}
          title="切换暗房深色 / 浅色主题"
        >
          {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
        </button>
      </div>
    </header>
  );
};
