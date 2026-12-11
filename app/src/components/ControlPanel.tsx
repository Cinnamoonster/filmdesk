import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Camera,
  Check,
  Hand,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { EnginePacket, ShotRecord } from "../types";
import { LiveMosaicBoard } from "./LiveMosaicBoard";

interface ControlPanelProps {
  packet: EnginePacket | null;
  invert: boolean;
  soundOn: boolean;
  autoArmFirst: boolean;
  onToggleSound: () => void;
  onToggleAutoArmFirst: (enabled: boolean) => void;
  onSnap: () => void;
  onToggleAuto: () => void;
  onUndo: () => void;
  onForceSnap: () => void;
  onRefreshCamera: () => void;
  onSetCameraField: (name: string, value: string) => void;
  onSetPreset: (preset: "strict" | "comfort" | "loose") => void;
  onToggleDeferRaw: (enabled: boolean) => void;
  onSyncDeferredRaws: () => void;
  onImportDeferredRaws: () => void;
  onQuickLinearStitch: () => void;
  onGoToStitch: () => void;
}

const formatAxis = (val: number, neg: string, pos: string) =>
  Math.abs(val) < 0.055 ? "" : `${val < 0 ? neg : pos} ${Math.abs(val).toFixed(2)}`;

export const ControlPanel: React.FC<ControlPanelProps> = ({
  packet,
  invert,
  soundOn,
  autoArmFirst,
  onToggleSound,
  onToggleAutoArmFirst,
  onSnap,
  onToggleAuto,
  onUndo,
  onForceSnap,
  onRefreshCamera,
  onSetCameraField,
  onSetPreset,
  onToggleDeferRaw,
  onSyncDeferredRaws,
  onImportDeferredRaws,
  onQuickLinearStitch,
  onGoToStitch,
}) => {
  const [selectedShot, setSelectedShot] = useState<number | null>(null);

  if (!packet || !packet.plan) {
    return (
      <aside className="right-panel">
        <div className="muted">等待引擎状态…</div>
      </aside>
    );
  }

  const { plan, index, auto, near, ready, busy, joining, history } = packet;
  const isIdle = packet.mode === "idle";
  const isUsb = packet.mode === "usb";
  const isFree = packet.scan_mode === "free";
  const total = plan.points.length;
  const complete = isFree ? Boolean(packet.coverage?.complete) : index >= total;
  const lock = Boolean(busy || joining || isIdle);

  const goal = isFree ? packet.coverage?.next_aim : plan.points[index];
  const prev = plan.points[index - 1] || [0, 0];
  const delta = packet.delta || (!isFree && goal ? [prev[0] - goal[0], prev[1] - goal[1]] : null);

  let moveText = "";
  if (isFree && complete && !near) moveText = `已 100% 覆盖（共 ${index} 格）· 可直接拼接`;
  else if (!isFree && complete) moveText = `本组已拍完 ${index} 格`;
  else if (busy) moveText = "曝光回传中 · 切勿移动片夹";
  else if (index === 0) moveText = `对准左上起拍角（留边 ${plan.pad}/${plan.ym} mm）`;
  else if (near) moveText = isFree ? "新区域到位 · 松手自动拍或按 Enter" : "到位停稳 · 松手等完成音";
  else if (delta) {
    const prefix = isFree ? "推向缺口 " : packet.delta ? "位移 " : "目标步长 ";
    moveText = `${prefix}${formatAxis(delta[0], "←", "→")} ${formatAxis(delta[1], "↑", "↓")} mm`.trim();
  }

  const holdPct = Math.min(100, ((packet.held || 0) / Math.max(0.1, packet.hold || 1.2)) * 100);
  const inspected: ShotRecord | null =
    selectedShot !== null && selectedShot < history.length ? history[selectedShot] : null;

  const cameraFields = packet.model?.fields || {};
  const writable = packet.model?.writable || [];
  const aeMode = (cameraFields.autoexposuremode?.value || "").trim();
  const imgFmt = (cameraFields.imageformat?.value || cameraFields.imageformatcf?.value || "").trim();
  const capTarget = (cameraFields.capturetarget?.value || "").trim();
  const capChoices = cameraFields.capturetarget?.choices || [];
  const cardChoice = capChoices.find((c) => /card|cf|sd|存储卡/i.test(c));
  const isDual = imgFmt.includes("+");
  const isCard = /card|cf|sd|存储卡/i.test(capTarget);
  const needsCardSwitch = isUsb && index === 0 && isDual && Boolean(cardChoice) && !isCard;
  const isManualMode = !aeMode || /manual|^m$/i.test(aeMode);
  const isRawOk = /raw/i.test(imgFmt) && !/\b[smc]\s*raw/i.test(imgFmt);

  const PRIORITY_FIELDS = ["shutterspeed", "iso", "capturetarget", "imageformat", "whitebalance", "drivemode", "batterylevel"];
  const orderedFieldEntries = Object.entries(cameraFields).sort(([a], [b]) => {
    const ia = PRIORITY_FIELDS.indexOf(a);
    const ib = PRIORITY_FIELDS.indexOf(b);
    if (ia !== -1 || ib !== -1) return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    return a.localeCompare(b);
  });

  return (
    <aside className="right-panel">
      {/* Header */}
      <div className="spread">
        <strong style={{ fontSize: 15 }}>
          {isFree
            ? `已拍 ${index} 格 · ${packet.coverage ? `${packet.coverage.coverage_pct.toFixed(1)}%` : "待首拍"}`
            : complete
            ? "本组采集完成"
            : `第 ${index + 1} / ${total} 格`}
        </strong>
        <span className="muted mono">
          {plan.fmt} · {isFree ? "自由拼图" : `${plan.nx}×${plan.ny}`}
          {(packet.bracket_count ?? 1) > 1 ? ` · HDR ${packet.bracket_count}×±${packet.bracket_step_ev ?? 2}EV` : ""}
        </span>
      </div>

      {/* USB Preflight Readiness Strip before first shot */}
      {isUsb && index === 0 && (
        <div className="card" style={{ padding: 10 }}>
          <div className="preflight-grid">
            <div className={`preflight-chip ${isManualMode ? "ok" : "warn"}`}>
              <span>曝光模式</span>
              <strong className="mono">{aeMode || "M"} {isManualMode ? "✓" : "!"}</strong>
            </div>
            <div className={`preflight-chip ${isRawOk ? "ok" : "warn"}`}>
              <span>画质格式</span>
              <strong className="mono">{imgFmt || "未知"} {isRawOk ? "✓" : "!"}</strong>
            </div>
            <div className={`preflight-chip ${!needsCardSwitch ? "ok" : "warn"}`}>
              <span>存储位置</span>
              <strong className="mono">{isCard ? "CF 卡 ✓" : capTarget || "RAM"}</strong>
            </div>
            <div className={`preflight-chip ${packet.stats?.recommendation?.status === "ok" ? "ok" : ""}`}>
              <span>快门 / ISO</span>
              <strong className="mono">
                {cameraFields.shutterspeed?.value || "-"}s · {cameraFields.iso?.value || "-"}
              </strong>
            </div>
          </div>
          {needsCardSwitch && cardChoice && (
            <button
              className="accent"
              style={{ width: "100%", marginTop: 8, padding: "6px 10px", fontSize: 12 }}
              disabled={lock}
              onClick={() => onSetCameraField("capturetarget", cardChoice)}
            >
              <Check size={13} />
              双格式必选：一键切为 {cardChoice}（CF 卡）
            </button>
          )}
        </div>
      )}

      {/* Live Mosaic & Gap Radar (Free mode) or Serpentine Grid */}
      {isFree ? (
        <LiveMosaicBoard
          packet={packet}
          invert={invert}
          onSelectTile={(idx) => setSelectedShot(idx)}
          onQuickLinearStitch={onQuickLinearStitch}
        />
      ) : (
        <div className="tile-grid" style={{ gridTemplateColumns: `repeat(${plan.nx}, 1fr)` }}>
          {plan.points.map((_, k) => {
            const row = Math.floor(k / plan.nx);
            const col = k % plan.nx;
            const tileIdx = row * plan.nx + (row % 2 ? plan.nx - 1 - col : col);
            const rec = history[tileIdx];
            const isWarn = rec && rec.after && !["预览一致", "模拟", "OK"].includes(rec.after);
            const cls =
              tileIdx < index
                ? isWarn
                  ? "tile-cell warn"
                  : "tile-cell done"
                : tileIdx === index
                ? "tile-cell current"
                : "tile-cell";
            return (
              <button
                key={k}
                type="button"
                className={cls}
                onClick={() => setSelectedShot(tileIdx < index ? tileIdx : null)}
                title={rec ? `${rec.file} · ${rec.after}` : `站位 #${tileIdx + 1}`}
              >
                {tileIdx + 1}
              </button>
            );
          })}
        </div>
      )}

      {/* Live Guidance & Capture Controller */}
      <div className="card" style={{ padding: 12 }}>
        <div className={`hero-status ${near || complete ? "ok" : ""}`}>
          {busy ? "保持静止，正在曝光…" : complete ? "画幅已覆盖完成" : packet.reason || "准备就绪"}
        </div>
        <div className={`move-readout ${near || complete ? "ok" : ""}`}>{moveText}</div>

        <div className="muted mono" style={{ marginBottom: 7 }}>
          {packet.match
            ? `锁定 ${packet.match.count} 点 · 倾角 ${(packet.angle ?? 0).toFixed(2)}° · 尺度差 ${(((packet.scale ?? 1) - 1) * 100).toFixed(2)}%`
            : index > 0 && !complete
            ? "未锁定重叠纹理，请往已拍绿区略微回推。"
            : "将画幅左上角对齐取景框白虚线后拍第一张。"}
        </div>

        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${holdPct}%` }} />
        </div>
        <div className="spread muted" style={{ marginTop: 4 }}>
          <span>{auto ? "● 自动快门待命（松手即拍 · Space 急停）" : "手动快门模式"}</span>
          <span className="mono">
            {(packet.held || 0).toFixed(1)} / {packet.hold.toFixed(1)} s
          </span>
        </div>

        {/* Primary Capture Buttons */}
        <div className="form-grid" style={{ marginTop: 10 }}>
          <button
            className="primary"
            style={{ padding: "9px 8px" }}
            disabled={lock || (!isFree && complete) || auto || (index > 0 && !ready && !near)}
            onClick={onSnap}
            title="快捷键 Enter"
          >
            <Camera size={15} />
            {index === 0 ? "拍第一张 (Enter)" : isFree ? "拍当前区 (Enter)" : "手动拍摄"}
          </button>

          <button
            className={auto ? "danger" : "accent"}
            style={{ padding: "9px 8px" }}
            disabled={!auto && (index === 0 || lock || (!isFree && complete))}
            onClick={onToggleAuto}
            title="快捷键 A（或 Space 急停）"
          >
            {auto ? <Pause size={15} /> : <Play size={15} />}
            {auto ? "暂停自动 (Space)" : "开启自动 (A)"}
          </button>
        </div>

        <label className="row muted" style={{ marginTop: 8, cursor: "pointer", fontSize: 12 }}>
          <input
            type="checkbox"
            checked={autoArmFirst}
            onChange={(e) => onToggleAutoArmFirst(e.target.checked)}
          />
          拍完第 1 张后自动开启推片自动快门（双手无需离片夹）
        </label>

        {isUsb && isDual && (
          <label
            className="row muted"
            style={{ marginTop: 6, cursor: "pointer", fontSize: 12 }}
            title="极大降低 5D2 USB 2.0 连续传输负载：拍摄过程只拉取 0EV 预览 JPG，CR2 安全存于 CF 卡并在拼接前统一拉取"
          >
            <input
              type="checkbox"
              checked={packet.defer_raw ?? true}
              disabled={busy || joining}
              onChange={(e) => onToggleDeferRaw(e.target.checked)}
            />
            ⚡ 极速防卡模式：拍时仅传 JPG，拍完统一拉 CR2
          </label>
        )}

        {(packet.pending_raw_count ?? 0) > 0 && !busy && !joining && (
          <div className="note-box" style={{ marginTop: 8, padding: "7px 9px", fontSize: 11.5 }}>
            <div>
              CF 卡暂存 <strong className="mono">{packet.pending_raw_count}</strong> 个 CR2 原片（点拼接可自动回传，也可手动拉取）：
            </div>
            <div className="form-grid" style={{ marginTop: 6 }}>
              <button
                type="button"
                style={{ fontSize: 11.5, padding: "4px 6px" }}
                disabled={!isUsb}
                onClick={onSyncDeferredRaws}
              >
                从相机拉取 CR2
              </button>
              <button
                type="button"
                style={{ fontSize: 11.5, padding: "4px 6px" }}
                onClick={onImportDeferredRaws}
              >
                读卡器秒拷导入…
              </button>
            </div>
          </div>
        )}

        {index >= 2 && !busy && !joining && (
          <button
            type="button"
            className={complete ? "accent" : ""}
            style={{ width: "100%", marginTop: 8, padding: "7px 10px", fontSize: 12.5 }}
            onClick={onGoToStitch}
          >
            进入第 ③ 步：拼接 · 去色罩 · XDR 交付
            <ArrowRight size={14} />
          </button>
        )}

        <div className="spread" style={{ marginTop: 9, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
          <button style={{ fontSize: 11.5, padding: "4px 8px" }} disabled={index === 0 || lock} onClick={onUndo}>
            <RotateCcw size={12} />
            退回补拍
          </button>
          <button
            style={{ fontSize: 11.5, padding: "4px 8px" }}
            disabled={index === 0 || lock || (!isFree && complete) || auto}
            onClick={onForceSnap}
            title="纯色天空等无纹理区域跳过视觉对位直接拍摄"
          >
            <Hand size={12} />
            手动盲拍接管
          </button>
          <button className="ghost" style={{ fontSize: 11.5, padding: "4px 7px" }} onClick={onToggleSound}>
            {soundOn ? <Volume2 size={13} /> : <VolumeX size={13} />}
            {soundOn ? "提示音" : "静音"}
          </button>
        </div>

        {/* Hand-push tolerance preset switcher */}
        <div style={{ marginTop: 8 }}>
          <div className="spread muted" style={{ marginBottom: 4, fontSize: 11.5 }}>
            <span>手推容错档位</span>
            <span className="mono">
              ±{(packet.thresholds?.max_pos_err_mm ?? 0.9).toFixed(2)} mm · {(packet.thresholds?.max_step_rot_deg ?? 0.65).toFixed(2)}°
            </span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5 }}>
            {(
              [
                ["strict", "精密导轨"],
                ["comfort", "手推舒适"],
                ["loose", "宽松自由"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                className={packet.tolerance_preset === id ? "primary" : ""}
                style={{ padding: "4px 6px", fontSize: 11.5 }}
                disabled={busy || joining}
                onClick={() => onSetPreset(id)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Engine Live Status Note */}
      <div className={`note-box ${packet.error || packet.blind ? "danger" : near ? "ok" : ""}`}>
        {packet.note}
        {packet.last && <div className="muted mono" style={{ marginTop: 3 }}>最近落盘：{packet.last}</div>}
      </div>

      {/* Selected Tile Inspector */}
      {inspected && selectedShot !== null && (
        <div className="card" style={{ padding: 10 }}>
          <div className="spread">
            <strong>格位 #{selectedShot + 1} · {inspected.file}</strong>
            <button className="ghost" style={{ padding: "2px 6px", fontSize: 12 }} onClick={() => setSelectedShot(null)}>
              关闭
            </button>
          </div>
          <div className="muted mono" style={{ marginTop: 4 }}>
            方式：{inspected.method} · 复核：{inspected.after}
            <br />
            坐标：({inspected.pos[0].toFixed(2)}, {inspected.pos[1].toFixed(2)}) mm · 旋转 {inspected.rotation}°
            {inspected.brackets && inspected.brackets.length > 1 && (
              <>
                <br />
                包围：{inspected.brackets.map((b) => `${b.shutter}s`).join(" / ")}
              </>
            )}
          </div>
        </div>
      )}

      {/* Collapsible Post-Shot JPEG QA */}
      <details className="card" style={{ padding: 10 }} open={Boolean(packet.jpeg?.error || packet.blind)}>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12.5 }}>
          拍后双格式 JPEG 复核 {packet.jpeg?.file ? `（${packet.jpeg.file}）` : ""}
        </summary>
        <div style={{ marginTop: 8 }}>
          {!packet.jpeg ? (
            <div className="muted">使用 RAW + L（CF 卡）时，每次快门后自动核对五区锐度与实拍偏移。</div>
          ) : packet.jpeg.error ? (
            <div className="note-box danger">
              <AlertTriangle size={14} /> {packet.jpeg.error}
            </div>
          ) : (
            <div className="muted mono" style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              <div>尺寸：{packet.jpeg.size?.join(" × ")} px</div>
              {packet.jpeg.focus && <div>五区：{packet.jpeg.focus.map((v) => v.toFixed(1)).join(" / ")}</div>}
              {packet.jpeg.view_delta_mm && packet.jpeg.match && (
                <div>
                  位移：X {packet.jpeg.view_delta_mm[0].toFixed(2)} · Y {packet.jpeg.view_delta_mm[1].toFixed(2)} mm · 旋转{" "}
                  {packet.jpeg.match.rot.toFixed(2)}°
                  {packet.jpeg.preview_difference_mm != null && (
                    <> · 误差 {packet.jpeg.preview_difference_mm.toFixed(3)} mm</>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </details>

      {/* Collapsible Camera Parameters (auto-open before Shot 1, collapsed once locked) */}
      {isUsb && (
        <details className="card" style={{ padding: 10 }} open={index === 0}>
          <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12.5 }}>
            机身参数微调 {index > 0 ? "（首拍后已锁定）" : ""}
          </summary>
          <div className="spread" style={{ margin: "8px 0" }}>
            <span className="muted">支持快门、ISO、白平衡与存储卡直调</span>
            <button style={{ fontSize: 11.5, padding: "3px 8px" }} disabled={lock} onClick={onRefreshCamera}>
              <RefreshCw size={12} />
              刷新机身
            </button>
          </div>
          <div className="kv-grid">
            {orderedFieldEntries.map(([key, field]) => {
              const canEdit = index === 0 && writable.includes(key) && field.choices.length > 0 && !field.readonly;
              return (
                <div key={key} className="kv-item">
                  <div className="muted mono" style={{ fontSize: 11 }}>{key}</div>
                  {canEdit ? (
                    <select
                      style={{ width: "100%", marginTop: 3, fontSize: 12, padding: "4px 6px" }}
                      value={field.value}
                      onChange={(e) => onSetCameraField(key, e.target.value)}
                    >
                      {field.choices.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <div className="mono" style={{ fontSize: 12, marginTop: 2 }}>
                      {field.value}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </details>
      )}
    </aside>
  );
};
