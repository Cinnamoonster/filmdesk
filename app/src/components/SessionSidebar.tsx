import React, { useEffect, useState } from "react";
import { FastForward, FolderOpen, PlayCircle, Plus, RefreshCw, Trash2 } from "lucide-react";
import type { EnginePacket, SessionSummary } from "../types";

export function incrementFrameLabel(rawName: string): string {
  const trimmed = rawName.trim();
  if (!trimmed) return "Roll01_F02";
  const match = trimmed.match(/^(.*?)(\d+)(\D*)$/);
  if (!match) return `${trimmed}_02`;
  const [, prefix, digits, suffix] = match;
  const nextNum = String(Number(digits) + 1).padStart(digits.length, "0");
  return `${prefix}${nextNum}${suffix}`;
}

interface SessionSidebarProps {
  packet: EnginePacket | null;
  sessions: SessionSummary[];
  onCreateSession: (cfg: {
    fmt: string;
    scan_mode: "free" | "grid";
    width: number;
    pitch: number;
    hold: number;
    name: string;
    bracket_count: number;
    bracket_step_ev: number;
  }) => void;
  onChangeBrackets?: (bracketCount: number, bracketStepEv: number) => void;
  onResumeSession: (path: string, status: SessionSummary["status"]) => void;
  onDeleteSession?: (session: SessionSummary) => void;
  onRefreshSessions: () => void;
  onOpenFolder: (path: string) => void;
}

const STATUS_MAP: Record<SessionSummary["status"], { label: string; cls: string }> = {
  in_progress: { label: "采集中", cls: "badge" },
  review_needed: { label: "待复核", cls: "badge danger" },
  completed: { label: "待拼接", cls: "badge ok" },
  stitched: { label: "已出片", cls: "badge ok" },
  broken: { label: "文件残缺", cls: "badge danger" },
};

export const SessionSidebar: React.FC<SessionSidebarProps> = ({
  packet,
  sessions,
  onCreateSession,
  onChangeBrackets,
  onResumeSession,
  onDeleteSession,
  onRefreshSessions,
  onOpenFolder,
}) => {
  const [name, setName] = useState("");
  const [scanMode, setScanMode] = useState<"free" | "grid">("free");
  const [fmt, setFmt] = useState("135");
  const [width, setWidth] = useState(18);
  const [pitch, setPitch] = useState(4.75);
  const [hold, setHold] = useState(1.2);
  const [bracketOpt, setBracketOpt] = useState("1:2.0");

  useEffect(() => {
    if (packet?.mode === "usb" && packet.plan?.mm && Number.isFinite(packet.plan.mm)) {
      setWidth(Number(packet.plan.mm.toFixed(2)));
    }
  }, [packet?.mode, packet?.plan?.mm]);

  useEffect(() => {
    if (packet?.bracket_count && packet?.bracket_step_ev) {
      setBracketOpt(`${packet.bracket_count}:${packet.bracket_step_ev.toFixed(1)}`);
    }
  }, [packet?.bracket_count, packet?.bracket_step_ev]);

  const lock = Boolean(packet?.busy || packet?.joining);
  const isDemo = packet?.mode === "demo";
  const hasActiveShots = (packet?.index ?? 0) >= 1;

  const startWithName = (targetName: string) => {
    const [bCount, bEv] = bracketOpt.split(":").map(Number);
    onCreateSession({
      fmt,
      scan_mode: scanMode,
      width: isDemo ? 18 : width,
      pitch,
      hold,
      name: targetName,
      bracket_count: bCount || 1,
      bracket_step_ev: bEv || 2.0,
    });
  };

  const handleStart = (e: React.FormEvent) => {
    e.preventDefault();
    startWithName(name);
  };

  const handleNextFrame = () => {
    const nextLabel = incrementFrameLabel(name || packet?.session_name || "Roll01_F01");
    setName(nextLabel);
    startWithName(nextLabel);
  };

  return (
    <aside className="sidebar">
      <form className="sidebar-section" onSubmit={handleStart}>
        <div className="spread" style={{ marginBottom: 8 }}>
          <strong>画格与包围设置</strong>
          <span className="badge muted">{scanMode === "free" ? "自由拼图" : "蛇形网格"}</span>
        </div>

        <div className="form-grid">
          <label className="field full">
            采集方式
            <select value={scanMode} onChange={(e) => setScanMode(e.target.value as "free" | "grid")}>
              <option value="free">自由边拍边拼（推荐 · 缺口雷达）</option>
              <option value="grid">固定蛇形网格（按坐标点）</option>
            </select>
          </label>

          <label className="field full">
            包围曝光（5D2 多档快门 · HDR）
            <select
              value={bracketOpt}
              onChange={(e) => {
                const val = e.target.value;
                setBracketOpt(val);
                if ((packet?.index ?? 0) === 0 && !lock && onChangeBrackets) {
                  const [bc, bev] = val.split(":").map(Number);
                  onChangeBrackets(bc || 1, bev || 2.0);
                }
              }}
            >
              <option value="1:2.0">关闭（单张快门）</option>
              <option value="3:2.0">3 张 · ±2.0 EV（推荐 HDR）</option>
              <option value="3:1.5">3 张 · ±1.5 EV</option>
              <option value="5:1.5">5 张 · ±1.5 EV（超高动态）</option>
            </select>
          </label>

          <label className="field">
            画幅预设
            <select value={fmt} onChange={(e) => setFmt(e.target.value)}>
              <option value="135">135 · 常规</option>
              <option value="135edge">135 · 带齿孔</option>
              <option value="66">6×6 · 56 mm</option>
            </select>
          </label>

          <label className="field">
            视野宽 (mm)
            <input
              type="number"
              step="0.01"
              min="5"
              max="60"
              disabled={isDemo}
              value={isDemo ? 18 : width}
              onChange={(e) => setWidth(Number(e.target.value))}
            />
          </label>

          <label className="field">
            齿孔节距
            <select value={pitch} onChange={(e) => setPitch(Number(e.target.value))}>
              <option value={4.75}>4.75 mm</option>
              <option value={4.74}>4.74 mm</option>
            </select>
          </label>

          <label className="field">
            停稳时间
            <select value={hold} onChange={(e) => setHold(Number(e.target.value))}>
              <option value={1.2}>1.2 s</option>
              <option value={2}>2.0 s</option>
              <option value={3}>3.0 s</option>
            </select>
          </label>

          <label className="field full">
            卷号 / 格号备注（连扫自动递增）
            <input
              type="text"
              placeholder="例如 Roll01_F01"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
        </div>

        <div style={{ display: "flex", gap: 6, marginTop: 10 }}>
          <button type="submit" className="primary" style={{ flex: 1, padding: "7px 8px", fontSize: 12.5 }} disabled={lock}>
            <Plus size={14} />
            {hasActiveShots ? "重置并新建组" : "应用设置"}
          </button>
          {hasActiveShots && (
            <button
              type="button"
              className="accent"
              style={{ padding: "7px 10px", fontSize: 12.5 }}
              disabled={lock}
              onClick={handleNextFrame}
              title="保留当前定标视野宽、快门与包围档位，自动递增格号拍下一格"
            >
              <FastForward size={14} />
              同卷下一格
            </button>
          )}
        </div>
      </form>

      <div className="sidebar-section spread" style={{ padding: "8px 12px" }}>
        <strong style={{ fontSize: 13 }}>历史拍摄组 ({sessions.length})</strong>
        <button className="ghost" style={{ padding: 4 }} onClick={onRefreshSessions} title="刷新拍摄组列表">
          <RefreshCw size={13} />
        </button>
      </div>

      <div className="sidebar-list">
        {sessions.length === 0 ? (
          <div className="muted" style={{ padding: 8 }}>
            暂无历史拍摄组。拍下第一张后会自动保存在工作目录。
          </div>
        ) : (
          sessions.map((s) => {
            const st = STATUS_MAP[s.status];
            const isActive = packet?.session_id === s.id;
            const isFreeSess = s.scan_mode === "free";
            const bTag = (s.bracket_count ?? 1) > 1 ? ` · HDR ${s.bracket_count}×` : "";
            return (
              <div key={s.id} className={`session-item ${isActive ? "active" : ""}`}>
                <div className="spread">
                  <strong
                    style={{
                      fontSize: 12.5,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                    title={s.name}
                  >
                    {s.name}
                  </strong>
                  <span className={st.cls}>{st.label}</span>
                </div>
                <div className="spread muted">
                  <span>
                    {s.fmt} · {isFreeSess ? "自由拼图" : `${s.nx}×${s.ny}`}
                    {bTag}
                  </span>
                  <span className="mono">{isFreeSess ? `${s.captured} 格` : `${s.captured}/${s.total}`}</span>
                </div>
                {s.warnings.length > 0 && (
                  <div className="muted" style={{ color: "var(--danger)", fontSize: 11.5 }}>
                    {s.warnings[0]}
                  </div>
                )}
                <div className="row" style={{ marginTop: 2, gap: 5 }}>
                  {(s.resumable || s.status === "completed" || s.status === "stitched") && (
                    <button
                      style={{ flex: 1, padding: "4px 8px", fontSize: 11.5 }}
                      className={isActive && (s.status === "completed" || s.status === "stitched") ? "primary" : ""}
                      onClick={() => onResumeSession(s.path, s.status)}
                      disabled={lock}
                    >
                      <PlayCircle size={12} />
                      {s.status === "stitched"
                        ? "查看 / 调色"
                        : s.status === "completed"
                        ? "去拼接"
                        : isActive
                        ? "继续采集"
                        : "断点续拍"}
                    </button>
                  )}
                  <button
                    className="ghost"
                    style={{ padding: "4px 7px", fontSize: 11.5 }}
                    onClick={() => onOpenFolder(s.path)}
                    title={`在访达中打开：${s.path}`}
                  >
                    <FolderOpen size={13} />
                  </button>
                  {onDeleteSession && (
                    <button
                      className="ghost"
                      style={{ padding: "4px 7px", fontSize: 11.5, color: "var(--danger)" }}
                      disabled={Boolean(isActive && packet?.busy)}
                      onClick={() => onDeleteSession(s)}
                      title="移入废纸篓（可在系统废纸篓找回）"
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
