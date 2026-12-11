import React from "react";
import { CheckCircle2, Sparkles } from "lucide-react";
import type { EnginePacket } from "../types";

interface LiveMosaicBoardProps {
  packet: EnginePacket;
  invert: boolean;
  onSelectTile: (idx: number) => void;
  onQuickLinearStitch: () => void;
}

export const LiveMosaicBoard: React.FC<LiveMosaicBoardProps> = ({
  packet,
  invert,
  onSelectTile,
  onQuickLinearStitch,
}) => {
  const cov = packet.coverage;
  if (!cov) return null;

  const padView = 3; // mm visual margin around target frame
  const vbX = -padView;
  const vbY = -padView;
  const vbW = cov.target_w + padView * 2;
  const vbH = cov.target_h + padView * 2;
  const cur = packet.current_pos;
  const isNear = Boolean(packet.near);
  const canStitch = packet.mode === "usb" && packet.index >= 2 && !packet.busy && !packet.joining;
  const hasBrackets = (packet.bracket_count ?? 1) > 1 || packet.history.some((h) => (h.brackets?.length ?? 0) > 1);

  return (
    <div className="card" style={{ padding: 10 }}>
      <div className="spread" style={{ marginBottom: 6 }}>
        <strong style={{ fontSize: 13 }}>实时拼图 & 缺口雷达</strong>
        <span
          className={`badge ${cov.complete ? "ok" : ""}`}
          style={{ fontSize: 12, padding: "2px 8px" }}
        >
          {cov.complete ? (
            <>
              <CheckCircle2 size={12} /> 100% 完整覆盖
            </>
          ) : (
            <>覆盖 {cov.coverage_pct.toFixed(1)}% · 缺 {cov.gaps.length} 处</>
          )}
        </span>
      </div>

      {/* Live coverage progress bar */}
      <div className="progress-track" style={{ marginBottom: 8 }}>
        <div className="progress-fill" style={{ width: `${Math.min(100, cov.coverage_pct)}%` }} />
      </div>

      {/* Real-time assembled thumbnail mosaic + gap overlay + moving camera box */}
      <div
        style={{
          width: "100%",
          background: "#070b0a",
          borderRadius: 8,
          border: "1px solid var(--border)",
          overflow: "hidden",
        }}
      >
        <svg
          viewBox={`${vbX} ${vbY} ${vbW} ${vbH}`}
          style={{ width: "100%", height: "auto", display: "block" }}
        >
          {/* Target scan outer boundary */}
          <rect
            x={0}
            y={0}
            width={cov.target_w}
            height={cov.target_h}
            fill="#101917"
            stroke="#334a44"
            strokeWidth={0.35}
          />

          {/* Assembled live thumbnails of captured tiles */}
          {packet.history.map((tile, idx) => {
            const [tx, ty] = tile.pos;
            const warn = tile.after && !["预览一致", "模拟", "OK"].includes(tile.after);
            return (
              <g
                key={idx}
                style={{ cursor: "pointer" }}
                onClick={() => onSelectTile(idx)}
              >
                {tile.thumb ? (
                  <image
                    href={`data:image/jpeg;base64,${tile.thumb}`}
                    x={tx}
                    y={ty}
                    width={cov.fov_w}
                    height={cov.fov_h}
                    preserveAspectRatio="none"
                    style={invert ? { filter: "invert(1)" } : undefined}
                    opacity={0.92}
                  />
                ) : (
                  <rect
                    x={tx}
                    y={ty}
                    width={cov.fov_w}
                    height={cov.fov_h}
                    fill="rgba(46, 166, 122, 0.25)"
                  />
                )}
                <rect
                  x={tx}
                  y={ty}
                  width={cov.fov_w}
                  height={cov.fov_h}
                  fill="none"
                  stroke={warn ? "#d65445" : "rgba(46, 166, 122, 0.65)"}
                  strokeWidth={warn ? 0.55 : 0.28}
                />
                <text
                  x={tx + 1.0}
                  y={ty + 2.6}
                  fontSize={2.2}
                  fontWeight={700}
                  fill="#ffffff"
                  stroke="#000000"
                  strokeWidth={0.35}
                  paintOrder="stroke"
                >
                  {idx + 1}
                </text>
              </g>
            );
          })}

          {/* Effective film frame guide (e.g. 36x24 or 56x56) */}
          <rect
            x={cov.film_x}
            y={cov.film_y}
            width={cov.film_w}
            height={cov.film_h}
            fill="none"
            stroke="rgba(255, 255, 255, 0.55)"
            strokeWidth={0.35}
            strokeDasharray="1.2 0.8"
            pointerEvents="none"
          />

          {/* Uncovered gap highlights */}
          {cov.gaps.map((g, i) => (
            <g key={i} pointerEvents="none">
              <rect
                x={g.x}
                y={g.y}
                width={g.w}
                height={g.h}
                fill="rgba(214, 84, 69, 0.28)"
                stroke="#ff6b57"
                strokeWidth={0.45}
                strokeDasharray="0.9 0.6"
              />
              {g.w >= 3 && g.h >= 2.5 && (
                <text
                  x={g.cx}
                  y={g.cy + 0.8}
                  textAnchor="middle"
                  fontSize={2.1}
                  fontWeight={700}
                  fill="#ffd2cc"
                  stroke="#3b0d07"
                  strokeWidth={0.35}
                  paintOrder="stroke"
                >
                  缺:{g.region}
                </text>
              )}
            </g>
          ))}

          {/* Live moving camera FOV box */}
          {cur && (
            <rect
              x={cur[0]}
              y={cur[1]}
              width={cov.fov_w}
              height={cov.fov_h}
              fill={isNear ? "rgba(46, 166, 122, 0.16)" : "rgba(224, 123, 57, 0.12)"}
              stroke={isNear ? "#2ea67a" : "#ffc982"}
              strokeWidth={0.65}
              pointerEvents="none"
            />
          )}
        </svg>
      </div>

      {/* Gap summary & one-click stitch CTA */}
      <div className="spread muted" style={{ marginTop: 6 }}>
        <span>
          {cov.complete
            ? hasBrackets
              ? `已拍 ${packet.index} 格包围 · 随时可输出 32-bit HDR & XDR`
              : `已拍 ${packet.index} 张 · 随时可输出 16-bit 拼接图`
            : cov.gaps.length > 0
            ? `缺口：${cov.gaps
                .slice(0, 3)
                .map((g) => g.region)
                .join("、")}${cov.gaps.length > 3 ? "…" : ""}`
            : "拍下第一张后开始实时拼图"}
        </span>
        {cur && (
          <span className="mono">
            重叠 {(packet.overlap_pct ?? 0).toFixed(0)}% · 新增 {(packet.novel_pct ?? 0).toFixed(0)}%
          </span>
        )}
      </div>

      {canStitch && cov.complete && (
        <button
          className={hasBrackets ? "accent" : "primary"}
          style={{ width: "100%", marginTop: 8, padding: "7px 10px" }}
          onClick={onQuickLinearStitch}
        >
          <Sparkles size={14} />
          {hasBrackets ? "100% 覆盖完成 · 一键 HDR 融合拼接 & XDR" : "100% 覆盖完成 · 一键从 RAW 线性试拼"}
        </button>
      )}
    </div>
  );
};
