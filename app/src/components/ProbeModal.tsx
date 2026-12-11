import React from "react";
import { Download, RefreshCw, ShieldAlert, X } from "lucide-react";
import type { ConflictProcess, ProbeReport } from "../types";

interface ProbeModalProps {
  open: boolean;
  loading: boolean;
  report: ProbeReport | null;
  conflicts: ConflictProcess[];
  onClose: () => void;
  onRunProbe: () => void;
  onReleaseUsb: () => void;
}

export const ProbeModal: React.FC<ProbeModalProps> = ({
  open,
  loading,
  report,
  conflicts,
  onClose,
  onRunProbe,
  onReleaseUsb,
}) => {
  if (!open) return null;

  const handleExport = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `filmdesk-probe-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="spread" style={{ marginBottom: 12 }}>
          <div>
            <strong style={{ fontSize: 17 }}>只读 USB 硬件体检（不触发快门）</strong>
            <div className="muted">自动过滤序列号、机主、版权等隐私字段，报告可安全用于开源社区排障。</div>
          </div>
          <button className="ghost" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        {conflicts.length > 0 && (
          <div className="note-box danger" style={{ marginBottom: 12 }}>
            <div className="row">
              <ShieldAlert size={16} />
              <strong>检测到可能抢占 USB 相机的系统/第三方进程：</strong>
            </div>
            <div className="mono" style={{ marginTop: 4 }}>
              {conflicts.map((c) => `${c.name} (PID ${c.pid})`).join(" · ")}
            </div>
            <div className="spread" style={{ marginTop: 6 }}>
              <span className="muted">
                macOS 自带的 ptpcamerad / mscamerad-xpc 会自动抢占 USB，可点右侧一键释放；第三方软件请手动退出。
              </span>
              <button className="danger" style={{ fontSize: 12, padding: "4px 10px" }} onClick={onReleaseUsb}>
                一键释放系统占用
              </button>
            </div>
          </div>
        )}

        <div className="row" style={{ marginBottom: 12 }}>
          <button className="primary" disabled={loading} onClick={onRunProbe}>
            <RefreshCw size={14} />
            {loading ? "正在读取配置与 12 帧预览…" : "开始只读体检"}
          </button>
          <button disabled={!report} onClick={handleExport}>
            <Download size={14} />
            导出脱敏 JSON 报告
          </button>
        </div>

        {report && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {!report.ok ? (
              <div className="note-box danger">{report.error || "体检未通过"}</div>
            ) : (
              <>
                <div className="note-box ok">
                  连接正常：{report.model} {report.certified ? "（V1 官方认证机型）" : "（实验性兼容机型）"}
                  {report.preview && (
                    <>
                      {" "}
                      · 预览 {report.preview.width}×{report.preview.height} · 首帧 {report.preview.first_frame_ms} ms · 平均{" "}
                      {report.preview.fps} fps
                    </>
                  )}
                </div>
                <div className="kv-grid">
                  {["imageformat", "capturetarget", "drivemode", "iso", "shutterspeed", "whitebalance", "batterylevel"].map(
                    (k) => {
                      const f = report.fields?.[k];
                      if (!f) return null;
                      return (
                        <div key={k} className="kv-item">
                          <div className="muted mono">{k}</div>
                          <div className="mono" style={{ fontWeight: 600 }}>
                            {f.value}
                          </div>
                        </div>
                      );
                    }
                  )}
                </div>
                <div className="muted mono">
                  libgphoto2: {report.libgphoto2 || "-"} · 可写白名单：{(report.writable || []).join(", ") || "无"}
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
