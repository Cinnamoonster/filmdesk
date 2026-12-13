import React, { useCallback, useEffect, useRef, useState } from "react";
import { ExternalLink, X } from "lucide-react";
import { FilmDeskClient, openFolderNative, pickDirectoryNative, resolveEngineConnection } from "./api/client";
import { CalibrationPanel } from "./components/CalibrationPanel";
import { ChartCalibrationModal } from "./components/ChartCalibrationModal";
import { ControlPanel } from "./components/ControlPanel";
import { LiveViewport } from "./components/LiveViewport";
import { ProbeModal } from "./components/ProbeModal";
import { incrementFrameLabel, SessionSidebar } from "./components/SessionSidebar";
import { StitchPanel } from "./components/StitchPanel";
import { TopBar, WorkspaceTab } from "./components/TopBar";
import type {
  CameraDevice,
  ColorPriorsInfo,
  ConflictProcess,
  DarktableStatus,
  EnginePacket,
  FilmStockPreset,
  ProbeReport,
  ScannerProfile,
  SessionSummary,
} from "./types";

function useBeep(enabled: boolean) {
  const ctxRef = useRef<AudioContext | null>(null);
  return useCallback(
    (freq: number) => {
      if (!enabled) return;
      try {
        ctxRef.current ??= new AudioContext();
        ctxRef.current.resume().catch(() => {});
        const ctx = ctxRef.current;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.frequency.value = freq;
        gain.gain.setValueAtTime(0.06, ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.16);
        osc.start();
        osc.stop(ctx.currentTime + 0.17);
      } catch {
        // ignore audio errors
      }
    },
    [enabled]
  );
}

export default function App() {
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [connected, setConnected] = useState(false);
  const [packet, setPacket] = useState<EnginePacket | null>(null);
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [conflicts, setConflicts] = useState<ConflictProcess[]>([]);
  const [darktable, setDarktable] = useState<DarktableStatus | null>(null);
  const [presets, setPresets] = useState<FilmStockPreset[]>([]);
  const [scannerProfiles, setScannerProfiles] = useState<ScannerProfile[]>([]);
  const [priors, setPriors] = useState<ColorPriorsInfo | null>(null);
  const [chartWizardOpen, setChartWizardOpen] = useState(false);
  const [previewRev, setPreviewRev] = useState<number>(1);
  const [errorBanner, setErrorBanner] = useState<string>("");
  const [toast, setToast] = useState<{ text: string; file?: string } | null>(null);

  const [invert, setInvert] = useState(false);
  const [showGuide, setShowGuide] = useState(true);
  const [soundOn, setSoundOn] = useState(true);
  const [autoArmFirst, setAutoArmFirst] = useState(true);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("capture");

  const [probeOpen, setProbeOpen] = useState(false);
  const [probeLoading, setProbeLoading] = useState(false);
  const [probeReport, setProbeReport] = useState<ProbeReport | null>(null);

  const clientRef = useRef<FilmDeskClient | null>(null);
  const packetRef = useRef<EnginePacket | null>(null);
  const activeTabRef = useRef<WorkspaceTab>("capture");
  const autoArmFirstRef = useRef<boolean>(true);
  const prevIndexRef = useRef<number>(-1);
  const prevNearRef = useRef<boolean>(false);
  const prevJoiningRef = useRef<boolean>(false);
  const beep = useBeep(soundOn);

  packetRef.current = packet;
  activeTabRef.current = activeTab;
  autoArmFirstRef.current = autoArmFirst;

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const refreshSidebar = useCallback(async () => {
    const cli = clientRef.current;
    if (!cli) return;
    try {
      const [sessRes, devRes, dtRes, presetRes, priorsRes] = await Promise.all([
        cli.fetchSessions(),
        cli.fetchDevices(),
        cli.fetchDarktableStatus(),
        cli.fetchDarktablePresets(),
        cli.fetchColorPriors().catch(() => null),
      ]);
      setSessions(sessRes.sessions);
      setDevices(devRes.devices);
      setConflicts(devRes.conflicts);
      setDarktable(dtRes);
      setPresets(presetRes.presets);
      if (presetRes.scanner_profiles) {
        setScannerProfiles(presetRes.scanner_profiles);
      }
      if (priorsRes) {
        setPriors(priorsRes);
      }
    } catch {
      // ignore transient errors during reconnect
    }
  }, []);

  useEffect(() => {
    let active = true;
    resolveEngineConnection()
      .then((conn) => {
        if (!active) return;
        const cli = new FilmDeskClient(conn, {
          onState: (pkt) => {
            setPacket(pkt);
            if (prevIndexRef.current >= 0 && pkt.index > prevIndexRef.current) {
              beep(1040);
              refreshSidebar();
              // Hands-free darkroom flow: auto-arm push-to-shoot right after Tile #1 saves cleanly
              if (
                prevIndexRef.current === 0 &&
                pkt.index === 1 &&
                autoArmFirstRef.current &&
                !pkt.auto &&
                !pkt.blind &&
                !pkt.error
              ) {
                cli.sendCommand({ cmd: "arm" }).catch(() => {});
              }
            }
            if (pkt.near && !prevNearRef.current) {
              beep(550);
            }
            if (prevJoiningRef.current && !pkt.joining) {
              // Bust image cache whenever a stitch or Darktable grade finishes
              setPreviewRev((n) => n + 1);
              refreshSidebar();
            }
            prevIndexRef.current = pkt.index;
            prevNearRef.current = Boolean(pkt.near);
            prevJoiningRef.current = Boolean(pkt.joining);
          },
          onFrame: (url) => setFrameUrl(url),
          onStatus: (ok) => {
            setConnected(ok);
            if (ok) refreshSidebar();
          },
        });
        clientRef.current = cli;
        cli.connect();
      })
      .catch((err) => {
        setErrorBanner(`无法连接本地引擎：${String(err)}`);
      });

    return () => {
      active = false;
      clientRef.current?.dispose();
    };
  }, [beep, refreshSidebar]);

  const runCmd = useCallback(
    async (payload: Record<string, unknown>) => {
      setErrorBanner("");
      try {
        await clientRef.current?.sendCommand(payload);
        setTimeout(() => refreshSidebar(), 400);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      }
    },
    [refreshSidebar]
  );

  // Global darkroom keyboard shortcuts & background tab safety disarm
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const inField = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      const pkt = packetRef.current;

      if (e.code === "Space" || e.key === "Escape") {
        if (tag === "INPUT" || tag === "TEXTAREA") return;
        e.preventDefault();
        clientRef.current?.emergencyHalt();
        return;
      }
      if (inField) return;

      if (e.key === "Enter" && activeTabRef.current !== "stitch") {
        if (pkt && !pkt.busy && !pkt.joining && !pkt.auto && pkt.mode !== "idle") {
          const canShoot = pkt.index === 0 || pkt.ready || pkt.near;
          if (canShoot) {
            e.preventDefault();
            runCmd({ cmd: "snap" });
          }
        }
      } else if (e.key === "a" || e.key === "A") {
        if (pkt && pkt.index > 0 && !pkt.busy && !pkt.joining) {
          e.preventDefault();
          runCmd({ cmd: pkt.auto ? "halt" : "arm" });
        }
      } else if (e.key === "i" || e.key === "I") {
        setInvert((v) => !v);
      } else if (e.key === "g" || e.key === "G") {
        setShowGuide((v) => !v);
      } else if (e.key === "m" || e.key === "M") {
        setSoundOn((v) => !v);
      } else if (e.key === "1") {
        setActiveTab("calib");
      } else if (e.key === "2") {
        setActiveTab("capture");
      } else if (e.key === "3") {
        setActiveTab("stitch");
      }
    };
    const onVisibility = () => {
      clientRef.current?.sendHeartbeat(!document.hidden);
      if (document.hidden) clientRef.current?.emergencyHalt();
    };
    window.addEventListener("keydown", onKeyDown);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [runCmd]);

  const confirmLeaveSession = () => {
    const idx = packet?.index || 0;
    if (idx === 0) return true;
    const isFree = packet?.scan_mode === "free";
    const isFinished = isFree
      ? Boolean(packet?.coverage?.complete || packet?.last_mosaic || packet?.last_hdr_mosaic)
      : idx >= (packet?.plan?.points?.length || 0);
    if (!isFinished) {
      return window.confirm("当前画格尚未覆盖完成，已有原片会完整保留在磁盘（随时可断点续拍）。确定切换吗？");
    }
    return true;
  };

  const handleNextFrameQuick = () => {
    if (!confirmLeaveSession()) return;
    const nextName = incrementFrameLabel(packet?.session_name || "Roll01_F01");
    setToast(null);
    setActiveTab("capture");
    runCmd({
      cmd: "start",
      fmt: packet?.plan?.fmt ?? "135",
      scan_mode: packet?.scan_mode ?? "free",
      width: packet?.plan?.mm ?? 18,
      pitch: packet?.pitch ?? 4.75,
      hold: packet?.hold ?? 1.2,
      name: nextName,
      bracket_count: packet?.bracket_count ?? 1,
      bracket_step_ev: packet?.bracket_step_ev ?? 2.0,
    });
  };

  const handleRunProbe = async () => {
    if (!clientRef.current) return;
    setProbeLoading(true);
    try {
      const devRes = await clientRef.current.fetchDevices();
      setDevices(devRes.devices);
      setConflicts(devRes.conflicts);
      const rep = await clientRef.current.runProbe();
      setProbeReport(rep);
    } catch (err) {
      setProbeReport({ ok: false, error: err instanceof Error ? err.message : String(err) });
    } finally {
      setProbeLoading(false);
    }
  };

  const handleReleaseUsb = async () => {
    if (!clientRef.current) return;
    setErrorBanner("");
    try {
      const res = await clientRef.current.releaseMacosUsb();
      setConflicts(res.conflicts);
      await refreshSidebar();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const triggerRecommendedStitch = (peakNits = 1000) => {
    const isHdrSession =
      (packet?.bracket_count ?? 1) > 1 ||
      Boolean(packet?.history?.some((h) => (h.brackets?.length ?? 0) > 1));
    setToast(null);
    setActiveTab("stitch");
    if (isHdrSession) {
      runCmd({ cmd: "hdr_stitch", peak_nits: peakNits });
    } else {
      runCmd({ cmd: "linear" });
    }
  };

  const handleSyncDeferredRaws = async () => {
    if (!clientRef.current) return;
    setErrorBanner("");
    try {
      await clientRef.current.syncDeferredRaws(packet?.where);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const handleImportDeferredRaws = async () => {
    if (!clientRef.current) return;
    setErrorBanner("");
    try {
      const dir = await pickDirectoryNative("选择 CF 读卡器盘符或 DCIM 目录（自动按文件名匹配本组 CR2）");
      if (!dir) return;
      const res = await clientRef.current.importDeferredRawsFromDir(dir, packet?.where);
      setSessions(res.sessions);
      if (res.imported > 0 && res.remaining === 0) {
        setToast({ text: `✓ 已从读卡器秒拷导入全部 ${res.imported} 个 CR2 原片！` });
      } else if (res.imported > 0) {
        setToast({ text: `已导入 ${res.imported} 个 CR2，尚有 ${res.remaining} 个未在该目录找到。` });
      } else {
        setErrorBanner(`未在所选目录匹配到本组待回传的 CR2（尚待导入 ${res.remaining} 个）。`);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const isStudio = activeTab === "stitch";

  return (
    <div className="app-shell">
      <TopBar
        packet={packet}
        connected={connected}
        theme={theme}
        activeTab={activeTab}
        devices={devices}
        conflicts={conflicts}
        onChangeTab={setActiveTab}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        onSwitchDemo={() => {
          if (confirmLeaveSession()) runCmd({ cmd: "demo" });
        }}
        onConnectUsb={(port) => {
          if (confirmLeaveSession()) runCmd({ cmd: "usb", port });
        }}
        onOpenProbe={() => {
          setProbeOpen(true);
          refreshSidebar();
        }}
        onReleaseUsb={handleReleaseUsb}
      />

      {(errorBanner || (packet?.error && packet?.note)) && (
        <div className="toast-bar note-box danger">
          <span>{errorBanner || packet?.note}</span>
          {errorBanner && (
            <button className="ghost" style={{ padding: 2 }} onClick={() => setErrorBanner("")}>
              <X size={14} />
            </button>
          )}
        </div>
      )}

      {toast && !errorBanner && (
        <div className="toast-bar note-box ok">
          <span>{toast.text}</span>
          <div className="row" style={{ gap: 6 }}>
            {toast.file && (
              <button
                className="primary"
                style={{ padding: "3px 9px", fontSize: 12 }}
                onClick={() => openFolderNative(toast.file!)}
              >
                <ExternalLink size={12} />
                打开文件
              </button>
            )}
            <button className="ghost" style={{ padding: 2 }} onClick={() => setToast(null)}>
              <X size={14} />
            </button>
          </div>
        </div>
      )}

      <div className={`workspace-body ${isStudio ? "studio-mode" : ""}`}>
        <SessionSidebar
          packet={packet}
          sessions={sessions}
          onCreateSession={(cfg) => {
            if (confirmLeaveSession()) {
              setToast(null);
              if (activeTab === "stitch") setActiveTab("capture");
              runCmd({ cmd: "start", ...cfg });
            }
          }}
          onChangeBrackets={(bracket_count, bracket_step_ev) => {
            runCmd({ cmd: "set_brackets", bracket_count, bracket_step_ev });
          }}
          onResumeSession={(path, status) => {
            if (confirmLeaveSession()) {
              setToast(null);
              setActiveTab(status === "stitched" || status === "completed" ? "stitch" : "capture");
              runCmd({ cmd: "resume", path });
            }
          }}
          onDeleteSession={async (sess) => {
            const activeHint = packet?.session_id === sess.id ? "（当前已载入的拍摄组将同时重置）" : "";
            const ok = window.confirm(
              `确定将拍摄组「${sess.name}」（已拍 ${sess.captured} 格）移入废纸篓吗？${activeHint}\n注：不会永久粉碎，随时可在系统废纸篓中找回。`
            );
            if (!ok || !clientRef.current) return;
            setErrorBanner("");
            try {
              const res = await clientRef.current.deleteSession(sess.path);
              setSessions(res.sessions);
              setToast({ text: `已将「${res.deleted}」安全移入废纸篓。` });
            } catch (err) {
              setErrorBanner(err instanceof Error ? err.message : String(err));
            }
          }}
          onRefreshSessions={refreshSidebar}
          onOpenFolder={(p) => openFolderNative(p)}
        />

        <main className="center-stage">
          {!isStudio ? (
            <>
              {packet?.roll_lock_warning && (
                <div
                  className="note-box danger"
                  style={{ marginBottom: 8, fontSize: 12.5, fontWeight: 600 }}
                >
                  ⚠ 拍摄防漂移告警：{packet.roll_lock_warning}
                  {packet.roll_capture_guard !== false && "（已启用防漂移硬拦截，开拍前将自动阻止快门）"}
                </div>
              )}
              <LiveViewport
                packet={packet}
                frameUrl={frameUrl}
                invert={invert}
                showGuide={showGuide}
                onToggleInvert={() => setInvert((v) => !v)}
                onToggleGuide={() => setShowGuide((v) => !v)}
                onNudge={(args) => runCmd({ cmd: "nudge", ...args })}
                onConnectUsb={() => {
                  if (confirmLeaveSession()) runCmd({ cmd: "usb", port: devices[0]?.port });
                }}
                onSwitchDemo={() => {
                  if (confirmLeaveSession()) runCmd({ cmd: "demo" });
                }}
                onShootCalibRaw={() => runCmd({ cmd: "test", pitch: packet?.pitch ?? 4.75 })}
                onApplyShutter={(shutter) => runCmd({ cmd: "set", name: "shutterspeed", value: shutter })}
              />

              {activeTab === "calib" && (
                <CalibrationPanel
                  packet={packet}
                  priors={priors}
                  onDetectPerfs={() => runCmd({ cmd: "cal", pitch: packet?.pitch ?? 4.75 })}
                  onFlatField={async (clear) => {
                    const cli = clientRef.current;
                    if (!cli) return;
                    setErrorBanner("");
                    try {
                      if (clear) await cli.clearFlatField();
                      else await cli.buildFlatField();
                      setToast({ text: clear ? "已清除平场母版。" : "已启用平场暗角校正，重新拼接后生效。" });
                    } catch (err) {
                      setErrorBanner(err instanceof Error ? err.message : String(err));
                    }
                  }}
                  onLockRollBase={async () => {
                    const cli = clientRef.current;
                    if (!cli) return;
                    setErrorBanner("");
                    try {
                      const res = await cli.lockRollDmin(undefined, "dmin");
                      if (res?.ok) {
                        setToast({
                          text: `已锁定本卷实测片基 B（${res.locked_dmin_rgb.map((v) => v.toFixed(3)).join(" / ")}），已自动开启防漂移绑定。`,
                        });
                      }
                    } catch (err) {
                      setErrorBanner(err instanceof Error ? err.message : String(err));
                    }
                  }}
                  onClearRollLock={async () => {
                    const cli = clientRef.current;
                    if (!cli) return;
                    setErrorBanner("");
                    try {
                      await cli.clearRollDmin();
                      setToast({ text: "已解除整卷锁定。" });
                    } catch (err) {
                      setErrorBanner(err instanceof Error ? err.message : String(err));
                    }
                  }}
                  onToggleRollGuard={async (enabled) => {
                    const cli = clientRef.current;
                    if (!cli) return;
                    setErrorBanner("");
                    try {
                      await cli.setRollCaptureGuard(enabled);
                      setToast({ text: enabled ? "已开启拍摄期防漂移硬拦截护栏。" : "已关闭防漂移硬拦截（仍会显示告警）。" });
                    } catch (err) {
                      setErrorBanner(err instanceof Error ? err.message : String(err));
                    }
                  }}
                  onUpdateSpectralPrior={async (patch) => {
                    const cli = clientRef.current;
                    if (!cli) return;
                    setErrorBanner("");
                    try {
                      await cli.setSpectralPrior(patch);
                      const refreshed = await cli.fetchColorPriors().catch(() => null);
                      if (refreshed) setPriors(refreshed);
                      setPreviewRev((n) => n + 1);
                    } catch (err) {
                      setErrorBanner(err instanceof Error ? err.message : String(err));
                    }
                  }}
                  onShootCalibRaw={() => runCmd({ cmd: "test", pitch: packet?.pitch ?? 4.75 })}
                  onApplyWidth={(w) => {
                    if (confirmLeaveSession()) {
                      runCmd({
                        cmd: "start",
                        fmt: packet?.plan?.fmt ?? "135",
                        scan_mode: packet?.scan_mode ?? "free",
                        width: w,
                        pitch: packet?.pitch ?? 4.75,
                        hold: packet?.hold ?? 1.2,
                        bracket_count: packet?.bracket_count ?? 1,
                        bracket_step_ev: packet?.bracket_step_ev ?? 2.0,
                      });
                      setToast({ text: `已采用实测视野宽 ${w.toFixed(2)} mm。` });
                    }
                  }}
                  onApplyShutter={(shutter) => runCmd({ cmd: "set", name: "shutterspeed", value: shutter })}
                  onProceedCapture={() => setActiveTab("capture")}
                />
              )}
            </>
          ) : (
            <StitchPanel
              packet={packet}
              darktable={darktable}
              presets={presets}
              scannerProfiles={scannerProfiles}
              previewUrl={
                packet?.last_preview && clientRef.current
                  ? clientRef.current.previewImageUrl(packet.last_preview, previewRev)
                  : null
              }
              onBackToCapture={() => setActiveTab("capture")}
              onNextFrame={handleNextFrameQuick}
              onLinearStitch={() => {
                setToast(null);
                runCmd({ cmd: "linear" });
              }}
              onHdrStitch={(peakNits) => {
                setToast(null);
                runCmd({ cmd: "hdr_stitch", peak_nits: peakNits });
              }}
              onJoinTiff={() => {
                setToast(null);
                runCmd({ cmd: "join" });
              }}
              onOpenFolder={(p) => openFolderNative(p)}
              onSelectScannerProfile={async (profileId) => {
                setErrorBanner("");
                try {
                  await clientRef.current?.setScannerProfile(profileId);
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onToggleFlipHorizontal={async (enabled) => {
                setErrorBanner("");
                try {
                  await clientRef.current?.setFlipHorizontal(enabled);
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onPreviewChange={async (action) => {
                const cli = clientRef.current;
                if (!cli) return;
                setErrorBanner("");
                try {
                  const res = action === "reset"
                    ? await cli.resetAdjust()
                    : typeof action === "boolean"
                    ? await cli.setAutoCrop(action)
                    : await cli.previewAdjust(action);
                  const { preview_path, ...values } = res;
                  setPacket((prev) => prev && prev.session_id === packet?.session_id
                    ? { ...prev, ...values, last_preview: preview_path }
                    : prev);
                  setPreviewRev((n) => n + 1);
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onLockRollDmin={async (mode = "full") => {
                setErrorBanner("");
                try {
                  const res = await clientRef.current?.lockRollDmin(undefined, mode);
                  if (res?.ok) {
                    const tag = res.roll_lock_mode === "full" ? "全参数整卷锁定" : "片基 Dmin 锁定";
                    setToast({
                      text: `已启用${tag}（${res.locked_dmin_rgb.map((v) => v.toFixed(3)).join(" / ")}）`,
                    });
                  }
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onClearRollDmin={async () => {
                setErrorBanner("");
                try {
                  await clientRef.current?.clearRollDmin();
                  setToast({ text: "已解除整卷锁定，恢复逐格自动估算。" });
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onToggleNeutralizeHighlights={async (enabled) => {
                setErrorBanner("");
                try {
                  await clientRef.current?.setNeutralizeHighlights(enabled);
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onSelectCalibrationProfile={async (path) => {
                setErrorBanner("");
                try {
                  const res = await clientRef.current?.setCalibrationProfile(path);
                  if (res?.ok) {
                    setPreviewRev((n) => n + 1);
                    setToast({
                      text: path ? "已加载实测标定配置，预览与 SDR 导出已切换为 calibrated 引擎。" : "已清除实测标定配置。",
                    });
                  }
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onOpenChartWizard={() => setChartWizardOpen(true)}
              onUpdateSpectralPrior={async (patch) => {
                const cli = clientRef.current;
                if (!cli) return;
                setErrorBanner("");
                try {
                  await cli.setSpectralPrior(patch);
                  const refreshed = await cli.fetchColorPriors().catch(() => null);
                  if (refreshed) setPriors(refreshed);
                  setPreviewRev((n) => n + 1);
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onSelectPreset={(presetId) => runCmd({ cmd: "set_darktable_preset", preset_id: presetId })}
              onToggleAutoGrade={(enabled) => runCmd({ cmd: "set_auto_grade_darktable", enabled })}
              onGradePreset={async (presetId, format) => {
                setErrorBanner("");
                try {
                  const res = await clientRef.current?.gradeWithDarktablePreset(
                    packet?.active_mosaic || packet?.last_hdr_mosaic || packet?.last_mosaic,
                    presetId,
                    format
                  );
                  if (res?.ok) {
                    setPreviewRev((n) => n + 1);
                    setToast({
                      text: `去色罩出片完成（${res.preset_label}）：${res.output.split("/").pop()}`,
                      file: res.output,
                    });
                  }
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onToggleAutoDarktable={(enabled) => runCmd({ cmd: "set_auto_darktable", enabled })}
              onOpenDarktable={async (styleXmp) => {
                setErrorBanner("");
                try {
                  await clientRef.current?.openInDarktable(
                    packet?.active_mosaic || packet?.last_hdr_mosaic || packet?.last_mosaic,
                    styleXmp
                  );
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onExportDarktable={async (styleXmp) => {
                setErrorBanner("");
                try {
                  const res = await clientRef.current?.exportWithDarktable(
                    packet?.active_mosaic || packet?.last_hdr_mosaic || packet?.last_mosaic,
                    styleXmp
                  );
                  if (res?.output) {
                    setToast({ text: `自定义 XMP 16-bit 成品已导出：${res.output.split("/").pop()}`, file: res.output });
                  }
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onExportXdr={async (peakNits, negative) => {
                setErrorBanner("");
                try {
                  const res = await clientRef.current?.exportXdr(
                    packet?.active_mosaic || packet?.last_hdr_mosaic || packet?.last_mosaic,
                    peakNits,
                    negative
                  );
                  if (res?.xdr_png) {
                    setToast({
                      text: `XDR Rec.2020 PQ (${res.peak_nits} nit) 已就绪：${res.xdr_png.split("/").pop()}`,
                      file: res.xdr_png,
                    });
                  }
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : String(err));
                }
              }}
              onSyncDeferredRaws={handleSyncDeferredRaws}
              onImportDeferredRaws={handleImportDeferredRaws}
            />
          )}
        </main>

        {!isStudio && (
          <ControlPanel
            packet={packet}
            invert={invert}
            soundOn={soundOn}
            autoArmFirst={autoArmFirst}
            onToggleSound={() => setSoundOn((v) => !v)}
            onToggleAutoArmFirst={setAutoArmFirst}
            onSnap={() => runCmd({ cmd: "snap" })}
            onToggleAuto={() => runCmd({ cmd: packet?.auto ? "halt" : "arm" })}
            onUndo={() => {
              if (window.confirm("将上一张原片、配对 JPG 和锚点重命名留底并退回上一格，继续吗？")) {
                runCmd({ cmd: "undo" });
              }
            }}
            onForceSnap={() => {
              if (window.confirm("跳过视觉对位直接拍摄一张并关闭自动快门。确认当前位置合适吗？")) {
                runCmd({ cmd: "snap", force: true });
              }
            }}
            onRefreshCamera={() => runCmd({ cmd: "refresh" })}
            onSetCameraField={(name, value) => runCmd({ cmd: "set", name, value })}
            onSetPreset={(preset) => runCmd({ cmd: "set_preset", preset })}
            onToggleDeferRaw={(enabled) => runCmd({ cmd: "set_defer_raw", enabled })}
            onSyncDeferredRaws={handleSyncDeferredRaws}
            onImportDeferredRaws={handleImportDeferredRaws}
            onQuickLinearStitch={() => triggerRecommendedStitch(1000)}
            onGoToStitch={() => setActiveTab("stitch")}
          />
        )}
      </div>

      <ProbeModal
        open={probeOpen}
        loading={probeLoading}
        report={probeReport}
        conflicts={conflicts}
        onClose={() => setProbeOpen(false)}
        onRunProbe={handleRunProbe}
        onReleaseUsb={handleReleaseUsb}
      />

      {chartWizardOpen && (
        <ChartCalibrationModal
          client={clientRef.current}
          priors={priors}
          defaultCameraModel={String(packet?.model?.model || "")}
          defaultBacklight={packet?.spectral_prior_backlight || "LED-B5"}
          defaultChartPath={packet?.active_mosaic || packet?.last_hdr_mosaic || packet?.last_mosaic || ""}
          defaultFlipHorizontal={Boolean(packet?.flip_horizontal)}
          onClose={() => setChartWizardOpen(false)}
          onActivated={(res) => {
            setPreviewRev((n) => n + 1);
            setToast({
              text: `已生成并启用实测标定（${res.model} · 训练 ΔE₀₀=${res.train_metrics.mean_de00.toFixed(2)}）`,
              file: res.calibration_file,
            });
          }}
        />
      )}
    </div>
  );
}
