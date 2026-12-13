import type {
  CameraDevice,
  ChartFitResponse,
  ColorPriorsInfo,
  ConflictProcess,
  EngineConnection,
  EnginePacket,
  FilmStockPreset,
  GradeAdjustments,
  LivePreview,
  ProbeReport,
  ScannerProfile,
  SessionSummary,
} from "../types";

function arrayBufferToDataUrl(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return `data:image/jpeg;base64,${btoa(bin)}`;
}

export class FilmDeskClient {
  private baseUrl: string;
  private wsUrl: string;
  private token: string;
  private ws: WebSocket | null = null;
  private heartbeatTimer: number | null = null;
  private reconnectTimer: number | null = null;
  private disposed = false;

  private onState: (pkt: EnginePacket) => void;
  private onFrame: (blobUrl: string) => void;
  private onStatus: (connected: boolean) => void;
  private lastBlobUrl: string | null = null;

  constructor(
    conn: EngineConnection,
    handlers: {
      onState: (pkt: EnginePacket) => void;
      onFrame: (blobUrl: string) => void;
      onStatus: (connected: boolean) => void;
    }
  ) {
    this.baseUrl = `http://${conn.host}:${conn.port}`;
    this.wsUrl = `ws://${conn.host}:${conn.port}/ws/stream?tok=${encodeURIComponent(conn.token)}`;
    this.token = conn.token;
    this.onState = handlers.onState;
    this.onFrame = handlers.onFrame;
    this.onStatus = handlers.onStatus;
  }

  connect(): void {
    if (this.disposed) return;
    const ws = new WebSocket(this.wsUrl);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      this.onStatus(true);
      this.sendHeartbeat(!document.hidden);
      this.heartbeatTimer = window.setInterval(() => {
        this.sendHeartbeat(!document.hidden);
      }, 300);
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "state" && msg.data) {
            this.onState(msg.data as EnginePacket);
          }
        } catch {
          // ignore malformed frame
        }
      } else if (ev.data instanceof ArrayBuffer) {
        // Use data URL in WKWebView/Tauri for 100% deterministic decoding without blob URL race/revoke flickers
        if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
          this.onFrame(arrayBufferToDataUrl(ev.data));
        } else {
          const jpegBlob = new Blob([ev.data], { type: "image/jpeg" });
          const nextUrl = URL.createObjectURL(jpegBlob);
          const prev = this.lastBlobUrl;
          this.lastBlobUrl = nextUrl;
          this.onFrame(nextUrl);
          if (prev) {
            window.setTimeout(() => URL.revokeObjectURL(prev), 1200);
          }
        }
      } else if (ev.data instanceof Blob) {
        ev.data.arrayBuffer().then((buf) => {
          this.onFrame(arrayBufferToDataUrl(buf));
        });
      }
    };

    ws.onclose = () => {
      this.onStatus(false);
      if (this.heartbeatTimer !== null) {
        clearInterval(this.heartbeatTimer);
        this.heartbeatTimer = null;
      }
      if (!this.disposed) {
        this.reconnectTimer = window.setTimeout(() => this.connect(), 1000);
      }
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  sendHeartbeat(active: boolean): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "heartbeat", active }));
    }
  }

  emergencyHalt(): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "halt" }));
    }
    this.sendCommand({ cmd: "halt" }).catch(() => {});
  }

  dispose(): void {
    this.disposed = true;
    if (this.heartbeatTimer !== null) clearInterval(this.heartbeatTimer);
    if (this.reconnectTimer !== null) clearTimeout(this.reconnectTimer);
    this.ws?.close();
    if (this.lastBlobUrl) URL.revokeObjectURL(this.lastBlobUrl);
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        "X-Desk": this.token,
        ...(init?.headers || {}),
      },
    });
    if (!res.ok) {
      let msg = `请求失败 (${res.status})`;
      try {
        const err = await res.json();
        if (err?.detail) msg = String(err.detail);
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return (await res.json()) as T;
  }

  async sendCommand(payload: Record<string, unknown>): Promise<void> {
    await this.request("/api/cmd", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async fetchSessions(): Promise<{ workspace: string; sessions: SessionSummary[] }> {
    return this.request("/api/sessions");
  }

  async deleteSession(path: string): Promise<{
    ok: boolean;
    deleted: string;
    trashed_to: string;
    sessions: SessionSummary[];
  }> {
    return this.request("/api/sessions/delete", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
  }

  async syncDeferredRaws(sessionPath?: string): Promise<{
    ok: boolean;
    started: boolean;
    pending: number;
  }> {
    return this.request("/api/raws/sync", {
      method: "POST",
      body: JSON.stringify({ session_path: sessionPath }),
    });
  }

  async importDeferredRawsFromDir(
    sourceDir: string,
    sessionPath?: string
  ): Promise<{
    ok: boolean;
    imported: number;
    remaining: number;
    files: string[];
    sessions: SessionSummary[];
  }> {
    return this.request("/api/raws/import-dir", {
      method: "POST",
      body: JSON.stringify({ source_dir: sourceDir, session_path: sessionPath }),
    });
  }

  async fetchDevices(): Promise<{ devices: CameraDevice[]; conflicts: ConflictProcess[] }> {
    return this.request("/api/devices");
  }

  async runProbe(port?: string): Promise<ProbeReport> {
    const qs = port ? `?port=${encodeURIComponent(port)}` : "";
    return this.request(`/api/probe${qs}`, { method: "POST" });
  }

  async releaseMacosUsb(): Promise<{ ok: boolean; released: string[]; conflicts: ConflictProcess[] }> {
    return this.request("/api/system/release-usb", { method: "POST" });
  }

  async fetchDarktableStatus(): Promise<{ installed: boolean; gui: string | null; cli: string | null; install_hint: string }> {
    return this.request("/api/darktable/status");
  }

  async fetchDarktablePresets(): Promise<{ presets: FilmStockPreset[]; scanner_profiles?: ScannerProfile[] }> {
    return this.request("/api/darktable/presets");
  }

  async setScannerProfile(scannerProfile: string): Promise<{ ok: boolean; scanner_profile: string }> {
    return this.request("/api/color/scanner-profile", {
      method: "POST",
      body: JSON.stringify({ scanner_profile: scannerProfile }),
    });
  }

  async setFlipHorizontal(enabled: boolean): Promise<{ ok: boolean; flip_horizontal: boolean }> {
    return this.request("/api/color/flip-horizontal", {
      method: "POST",
      body: JSON.stringify({ enabled }),
    });
  }

  async buildFlatField(sourcePath?: string): Promise<{ flat_field_path: string }> {
    return this.request("/api/calibration/flat-field", {
      method: "POST",
      body: JSON.stringify({ source_path: sourcePath }),
    });
  }

  async clearFlatField(): Promise<void> {
    await this.request("/api/calibration/flat-field/clear", { method: "POST" });
  }

  async previewAdjust(values: GradeAdjustments): Promise<LivePreview> {
    return this.request("/api/color/preview-adjust", {
      method: "POST",
      body: JSON.stringify(values),
    });
  }

  async resetAdjust(): Promise<LivePreview> {
    return this.request("/api/color/reset-adjust", { method: "POST" });
  }

  async setAutoCrop(enabled: boolean): Promise<LivePreview> {
    return this.request("/api/color/auto-crop", {
      method: "POST",
      body: JSON.stringify({ enabled }),
    });
  }

  async lockRollDmin(
    sourcePath?: string,
    mode: "dmin" | "full" = "full"
  ): Promise<{
    ok: boolean;
    roll_lock_mode?: "off" | "dmin" | "full";
    locked_dmin_rgb: number[];
    locked_dmin_source: string;
    locked_roll_recipe?: Record<string, unknown> | null;
  }> {
    return this.request("/api/color/lock-dmin", {
      method: "POST",
      body: JSON.stringify({ source_path: sourcePath || undefined, mode }),
    });
  }

  async clearRollDmin(): Promise<{
    ok: boolean;
    roll_lock_mode?: "off";
    locked_dmin_rgb: null;
    locked_dmin_source: string;
    locked_roll_recipe?: null;
  }> {
    return this.request("/api/color/clear-dmin", {
      method: "POST",
    });
  }

  async setNeutralizeHighlights(enabled: boolean): Promise<{ ok: boolean; neutralize_highlights: boolean }> {
    return this.request("/api/color/neutralize-highlights", {
      method: "POST",
      body: JSON.stringify({ enabled }),
    });
  }

  async setCalibrationProfile(path: string | null): Promise<{
    ok: boolean;
    calibration_profile_path: string;
    calibration_profile_sha256: string;
    calibration_profile_summary: Record<string, unknown> | null;
  }> {
    return this.request("/api/color/calibration-profile", {
      method: "POST",
      body: JSON.stringify({ path: path || null }),
    });
  }

  async fetchColorPriors(): Promise<ColorPriorsInfo> {
    return this.request("/api/color/priors");
  }

  async setSpectralPrior(payload: {
    enabled?: boolean;
    backlight_id?: string;
    camera_id?: string | null;
    strength?: number;
  }): Promise<Record<string, unknown>> {
    return this.request("/api/color/spectral-prior", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async setRollCaptureGuard(enabled: boolean): Promise<{ ok: boolean; roll_capture_guard: boolean }> {
    return this.request("/api/color/roll-guard", {
      method: "POST",
      body: JSON.stringify({ enabled }),
    });
  }

  async renderChartPreview(
    chartPath: string,
    options?: { slot?: "train" | "val"; flip_horizontal?: boolean; rotation_deg?: number }
  ): Promise<{
    ok: boolean;
    slot: "train" | "val";
    preview_path: string;
    width: number;
    height: number;
    flip_horizontal: boolean;
    rotation_deg: number;
  }> {
    return this.request("/api/calibration/chart-preview", {
      method: "POST",
      body: JSON.stringify({
        chart_path: chartPath,
        slot: options?.slot ?? "train",
        flip_horizontal: Boolean(options?.flip_horizontal),
        rotation_deg: options?.rotation_deg ?? 0,
      }),
    });
  }

  async fitColorCheckerChart(payload: {
    base_path: string;
    chart_path: string;
    corners: [number, number][];
    val_chart_path?: string | null;
    val_corners?: [number, number][] | null;
    val_ev?: number;
    reference_id?: string;
    model?: "matrix3x3" | "poly2";
    film_stock?: string;
    camera_model?: string;
    scene_illuminant?: string;
    scan_backlight?: string;
    flip_horizontal?: boolean;
    rotation_deg?: number;
    output_path?: string | null;
    activate?: boolean;
  }): Promise<ChartFitResponse> {
    return this.request("/api/calibration/fit-chart", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async gradeWithDarktablePreset(
    mosaicPath: string | undefined,
    presetId: string,
    outputFormat: "tiff16" | "jpeg" = "tiff16"
  ): Promise<{
    ok: boolean;
    preset_id: string;
    preset_label: string;
    output: string;
    preview_path: string;
    xmp_path: string;
    dmin_rgb: number[];
    wb_high_rgb: number[];
    wb_low_rgb: number[];
    d_max: number;
  }> {
    return this.request("/api/darktable/grade", {
      method: "POST",
      body: JSON.stringify({
        mosaic_path: mosaicPath,
        preset_id: presetId,
        output_format: outputFormat,
      }),
    });
  }

  async openInDarktable(mosaicPath?: string, styleXmp?: string): Promise<{ ok: boolean; opened: string }> {
    return this.request("/api/darktable/open", {
      method: "POST",
      body: JSON.stringify({ mosaic_path: mosaicPath, style_xmp: styleXmp || undefined }),
    });
  }

  async exportWithDarktable(mosaicPath: string | undefined, styleXmp: string): Promise<{ ok: boolean; output: string }> {
    return this.request("/api/darktable/export", {
      method: "POST",
      body: JSON.stringify({ mosaic_path: mosaicPath, style_xmp: styleXmp }),
    });
  }

  async exportXdr(
    mosaicPath: string | undefined,
    peakNits: number,
    negative: boolean
  ): Promise<{ ok: boolean; xdr_png: string; xdr_avif?: string | null; peak_nits: number }> {
    return this.request("/api/hdr/export-xdr", {
      method: "POST",
      body: JSON.stringify({
        mosaic_path: mosaicPath,
        peak_nits: peakNits,
        negative,
      }),
    });
  }

  previewImageUrl(path: string, rev?: number): string {
    const v = rev ? `&v=${rev}` : "";
    return `${this.baseUrl}/api/mosaic/preview?path=${encodeURIComponent(path)}&tok=${encodeURIComponent(this.token)}${v}`;
  }
}

export async function resolveEngineConnection(): Promise<EngineConnection> {
  // 1. Tauri desktop runtime
  if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<EngineConnection>("get_engine_connection");
  }

  // 2. Standalone browser dev mode via URL query (?port=8765&token=xxx) or env defaults
  const params = new URLSearchParams(window.location.search);
  const host = params.get("host") || "127.0.0.1";
  const port = Number(params.get("port") || import.meta.env.VITE_ENGINE_PORT || "18765");
  const token = params.get("token") || import.meta.env.VITE_ENGINE_TOKEN || "dev-token";
  return { host, port, token, workspace: "" };
}

export async function openFolderNative(path: string): Promise<void> {
  if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("open_in_file_manager", { path });
  } else {
    await navigator.clipboard?.writeText(path).catch(() => {});
  }
}

export async function pickDirectoryNative(title = "选择 CF 读卡器或 DCIM 目录"): Promise<string | null> {
  if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({ directory: true, multiple: false, title });
    return typeof picked === "string" ? picked : null;
  }
  const entered = window.prompt(`${title}（例如 /Volumes/EOS_DIGITAL）：`);
  return entered && entered.trim() ? entered.trim() : null;
}

export async function pickFileNative(
  title: string,
  extensions: string[],
  filterName = "Files"
): Promise<string | null> {
  if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      directory: false,
      multiple: false,
      title,
      filters: [{ name: filterName, extensions }],
    });
    return typeof picked === "string" ? picked : null;
  }
  const entered = window.prompt(`${title}（完整路径）：`);
  return entered && entered.trim() ? entered.trim() : null;
}
