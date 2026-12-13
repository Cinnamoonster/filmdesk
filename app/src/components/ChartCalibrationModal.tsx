import React, { useMemo, useRef, useState } from "react";
import { CheckCircle2, Crosshair, RotateCcw, Sparkles, X } from "lucide-react";
import { pickFileNative } from "../api/client";
import type { FilmDeskClient } from "../api/client";
import type { ChartFitResponse, ColorPriorsInfo } from "../types";

interface ChartCalibrationModalProps {
  client: FilmDeskClient | null;
  priors: ColorPriorsInfo | null;
  defaultCameraModel?: string;
  defaultBacklight?: string;
  defaultChartPath?: string;
  onClose: () => void;
  onActivated: (res: ChartFitResponse) => void;
}

const CORNER_LABELS = ["1 左上 (深肤色外角)", "2 右上 (蓝绿外角)", "3 右下 (纯黑外角)", "4 左下 (纯白外角)"];

function bilinearPoint(corners: [number, number][], u: number, v: number): [number, number] {
  const [tl, tr, br, bl] = corners;
  const x =
    (1 - u) * (1 - v) * tl[0] +
    u * (1 - v) * tr[0] +
    u * v * br[0] +
    (1 - u) * v * bl[0];
  const y =
    (1 - u) * (1 - v) * tl[1] +
    u * (1 - v) * tr[1] +
    u * v * br[1] +
    (1 - u) * v * bl[1];
  return [x, y];
}

export const ChartCalibrationModal: React.FC<ChartCalibrationModalProps> = ({
  client,
  priors,
  defaultCameraModel = "",
  defaultBacklight = "LED-B5",
  defaultChartPath = "",
  onClose,
  onActivated,
}) => {
  const [basePath, setBasePath] = useState("");
  const [chartPath, setChartPath] = useState(defaultChartPath);
  const [valChartPath, setValChartPath] = useState("");
  const [valEv, setValEv] = useState("0");
  const [refId, setRefId] = useState("cc24_after2014");
  const [model, setModel] = useState<"poly2" | "matrix3x3">("poly2");
  const [filmStock, setFilmStock] = useState("Fujifilm C400");
  const [cameraModel, setCameraModel] = useState(defaultCameraModel);
  const [sceneLight, setSceneLight] = useState("Daylight D55");
  const [scanBacklight, setScanBacklight] = useState(defaultBacklight);
  const [activateAfter, setActivateAfter] = useState(true);

  const [previewPath, setPreviewPath] = useState("");
  const [previewRev, setPreviewRev] = useState(0);
  const [imgSize, setImgSize] = useState<[number, number] | null>(null);
  const [corners, setCorners] = useState<[number, number][]>([]);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [fitting, setFitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ChartFitResponse | null>(null);

  const imgRef = useRef<HTMLImageElement | null>(null);

  const loadChartPreview = async (path: string) => {
    if (!client || !path) return;
    setError("");
    setLoadingPreview(true);
    setResult(null);
    try {
      const res = await client.renderChartPreview(path);
      setPreviewPath(res.preview_path);
      setImgSize([res.width, res.height]);
      setPreviewRev((n) => n + 1);
      setCorners([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingPreview(false);
    }
  };

  const handlePickBase = async () => {
    const p = await pickFileNative("选择同卷未曝光空白片基线性 TIFF", ["tif", "tiff"], "Linear TIFF");
    if (p) setBasePath(p);
  };

  const handlePickChart = async () => {
    const p = await pickFileNative("选择 0 EV ColorChecker 24 色卡线性 TIFF", ["tif", "tiff"], "Linear TIFF");
    if (p) {
      setChartPath(p);
      await loadChartPreview(p);
    }
  };

  const handlePickValChart = async () => {
    const p = await pickFileNative("选择独立验证色卡线性 TIFF（可选）", ["tif", "tiff"], "Linear TIFF");
    if (p) setValChartPath(p);
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!imgRef.current || !imgSize || corners.length >= 4) return;
    const rect = imgRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const relX = (e.clientX - rect.left) / rect.width;
    const relY = (e.clientY - rect.top) / rect.height;
    if (relX < 0 || relX > 1 || relY < 0 || relY > 1) return;
    const px = Number((relX * imgSize[0]).toFixed(1));
    const py = Number((relY * imgSize[1]).toFixed(1));
    setCorners((prev) => [...prev, [px, py]]);
  };

  const patchRects = useMemo(() => {
    if (corners.length !== 4 || !imgSize) return [];
    const [w, h] = imgSize;
    const polys: string[] = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 6; c++) {
        const u0 = (c + 0.25) / 6;
        const u1 = (c + 0.75) / 6;
        const v0 = (r + 0.25) / 4;
        const v1 = (r + 0.75) / 4;
        const pts = [
          bilinearPoint(corners, u0, v0),
          bilinearPoint(corners, u1, v0),
          bilinearPoint(corners, u1, v1),
          bilinearPoint(corners, u0, v1),
        ];
        polys.push(pts.map(([x, y]) => `${(x / w) * 100},${(y / h) * 100}`).join(" "));
      }
    }
    return polys;
  }, [corners, imgSize]);

  const runFit = async () => {
    if (!client) return;
    if (!basePath || !chartPath) {
      setError("请先选择同卷「空白片基 TIFF」与「0 EV 色卡 TIFF」。");
      return;
    }
    if (corners.length !== 4) {
      setError("请在色卡预览图上按顺时针依次点选 4 个角点（左上 → 右上 → 右下 → 左下）。");
      return;
    }
    setError("");
    setFitting(true);
    try {
      const res = await client.fitColorCheckerChart({
        base_path: basePath,
        chart_path: chartPath,
        corners,
        val_chart_path: valChartPath || null,
        val_corners: valChartPath ? corners : null,
        val_ev: Number(valEv) || 0,
        reference_id: refId,
        model,
        film_stock: filmStock,
        camera_model: cameraModel,
        scene_illuminant: sceneLight,
        scan_backlight: scanBacklight,
        activate: activateAfter,
      });
      setResult(res);
      if (activateAfter) onActivated(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setFitting(false);
    }
  };

  const previewUrl = client && previewPath ? client.previewImageUrl(previewPath, previewRev) : "";

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 90,
        background: "rgba(6, 10, 14, 0.78)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 18,
      }}
      onClick={onClose}
    >
      <div
        className="card"
        style={{
          width: "min(980px, 96vw)",
          maxHeight: "92vh",
          overflowY: "auto",
          display: "flex",
          flexDirection: "column",
          gap: 10,
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="spread">
          <div>
            <strong style={{ fontSize: 15 }}>可视化 4 角点选 ColorChecker 24 实测标定向导</strong>
            <div className="muted" style={{ fontSize: 12 }}>
              零命令行生成 `.filmdesk_calib.json` 与 CIEDE2000 (ΔE₀₀) 定量评测报告
            </div>
          </div>
          <button className="ghost" onClick={onClose} style={{ padding: "4px 8px" }}>
            <X size={16} />
          </button>
        </div>

        {/* File Pickers & Metadata */}
        <div className="kv-grid">
          <div className="kv-item">
            <div className="spread">
              <strong style={{ fontSize: 12 }}>1. 同卷未曝光空白片基 TIFF</strong>
              <button className="ghost" style={{ padding: "2px 8px", fontSize: 11.5 }} onClick={handlePickBase}>
                选择文件
              </button>
            </div>
            <div className="muted mono" style={{ fontSize: 11, marginTop: 4, wordBreak: "break-all" }}>
              {basePath || "未选择（必需，用于实测真实片基 B）"}
            </div>
          </div>

          <div className="kv-item">
            <div className="spread">
              <strong style={{ fontSize: 12 }}>2. 0 EV 训练色卡线性 TIFF</strong>
              <div className="row" style={{ gap: 4 }}>
                <button className="ghost" style={{ padding: "2px 8px", fontSize: 11.5 }} onClick={handlePickChart}>
                  选择文件
                </button>
                {chartPath && (
                  <button
                    className="ghost"
                    style={{ padding: "2px 7px", fontSize: 11.5 }}
                    disabled={loadingPreview}
                    onClick={() => loadChartPreview(chartPath)}
                  >
                    {loadingPreview ? "加载中…" : "载入预览"}
                  </button>
                )}
              </div>
            </div>
            <div className="muted mono" style={{ fontSize: 11, marginTop: 4, wordBreak: "break-all" }}>
              {chartPath || "未选择（需线性母版 mosaic.tif）"}
            </div>
          </div>

          <div className="kv-item">
            <div className="spread">
              <strong style={{ fontSize: 12 }}>3. 独立验证色卡 TIFF（推荐）</strong>
              <div className="row" style={{ gap: 4 }}>
                <button className="ghost" style={{ padding: "2px 8px", fontSize: 11.5 }} onClick={handlePickValChart}>
                  选择文件
                </button>
                {valChartPath && (
                  <button className="ghost" style={{ padding: "2px 6px", fontSize: 11 }} onClick={() => setValChartPath("")}>
                    清除
                  </button>
                )}
              </div>
            </div>
            <div className="row" style={{ gap: 8, marginTop: 4, alignItems: "center" }}>
              <span className="muted mono" style={{ fontSize: 11, flex: 1, overflow: "hidden", textOverflow: "ellipsis" }}>
                {valChartPath ? valChartPath.split("/").pop() : "可选：另拍一张 0 EV 或 ±1 EV 独立帧"}
              </span>
              {valChartPath && (
                <label className="row muted" style={{ fontSize: 11, gap: 4 }}>
                  <span>曝光差 EV</span>
                  <input
                    type="number"
                    step="0.5"
                    value={valEv}
                    onChange={(e) => setValEv(e.target.value)}
                    style={{ width: 56, fontSize: 11, padding: "2px 4px" }}
                  />
                </label>
              )}
            </div>
          </div>
        </div>

        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
          <label className="row muted" style={{ fontSize: 12, gap: 5 }}>
            <span>官方色卡版次：</span>
            <select value={refId} onChange={(e) => setRefId(e.target.value)} style={{ fontSize: 12, padding: "3px 6px" }}>
              {(priors?.colorchecker_references || [
                { id: "cc24_after2014", label: "ColorChecker24 - 2014年11月后（现售 X-Rite/Calibrite）" },
                { id: "cc24_before2014", label: "ColorChecker24 - 2014年11月前（旧版）" },
                { id: "builtin_srgb_nominal_d65", label: "名义 8-bit sRGB（仅快速测试）" },
              ]).map((r) => (
                <option key={r.id} value={r.id}>
                  {r.label}
                </option>
              ))}
            </select>
          </label>
          <label className="row muted" style={{ fontSize: 12, gap: 5 }}>
            <span>回归模型：</span>
            <select value={model} onChange={(e) => setModel(e.target.value as "poly2" | "matrix3x3")} style={{ fontSize: 12, padding: "3px 6px" }}>
              <option value="poly2">poly2（二阶多项式 + LOOCV 岭回归，推荐）</option>
              <option value="matrix3x3">matrix3x3（仿射 3×3 矩阵）</option>
            </select>
          </label>
          <label className="row muted" style={{ fontSize: 12, gap: 5 }}>
            <span>胶卷：</span>
            <input value={filmStock} onChange={(e) => setFilmStock(e.target.value)} style={{ width: 120, fontSize: 12, padding: "3px 6px" }} />
          </label>
          <label className="row muted" style={{ fontSize: 12, gap: 5 }}>
            <span>机身：</span>
            <input value={cameraModel} onChange={(e) => setCameraModel(e.target.value)} style={{ width: 150, fontSize: 12, padding: "3px 6px" }} />
          </label>
          <label className="row muted" style={{ fontSize: 12, gap: 5 }}>
            <span>拍摄光：</span>
            <input value={sceneLight} onChange={(e) => setSceneLight(e.target.value)} style={{ width: 110, fontSize: 12, padding: "3px 6px" }} />
          </label>
          <label className="row muted" style={{ fontSize: 12, gap: 5 }}>
            <span>翻拍灯板：</span>
            <input value={scanBacklight} onChange={(e) => setScanBacklight(e.target.value)} style={{ width: 110, fontSize: 12, padding: "3px 6px" }} />
          </label>
        </div>

        {/* Interactive 4-Corner Canvas */}
        <div className="note-box" style={{ padding: 10 }}>
          <div className="spread" style={{ marginBottom: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 600 }}>
              <Crosshair size={13} style={{ verticalAlign: "-2px", marginRight: 4 }} />
              {corners.length < 4
                ? `请点击第 ${corners.length + 1}/4 个角点：${CORNER_LABELS[corners.length]}`
                : "✓ 已标定全部 4 个角点，请核对下方 24 块绿色采样框是否居中无压边"}
            </span>
            <button className="ghost" style={{ padding: "2px 8px", fontSize: 11.5 }} onClick={() => setCorners([])} disabled={corners.length === 0}>
              <RotateCcw size={12} />
              重选角点
            </button>
          </div>

          {previewUrl && imgSize ? (
            <div
              onClick={handleCanvasClick}
              style={{
                position: "relative",
                display: "inline-block",
                maxWidth: "100%",
                cursor: corners.length < 4 ? "crosshair" : "default",
                userSelect: "none",
              }}
            >
              <img
                ref={imgRef}
                src={previewUrl}
                alt="ColorChecker 预览"
                style={{ display: "block", maxWidth: "100%", maxHeight: 380, borderRadius: 6 }}
              />
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
              >
                {corners.length >= 2 && (
                  <polygon
                    points={corners.map(([x, y]) => `${(x / imgSize[0]) * 100},${(y / imgSize[1]) * 100}`).join(" ")}
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="0.45"
                  />
                )}
                {patchRects.map((pts, i) => (
                  <polygon key={i} points={pts} fill="rgba(34,197,94,0.16)" stroke="#22c55e" strokeWidth="0.28" />
                ))}
                {corners.map(([x, y], idx) => (
                  <g key={idx}>
                    <circle cx={(x / imgSize[0]) * 100} cy={(y / imgSize[1]) * 100} r="1.15" fill="#f59e0b" stroke="#000" strokeWidth="0.25" />
                    <text
                      x={(x / imgSize[0]) * 100 + 1.5}
                      y={(y / imgSize[1]) * 100 - 0.8}
                      fill="#fef08a"
                      fontSize="2.8"
                      fontWeight="bold"
                    >
                      {idx + 1}
                    </text>
                  </g>
                ))}
              </svg>
            </div>
          ) : (
            <div className="muted" style={{ padding: 28, textAlign: "center", fontSize: 12.5 }}>
              请先在上方选择「0 EV 训练色卡线性 TIFF」并载入预览，再在图上顺时针点击色卡 4 个角点。
            </div>
          )}
        </div>

        {error && (
          <div className="note-box danger" style={{ fontSize: 12 }}>
            {error}
          </div>
        )}

        {result && (
          <div className="note-box ok" style={{ fontSize: 12 }}>
            <div className="spread">
              <strong>
                <CheckCircle2 size={14} style={{ verticalAlign: "-2px", marginRight: 4 }} />
                标定拟合完成（{result.model} · λ={result.ridge} · LOOCV ΔE₀₀ = {result.loocv_mean_de00 ?? "—"}）
              </strong>
              <span className="mono" style={{ fontSize: 11 }}>
                {result.calibration_file.split("/").pop()}
              </span>
            </div>
            <div className="mono" style={{ marginTop: 6, display: "flex", flexWrap: "wrap", gap: 14 }}>
              <span>训练均值 ΔE₀₀：{result.train_metrics.mean_de00.toFixed(3)}（P95：{result.train_metrics.p95_de00.toFixed(3)}）</span>
              <span>中性灰 6 块：{result.train_metrics.neutral_mean_de00.toFixed(3)}</span>
              <span>肤色 2 块：{result.train_metrics.skin_mean_de00.toFixed(3)}</span>
            </div>
            {result.validation_metrics && (
              <div className="mono" style={{ marginTop: 4, display: "flex", flexWrap: "wrap", gap: 14 }}>
                <span>独立验证均值 ΔE₀₀：{result.validation_metrics.mean_de00.toFixed(3)}</span>
                {result.validation_metrics.ev_normalized && Math.abs(result.validation_metrics.exposure_ev_offset || 0) > 1e-6 && (
                  <span>截断前 EV 归一均值：{result.validation_metrics.ev_normalized.mean_de00.toFixed(3)}</span>
                )}
                <span>越界块数：{result.validation_metrics.out_of_gamut_patches ?? 0}</span>
              </div>
            )}
          </div>
        )}

        <div className="spread">
          <label className="row muted" style={{ fontSize: 12, cursor: "pointer" }}>
            <input type="checkbox" checked={activateAfter} onChange={(e) => setActivateAfter(e.target.checked)} />
            拟合完成后立即启用该 `.filmdesk_calib.json`（预览与 SDR 导出切至 calibrated 引擎）
          </label>
          <div className="row" style={{ gap: 8 }}>
            <button className="ghost" onClick={onClose}>
              关闭
            </button>
            <button className="primary" disabled={fitting || corners.length !== 4 || !basePath || !chartPath} onClick={runFit}>
              <Sparkles size={14} />
              {fitting ? "正在拟合与评测…" : "一键拟合标定并生成 ΔE₀₀ 报告"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
