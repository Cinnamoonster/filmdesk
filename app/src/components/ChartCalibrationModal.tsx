import React, { useMemo, useRef, useState } from "react";
import { CheckCircle2, Crosshair, FlipHorizontal2, RotateCcw, RotateCw, Sparkles, X } from "lucide-react";
import { pickFileNative } from "../api/client";
import type { FilmDeskClient } from "../api/client";
import type { ChartFitResponse, ColorPriorsInfo } from "../types";

interface ChartCalibrationModalProps {
  client: FilmDeskClient | null;
  priors: ColorPriorsInfo | null;
  defaultCameraModel?: string;
  defaultBacklight?: string;
  defaultChartPath?: string;
  defaultFlipHorizontal?: boolean;
  onClose: () => void;
  onActivated: (res: ChartFitResponse) => void;
}

const CORNER_LABELS = [
  "1 左上 (#1 深肤色外角)",
  "2 右上 (#6 蓝绿外角)",
  "3 右下 (#24 纯黑外角)",
  "4 左下 (#19 纯白外角)",
];

const CHART_W = 600;
const CHART_H = 400;
const CHART_DST_CORNERS: [number, number][] = [
  [0, 0],
  [CHART_W - 1, 0],
  [CHART_W - 1, CHART_H - 1],
  [0, CHART_H - 1],
];

/**
 * Exact 3x3 perspective homography solver (8x8 Gaussian elimination with partial pivoting)
 * mapping canonical 600x400 ColorChecker coordinates -> image pixel coordinates, matching
 * OpenCV `cv.getPerspectiveTransform` to sub-pixel precision.
 */
export function solveHomography(
  srcPts: [number, number][],
  dstPts: [number, number][]
): number[] | null {
  if (srcPts.length !== 4 || dstPts.length !== 4) return null;
  const A: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = srcPts[i];
    const [x, y] = dstPts[i];
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
  }
  const n = 8;
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(A[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(A[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = A[col];
      A[col] = A[pivotRow];
      A[pivotRow] = tmp;
    }
    const diag = A[col][col];
    for (let c = col; c <= n; c++) A[col][c] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = A[r][col];
      if (Math.abs(factor) < 1e-15) continue;
      for (let c = col; c <= n; c++) {
        A[r][c] -= factor * A[col][c];
      }
    }
  }
  return [A[0][n], A[1][n], A[2][n], A[3][n], A[4][n], A[5][n], A[6][n], A[7][n], 1];
}

export function projectHomography(H: number[], u: number, v: number): [number, number] {
  const w = H[6] * u + H[7] * v + H[8];
  const denom = Math.abs(w) < 1e-12 ? 1e-12 : w;
  return [(H[0] * u + H[1] * v + H[2]) / denom, (H[3] * u + H[4] * v + H[5]) / denom];
}

export const ChartCalibrationModal: React.FC<ChartCalibrationModalProps> = ({
  client,
  priors,
  defaultCameraModel = "",
  defaultBacklight = "LED-B5",
  defaultChartPath = "",
  defaultFlipHorizontal = false,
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
  const [flipHorizontal, setFlipHorizontal] = useState(defaultFlipHorizontal);
  const [rotationDeg, setRotationDeg] = useState<0 | 90 | 180 | 270>(0);
  const [activateAfter, setActivateAfter] = useState(true);

  const [activeSlot, setActiveSlot] = useState<"train" | "val">("train");
  const [trainPreviewPath, setTrainPreviewPath] = useState("");
  const [trainImgSize, setTrainImgSize] = useState<[number, number] | null>(null);
  const [trainCorners, setTrainCorners] = useState<[number, number][]>([]);

  const [valPreviewPath, setValPreviewPath] = useState("");
  const [valImgSize, setValImgSize] = useState<[number, number] | null>(null);
  const [valCorners, setValCorners] = useState<[number, number][]>([]);

  const [previewRev, setPreviewRev] = useState(0);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [fitting, setFitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ChartFitResponse | null>(null);

  const imgRef = useRef<HTMLImageElement | null>(null);

  const loadSlotPreview = async (
    slot: "train" | "val",
    path: string,
    orient?: { flip: boolean; rot: 0 | 90 | 180 | 270 }
  ) => {
    if (!client || !path) return;
    const flip = orient ? orient.flip : flipHorizontal;
    const rot = orient ? orient.rot : rotationDeg;
    setError("");
    setLoadingPreview(true);
    setResult(null);
    try {
      const res = await client.renderChartPreview(path, {
        slot,
        flip_horizontal: flip,
        rotation_deg: rot,
      });
      if (slot === "train") {
        setTrainPreviewPath(res.preview_path);
        setTrainImgSize([res.width, res.height]);
        setTrainCorners([]);
      } else {
        setValPreviewPath(res.preview_path);
        setValImgSize([res.width, res.height]);
        setValCorners([]);
      }
      setPreviewRev((n) => n + 1);
      setActiveSlot(slot);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingPreview(false);
    }
  };

  const applyOrientationChange = async (nextFlip: boolean, nextRot: 0 | 90 | 180 | 270) => {
    setFlipHorizontal(nextFlip);
    setRotationDeg(nextRot);
    setTrainCorners([]);
    setValCorners([]);
    if (chartPath) {
      await loadSlotPreview("train", chartPath, { flip: nextFlip, rot: nextRot });
    }
    if (valChartPath) {
      await loadSlotPreview("val", valChartPath, { flip: nextFlip, rot: nextRot });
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
      await loadSlotPreview("train", p);
    }
  };

  const handlePickValChart = async () => {
    const p = await pickFileNative("选择独立验证色卡线性 TIFF（可选）", ["tif", "tiff"], "Linear TIFF");
    if (p) {
      setValChartPath(p);
      await loadSlotPreview("val", p);
    }
  };

  const curPreviewPath = activeSlot === "train" ? trainPreviewPath : valPreviewPath;
  const curImgSize = activeSlot === "train" ? trainImgSize : valImgSize;
  const curCorners = activeSlot === "train" ? trainCorners : valCorners;
  const setCurCorners = activeSlot === "train" ? setTrainCorners : setValCorners;

  const handleCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!imgRef.current || !curImgSize || curCorners.length >= 4) return;
    const rect = imgRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const relX = (e.clientX - rect.left) / rect.width;
    const relY = (e.clientY - rect.top) / rect.height;
    if (relX < 0 || relX > 1 || relY < 0 || relY > 1) return;
    const px = Number((relX * curImgSize[0]).toFixed(1));
    const py = Number((relY * curImgSize[1]).toFixed(1));
    setCurCorners((prev) => [...prev, [px, py]]);
  };

  const patchOverlays = useMemo(() => {
    if (curCorners.length !== 4 || !curImgSize) return [];
    const H = solveHomography(CHART_DST_CORNERS, curCorners);
    if (!H) return [];
    const [w, h] = curImgSize;
    const items: { idx: number; points: string; cx: number; cy: number; tag?: string }[] = [];
    const cell = 100;
    const margin = 25;
    let idx = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 6; c++) {
        const u0 = c * cell + margin;
        const u1 = (c + 1) * cell - margin;
        const v0 = r * cell + margin;
        const v1 = (r + 1) * cell - margin;
        const pts = [
          projectHomography(H, u0, v0),
          projectHomography(H, u1, v0),
          projectHomography(H, u1, v1),
          projectHomography(H, u0, v1),
        ];
        const [cxPx, cyPx] = projectHomography(H, (u0 + u1) / 2, (v0 + v1) / 2);
        const tag =
          idx === 0 ? "#1深肤" : idx === 5 ? "#6蓝绿" : idx === 18 ? "#19白" : idx === 23 ? "#24黑" : undefined;
        items.push({
          idx,
          points: pts.map(([x, y]) => `${(x / w) * 100},${(y / h) * 100}`).join(" "),
          cx: (cxPx / w) * 100,
          cy: (cyPx / h) * 100,
          tag,
        });
        idx++;
      }
    }
    return items;
  }, [curCorners, curImgSize]);

  const runFit = async () => {
    if (!client) return;
    if (!basePath || !chartPath) {
      setError("请先选择同卷「空白片基 TIFF」与「0 EV 色卡 TIFF」。");
      return;
    }
    if (trainCorners.length !== 4) {
      setError("请在「训练色卡」预览图上按顺时针依次点选 4 个角点（#1深肤色 → #6蓝绿 → #24纯黑 → #19纯白）。");
      return;
    }
    if (valChartPath && valCorners.length !== 4) {
      setError("已选择独立验证色卡，请切换至「独立验证色卡」标签并单独标注其 4 个角点（禁止复用训练角点）。");
      setActiveSlot("val");
      return;
    }
    setError("");
    setFitting(true);
    try {
      const res = await client.fitColorCheckerChart({
        base_path: basePath,
        chart_path: chartPath,
        corners: trainCorners,
        val_chart_path: valChartPath || null,
        val_corners: valChartPath ? valCorners : null,
        val_ev: Number(valEv) || 0,
        reference_id: refId,
        model,
        film_stock: filmStock,
        camera_model: cameraModel,
        scene_illuminant: sceneLight,
        scan_backlight: scanBacklight,
        flip_horizontal: flipHorizontal,
        rotation_deg: rotationDeg,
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

  const previewUrl = client && curPreviewPath ? client.previewImageUrl(curPreviewPath, previewRev) : "";
  const canSubmit =
    !fitting &&
    Boolean(basePath) &&
    Boolean(chartPath) &&
    trainCorners.length === 4 &&
    (!valChartPath || valCorners.length === 4);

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
              前后端共享 3×3 透视单应矩阵 · 训练帧与独立验证帧分开标注 · 自动真色卡校验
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
                    onClick={() => loadSlotPreview("train", chartPath)}
                  >
                    {loadingPreview && activeSlot === "train" ? "加载中…" : "载入预览"}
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
                  <button
                    className="ghost"
                    style={{ padding: "2px 6px", fontSize: 11 }}
                    onClick={() => {
                      setValChartPath("");
                      setValPreviewPath("");
                      setValImgSize(null);
                      setValCorners([]);
                      setActiveSlot("train");
                    }}
                  >
                    清除
                  </button>
                )}
              </div>
            </div>
            <div className="row" style={{ gap: 8, marginTop: 4, alignItems: "center" }}>
              <span className="muted mono" style={{ fontSize: 11, flex: 1, overflow: "hidden", textOverflow: "ellipsis" }}>
                {valChartPath ? valChartPath.split("/").pop() : "可选：另拍一张 0 EV 或 ±1 EV 独立帧（需独立标 4 角）"}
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

        <div className="row" style={{ gap: 10, flexWrap: "wrap", alignItems: "center" }}>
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
          <label className="row muted" style={{ fontSize: 12, gap: 5, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={flipHorizontal}
              disabled={loadingPreview}
              onChange={(e) => applyOrientationChange(e.target.checked, rotationDeg)}
            />
            <FlipHorizontal2 size={12} />
            <span>水平镜像（药膜面朝上）</span>
          </label>
          <label className="row muted" style={{ fontSize: 12, gap: 5 }}>
            <RotateCw size={12} />
            <span>旋转：</span>
            <select
              value={rotationDeg}
              disabled={loadingPreview}
              onChange={(e) => applyOrientationChange(flipHorizontal, Number(e.target.value) as 0 | 90 | 180 | 270)}
              style={{ fontSize: 12, padding: "3px 6px" }}
            >
              <option value={0}>0°</option>
              <option value={90}>90°</option>
              <option value={180}>180°</option>
              <option value={270}>270°</option>
            </select>
          </label>
        </div>

        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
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

        {/* Interactive 4-Corner Canvas with Train / Validation Tabs */}
        <div className="note-box" style={{ padding: 10 }}>
          <div className="spread" style={{ marginBottom: 6, flexWrap: "wrap", gap: 6 }}>
            <div className="row" style={{ gap: 6 }}>
              <button
                type="button"
                className={activeSlot === "train" ? "accent" : "ghost"}
                style={{ padding: "2px 8px", fontSize: 11.5 }}
                onClick={() => setActiveSlot("train")}
              >
                训练色卡 (0 EV) · {trainCorners.length}/4
              </button>
              {valChartPath && (
                <button
                  type="button"
                  className={activeSlot === "val" ? "accent" : "ghost"}
                  style={{ padding: "2px 8px", fontSize: 11.5 }}
                  onClick={() => {
                    setActiveSlot("val");
                    if (!valPreviewPath) loadSlotPreview("val", valChartPath);
                  }}
                >
                  独立验证色卡 · {valCorners.length}/4
                </button>
              )}
            </div>
            <button
              className="ghost"
              style={{ padding: "2px 8px", fontSize: 11.5 }}
              onClick={() => setCurCorners([])}
              disabled={curCorners.length === 0}
            >
              <RotateCcw size={12} />
              重选当前帧角点
            </button>
          </div>

          <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
            <Crosshair size={13} style={{ verticalAlign: "-2px", marginRight: 4 }} />
            {curCorners.length < 4
              ? `【${activeSlot === "train" ? "训练帧" : "独立验证帧"}】请点击第 ${curCorners.length + 1}/4 个角点：${CORNER_LABELS[curCorners.length]}`
              : `✓ 【${activeSlot === "train" ? "训练帧" : "独立验证帧"}】已标定全部 4 个角点，请核对 24 块单应投影采样框与 #1深肤/#19白/#24黑 位置`}
          </div>

          {previewUrl && curImgSize ? (
            <div
              onClick={handleCanvasClick}
              style={{
                position: "relative",
                display: "inline-block",
                maxWidth: "100%",
                cursor: curCorners.length < 4 ? "crosshair" : "default",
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
                {curCorners.length >= 2 && (
                  <polygon
                    points={curCorners.map(([x, y]) => `${(x / curImgSize[0]) * 100},${(y / curImgSize[1]) * 100}`).join(" ")}
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="0.45"
                  />
                )}
                {patchOverlays.map((item) => (
                  <g key={item.idx}>
                    <polygon points={item.points} fill="rgba(34,197,94,0.16)" stroke="#22c55e" strokeWidth="0.28" />
                    {item.tag && (
                      <text
                        x={item.cx}
                        y={item.cy}
                        fill="#ffffff"
                        stroke="#000000"
                        strokeWidth="0.16"
                        fontSize="2.2"
                        fontWeight="bold"
                        textAnchor="middle"
                        dominantBaseline="middle"
                      >
                        {item.tag}
                      </text>
                    )}
                  </g>
                ))}
                {curCorners.map(([x, y], idx) => (
                  <g key={idx}>
                    <circle cx={(x / curImgSize[0]) * 100} cy={(y / curImgSize[1]) * 100} r="1.15" fill="#f59e0b" stroke="#000" strokeWidth="0.25" />
                    <text
                      x={(x / curImgSize[0]) * 100 + 1.5}
                      y={(y / curImgSize[1]) * 100 - 0.8}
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
              请先在上方选择「{activeSlot === "train" ? "0 EV 训练色卡线性 TIFF" : "独立验证色卡 TIFF"}」并载入预览，再顺时针点选 4 个角点。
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
            <button className="primary" disabled={!canSubmit} onClick={runFit}>
              <Sparkles size={14} />
              {fitting ? "正在拟合与评测…" : "一键拟合标定并生成 ΔE₀₀ 报告"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
