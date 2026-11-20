// Source of app.js. Run npm run build:ui after editing.
type RobotState = "NORMAL" | "CAUTION" | "HALT";
type SmoothingMethod = "raw" | "mean" | "median" | "ema";
interface FrameResult {
  score: number; state: RobotState; temporal_score: number; temporal_state: RobotState;
  fsm_state: RobotState; final_state: RobotState; reason: string; command: string;
  thresholds: {caution: number; halt: number}; heatmap_scale: number;
  heatmap_png: string; crop_png: string; latency_ms: number; detector: string; name?: string;
  region: {x0:number; y0:number; x1:number; y1:number} | null;
  quality: {camera_health:string; flags:string[]; sharpness:number; brightness:number;
            dark_fraction:number; blur_ratio?:number};
}
interface ClipFrame extends FrameResult {source_frame_index:number; timestamp_s:number|null;}
interface ClipResult {
  frames:ClipFrame[]; sampled_frames:number; state_counts:Record<RobotState,number>;
  truncated:boolean; decode_incomplete:boolean; policy_note:string;
}
interface ClipOptions {
  method:SmoothingMethod; window:number; alpha:number; caution_frames:number;
  halt_frames:number; release_frames:number; frame_step:number; max_frames:number;
}
interface Health {detector:string; mock:boolean;}
interface RecentFrame {name:string; score:number; state:RobotState; ms:number;}

const h = React.createElement;
const { useState, useRef, useEffect } = React;

// anomaly value 0..1 -> blue / cyan / green / yellow / red
function colormap(t: number) {
  const stops: [number, number[]][] = [[0,[20,20,120]],[0.35,[0,160,200]],[0.55,[60,200,80]],[0.75,[250,220,40]],[1,[230,40,30]]];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i-1], [t1, c1] = stops[i], f = (t - t0) / (t1 - t0);
      return [0,1,2].map(k => Math.round(c0[k] + f * (c1[k] - c0[k])));
    }
  }
  return stops[stops.length-1][1];
}

function loadImage(b64: string) {
  return new Promise<HTMLImageElement>((resolve) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.src = "data:image/png;base64," + b64;
  });
}

function HeatCanvas(props: {result: FrameResult; opacity: number; showBox: boolean}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !props.result) return;
    const ctx = cv.getContext && cv.getContext("2d");
    if (!ctx) return;
    let cancelled = false;
    Promise.all([loadImage(props.result.crop_png), loadImage(props.result.heatmap_png)]).then(([crop, heat]) => {
      if (cancelled) return;
      const S = 448;
      cv.width = S; cv.height = S;
      ctx.drawImage(crop, 0, 0, S, S);
      const off = document.createElement("canvas");
      off.width = 224; off.height = 224;
      const octx = off.getContext("2d");
      if (!octx) return;
      octx.drawImage(heat, 0, 0);
      const px = octx.getImageData(0, 0, 224, 224);
      for (let i = 0; i < px.data.length; i += 4) {
        const c = colormap(px.data[i] / 255);
        px.data[i] = c[0]; px.data[i+1] = c[1]; px.data[i+2] = c[2]; px.data[i+3] = 255;
      }
      octx.putImageData(px, 0, 0);
      ctx.globalAlpha = props.opacity;
      ctx.drawImage(off, 0, 0, S, S);
      ctx.globalAlpha = 1;
      const r = props.result.region;
      if (props.showBox && r) {
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3;
        ctx.strokeRect(r.x0 * S, r.y0 * S, (r.x1 - r.x0) * S, (r.y1 - r.y0) * S);
      }
    });
    return () => { cancelled = true; };
  }, [props.result, props.opacity, props.showBox]);
  return h("canvas", { ref: ref, className: "heat", width: 448, height: 448 });
}

function Gauge(props: {result: FrameResult}) {
  const r = props.result, vmax = r.heatmap_scale;
  const pct = (v: number) => Math.min(100, (v / vmax) * 100) + "%";
  const color = r.state === "HALT" ? "var(--red)" : r.state === "CAUTION" ? "var(--amber)" : "var(--green)";
  return h("div", { className: "gauge" },
    h("div", { className: "fill", style: { width: pct(r.score), background: color } }),
    h("div", { className: "mark", style: { left: pct(r.thresholds.caution) } },
      h("span", { className: "lab" }, "caution " + r.thresholds.caution.toFixed(1))),
    h("div", { className: "mark", style: { left: pct(r.thresholds.halt) } },
      h("span", { className: "lab", style: { top: "auto", bottom: "-22px" } }, "halt " + r.thresholds.halt.toFixed(1))));
}

function StateCard(props: {result: FrameResult | null}) {
  const r = props.result;
  if (!r) return h("div", { className: "badge idle" }, h("div", { className: "big" }, "WAITING"),
                   h("div", { className: "cmd" }, "Upload a frame or clip to start"));
  return h("div", { className: "badge " + r.final_state },
    h("div", { className: "big" }, r.final_state),
    h("div", { className: "cmd" }, r.command),
    r.reason ? h("div", { className: "why" }, r.reason) : null,
    r.final_state !== r.state
      ? h("div", { className: "why" }, "Score alone says " + r.state) : null);
}

function App() {
  const [clip, setClip] = useState<ClipResult | null>(null);
  const [selected, setSelected] = useState(0);
  const [options, setOptions] = useState<ClipOptions>({method: "raw", window: 5, alpha: 0.3,
    caution_frames: 1, halt_frames: 1, release_frames: 1, frame_step: 3, max_frames: 60});
  function selectFrame(index: number, data = clip) {
    if (!data || index < 0 || index >= data.frames.length) return;
    setSelected(index); setResult(data.frames[index]);
  }
  async function analyseClip(file: File | undefined) {
    if (!file) return;
    setBusy(true); setError(""); setClip(null); setResult(null);
    setProgress("Processing clip: " + file.name);
    try {
      const fd = new FormData(); fd.append("file", file);
      Object.entries(options).forEach(([key, value]) => fd.append(key, String(value)));
      const response = await fetch("/predict/clip", {method: "POST", body: fd});
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Invalid clip settings or upload");
      setClip(data); selectFrame(0, data);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); setProgress(""); }
  }
  function numericOption(key: Exclude<keyof ClipOptions, "method">, label: string, min: number, max: number, step = 1) {
    return h("label", {key}, label, h("input", {type: "number", min, max, step,
      value: options[key], disabled: busy,
      onChange: (e: React.ChangeEvent<HTMLInputElement>) => setOptions({...options, [key]: Number(e.target.value)})}));
  }
  const [cfg, setCfg] = useState<Health | null>(null);
  const [result, setResult] = useState<FrameResult | null>(null);
  const [history, setHistory] = useState<RecentFrame[]>([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [opacity, setOpacity] = useState(0.55);
  const [showBox, setShowBox] = useState(true);

  useEffect(() => {
    fetch("/health").then((r) => r.json()).then(setCfg)
      .catch(() => setError("Cannot reach the API. Is the server running?"));
  }, []);

  async function analyse(fileList: FileList | null) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setBusy(true); setError(""); setClip(null);
    for (let i = 0; i < files.length; i++) {
      setProgress("Frame " + (i + 1) + " of " + files.length + ": " + files[i].name);
      const fd = new FormData();
      fd.append("file", files[i]);
      try {
        const resp = await fetch("/predict", { method: "POST", body: fd });
        if (!resp.ok) {
          const body = await resp.json().catch(() => ({ detail: resp.statusText }));
          throw new Error(body.detail || resp.statusText);
        }
        const data = await resp.json();
        data.name = files[i].name;
        setResult(data);
        setHistory((hs) => [{ name: files[i].name, score: data.score, state: data.final_state,
                              ms: data.latency_ms }, ...hs].slice(0, 12));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        break;
      }
    }
    setBusy(false); setProgress("");
  }

  const q = result && result.quality;
  return h("div", null,
    h("header", null,
      h("h1", null, "Robot perception: visual anomaly detection"),
      h("p", null, cfg
        ? "Detector: " + cfg.detector + (cfg.mock ? " (MOCK: scores are fake, for testing only)" : " (PatchCore, WideResNet-50)")
        : "Connecting...")),
    h("main", null,
      h("div", { className: "card" },
        h("h2", null, "Camera frame and anomaly heatmap"),
        result ? h(HeatCanvas, { result: result, opacity: opacity, showBox: showBox })
               : h("div", { className: "empty" }, "No frame yet. Choose one or more images below."),
        h("div", { className: "row" },
          h("input", { "aria-label": "Upload images", type: "file", accept: "image/*", multiple: true, disabled: busy,
                       onChange: (e: React.ChangeEvent<HTMLInputElement>) => { analyse(e.target.files); e.target.value = ""; } })),
        h("details", {className: "clip-controls"},
          h("summary", null, "Analyse a video clip"),
          h("p", {className: "note"}, "Experimental controls. Each clip starts fresh. Persistence counts analysed frames, not seconds. Maximum upload: 50 MB."),
          h("div", {className: "options"},
            h("label", null, "Smoothing", h("select", {"aria-label": "Smoothing", value: options.method, disabled: busy,
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) => setOptions({...options, method: e.target.value as SmoothingMethod})},
              ["raw", "mean", "median", "ema"].map(value => h("option", {key: value, value}, value)))),
            numericOption("window", "Mean / median window", 1, 60),
            numericOption("alpha", "EMA alpha", 0.01, 1, 0.01),
            numericOption("caution_frames", "Caution persistence", 1, 30),
            numericOption("halt_frames", "Halt persistence", 1, 30),
            numericOption("release_frames", "Release persistence", 1, 30),
            numericOption("frame_step", "Every Nth frame", 1, 30),
            numericOption("max_frames", "Frames to analyse", 1, 120)),
          h("input", {type: "file", accept: ".mp4,.avi,.mov,.mkv,.webm", disabled: busy,
            "aria-label": "Upload video clip",
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => { analyseClip(e.target.files?.[0]); e.target.value = ""; }})),
        busy ? h("div", { className: "note", role: "status" }, "Analysing... " + progress) : null,
        clip ? h("section", {className: "clip-controls", "aria-label": "Clip timeline"},
          h("h2", null, "Clip timeline"),
          h("p", {className: "note"}, clip.sampled_frames + " analysed frames. " +
            Object.entries(clip.state_counts).map(([state, count]) => state + ": " + count).join(" | ")),
          h("div", {className: "timeline"}, clip.frames.map((frame, index) =>
            h("button", {key: index, className: frame.final_state,
              "aria-label": "Source frame " + frame.source_frame_index + ": " + frame.final_state,
              "aria-pressed": selected === index, onClick: () => selectFrame(index)}, index + 1))),
          h("label", null, "Selected frame ", h("input", {type: "range", min: 0,
            max: clip.frames.length - 1, value: selected,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => selectFrame(Number(e.target.value))})),
          h("p", {className: "note"}, "Source frame " + clip.frames[selected].source_frame_index +
            (clip.frames[selected].timestamp_s === null ? " - time unavailable" :
              " - approximately " + clip.frames[selected].timestamp_s.toFixed(2) + " s")),
          clip.truncated ? h("p", {className: "note"}, "Stopped at the selected frame limit; the rest of the clip was not analysed.") : null,
          clip.decode_incomplete ? h("p", {className: "err"}, "Decoding ended before the reported frame count. Results may be incomplete.") : null,
          h("p", {className: "note"}, clip.policy_note)) : null,
        h("div", { className: "row" },
          h("label", null, "Heatmap opacity ",
            h("input", { type: "range", min: 0, max: 1, step: 0.05, value: opacity,
                         onChange: (e: React.ChangeEvent<HTMLInputElement>) => setOpacity(parseFloat(e.target.value)) })),
          h("label", null, h("input", { type: "checkbox", checked: showBox,
                                        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setShowBox(e.target.checked) }),
            " Show anomalous region")),
        error ? h("div", { className: "err" }, error) : null,
        h("div", { className: "note" },
          "The frame and heatmap use the same full-frame view. Region boxes are a heuristic: " +
          "this dataset has no pixel masks, so localisation is not validated.")),
      h("div", { className: "stack" },
        h("div", { className: "card" }, h("h2", null, "Robot command"),
          h(StateCard, { result: result }),
          result ? h(Gauge, { result: result }) : null,
          result ? h("div", { className: "kv" },
            h("span", null, "Raw anomaly score"), h("span", null, result.score.toFixed(2)),
            h("span", null, "Raw score state"), h("span", null, result.state),
            h("span", null, "Smoothed score"), h("span", null, result.temporal_score.toFixed(2)),
            h("span", null, "Smoothed score state"), h("span", null, result.temporal_state),
            h("span", null, "FSM state"), h("span", null, result.fsm_state),
            h("span", null, "Inference time"), h("span", null, Math.round(result.latency_ms) + " ms"))
          : null),
        h("div", { className: "card" }, h("h2", null, "Camera health"),
          q ? h("div", null,
            h("span", { className: "pill", style: { background: q.camera_health === "ok" ? "var(--green)" : "var(--amber)" } },
              q.camera_health === "ok" ? "image looks fine" : "image looks degraded: " + q.flags.join(", ")),
            h("div", { className: "kv", style: { marginTop: 10 } },
              h("span", null, "Sharpness"), h("span", null, q.sharpness.toFixed(1)),
              h("span", null, "Blur ratio"), h("span", null, q.blur_ratio !== undefined ? q.blur_ratio.toFixed(2) : "n/a"),
              h("span", null, "Brightness"), h("span", null, q.brightness.toFixed(1)),
              h("span", null, "Dark area"), h("span", null, (q.dark_fraction * 100).toFixed(1) + " %")))
          : h("div", { className: "note" }, "Shown after the first frame.")),
        h("div", { className: "card" }, h("h2", null, "Recent frames"),
          history.length
            ? h("table", null,
                h("thead", null, h("tr", null, ["Frame", "Score", "State", "ms"].map((t) => h("th", { key: t }, t)))),
                h("tbody", null, history.map((x, i) => h("tr", { key: i },
                  h("td", null, x.name), h("td", null, x.score.toFixed(1)),
                  h("td", null, h("span", { className: "pill " + x.state }, x.state)),
                  h("td", null, Math.round(x.ms))))))
            : h("div", { className: "note" }, "Nothing yet.")))));
}

const rootElement = document.getElementById("root");
if (!rootElement) throw new Error("Dashboard root element is missing");
// React 18 UMD exposes client functions on ReactDOM; package types separate them.
const domClient = ReactDOM as typeof ReactDOM & Pick<typeof import("react-dom/client"), "createRoot">;
domClient.createRoot(rootElement).render(h(App));
