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

function HeatCanvas(props: {result: Pick<FrameResult,"crop_png"|"heatmap_png"|"region">; opacity: number; showBox: boolean}) {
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

type Metric = "auroc" | "recall" | "false_positive_rate" | "precision" | "f1" | "miss_rate" | "average_precision";
interface FindingModel {name:string; policy:string; seeds:number; auroc:number; recall:number; false_positive_rate:number; accuracy:number;precision:number;f1:number;miss_rate:number;average_precision:number;mcc:number;balanced_accuracy:number;runs:{tp:number;fp:number;fn:number;tn:number}[];}
interface Sensitivity {policy:string;threshold:number;tp:number;fp:number;fn:number;tn:number;recall:number;false_positive_rate:number;precision:number;f1:number;accuracy:number;}
interface FindingsData {sensitivity:Sensitivity[]|null;test_frames:number; normal_frames:number; hazard_frames:number; training_frames:number;
  validation_frames:number; scope:string; pending:string; models:FindingModel[]; sources:Record<string,string>;
  classes:{name:string;patchcore:number;dino:number;dino_min:number;dino_max:number;patchcore_auroc:number;dino_auroc:number}[];}
const percent = (v:number) => (v*100).toFixed(1)+"%";

interface ResearchCase {
  title:string;source_frame_id:number;score:number;threshold:number;flag:string;expected:string;outcome:string;
  selection:string;source_image:string;crop_png:string;heatmap_png:string;region:FrameResult["region"];
}
function ResearchScenes() {
  const [data,setData]=useState<{model:string;dataset:string;scope:string;cases:ResearchCase[]}|null>(null);
  const [selected,setSelected]=useState(0);
  const [error,setError]=useState("");
  useEffect(()=>{fetch("/static/research_scenarios.json").then(r=>{if(!r.ok)throw new Error("Scenario evidence unavailable");return r.json();}).then(setData).catch(e=>setError(String(e)));},[]);
  if(error)return h("p",{role:"alert"},error);
  if(!data)return h("p",{role:"status"},"Loading verified scenes...");
  const scene=data.cases[selected];
  return h("article",{className:"card research-scenes"},
    h("h2",null,"See the same research model on four test scenes"),
    h("p",null,data.model+" / "+data.dataset+". These images belong to the same test population as the comparison below."),
    h("div",{className:"scene-buttons"},data.cases.map((c,i)=>h("button",{key:c.source_frame_id,"aria-pressed":selected===i,onClick:()=>setSelected(i)},c.title))),
    h("div",{className:"scene-images"},
      h("figure",null,h("img",{src:"/static/images/"+scene.source_image,alt:scene.title}),h("figcaption",null,"Original test image / frame "+scene.source_frame_id)),
      h("figure",null,h(HeatCanvas,{result:scene,opacity:.55,showBox:false}),h("figcaption",null,"Verified prediction / heuristic anomaly heatmap"))),
    h("div",{className:"scene-decision"},h("strong",{className:"pill "+(scene.flag==="ANOMALY"?"HALT":"NORMAL")},scene.flag),
      h("strong",null,scene.outcome),h("span",null,"Score "+scene.score.toFixed(3)+" / anomaly threshold "+scene.threshold.toFixed(3))),
    h("p",null,"Dataset expectation: "+scene.expected+". The score is "+(scene.score>=scene.threshold?"at or above":"below")+" the threshold. It is an anomaly score, not a probability or a predicted object category."),
    h("p",{className:"note"},"These are recorded, checksum-verified predictions reproduced from the measured 512px checkpoint. ANOMALY is the binary decision used in the charts, not a physical robot command. No camera-quality override or temporal persistence is applied here."),
    h("details",null,h("summary",null,"Selection and limitations"),h("p",{className:"note"},scene.selection+". "+data.scope+". Four scenes cannot estimate detection accuracy. Pixel localisation is not validated on this dataset.")));
}

function Findings() {
  const [data,setData] = useState<FindingsData|null>(null);
  const [error,setError] = useState("");
  const [metric,setMetric] = useState<Metric>("recall");
  const [hazard,setHazard] = useState("Human");
  useEffect(() => {fetch("/static/findings.json").then(r=>{if(!r.ok)throw new Error("Findings unavailable");return r.json();})
    .then(setData).catch(e=>setError(String(e)));},[]);
  if(error)return h("section",{className:"research-shell",role:"alert"},error);
  if(!data)return h("section",{className:"research-shell",role:"status"},"Loading verified findings...");
  const low=data.models[0],pc=data.models[1],dino=data.models[2],higher=data.models[3];
  const chosen=data.classes.find(c=>c.name===hazard)!;
  const titles:Record<Metric,string>={auroc:"Ranking quality (AUROC)",recall:"Hazards detected",false_positive_rate:"Normal frames falsely flagged",precision:"Precision: flagged frames that are hazardous",f1:"F1: precision and recall balance",miss_rate:"Missed-hazard rate",average_precision:"Average precision (PR ranking)"};
  const fmt=(v:number)=>["auroc","average_precision"].includes(metric)?v.toFixed(4):percent(v);
  const metricHelp:Record<Metric,string>={
    auroc:"Higher is better. AUROC measures ranking across thresholds, not percentage accuracy.",
    recall:"Higher is better. Recall is the fraction of labelled hazard frames detected.",
    false_positive_rate:"Lower is better. Fraction of normal frames incorrectly flagged.",
    precision:"Higher is better. Of the frames flagged, how many were actually labelled hazardous? Depends on test prevalence.",
    f1:"Higher is better. Harmonic mean of precision and recall at the stated threshold; it does not measure true negatives.",
    miss_rate:"Lower is better. Fraction of labelled hazardous frames missed (1 minus recall).",
    average_precision:"Higher is better. Summary of the precision-recall ranking curve, not accuracy. Hazard prevalence here is 46.6%."};
  const counts=pc.runs[0];
  const candidate=data.sensitivity?.find(r=>r.policy==="val90");
  return h("section",{className:"research-shell","aria-label":"Research findings"},
    h("div",{className:"section-heading"},h("div",null,h("p",{className:"eyebrow"},"MEASURED EVIDENCE"),
      h("h2",null,"Better detection. Visible trade-offs."),h("p",null,"A shared test set makes the comparisons meaningful. Failure cases keep them honest.")),
      h("span",{className:"status-tag"},"Retrospective study")),
    h("div",{className:"stat-grid"},
      h("article",{className:"stat-card"},h("span",null,"Shared test frames"),h("strong",null,data.test_frames.toLocaleString()),h("small",null,"9,591 normal / 8,380 hazardous")),
      h("article",{className:"stat-card"},h("span",null,"Extra hazardous frames detected"),h("strong",null,"+"+Math.round((pc.recall-low.recall)*data.hazard_frames)),h("small",null,"Matched PatchCore 512px versus 256px")),
      h("article",{className:"stat-card"},h("span",null,"Fewer normal frames falsely flagged"),h("strong",null,Math.round((low.false_positive_rate-pc.false_positive_rate)*data.normal_frames)),h("small",null,"Same resolution comparison; higher compute cost"))),
    h(ResearchScenes),
    h("p",{className:"population-summary"},"Across the full test set, PatchCore 512px flags "+Math.round(pc.recall*data.hazard_frames).toLocaleString()+" of "+data.hazard_frames.toLocaleString()+" hazardous frames and falsely flags "+Math.round(pc.false_positive_rate*data.normal_frames).toLocaleString()+" of "+data.normal_frames.toLocaleString()+" normal frames. These counts, not the four examples, measure its performance."),
    h("div",{className:"research-grid"},
      h("article",{className:"card"},h("h2",null,"Compare operating points"),
        h("label",{className:"metric-select"},"Show metric ",h("select",{value:metric,onChange:(e:React.ChangeEvent<HTMLSelectElement>)=>setMetric(e.target.value as Metric)},
          Object.entries(titles).map(([v,label])=>h("option",{value:v,key:v},label)))),
        h("p",{className:"note"},metricHelp[metric]),
        h("div",{className:"bar-chart",role:"img","aria-label":titles[metric]+" comparison; exact values listed on each bar"},data.models.map((m,i)=>
          h("div",{className:"bar-row",key:m.name},h("div",{className:"bar-label"},h("span",null,m.name),h("strong",null,fmt(m[metric]))),
            h("div",{className:"bar-track"},h("div",{className:"bar-value color-"+i,style:{width:(m[metric]*100)+"%"}})),
            h("small",null,m.policy+" / "+(m.seeds===3?"mean of 3 seeds":"1 seed"))))),
        h("p",{className:"note"},"Bars share a zero-to-one scale. Switching metrics does not change any threshold or rerun a model.")),
      h("article",{className:"card insight"},h("p",{className:"eyebrow"},"WHAT THE RESULTS MEAN"),h("h3",null,"Improvement is not one number."),
        h("p",null,"Increasing PatchCore resolution improves both detection and false alarms in the controlled comparison. It also costs more CPU time."),
        h("p",null,"DINOv2 detects "+percent(dino.recall)+" of hazards, but falsely flags "+percent(dino.false_positive_rate)+" of normal frames. Its original overall success criterion failed."),
        h("p",null,"The higher validation threshold reduces false alarms to "+percent(higher.false_positive_rate)+", while detection falls to "+percent(higher.recall)+". This is a trade-off, not a universal win."),
        h("div",{className:"callout"},"The four scenes above use the measured 512px research model. The Live inspection tab remains the historical prototype with its separate decision policy."))),
    h("div",{className:"research-grid"},
      h("article",{className:"card"},h("h2",null,"Where does each model succeed?"),
        h("label",{className:"metric-select"},"Hazard category ",h("select",{value:hazard,onChange:(e:React.ChangeEvent<HTMLSelectElement>)=>setHazard(e.target.value)},
          data.classes.map(c=>h("option",{key:c.name,value:c.name},c.name)))),
        h("div",{className:"class-pair"},h("div",null,h("span",null,"PatchCore 512px"),h("strong",null,percent(chosen.patchcore)),h("small",null,"Hazard recall")),
          h("div",null,h("span",null,"DINOv2 / 3-seed mean"),h("strong",null,percent(chosen.dino)),h("small",null,"Seed range "+percent(chosen.dino_min)+" to "+percent(chosen.dino_max)))),
        h("p",null,chosen.dino>chosen.patchcore?"DINOv2 detects more of this hazard at the measured operating points.":"DINOv2 detects fewer of this hazard. This failure must remain part of the conclusion."),
        h("p",{className:"note"},"Both use their own normal-validation 95th percentile. Their false-alarm rates differ. Category AUROC: "+chosen.patchcore_auroc.toFixed(4)+" / "+chosen.dino_auroc.toFixed(4)+" (PatchCore / DINOv2).")),
      h("article",{className:"card"},h("h2",null,"How to read this study"),
        h("ol",{className:"study-steps"},h("li",null,"Fit both feature memories using the same 600 normal training images."),h("li",null,"Use 2,040 normal validation images to set the stated percentile thresholds."),h("li",null,"Evaluate the same 17,971 original Corridors test frames. Report gains and losses.")),
        h("p",{className:"note"},"The backbones, score definitions and input sizes differ. This is a system comparison, not an isolated backbone ablation. Adjacent video frames are correlated; seed ranges are not confidence intervals."),
        h("div",{className:"pending"},h("strong",null,"Next experiment / pending"),h("p",null,data.pending)))),
    h("article",{className:"card error-analysis"},h("h2",null,"Every test frame accounted for / PatchCore 512px"),
      h("div",{className:"confusion-grid"},[
        ["Hazards detected (TP)",counts.tp],["Hazards missed (FN)",counts.fn],
        ["Normal frames falsely flagged (FP)",counts.fp],["Normal frames accepted (TN)",counts.tn]
      ].map(([label,count])=>h("div",{key:String(label)},h("span",null,String(label)),h("strong",null,Number(count).toLocaleString())))),
      h("p",null,"Precision "+percent(pc.precision)+" / F1 "+pc.f1.toFixed(4)+" / balanced accuracy "+percent(pc.balanced_accuracy)+" / MCC "+pc.mcc.toFixed(4)+". These use the existing validation-p95 policy."),
      h("p",{className:"note"},"Balanced accuracy gives normal and hazardous classes equal weight. MCC uses all four confusion counts: +1 is perfect, 0 indicates no correlation, and -1 is complete disagreement. These frame-level metrics do not establish recording independence.")),
    candidate?h("article",{className:"card sensitivity-panel"},h("h2",null,"Same model, fewer misses: a measured threshold trade-off"),
      h("p",null,"A single fixed candidate uses the 90th percentile of normal validation scores. The checkpoint, dataset and test scores are unchanged. No test-label threshold search was used."),
      h("div",{className:"table-scroll"},h("table",null,
        h("thead",null,h("tr",null,["Policy","Hazards detected","False alarms","Precision","F1"].map(t=>h("th",{key:t},t)))),
        h("tbody",null,data.sensitivity!.map(r=>h("tr",{key:r.policy},h("td",null,r.policy==="val95"?"Existing p95":"Candidate p90"),h("td",null,percent(r.recall)),h("td",null,percent(r.false_positive_rate)),h("td",null,percent(r.precision)),h("td",null,r.f1.toFixed(4))))))),
      h("p",null,(candidate.tp-counts.tp)+" additional hazardous frames detected, with "+(candidate.fp-counts.fp)+" additional normal false alarms. Misses fall from "+counts.fn.toLocaleString()+" to "+candidate.fn.toLocaleString()+"."),
      h("p",{className:"callout"},"This improves sensitivity and F1, not every metric. AUROC and average precision are unchanged because the model's ranking has not changed. The default policy and four main scenarios remain p95; this retrospective candidate is not deployed.")):null,
    h("details",{className:"card source-details"},h("summary",null,"Evidence, provenance and limitations"),
      h("p",null,data.scope+". Recording independence is unverified. Image-level metrics do not validate robot safety or pixel-level localisation."),
      h("p",null,"Values are generated from preserved result tables, not from demo uploads. Rejected cross-release calibration is preserved in the archive; it is not an improved policy."),
      h("ul",null,Object.keys(data.sources).map(name=>h("li",{key:name},name))),
      h("a",{href:"/static/findings.json",download:"verified_findings.json"},"Download the displayed values and source checksums")));
}

function ScoreTrace(props:{frames:ClipFrame[]}) {
  const frames=props.frames;
  if(!frames.length)return null;
  const width=600,height=160,pad=20;
  const max=Math.max(...frames.map(f=>Math.max(f.score,f.temporal_score,f.thresholds.halt)),1)*1.12;
  const y=(v:number)=>height-pad-v/max*(height-2*pad);
  const points=(key:"score"|"temporal_score")=>frames.map((f,i)=>
    `${pad+i/Math.max(1,frames.length-1)*(width-2*pad)},${y(f[key])}`).join(" ");
  return h("div",{className:"score-trace"},h("h3",null,"Score evolution"),
    h("svg",{viewBox:`0 0 ${width} ${height}`,role:"img","aria-label":"Raw and smoothed anomaly scores across analysed clip frames, with Caution and Halt thresholds"},
      h("line",{x1:pad,x2:width-pad,y1:y(0),y2:y(0),stroke:"var(--line)"}),
      ...(["caution","halt"] as const).map(key=>h("g",{key},
        h("line",{x1:pad,x2:width-pad,y1:y(frames[0].thresholds[key]),y2:y(frames[0].thresholds[key]),stroke:key==="halt"?"var(--red)":"var(--amber)",strokeDasharray:"5 4"}),
        h("text",{x:pad,y:y(frames[0].thresholds[key])-4,fontSize:10,fill:"var(--muted)"},key+" "+frames[0].thresholds[key].toFixed(1)))),
      h("polyline",{points:points("score"),fill:"none",stroke:"#9c91d5",strokeWidth:2}),
      h("polyline",{points:points("temporal_score"),fill:"none",stroke:"#16847a",strokeWidth:3})),
    h("p",{className:"note"},"Purple: raw score. Teal: smoothed score. Left to right: analysed frames in order; not a live stream. The state timeline below also includes persistence and camera-quality checks."));
}

function App() {
  const [view,setView] = useState<"inspect"|"results">("inspect");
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

  async function analyse(fileList: FileList | File[] | null) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setBusy(true); setError(""); setClip(null); setResult(null);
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

  async function example(file:string) {
    setBusy(true); setError("");
    try {
      const response=await fetch("/static/images/"+file);
      if(!response.ok)throw new Error("Example image unavailable");
      await analyse([new File([await response.blob()],file,{type:"image/jpeg"})]);
    } catch(e) {setError(String(e));} finally {setBusy(false);}
  }
  const q = result && result.quality;
  return h("div", null,
    h("header", null,
      h("p", {className:"eyebrow"}, "ROBOT VISION / RESEARCH WORKSPACE"),
      h("h1", null, "See the anomaly. Understand the decision."),
      h("p", null, cfg
        ? "Detector: " + cfg.detector + (cfg.mock ? " (MOCK: scores are fake, for testing only)" : " (PatchCore, WideResNet-50)")
        : "Connecting...")),
    h("nav",{className:"view-nav","aria-label":"Dashboard views"},
      h("button",{className:view==="inspect"?"active":"","aria-pressed":view==="inspect",onClick:()=>setView("inspect")},"Live inspection"),
      h("button",{className:view==="results"?"active":"","aria-pressed":view==="results",onClick:()=>setView("results")},"Research findings")),
    view==="results"?h(Findings):null,
    h("div",{className:"intro-strip",hidden:view!=="inspect"},
      h("p",null,"Normal scenes teach the model what to expect. Anomaly scores highlight unfamiliar appearance; heatmaps show where to inspect."),
      h("span",{className:"status-tag"},cfg?.mock?"MOCK / synthetic predictions":"Historical PatchCore / research prototype")),
    h("main", {hidden:view!=="inspect"},
      h("div", { className: "card" },
        h("h2", null, "Camera frame and anomaly heatmap"),
        h("div",{className:"example-grid"},[
          ["01_normal.jpg","Normal scene","Normal reference"],
          ["02_hazard_high_score.jpg","Floor hazard","Known detection"],
          ["03_hazard_low_score.jpg","Debris hazard","Known miss"],
          ["04_human.jpg","Person in path","Verified HALT"]
        ].map(([file,label,description])=>h("button",{key:file,disabled:busy,className:"example-button",onClick:()=>example(file)},
          h("img",{src:"/static/images/"+file,alt:label,loading:"lazy"}),h("strong",null,label),h("small",null,description)))),
        h("p",{className:"note"},"Click an example to run inference, or upload your own image. These selected examples illustrate behaviour, not accuracy. Dataset: Hazards&Robots / CC BY 4.0."),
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
          h(ScoreTrace,{frames:clip.frames}),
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
        h("div", { className: "card" }, h("h2", null, "Decision recommendation"),
          h(StateCard, { result: result }),
          h("p", {className:"note"}, "A recommendation for inspection, not a command sent to a robot. A low score can still miss a real hazard."),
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
