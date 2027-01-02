// Source of app.js. Run npm run build:ui after editing.
type RobotState = "NORMAL" | "CAUTION" | "HALT";
type SmoothingMethod = "raw" | "mean" | "median" | "ema";
interface FrameResult {
  decision_label?: string;
  decision_kind?: string;
  model_name?: string;
  checkpoint_verified?: boolean;
  score: number;
  state: RobotState;
  temporal_score: number;
  temporal_state: RobotState;
  fsm_state: RobotState;
  final_state: RobotState;
  reason: string;
  command: string;
  thresholds: { caution: number; halt: number };
  heatmap_scale: number;
  heatmap_png: string;
  crop_png: string;
  latency_ms: number;
  detector: string;
  name?: string;
  region: { x0: number; y0: number; x1: number; y1: number } | null;
  quality: {
    camera_health: string;
    flags: string[];
    sharpness: number;
    brightness: number;
    dark_fraction: number;
    blur_ratio?: number;
  };
}
interface ClipFrame extends FrameResult {
  source_frame_index: number;
  timestamp_s: number | null;
}
interface ClipResult {
  frames: ClipFrame[];
  sampled_frames: number;
  state_counts: Record<RobotState, number>;
  truncated: boolean;
  decode_incomplete: boolean;
  policy_note: string;
}
interface ClipOptions {
  method: SmoothingMethod;
  window: number;
  alpha: number;
  caution_frames: number;
  halt_frames: number;
  release_frames: number;
  frame_step: number;
  max_frames: number;
}
interface LiveModel {
  id: string;
  name: string;
  dataset: string;
  available: boolean;
}
interface DemoCase {
  annotation: number;
  id: string;
  file: string;
  upload_name: string;
  title: string;
  category: string;
  tag: string;
  model_id: string;
  compatible_models: string[];
  truth: string;
  sha256: string;
  source_id: string;
  license: string;
  source: string;
}
interface RecentFrame {
  name: string;
  score: number;
  state: RobotState;
  ms: number;
}

const h = React.createElement;
const { useState, useRef, useEffect } = React;

// anomaly value 0..1 -> blue / cyan / green / yellow / red
function colormap(t: number) {
  const stops: [number, number[]][] = [
    [0, [20, 20, 120]],
    [0.35, [0, 160, 200]],
    [0.55, [60, 200, 80]],
    [0.75, [250, 220, 40]],
    [1, [230, 40, 30]],
  ];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i - 1],
        [t1, c1] = stops[i],
        f = (t - t0) / (t1 - t0);
      return [0, 1, 2].map((k) => Math.round(c0[k] + f * (c1[k] - c0[k])));
    }
  }
  return stops[stops.length - 1][1];
}

function loadImage(b64: string) {
  return new Promise<HTMLImageElement>((resolve) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.src = "data:image/png;base64," + b64;
  });
}

function HeatCanvas(props: {
  result: Pick<FrameResult, "crop_png" | "heatmap_png" | "region">;
  opacity: number;
  showBox: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !props.result) return;
    const ctx = cv.getContext && cv.getContext("2d");
    if (!ctx) return;
    let cancelled = false;
    Promise.all([
      loadImage(props.result.crop_png),
      loadImage(props.result.heatmap_png),
    ]).then(([crop, heat]) => {
      if (cancelled) return;
      const S = 448;
      cv.width = S;
      cv.height = S;
      ctx.drawImage(crop, 0, 0, S, S);
      const off = document.createElement("canvas");
      off.width = 224;
      off.height = 224;
      const octx = off.getContext("2d");
      if (!octx) return;
      octx.drawImage(heat, 0, 0);
      const px = octx.getImageData(0, 0, 224, 224);
      for (let i = 0; i < px.data.length; i += 4) {
        const c = colormap(px.data[i] / 255);
        px.data[i] = c[0];
        px.data[i + 1] = c[1];
        px.data[i + 2] = c[2];
        px.data[i + 3] = 255;
      }
      octx.putImageData(px, 0, 0);
      ctx.globalAlpha = props.opacity;
      ctx.drawImage(off, 0, 0, S, S);
      ctx.globalAlpha = 1;
      const r = props.result.region;
      if (props.showBox && r) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 3;
        ctx.strokeRect(
          r.x0 * S,
          r.y0 * S,
          (r.x1 - r.x0) * S,
          (r.y1 - r.y0) * S,
        );
      }
    });
    return () => {
      cancelled = true;
    };
  }, [props.result, props.opacity, props.showBox]);
  return h("canvas", { ref: ref, className: "heat", width: 448, height: 448 });
}

function Gauge(props: { result: FrameResult }) {
  const r = props.result,
    vmax = r.heatmap_scale;
  const pct = (v: number) => Math.min(100, (v / vmax) * 100) + "%";
  const color =
    r.state === "HALT"
      ? "var(--red)"
      : r.state === "CAUTION"
        ? "var(--amber)"
        : "var(--green)";
  return h(
    "div",
    { className: "gauge" },
    h("div", {
      className: "fill",
      style: { width: pct(r.score), background: color },
    }),
    h(
      "div",
      {
        className: "mark",
        hidden: !!r.decision_kind,
        style: { left: pct(r.thresholds.caution) },
      },
      h(
        "span",
        { className: "lab" },
        "caution " + r.thresholds.caution.toFixed(1),
      ),
    ),
    h(
      "div",
      { className: "mark", style: { left: pct(r.thresholds.halt) } },
      h(
        "span",
        { className: "lab", style: { top: "auto", bottom: "-22px" } },
        (r.decision_kind ? "threshold " : "halt ") +
          r.thresholds.halt.toFixed(r.decision_kind ? 4 : 1),
      ),
    ),
  );
}

function sceneState(r: FrameResult) {
  if (r.final_state === "HALT") return "Anomalous";
  return r.final_state === "CAUTION" ? "Caution" : "Normal";
}

function StateCard(props: { result: FrameResult | null }) {
  const r = props.result;
  if (!r)
    return h(
      "div",
      { className: "badge idle" },
      h("div", { className: "big" }, "WAITING"),
      h("div", { className: "cmd" }, "Upload a frame or clip to start"),
    );
  return h(
    "div",
    { className: "badge " + r.final_state },
    h(
      "div",
      { className: "big" },
      r.final_state === "HALT" && !r.decision_kind
        ? "ANOMALOUS"
        : r.decision_label || r.final_state,
    ),
    h(
      "div",
      { className: "cmd" },
      r.decision_kind
        ? r.command
        : r.final_state === "HALT"
          ? "HALT - Stop and check the scene"
          : r.final_state === "CAUTION"
            ? "Check the scene and camera"
            : "No warning triggered",
    ),
    r.reason ? h("div", { className: "why" }, r.reason) : null,
    r.final_state !== r.state
      ? h("div", { className: "why" }, "Score alone says " + r.state)
      : null,
  );
}

type Metric =
  | "auroc"
  | "recall"
  | "false_positive_rate"
  | "precision"
  | "f1"
  | "miss_rate"
  | "average_precision";
interface FindingModel {
  name: string;
  policy: string;
  seeds: number;
  auroc: number;
  recall: number;
  false_positive_rate: number;
  accuracy: number;
  precision: number;
  f1: number;
  miss_rate: number;
  average_precision: number;
  mcc: number;
  balanced_accuracy: number;
  runs: { tp: number; fp: number; fn: number; tn: number }[];
}
interface Sensitivity {
  policy: string;
  threshold: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  recall: number;
  false_positive_rate: number;
  precision: number;
  f1: number;
  accuracy: number;
}
interface GrowthRow {
  training_images: number;
  auroc: number;
  average_precision: number;
  recall: number;
  false_positive_rate: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}
interface GrowthExample {
  title: string;
  file: string;
  source_frame_id: number;
  expected: string;
  selection: string;
  outputs: {
    training_images: number;
    score: number;
    threshold: number;
    flag: string;
  }[];
}
interface GrowthData {
  per_class: {
    class_id: number;
    name: string;
    hazard_frames: number;
    baseline_recall: number;
    candidate_recall: number;
    recovered: number;
    newly_missed: number;
    remaining_misses: number;
  }[];
  examples: GrowthExample[];
  models: GrowthRow[];
  subsets: (GrowthRow & {
    name: string;
    hazard_frames: number;
    normal_frames: number;
  })[];
  paired: { name: string; recovered: number; newly_missed: number }[];
  scope: string;
  checkpoint_status: string;
}
interface AlarmBudgetData {
  models: {
    name: string;
    training_images: number;
    standardized_partial_auroc05: number;
    points: {
      false_alarm_ceiling: number;
      actual_false_positive_rate: number;
      recall: number;
      tp: number;
      fp: number;
    }[];
  }[];
  scope: string;
  partial_auc: string;
}
interface PublishedIndustrial {
  rows: {
    category: string;
    published_auroc: number;
    our_auroc: number;
    difference: number;
  }[];
  source: string;
  table: string;
  comparability: string;
}
interface EvaluationReview {
  robot: {
    published_s8_auroc: number;
    adapted_ae_auroc: number;
    deployed_auroc: number;
    source: string;
    table: string;
    comparability: string;
    metric: string;
  };
  intervals: {
    block_size: number;
    valid_replicates: number;
    scope: string;
    rows: {
      metric: string;
      baseline: number;
      candidate: number;
      difference: number;
      lower: number;
      upper: number;
    }[];
  }[];
  difficulty: {
    code: number;
    frames: number;
    baseline_detected: number;
    candidate_detected: number;
    baseline_recall: number;
    candidate_recall: number;
    recovered: number;
    newly_missed: number;
  }[];
  difficulty_note: string;
}
interface DeployedTemporal {
  frames: number;
  windows: number;
  premature_halt_onsets: number;
  scope: string;
  interpretation: string;
  rows: {
    method: string;
    window: number;
    alpha: number;
    halt_f1: number;
    halt_frame_recall: number;
    halt_frame_false_positive_rate: number;
    false_halt_episodes: number;
    onsets: number;
  }[];
}
interface LocalizationPolicyMetrics {
  pixel_iou: number;
  pixel_precision: number;
  pixel_recall: number;
  background_false_positive_rate: number;
}
interface LocalizationRefinement {
  rows: {
    category: string;
    before: LocalizationPolicyMetrics;
    after: LocalizationPolicyMetrics;
  }[];
  scope: string;
}
interface FinalGpuRow {
  policy: string;
  condition: string;
  schedule: string;
  method: string;
  window: number;
  alpha: number;
  auroc: number;
  halt_frame_recall: number;
  halt_frame_false_positive_rate: number;
  halt_f1: number;
  halt_tp: number;
  halt_fp: number;
  halt_fn: number;
  halt_tn: number;
  false_halt_episodes: number;
}
interface FinalGpu {
  rows: FinalGpuRow[];
  clean: FinalGpuRow[];
  calibration_frames: number;
  sequence_frames: number;
  parity: {
    strict_passed: boolean;
    max_abs_difference: number;
    decision_changes: { caution: number; halt: number };
  };
}
interface FinalEvaluation {
  gpu?: FinalGpu | null;
  runtime: {
    samples: number;
    timings: { frame_pipeline_ms: { p50: number; p95: number } };
    peak_sampled_process_rss_bytes: number;
  };
  policies: {
    rule: string;
    recall: number;
    false_positive_rate: number;
    f1: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
  }[];
  calibration_scope: string;
  gpu_status: string;
}
interface ConfirmationRow extends Omit<FinalGpuRow, "policy"> {
  model: string;
  halt_detect: number;
  median_halt_delay: number | null;
}
interface ConfirmationData {
  alarm_budgets: {
    seed: number;
    training_images: number;
    standardized_partial_auroc05: number;
    points: {
      false_alarm_ceiling: number;
      actual_false_positive_rate: number;
      recall: number;
      tp: number;
      fp: number;
    }[];
  }[];
  status: string;
  deployment_approved: boolean;
  seed_rows: (GrowthRow & { seed: number })[];
  per_class: (GrowthRow & { seed: number; label: number; recall: number })[];
  seed_comparison: { all_seeds_pass: boolean; limitation: string };
  temporal: {
    passed: boolean;
    raw: ConfirmationRow;
    candidate: ConfirmationRow;
  };
  robustness: {
    passed: boolean;
    mean_persistent_delta: {
      auroc: number;
      halt_frame_recall: number;
      halt_frame_false_positive_rate: number;
    };
  };
  temporal_rows: ConfirmationRow[];
  robustness_rows: ConfirmationRow[];
}
interface FindingsData {
  final_evaluation?: FinalEvaluation;
  deployed_temporal?: DeployedTemporal;
  evaluation_review?: EvaluationReview;
  alarm_budget: AlarmBudgetData | null;
  appearance_controls: {
    models: (GrowthRow & { method: string })[];
    conclusion: string;
  } | null;
  training_growth: GrowthData | null;
  autoencoder: {
    name: string;
    scope: string;
    accuracy: number;
    auroc: number;
    average_precision: number;
    recall: number;
    false_positive_rate: number;
    precision: number;
    f1: number;
    balanced_accuracy: number;
  };
  sensitivity: Sensitivity[] | null;
  test_frames: number;
  normal_frames: number;
  hazard_frames: number;
  training_frames: number;
  validation_frames: number;
  scope: string;
  pending: string;
  models: FindingModel[];
  sources: Record<string, string>;
  classes: {
    name: string;
    patchcore: number;
    dino: number;
    dino_min: number;
    dino_max: number;
    patchcore_auroc: number;
    dino_auroc: number;
  }[];
}
const percent = (v: number) => (v * 100).toFixed(1) + "%";

interface ResearchCase {
  title: string;
  source_frame_id: number;
  score: number;
  threshold: number;
  flag: string;
  expected: string;
  outcome: string;
  selection: string;
  source_image: string;
  crop_png: string;
  heatmap_png: string;
  region: FrameResult["region"];
}

interface IndustrialRow {
  category: string;
  policy: string;
  test_images: number;
  auroc: number;
  average_precision: number;
  recall: number;
  false_positive_rate: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  pixel_auroc: number;
  aupro: number;
}
interface LocalizationData {
  focus?: {
    groups: {
      category: string;
      area_band: string;
      images: number;
      detected: number;
      peak_hits: number;
      detected_and_located: number;
      peak_hit_rate: number | null;
      joint_rate: number | null;
      uniform_point_reference: number | null;
    }[];
    protocol: { scope: string };
  };
  categories: {
    category: string;
    pixel_average_precision: number;
    pixel_auroc: number;
    aupro05: number;
    pixel_precision: number;
    pixel_recall: number;
    pixel_iou: number;
    background_false_positive_rate: number;
  }[];
  size_groups: {
    category: string;
    area_band: string;
    images: number;
    detected: number;
    missed: number;
    recall: number | null;
  }[];
  limitations: string;
  illustrations: {
    license: string;
    source: string;
    examples: {
      category: string;
      file: string;
      flag: string;
      score: number;
      threshold: number;
      area_fraction: number;
      selection: string;
    }[];
  };
}
interface PoolingData {
  comparison: {
    category: string;
    method: string;
    auroc: number;
    recall: number;
    false_positive_rate: number;
    f1: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
  }[];
}
function LocalisationFindings({
  data,
  category,
}: {
  data: LocalizationData;
  category: string;
}) {
  const [selected, setSelected] = useState("");
  const metrics = data.categories.find((r) => r.category === category)!;
  const examples = data.illustrations.examples.filter(
    (r) => r.category === category,
  );
  const example = examples.find((r) => r.file === selected) || examples[0];
  const bands: Record<string, string> = {
    outside_crop: "Outside evaluated crop",
    up_to_1_percent: "Up to 1%",
    "1_to_5_percent": "Over 1% to 5%",
    over_5_percent: "Over 5%",
  };
  return h(
    "section",
    { className: "localisation-findings" },
    h("h3", null, "Are small defects detected and correctly located?"),
    h(
      "p",
      null,
      "Defect size is measured from the dataset's annotated mask within the evaluated crop. These groups measure detection at the original p95 image threshold; they do not train or tune the model.",
    ),
    h(EvidenceTable, {
      headers: [
        "Defect area in crop",
        "Images",
        "Detected",
        "Missed",
        "Recall",
      ],
      rows: data.size_groups
        .filter((r) => r.category === category)
        .map((r) => [
          bands[r.area_band],
          String(r.images),
          String(r.detected),
          String(r.missed),
          r.recall === null ? "Not available" : percent(r.recall),
        ]),
    }),
    h(
      "p",
      { className: "note" },
      "Read counts alongside percentages: two successes out of two images cannot establish reliable general performance.",
    ),
    data.focus
      ? h(
          "section",
          { className: "spatial-focus" },
          h("h3", null, "Does the heatmap point at the actual defect?"),
          h(
            "p",
            null,
            "A correct image flag does not establish correct localisation. We check whether the strongest heatmap point lies inside the annotated defect. All anomalous images are included, even missed detections; the joint count requires both a correct flag and a correctly located peak.",
          ),
          h(EvidenceTable, {
            headers: [
              "Defect area",
              "Images",
              "Peak on defect",
              "Detected AND located",
              "Uniform-point reference",
            ],
            rows: data.focus.groups
              .filter((r) => r.category === category && r.images > 0)
              .map((r) => [
                r.area_band === "all"
                  ? "All anomalous images"
                  : bands[r.area_band],
                r.images,
                `${r.peak_hits} / ${r.images} (${percent(r.peak_hit_rate!)})`,
                `${r.detected_and_located} / ${r.images} (${percent(r.joint_rate!)})`,
                `${(100 * r.uniform_point_reference!).toFixed(2)}%`,
              ]),
          }),
          h(
            "p",
            { className: "note" },
            "The uniform-point reference is the mean defect area: the expected hit rate for one randomly placed point, not another trained model. A correct peak does not prove a precise defect boundary; inspect pixel precision and IoU below. This is additional analysis of existing predictions, not a newly improved model.",
          ),
        )
      : null,
    h(EvidenceTable, {
      headers: [
        "Pixel AP",
        "Region overlap AUPRO@5%",
        "Pixel precision",
        "Pixel recall",
        "Mask IoU",
        "Background pixels flagged",
      ],
      rows: [
        [
          percent(metrics.pixel_average_precision),
          percent(metrics.aupro05),
          percent(metrics.pixel_precision),
          percent(metrics.pixel_recall),
          percent(metrics.pixel_iou),
          percent(metrics.background_false_positive_rate),
        ],
      ],
    }),
    h(
      "p",
      { className: "note" },
      "Pixel AP measures precision across thresholds. AUPRO@5% measures region overlap while limiting background false positives; it differs from AUPRO@30% above. Precision, recall and IoU use a fixed threshold from the 99.5th percentile of normal-validation pixels. Background pixels flagged is a pixel rate across test images, not the image false-alarm rate.",
    ),
    h(
      "p",
      { className: "callout" },
      "High pixel AUROC does not guarantee a precise boundary: broad heatmaps can cover the defect while also flagging substantial background.",
    ),
    example
      ? h(
          "div",
          null,
          h(
            "label",
            null,
            "Annotated defect example ",
            h(
              "select",
              {
                value: example.file,
                onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                  setSelected(e.target.value),
              },
              examples.map((r) =>
                h(
                  "option",
                  { value: r.file, key: r.file },
                  r.flag === "Normal"
                    ? "Missed small defect"
                    : "Detected small defect",
                ),
              ),
            ),
          ),
          h("img", {
            className: "localisation-image",
            src: "/static/images/" + example.file,
            alt:
              category +
              " evaluated image, annotated defect boundary and measured anomaly map",
            loading: "lazy",
          }),
          h(
            "p",
            null,
            "Expected: defect. Recorded flag: " +
              example.flag +
              ". Image score " +
              example.score.toFixed(2) +
              " / threshold " +
              example.threshold.toFixed(2) +
              ". Defect area: " +
              (example.area_fraction * 100).toFixed(2) +
              "% of crop.",
          ),
          h("p", { className: "note" }, example.selection),
          h(
            "p",
            { className: "note" },
            "Images: ",
            h(
              "a",
              {
                href: data.illustrations.source,
                target: "_blank",
                rel: "noreferrer",
              },
              "MVTec AD",
            ),
            " / " +
              data.illustrations.license +
              ". These are stored predictions with a fixed colour scale within each category.",
          ),
        )
      : null,
    h("p", { className: "note" }, data.limitations),
  );
}
function PoolingFindings({
  data,
  category,
}: {
  data: PoolingData;
  category: string;
}) {
  return h(
    "section",
    { className: "pooling-findings" },
    h("h3", null, "Can a score change help without retraining?"),
    h(
      "p",
      null,
      "One exploratory candidate averages the strongest 1% of anomaly-map pixels. The model stays fixed; each rule is calibrated on normal validation images at p95.",
    ),
    h(EvidenceTable, {
      headers: [
        "Scoring rule",
        "AUROC",
        "Recall",
        "False alarms",
        "F1",
        "TP / FP / FN / TN",
      ],
      rows: data.comparison
        .filter((r) => r.category === category)
        .map((r) => [
          r.method === "original" ? "Original PatchCore" : "Top 1% map mean",
          percent(r.auroc),
          percent(r.recall),
          percent(r.false_positive_rate),
          percent(r.f1),
          [r.tp, r.fp, r.fn, r.tn].join(" / "),
        ]),
    }),
    h(
      "p",
      { className: "callout" },
      "Cable: two extra defects detected and one fewer false alarm. Bottle: one extra false alarm. Carpet: unchanged decisions. This retrospective candidate is not deployed; the result is category-dependent.",
    ),
  );
}
function AlarmBudgetFindings({ data }: { data: AlarmBudgetData }) {
  const [ceiling, setCeiling] = useState(0.05);
  const [group, setGroup] = useState("patchcore");
  const selected = data.models.filter(
    (r) => group === "all" || r.name.startsWith("PatchCore"),
  );
  const point = (row: AlarmBudgetData["models"][number]) =>
    row.points.find((p) => p.false_alarm_ceiling === ceiling)!;
  const base = point(
    data.models.find((r) => r.name === "PatchCore 512px / 600")!,
  );
  const expanded = point(
    data.models.find((r) => r.name === "PatchCore 512px / 2,400")!,
  );
  return h(
    "article",
    { className: "card alarm-budget" },

    h("h2", null, "Does the gain remain when false alarms are limited?"),
    h(
      "p",
      null,
      "All rows use the same 17,971 robot test frames. Compare the best observed recall at or below a common false-alarm ceiling. This separates ranking improvement from simply lowering an alarm threshold.",
    ),
    h(
      "label",
      null,
      "Test false-alarm ceiling ",
      h(
        "select",
        {
          value: ceiling,
          onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
            setCeiling(Number(e.target.value)),
        },
        [0.01, 0.05, 0.1].map((v) =>
          h("option", { value: v, key: v }, percent(v)),
        ),
      ),
    ),
    h(
      "label",
      null,
      " Comparison group ",
      h(
        "select",
        {
          value: group,
          onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
            setGroup(e.target.value),
        },
        h("option", { value: "patchcore" }, "PatchCore configuration study"),
        h("option", { value: "all" }, "All methods and controls"),
      ),
    ),
    h(
      "div",
      {
        className: "budget-chart",
        role: "img",
        "aria-label": "Recall at common test false-alarm ceiling",
      },
      selected.map((r) =>
        h(
          "div",
          { className: "budget-chart-row", key: r.name },
          h("span", null, r.name),
          h(
            "div",
            { className: "growth-track" },
            h("div", {
              className: "growth-fill",
              style: { width: point(r).recall * 100 + "%" },
            }),
          ),
          h("strong", null, percent(point(r).recall)),
        ),
      ),
    ),
    h(EvidenceTable, {
      headers: [
        "Method",
        "Recall",
        "Actual false alarms",
        "Hazards detected",
        "False alarms / 9,591",
        "Partial AUROC through 5%",
      ],
      rows: selected.map((r) => {
        const p = point(r);
        return [
          r.name,
          percent(p.recall),
          percent(p.actual_false_positive_rate),
          String(p.tp),
          String(p.fp),
          r.standardized_partial_auroc05.toFixed(4),
        ];
      }),
    }),
    h(
      "p",
      { className: "callout" },
      "At this ceiling, 512px / 2,400 detects " +
        (expanded.tp - base.tp) +
        " additional hazard frames compared with 512px / 600. Actual false alarms: " +
        base.fp +
        " versus " +
        expanded.fp +
        ". DINOv2 can outperform the PatchCore configurations; use the full comparison to inspect every seed.",
    ),
    h("p", { className: "note" }, data.scope),
    h(
      "details",
      null,
      h("summary", null, "How to interpret this comparison"),
      h(
        "p",
        null,
        data.partial_auc +
          " These test-derived ROC points are not the validation-calibrated p95 deployment policies shown in the other tables. Autoencoder training counts, resolution and pretraining differ; appearance controls are coarse.",
      ),
    ),
  );
}

function AppearanceFindings({
  data,
  growth,
}: {
  data: NonNullable<FindingsData["appearance_controls"]>;
  growth: GrowthData | null;
}) {
  const names: Record<string, string> = {
    raw_rgb32_nearest_normal: "Raw RGB (32px) nearest normal",
    rgb_hist16_nearest_normal: "Colour histogram nearest normal",
  };
  const rows = data.models.map((r) => [
    names[r.method],
    String(r.training_images),
    percent(r.auroc),
    percent(r.recall),
    percent(r.false_positive_rate),
  ]);
  if (growth)
    for (const r of growth.models.filter((r) => r.training_images !== 1200))
      rows.push([
        "PatchCore learned features (512px)",
        String(r.training_images),
        percent(r.auroc),
        percent(r.recall),
        percent(r.false_positive_rate),
      ]);
  return h(
    "article",
    { className: "card appearance-controls" },
    h("h2", null, "Can simple colour comparisons detect hazards?"),
    h(
      "p",
      null,
      "Two simple controls compare each image with normal training examples: downsampled RGB appearance and colour histograms. They use the same training identities, 2,040 validation images and 17,971 test frames as the learned-feature comparison.",
    ),
    h(EvidenceTable, {
      headers: [
        "Method",
        "Training images",
        "AUROC",
        "Hazard recall",
        "False-alarm rate",
      ],
      rows,
    }),
    h("p", { className: "callout" }, data.conclusion),
    h(
      "p",
      { className: "note" },
      "Each threshold uses normal-validation p95. Achieved test false-alarm rates differ. The raw-pixel control is deliberately coarse and may lose small details; this comparison does not isolate pretraining from resolution, or represent every classical vision method.",
    ),
  );
}

function IndustrialFindings() {
  const [data, setData] = useState<{
    localization_refinement?: LocalizationRefinement;
    published_reference?: PublishedIndustrial;
    localization?: LocalizationData;
    pooling?: PoolingData;
    categories: IndustrialRow[];
    limitations: string;
    defects: {
      category: string;
      policy: string;
      defect: string;
      images: number;
      flagged: number;
    }[];
    conditions: {
      category: string;
      condition: string;
      recall: number;
      false_positive_rate: number;
      auroc: number;
    }[];
  } | null>(null);
  const [category, setCategory] = useState("carpet");
  const [error, setError] = useState("");
  useEffect(() => {
    fetch("/static/mvtec_findings.json")
      .then((r) => {
        if (!r.ok) throw new Error("Industrial evidence unavailable");
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(String(e)));
  }, []);
  if (error) return h("p", { role: "alert" }, error);
  if (!data) return h("p", null, "Loading industrial evidence...");
  const rows = data.categories.filter((r) => r.category === category);
  const primary = rows[0];
  return h(
    "article",
    { className: "card industrial-findings" },

    h("h2", null, "MVTec: detect defects, measure false alarms"),
    h(
      "p",
      null,
      "Three category-specific PatchCore models: bottle, cable and carpet. These scores are not comparable with robot-camera scores. 570 normal fitting images, 143 normal validation images and 350 test images across these categories.",
    ),
    data.published_reference
      ? h(
          "section",
          null,
          h("h3", null, "Published category benchmarks"),
          h(EvidenceTable, {
            headers: ["Category", "Published PatchCore-1% AUROC", "Our AUROC"],
            rows: data.published_reference.rows.map((r) => [
              r.category,
              percent(r.published_auroc),
              percent(r.our_auroc),
            ]),
          }),
          h("p", { className: "note" }, data.published_reference.comparability),
          h(
            "a",
            {
              href: data.published_reference.source,
              target: "_blank",
              rel: "noopener noreferrer",
            },
            data.published_reference.table,
          ),
        )
      : null,
    h(
      "label",
      null,
      "Industrial category ",
      h(
        "select",
        {
          value: category,
          onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
            setCategory(e.target.value),
        },
        ["bottle", "cable", "carpet"].map((c) =>
          h("option", { value: c, key: c }, c),
        ),
      ),
    ),
    h(
      "p",
      null,
      "Image AUROC " +
        percent(primary.auroc) +
        " / average precision " +
        percent(primary.average_precision) +
        ". Crop pixel AUROC " +
        percent(primary.pixel_auroc) +
        " / AUPRO " +
        percent(primary.aupro) +
        " (FPR limit 0.30). Pixel ranking and region overlap describe localisation, not the image-level flag.",
    ),
    h(
      "div",
      { className: "table-scroll" },
      h(
        "table",
        null,
        h(
          "thead",
          null,
          h(
            "tr",
            null,
            ["Policy", "Recall", "False alarms", "F1", "TP / FP / FN / TN"].map(
              (t) => h("th", { key: t }, t),
            ),
          ),
        ),
        h(
          "tbody",
          null,
          rows.map((r) =>
            h(
              "tr",
              { key: r.policy },
              h("td", null, r.policy),
              h("td", null, percent(r.recall)),
              h("td", null, percent(r.false_positive_rate)),
              h("td", null, percent(r.f1)),
              h("td", null, [r.tp, r.fp, r.fn, r.tn].join(" / ")),
            ),
          ),
        ),
      ),
    ),
    h(
      "p",
      { className: "callout" },
      "Fixed p99 candidate, selected from normal validation only. Carpet: three fewer false alarms but one additional missed defect. Cable: three fewer false alarms but eight additional misses. Bottle: unchanged. No policy is automatically deployed.",
    ),
    data.localization
      ? h(LocalisationFindings, { data: data.localization, category })
      : null,
    data.localization_refinement
      ? h(
          "section",
          { className: "localization-refinement" },
          h(
            "h3",
            null,
            "Can a stricter normal-only threshold improve the mask?",
          ),
          h(EvidenceTable, {
            headers: [
              "Pixel policy",
              "IoU",
              "Precision",
              "Recall",
              "Background false positives",
            ],
            rows: data.localization_refinement.rows
              .filter((r) => r.category === category)
              .flatMap((r) => [
                [
                  "Original p99.5",
                  percent(r.before.pixel_iou),
                  percent(r.before.pixel_precision),
                  percent(r.before.pixel_recall),
                  percent(r.before.background_false_positive_rate),
                ],
                [
                  "Fixed p99.9 candidate",
                  percent(r.after.pixel_iou),
                  percent(r.after.pixel_precision),
                  percent(r.after.pixel_recall),
                  percent(r.after.background_false_positive_rate),
                ],
              ]),
          }),
          h(
            "p",
            { className: "note" },
            data.localization_refinement.scope +
              " The candidate improves mask overlap in all three categories, but cable pixel recall falls. This is a precision?recall trade-off, not perfect segmentation.",
          ),
        )
      : null,
    data.pooling ? h(PoolingFindings, { data: data.pooling, category }) : null,
    h(
      "details",
      null,
      h("summary", null, "Defect types and corruption failures"),
      h(
        "p",
        null,
        "Standard p95: flagged / total for each test type; 'good' flags are false alarms.",
      ),
      h(
        "ul",
        null,
        data.defects
          .filter((r) => r.category === category && r.policy === "p95")
          .map((r) =>
            h(
              "li",
              { key: r.defect },
              r.defect + ": " + r.flagged + " / " + r.images,
            ),
          ),
      ),
      h(
        "div",
        { className: "table-scroll" },
        h(
          "table",
          null,
          h(
            "thead",
            null,
            h(
              "tr",
              null,
              ["Condition (p95)", "AUROC", "Recall", "False alarms"].map((t) =>
                h("th", { key: t }, t),
              ),
            ),
          ),
          h(
            "tbody",
            null,
            data.conditions
              .filter((r) => r.category === category)
              .map((r) =>
                h(
                  "tr",
                  { key: r.condition },
                  h("td", null, r.condition),
                  h("td", null, percent(r.auroc)),
                  h("td", null, percent(r.recall)),
                  h("td", null, percent(r.false_positive_rate)),
                ),
              ),
          ),
        ),
      ),
    ),
    h(
      "p",
      { className: "note" },
      data.limitations +
        " This is a retrospective threshold analysis, not new training or a full-benchmark superiority claim.",
    ),
  );
}

function GrowthFindings({ data }: { data: GrowthData }) {
  const [subset, setSubset] = useState("Human-labelled frames excluded");
  const [exampleIndex, setExampleIndex] = useState(0);
  const example = data.examples[exampleIndex];
  const selected = data.subsets.filter((r) => r.name === subset);
  const paired = data.paired.find((r) => r.name === subset)!;
  return h(
    "article",
    { className: "card growth-findings" },

    h("h2", null, "Does learning more normal scenes help?"),
    h(
      "p",
      null,
      "Same PatchCore features, 512px images, 6,144 memory vectors and test frames. Only the nested normal training set grows. Each threshold uses its own 2,040 normal validation scores (p95).",
    ),
    h(EvidenceTable, {
      headers: [
        "Normal training images",
        "AUROC",
        "Average precision",
        "Recall",
        "False alarms",
        "F1",
        "Missed / false alarms",
      ],
      rows: data.models.map((r) => [
        String(r.training_images),
        percent(r.auroc),
        percent(r.average_precision),
        percent(r.recall),
        percent(r.false_positive_rate),
        percent(r.f1),
        r.fn + " / " + r.fp,
      ]),
    }),
    h(
      "p",
      { className: "callout" },
      "600 to 2,400 images: 654 additional hazard frames detected and 35.4% fewer misses, with 187 additional false alarms. Feature-memory storage stays at 36 MiB. This is a trade-off, not improvement in every metric.",
    ),
    h("h3", null, "Is the improvement only about people?"),
    h(
      "label",
      null,
      "Inspect hazard group ",
      h(
        "select",
        {
          value: subset,
          onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
            setSubset(e.target.value),
        },
        Array.from(new Set(data.subsets.map((r) => r.name))).map((name) =>
          h("option", { value: name, key: name }, name),
        ),
      ),
    ),
    h(
      "p",
      null,
      selected[0].hazard_frames.toLocaleString() +
        " hazard frames compared with the same " +
        selected[0].normal_frames.toLocaleString() +
        " normal frames. Class labels describe the scene; they do not measure anomaly area.",
    ),
    h(
      "div",
      {
        className: "growth-chart",
        role: "img",
        "aria-label": "Hazard recall by training-set size",
      },
      selected.map((r) =>
        h(
          "div",
          { key: r.training_images, className: "growth-chart-row" },
          h("span", null, r.training_images + " images"),
          h(
            "div",
            { className: "growth-track" },
            h("div", {
              className: "growth-fill",
              style: { width: r.recall * 100 + "%" },
            }),
          ),
          h("strong", null, percent(r.recall)),
        ),
      ),
    ),
    h(EvidenceTable, {
      headers: [
        "Training images",
        "Detected / hazards",
        "Missed",
        "AUROC",
        "False-alarm rate",
      ],
      rows: selected.map((r) => [
        String(r.training_images),
        r.tp + " / " + r.hazard_frames,
        String(r.fn),
        percent(r.auroc),
        percent(r.false_positive_rate),
      ]),
    }),
    h(
      "p",
      null,
      "Paired comparison of the same hazard frames: " +
        paired.recovered +
        " previous misses recovered; " +
        paired.newly_missed +
        " previously detected frames now missed (600 to 2,400).",
    ),
    h(
      "section",
      { className: "all-hazard-classes" },
      h("h3", null, "Every hazard class: gains and remaining misses"),
      h(
        "p",
        { className: "note" },
        "All eight original-v1 hazard labels are included. These are frame counts, not independent incidents or measurements of object size. Classes 2 and 3 retain numeric IDs because their names have not been verified for this release.",
      ),
      h(EvidenceTable, {
        headers: [
          "Hazard",
          "Frames",
          "600-image recall",
          "2,400-image recall",
          "Recovered misses",
          "New misses",
          "Still missed",
        ],
        rows: data.per_class.map((r) => [
          r.name,
          r.hazard_frames,
          percent(r.baseline_recall),
          percent(r.candidate_recall),
          r.recovered,
          r.newly_missed,
          r.remaining_misses,
        ]),
      }),
      h(
        "p",
        { className: "note" },
        "Recovered and new misses compare the exact same frames at each model's validation-only threshold. The common normal-frame false-alarm rate rises from 4.51% to 6.46%; subgroup gains do not remove that cost.",
      ),
    ),
    h("h3", null, "Inspect successes and failures"),
    h(
      "label",
      null,
      "Recorded growth scenario ",
      h(
        "select",
        {
          value: exampleIndex,
          onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
            setExampleIndex(Number(e.target.value)),
        },
        data.examples.map((row, i) =>
          h("option", { value: i, key: row.file }, row.title),
        ),
      ),
    ),
    h(
      "div",
      { className: "growth-example" },
      h("img", {
        src: "/static/images/" + example.file,
        alt: example.title + "; dataset frame " + example.source_frame_id,
        loading: "lazy",
      }),
      h(
        "div",
        null,
        h(
          "p",
          null,
          "Dataset label: " +
            example.expected +
            ". Original Corridors test frame " +
            example.source_frame_id +
            ".",
        ),
        h(EvidenceTable, {
          headers: ["Training images", "Score", "Threshold", "Recorded flag"],
          rows: example.outputs.map((r) => [
            String(r.training_images),
            r.score.toFixed(2),
            r.threshold.toFixed(2),
            r.flag,
          ]),
        }),
        h(
          "p",
          { className: "note" },
          "Scores are anomaly distances, not probabilities. Each model has its own validation threshold. These are saved test predictions, not live inference.",
        ),
      ),
    ),
    h("p", { className: "note" }, example.selection),
    h("p", { className: "note" }, data.scope),
    h(
      "p",
      { className: "note" },
      "For measured localisation, the separate MVTec study reports pixel AUROC and region overlap against annotated masks. Robot heatmaps alone cannot establish localisation accuracy.",
    ),
    h(
      "details",
      null,
      h("summary", null, "Model availability"),
      h("p", null, data.checkpoint_status),
    ),
  );
}

function ResearchScenes() {
  const [data, setData] = useState<{
    model: string;
    dataset: string;
    scope: string;
    cases: ResearchCase[];
  } | null>(null);
  const [selected, setSelected] = useState(0);
  const [error, setError] = useState("");
  useEffect(() => {
    fetch("/static/research_scenarios.json")
      .then((r) => {
        if (!r.ok) throw new Error("Scenario evidence unavailable");
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(String(e)));
  }, []);
  if (error) return h("p", { role: "alert" }, error);
  if (!data) return h("p", { role: "status" }, "Loading verified scenes...");
  const scene = data.cases[selected];
  return h(
    "article",
    { className: "card research-scenes" },
    h("h2", null, "See the deployed model on four test scenes"),
    h(
      "p",
      null,
      data.model +
        " / " +
        data.dataset +
        ". These images belong to the same test population as the comparison below.",
    ),
    h(
      "div",
      { className: "scene-buttons" },
      data.cases.map((c, i) =>
        h(
          "button",
          {
            key: c.source_frame_id,
            "aria-pressed": selected === i,
            onClick: () => setSelected(i),
          },
          c.title,
        ),
      ),
    ),
    h(
      "div",
      { className: "scene-images" },
      h(
        "figure",
        null,
        h("img", {
          src: "/static/images/" + scene.source_image,
          alt: scene.title,
        }),
        h(
          "figcaption",
          null,
          "Original test image / frame " + scene.source_frame_id,
        ),
      ),
      h(
        "figure",
        null,
        h(HeatCanvas, { result: scene, opacity: 0.55, showBox: false }),
        h(
          "figcaption",
          null,
          "Verified prediction / heuristic anomaly heatmap",
        ),
      ),
    ),
    h(
      "div",
      { className: "scene-decision" },
      h(
        "strong",
        { className: "pill " + (scene.flag === "ANOMALY" ? "HALT" : "NORMAL") },
        scene.flag,
      ),
      h("strong", null, scene.outcome),
      h(
        "span",
        null,
        "Score " +
          scene.score.toFixed(3) +
          " / anomaly threshold " +
          scene.threshold.toFixed(3),
      ),
    ),
    h(
      "p",
      null,
      "Dataset expectation: " +
        scene.expected +
        ". The score is " +
        (scene.score >= scene.threshold ? "at or above" : "below") +
        " the threshold. It is an anomaly score, not a probability or a predicted object category.",
    ),
    h(
      "p",
      { className: "note" },
      "These saved decisions use the 512 px model score alone. Camera warnings and video smoothing are excluded.",
    ),
    h(
      "details",
      null,
      h("summary", null, "Selection and limitations"),
      h(
        "p",
        { className: "note" },
        scene.selection +
          ". " +
          data.scope +
          ". Four scenes cannot estimate detection accuracy. Pixel localisation is not validated on this dataset.",
      ),
    ),
  );
}

interface V3Study {
  split_counts: { train: number; validation: number; test: number };
  seeds_passing: number;
  rows: {
    model: string;
    rule: string;
    auroc: number;
    recall: number;
    false_positive_rate: number;
    f1: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
  }[];
  limitations: string[];
}
interface StudyData {
  confirmation?: ConfirmationData | null;
  final_evaluation?: FinalEvaluation;
  consistent_release: V3Study | null;
  transfer: {
    scenario: string;
    method: string;
    frames: number;
    auroc: number;
    recall: number;
    false_positive_rate: number;
  }[];
  temporal: {
    rule: string;
    halt_f1: number;
    halt_recall: number;
    frame_false_positive_rate: number;
    false_halt_episodes: number;
    detected_onsets: number;
    onsets: number;
  }[];
  delays: { test_fold: number; rule: string; median_halt_delay: number }[];
  robustness: {
    condition: string;
    schedule: string;
    method: string;
    window: number;
    auroc: number;
    recall: number;
    false_positive_rate: number;
  }[];
}
function EvidenceTable(props: {
  headers: string[];
  rows: (string | number)[][];
}) {
  return h(
    "div",
    { className: "table-scroll" },
    h(
      "table",
      null,
      h(
        "thead",
        null,
        h(
          "tr",
          null,
          props.headers.map((t) => h("th", { key: t, scope: "col" }, t)),
        ),
      ),
      h(
        "tbody",
        null,
        props.rows.map((r, i) =>
          h(
            "tr",
            { key: i },
            r.map((v, j) => h("td", { key: j }, v)),
          ),
        ),
      ),
    ),
  );
}
function FinalGpuFindings({ data }: { data: FinalGpu }) {
  const [policy, setPolicy] = useState("source_v1");
  const [schedule, setSchedule] = useState("persistent");
  const [rule, setRule] = useState("raw/1/1");
  const ruleKey = (r: FinalGpuRow) => `${r.method}/${r.window}/${r.alpha}`;
  const ruleLabel = (r: FinalGpuRow) =>
    r.method === "raw"
      ? "Raw score"
      : r.method === "ema"
        ? `EMA alpha ${r.alpha}`
        : `${r.method} / ${r.window} frames`;
  const rules = data.rows.filter(
    (r) => r.condition === "clean" && r.policy === policy,
  );
  const rows = data.rows.filter(
    (r) =>
      r.policy === policy &&
      ruleKey(r) === rule &&
      (r.condition === "clean" || r.schedule === schedule),
  );
  const rawRows = data.rows.filter(
    (r) =>
      r.policy === "source_v1" &&
      r.method === "raw" &&
      (r.condition === "clean" || r.schedule === schedule),
  );
  const policyLabel = (p: string) =>
    p === "source_v1"
      ? "Original source thresholds"
      : "Target-normal calibration (rejected)";
  return h(
    "article",
    { className: "card final-gpu" },

    h("h2", null, "Fewer false stops can hide missed hazards"),
    h(
      "p",
      null,
      `${data.sequence_frames.toLocaleString()} existing v3.1 sequence frames: 600 hazard and 2,100 normal frames in 18 windows. The v1-trained checkpoint is fixed. Candidate thresholds use only ${data.calibration_frames.toLocaleString()} separate normal v3.1 validation images (p90 / p95), with no image-content overlap with training or these sequence windows.`,
    ),
    h(EvidenceTable, {
      headers: [
        "Clean / raw policy",
        "Hazards detected / 600",
        "False HALTs / 2,100",
        "HALT recall",
        "Normal-frame false HALTs",
        "HALT F1",
      ],
      rows: data.clean.map((r) => [
        policyLabel(r.policy),
        r.halt_tp,
        r.halt_fp,
        percent(r.halt_frame_recall),
        `${(100 * r.halt_frame_false_positive_rate).toFixed(2)}%`,
        percent(r.halt_f1),
      ]),
    }),
    h(
      "p",
      { className: "callout" },
      "Candidate rejected: it misses 558 of 600 hazard frames. The original source policy also fails on this release because it stops on 61% of normal frames. Neither is evidence of reliable cross-release operation; the live v1 demo keeps its existing policy.",
    ),
    h("h3", null, "How corruption changes score ranking"),
    h(
      "p",
      { className: "note" },
      "Raw-score AUROC on a fixed 0 to 100% scale; 50% is chance-level ranking. Threshold recalibration cannot improve AUROC. Motion blur uses 9/25-pixel kernels; Gaussian blur uses sigma 1/3; brightness multiplies intensities by 0.5/1.6; occlusion masks 10%/25% of image area. Persistent corruption affects every frame; bursts affect scheduled frames within each window.",
    ),
    h(
      "figure",
      { className: "gpu-ranking" },
      rawRows.map((r) =>
        h(
          "div",
          { className: "gpu-ranking-row", key: r.condition },
          h("span", null, r.condition.replace(/_/g, " ")),
          h(
            "div",
            { className: "gpu-ranking-track", "aria-hidden": true },
            h("span", { style: { width: `${100 * r.auroc}%` } }),
          ),
          h("strong", null, percent(r.auroc)),
        ),
      ),
      h(
        "figcaption",
        null,
        `Raw scores / ${schedule === "persistent" ? "persistent corruption" : "short bursts"}. The vertical marker is 50% AUROC. These are artificial stress tests, not new independent recordings.`,
      ),
    ),
    h("h3", null, "Inspect every tested condition and decision rule"),
    h(
      "div",
      { className: "gpu-controls" },
      h(
        "label",
        null,
        "Final-model policy ",
        h(
          "select",
          {
            value: policy,
            onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
              setPolicy(e.target.value),
          },
          h("option", { value: "source_v1" }, "Original source thresholds"),
          h(
            "option",
            { value: "v3_normal_validation" },
            "Target-normal candidate",
          ),
        ),
      ),
      h(
        "label",
        null,
        "Final-model schedule ",
        h(
          "select",
          {
            value: schedule,
            onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
              setSchedule(e.target.value),
          },
          h("option", { value: "persistent" }, "Persistent"),
          h("option", { value: "burst" }, "Short bursts"),
        ),
      ),
      h(
        "label",
        null,
        "Final-model smoothing ",
        h(
          "select",
          {
            value: rule,
            onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
              setRule(e.target.value),
          },
          rules.map((r) =>
            h("option", { value: ruleKey(r), key: ruleKey(r) }, ruleLabel(r)),
          ),
        ),
      ),
    ),
    h(EvidenceTable, {
      headers: [
        "Condition",
        "AUROC",
        "HALT recall",
        "Normal-frame false HALTs",
        "HALT F1",
        "False episodes",
      ],
      rows: rows.map((r) => [
        r.condition,
        percent(r.auroc),
        percent(r.halt_frame_recall),
        `${(100 * r.halt_frame_false_positive_rate).toFixed(2)}%`,
        percent(r.halt_f1),
        r.false_halt_episodes,
      ]),
    }),
    h(
      "p",
      { className: "note" },
      "All 340 metric rows were independently recomputed from saved scores: two policies, ten scoring rules, clean frames and eight corruptions under two schedules. Selection here only changes the display; it does not tune or deploy a policy. Recall and false-alarm columns refer specifically to HALT.",
    ),
    h(
      "details",
      null,
      h("summary", null, "Numerical compatibility and evaluation limits"),
      h(
        "p",
        null,
        `The strict CPU/GPU tolerance failed for one of 2,700 frames (maximum score difference ${data.parity.max_abs_difference.toFixed(6)}). Reviewed compatibility was accepted after investigation, with ${data.parity.decision_changes.caution} Caution and ${data.parity.decision_changes.halt} HALT decisions changed. Original scores and the strict failure are preserved; the compatibility limits were introduced after diagnosis.`,
      ),
      h(
        "p",
        null,
        "These previously inspected windows are a retrospective cross-release stress test. They do not replace the main v1 benchmark or establish independent robot safety. Source thresholds already trigger HALT before five of the six hazard onsets, so onset coverage alone is misleading.",
      ),
    ),
  );
}

function OtherStudies(props: { kind: string; data: StudyData }) {
  const [schedule, setSchedule] = useState("persistent");
  const d = props.data;
  if (props.kind === "transfer")
    return h(
      "section",
      { className: "study-content" },
      h(
        "article",
        { className: "card" },

        h("h2", null, "Does learning one corridor transfer?"),
        h(
          "p",
          null,
          "Models fit normal Corridors images; thresholds come from 200 source validation images. Evaluate the same two methods on 719 Corridors, 241 Factory and 2,284 Tunnel frames. This smaller study is not the 17,971-frame resolution comparison.",
        ),
        h(EvidenceTable, {
          headers: [
            "Scene",
            "Model",
            "Frames",
            "AUROC",
            "Recall",
            "False alarms",
          ],
          rows: d.transfer.map((r) => [
            r.scenario,
            r.method,
            r.frames,
            percent(r.auroc),
            percent(r.recall),
            percent(r.false_positive_rate),
          ]),
        }),
        h(
          "p",
          { className: "callout" },
          "Both methods flag 100% of normal Factory and Tunnel test frames at the source threshold. High recall here does not mean useful detection: the system also alarms on every normal frame.",
        ),
        h("h3", null, "What needs to improve"),
        h(
          "p",
          null,
          "Target-normal calibration is the next research need. Target test labels must not select thresholds. No target-calibrated improvement or unseen-environment reliability is claimed.",
        ),
      ),
    );
  const conditionRows = d.robustness.filter(
    (r) => r.schedule === schedule || r.condition === "clean",
  );
  return h(
    "section",
    { className: "study-content" },
    d.final_evaluation?.gpu
      ? h(FinalGpuFindings, { data: d.final_evaluation.gpu })
      : null,
    h(
      "article",
      { className: "card" },

      h("h2", null, "Earlier-model temporal study"),
      h(
        "p",
        null,
        "Historical results from the earlier checkpoint, not the final 2,400-image model. 18 selected windows, 2,700 frames and six hazard onsets. Persistence requires sustained evidence before changing the flag. Calibration uses folds, but previously examined windows are not independent recordings.",
      ),
      h(EvidenceTable, {
        headers: [
          "Policy",
          "HALT recall",
          "False-alarm frames",
          "F1",
          "False episodes",
          "Onsets detected",
        ],
        rows: d.temporal.map((r) => [
          r.rule === "calibrated_fsm" ? "Persistence FSM" : "Threshold only",
          percent(r.halt_recall),
          percent(r.frame_false_positive_rate),
          percent(r.halt_f1),
          r.false_halt_episodes,
          r.detected_onsets + " / " + r.onsets,
        ]),
      }),
      h(
        "p",
        { className: "callout" },
        "Persistence reduces false episodes from 15 to 3 (80% fewer), but HALT recall falls from 69.33% to 66.33%. All six onsets are detected; that small sample does not establish safety.",
      ),
      h(
        "details",
        null,
        h("summary", null, "Detection delay by evaluation fold"),
        h(EvidenceTable, {
          headers: ["Fold", "Rule", "Median delay (frames)"],
          rows: d.delays.map((r) => [r.test_fold, r.rule, r.median_halt_delay]),
        }),
        h(
          "p",
          { className: "note" },
          "Fold medians are shown separately; they cannot be averaged into a pooled median.",
        ),
      ),
    ),
    h(
      "article",
      { className: "card" },
      h("h2", null, "Earlier-model corruption comparison"),
      h(
        "p",
        null,
        "Raw scores versus a fixed five-frame mean. This exploratory comparison uses its original policy, distinct from the calibrated persistence study above. All tested conditions are shown, not just favourable examples.",
      ),
      h(
        "label",
        null,
        "Corruption schedule ",
        h(
          "select",
          {
            value: schedule,
            onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
              setSchedule(e.target.value),
          },
          h("option", { value: "persistent" }, "Persistent"),
          h("option", { value: "burst" }, "Short bursts"),
        ),
      ),
      h(EvidenceTable, {
        headers: ["Condition", "Scoring", "AUROC", "Recall", "False alarms"],
        rows: conditionRows.map((r) => [
          r.condition,
          r.method === "raw" ? "Raw" : "Mean of 5",
          percent(r.auroc),
          percent(r.recall),
          percent(r.false_positive_rate),
        ]),
      }),
      h(
        "p",
        { className: "note" },
        "Artificial corruptions stress the existing images; they do not create an independent dataset or validate real-world fault rates.",
      ),
    ),
  );
}

function MatchedRelease(props: { data: V3Study }) {
  const d = props.data;
  const candidates = d.rows.filter(
    (r) => r.model !== "patchcore512" && r.rule === "val99",
  );
  const baseline = d.rows.find(
    (r) => r.model === "patchcore512" && r.rule === "val95",
  )!;
  const avg = (key: "auroc" | "recall" | "false_positive_rate") =>
    candidates.reduce((a, r) => a + r[key], 0) / candidates.length;
  return h(
    "section",
    { className: "study-content" },
    h(
      "article",
      { className: "card" },

      h("h2", null, "More hazards detected on matched v3.1 data"),
      h(
        "p",
        null,
        "All four memories were refitted on the same 600 normal v3.1 images. 2,801 normal validation images set the thresholds; 5,341 stratified test images (1,200 normal / 4,141 hazardous) measure outcomes. Three exact duplicate test images were excluded.",
      ),
      h(
        "div",
        { className: "confusion-grid" },
        h(
          "div",
          null,
          h("span", null, "PatchCore p95 recall"),
          h("strong", null, percent(baseline.recall)),
        ),
        h(
          "div",
          null,
          h("span", null, "DINO p99 mean recall"),
          h("strong", null, percent(avg("recall"))),
        ),
        h(
          "div",
          null,
          h("span", null, "PatchCore false alarms"),
          h("strong", null, percent(baseline.false_positive_rate)),
        ),
        h(
          "div",
          null,
          h("span", null, "DINO mean false alarms"),
          h("strong", null, percent(avg("false_positive_rate"))),
        ),
      ),
      h(
        "p",
        { className: "callout" },
        "Primary criterion NOT met: improvement required all three seeds to have no higher false-alarm rate. Two pass; seed 0 produces 74 false alarms versus PatchCore's 73. The three-seed mean improves recall and false-alarm rate, but the mean cannot replace the predefined all-seeds requirement.",
      ),
      h(EvidenceTable, {
        headers: [
          "Model",
          "Policy",
          "AUROC",
          "Recall",
          "False alarms",
          "F1",
          "TP / FP / FN / TN",
        ],
        rows: d.rows.map((r) => [
          r.model,
          r.rule,
          percent(r.auroc),
          percent(r.recall),
          percent(r.false_positive_rate),
          percent(r.f1),
          [r.tp, r.fp, r.fn, r.tn].join(" / "),
        ]),
      }),
      h("h3", null, "What this establishes"),
      h(
        "p",
        null,
        "Unlike the rejected cross-release calibration attempt, fitting, validation and testing now use v3.1 throughout. DINOv2 improves ranking and detection in this matched retrospective comparison. Both fixed policies are reported for every model; no test-selected winner is deployed.",
      ),
      h(
        "details",
        null,
        h("summary", null, "Evaluation limits"),
        h(
          "ul",
          null,
          d.limitations.map((t) => h("li", { key: t }, t)),
        ),
      ),
      h(
        "p",
        { className: "note" },
        "These results use a separate research model. Live inspection uses the original corridor release.",
      ),
    ),
  );
}

function EvaluationFindings({ data }: { data: EvaluationReview }) {
  const [metric, setMetric] = useState("auroc");
  const labels: Record<string, string> = {
    auroc: "AUROC",
    recall: "Recall",
    false_positive_rate: "False-positive rate",
    f1: "F1",
  };
  const selected = data.intervals.map((g) => ({
    block: g.block_size,
    ...g.rows.find((r) => r.metric === metric)!,
  }));
  const low = Math.min(0, ...selected.map((r) => r.lower)) - 0.01;
  const high = Math.max(0, ...selected.map((r) => r.upper)) + 0.01;
  const x = (n: number) => 140 + ((n - low) / (high - low)) * 450;
  const pp = (n: number) => (n >= 0 ? "+" : "") + (100 * n).toFixed(2) + " pp";
  return h(
    "article",
    { className: "card evaluation-review" },
    h("h2", null, "How strong is the improvement?"),
    h("h3", null, "Published robot benchmark"),
    h(EvidenceTable, {
      headers: ["Method", "Image AUROC"],
      rows: [
        ["Published S8 autoencoder", percent(data.robot.published_s8_auroc)],
        ["Our adapted autoencoder", percent(data.robot.adapted_ae_auroc)],
        ["Our deployed PatchCore / 2,400", percent(data.robot.deployed_auroc)],
      ],
    }),
    h(
      "p",
      { className: "note" },
      data.robot.metric + ". " + data.robot.comparability,
    ),
    h(
      "a",
      { href: data.robot.source, target: "_blank", rel: "noopener noreferrer" },
      data.robot.table,
    ),
    h("h3", null, "Paired improvement: 600 to 2,400 training images"),
    h(
      "p",
      null,
      "Same 17,971 test frames, 512px input and memory budget; unchanged normal-validation thresholds. Each interval uses 2,000 paired resamples of ordered frame blocks. Larger blocks test sensitivity to dependence between neighbouring released frame IDs.",
    ),
    h(
      "label",
      null,
      "Improvement metric ",
      h(
        "select",
        {
          value: metric,
          onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
            setMetric(e.target.value),
        },
        Object.entries(labels).map(([v, label]) =>
          h("option", { key: v, value: v }, label),
        ),
      ),
    ),
    h(
      "svg",
      {
        viewBox: "0 0 640 205",
        role: "img",
        "aria-label":
          labels[metric] + " difference and 95% block-resampling intervals",
        style: {
          display: "block",
          width: "100%",
          maxWidth: "800px",
          marginTop: "16px",
        },
      },
      h("line", {
        x1: x(0),
        x2: x(0),
        y1: 20,
        y2: 150,
        stroke: "#94a3b8",
        strokeDasharray: "4 4",
      }),
      ...selected.map((r, i) =>
        h(
          "g",
          { key: r.block },
          h(
            "text",
            { x: 5, y: 42 + i * 42, fill: "currentColor", fontSize: 13 },
            r.block + "-frame blocks",
          ),
          h("line", {
            x1: x(r.lower),
            x2: x(r.upper),
            y1: 38 + i * 42,
            y2: 38 + i * 42,
            stroke: metric === "false_positive_rate" ? "#ea580c" : "#0d9488",
            strokeWidth: 5,
          }),
          h("circle", {
            cx: x(r.difference),
            cy: 38 + i * 42,
            r: 6,
            fill: "currentColor",
          }),
        ),
      ),
      ...[low, 0, high].map((n, i) =>
        h(
          "text",
          {
            key: i,
            x: x(n),
            y: 175,
            textAnchor: "middle",
            fill: "currentColor",
            fontSize: 12,
          },
          pp(n),
        ),
      ),
      h(
        "text",
        {
          x: 330,
          y: 200,
          textAnchor: "middle",
          fill: "currentColor",
          fontSize: 12,
        },
        "Difference in percentage points; false-positive increases are a cost",
      ),
    ),
    h(EvidenceTable, {
      headers: ["Block size", "Observed change", "95% resampling interval"],
      rows: selected.map((r) => [
        String(r.block),
        pp(r.difference),
        pp(r.lower) + " to " + pp(r.upper),
      ]),
    }),
    h(
      "p",
      { className: "note" },
      data.intervals[0].scope +
        ". These intervals do not establish generalisation to new recordings. Positive recall and F1 gains come with more false alarms.",
    ),
    h("h3", null, "Where do remaining misses occur?"),
    h(EvidenceTable, {
      headers: [
        "Original annotation group",
        "Hazard frames",
        "600-image recall",
        "2,400-image recall",
        "Remaining misses",
      ],
      rows: data.difficulty.map((r) => [
        "Code " + r.code,
        String(r.frames),
        percent(r.baseline_recall),
        percent(r.candidate_recall),
        String(r.frames - r.candidate_detected),
      ]),
    }),
    h(
      "p",
      { className: "note" },
      data.difficulty_note +
        " Groups are descriptive, not new training or threshold-selection data.",
    ),
  );
}

function DeployedTemporalFindings({
  data,
  review,
}: {
  data: DeployedTemporal;
  review?: FinalEvaluation;
}) {
  return h(
    "article",
    { className: "card deployed-temporal" },
    h("h2", null, "Does the deployed policy transfer to sequence data?"),
    review
      ? h(
          "p",
          { className: "note" },
          "Final-model CPU frame pipeline: median " +
            (review.runtime.timings.frame_pipeline_ms.p50 / 1000).toFixed(2) +
            " s; p95 " +
            (review.runtime.timings.frame_pipeline_ms.p95 / 1000).toFixed(2) +
            " s across " +
            review.runtime.samples +
            " normal validation images. Includes model inference, heatmap and decision processing; excludes HTTP upload. Not real-time robot control.",
        )
      : null,

    h(
      "p",
      null,
      data.frames.toLocaleString() +
        " frames in " +
        data.windows +
        " existing windows. Same deployed 2,400-image model and unchanged v1 thresholds; v3.1 sequence data. No additional fitting or threshold tuning.",
    ),
    h(EvidenceTable, {
      headers: [
        "Temporal rule",
        "HALT recall",
        "Normal frames falsely halted",
        "HALT F1",
        "False HALT episodes",
      ],
      rows: data.rows.map((r) => [
        r.method === "raw"
          ? "Raw (live default)"
          : r.method === "ema"
            ? "EMA / alpha " + r.alpha
            : r.method + " / " + r.window + " frames",
        percent(r.halt_frame_recall),
        percent(r.halt_frame_false_positive_rate),
        percent(r.halt_f1),
        String(r.false_halt_episodes),
      ]),
    }),
    review
      ? h(
          "section",
          { className: "final-calibration" },
          h("h3", null, "Retrospective HALT-F1 calibration: not adopted"),
          h(EvidenceTable, {
            headers: [
              "Policy",
              "Recall",
              "False-positive rate",
              "F1",
              "TP / FP / FN / TN",
            ],
            rows: review.policies.map((r) => [
              r.rule,
              percent(r.recall),
              percent(r.false_positive_rate),
              percent(r.f1),
              [r.tp, r.fp, r.fn, r.tn].join(" / "),
            ]),
          }),
          h("p", { className: "note" }, review.calibration_scope),
          h(
            "p",
            { className: "callout" },
            review.gpu_status +
              " Open Video and camera changes for the completed GPU comparison and all corruption conditions.",
          ),
        )
      : null,
    h("p", { className: "note" }, data.interpretation),
    h(
      "p",
      { className: "note" },
      data.scope +
        ". Sampled-frame delays are not seconds or measured robot stopping times.",
    ),
  );
}

function ConfirmationFindings({
  data,
  study,
}: {
  data: ConfirmationData;
  study: string;
}) {
  const [schedule, setSchedule] = useState("persistent");
  const [ceiling, setCeiling] = useState(0.05);
  const [rule, setRule] = useState("raw/1/1");
  const percent = (n: number) => (n * 100).toFixed(2) + "%";
  const key = (r: ConfirmationRow) => `${r.method}/${r.window}/${r.alpha}`;
  if (study === "corridors") {
    const means = [600, 2400].map((budget) => {
      const rows = data.seed_rows.filter((r) => r.training_images === budget);
      const avg = (metric: "auroc" | "recall" | "false_positive_rate" | "f1") =>
        percent(rows.reduce((sum, r) => sum + r[metric], 0) / rows.length);
      return [
        budget,
        avg("auroc"),
        avg("recall"),
        avg("false_positive_rate"),
        avg("f1"),
      ];
    });
    return h(
      "article",
      { className: "card confirmation-seeds" },
      h("h2", null, "Did more training images help in all three runs?"),
      h(
        "p",
        null,
        "Confirmed across all three coreset seeds: 600 versus 2,400 normal training images, the same 17,971 v1 test frames and a fixed 6,144-vector memory bank. Each run uses its own normal-validation p95 threshold.",
      ),
      h(EvidenceTable, {
        headers: [
          "Training images",
          "Mean AUROC",
          "Mean recall",
          "Mean false-positive rate",
          "Mean F1",
        ],
        rows: means,
      }),
      h(
        "p",
        { className: "note" },
        "All three comparisons pass the planned gain/cost criteria. Higher recall comes with more false alarms. Seed 0 reuses the original measured run; seeds 1 and 2 are additional runs. " +
          data.seed_comparison.limitation,
      ),
      h(
        "section",
        { className: "seed-alarm-budget" },
        h("h3", null, "Is the gain only due to more false alarms?"),
        h(
          "p",
          null,
          "Compare the best observed recall under identical false-alarm ceilings. This secondary retrospective ROC analysis uses test labels; it is not threshold calibration or a deployable policy.",
        ),
        h(
          "label",
          null,
          "Seed comparison false-alarm ceiling ",
          h(
            "select",
            {
              value: ceiling,
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                setCeiling(Number(e.target.value)),
            },
            [0.01, 0.05, 0.1].map((v) =>
              h("option", { key: v, value: v }, `${v * 100}%`),
            ),
          ),
        ),
        h(EvidenceTable, {
          headers: [
            "Seed",
            "Training images",
            "Hazards detected",
            "False alarms",
            "Recall",
            "Standardized partial AUROC (0-5% FPR)",
          ],
          rows: data.alarm_budgets.map((r) => {
            const point = r.points.find(
              (p) => p.false_alarm_ceiling === ceiling,
            )!;
            return [
              r.seed,
              r.training_images,
              point.tp,
              point.fp,
              percent(point.recall),
              r.standardized_partial_auroc05.toFixed(4),
            ];
          }),
        }),
        h(
          "p",
          { className: "note" },
          "At the 5% ceiling, the expanded model detects 394, 551 and 387 additional hazard frames across seeds 0, 1 and 2, respectively, with no more false alarms. All runs use the same 8,380 hazard and 9,591 normal frames. Tied scores are kept together; actual false-alarm counts can differ slightly. Partial AUROC measures low-false-alarm ranking and does not change with this selector.",
        ),
      ),
      h(
        "details",
        null,
        h("summary", null, "Inspect every seed and hazard group"),
        h(EvidenceTable, {
          headers: [
            "Seed",
            "Training images",
            "AUROC",
            "Recall",
            "False-positive rate",
            "F1",
          ],
          rows: data.seed_rows.map((r) => [
            r.seed,
            r.training_images,
            percent(r.auroc),
            percent(r.recall),
            percent(r.false_positive_rate),
            percent(r.f1),
          ]),
        }),
        h(
          "p",
          { className: "note" },
          "Class numbers follow the original v1 annotations. Each class is compared with the same normal frames; class false alarms must not be added together.",
        ),
        h(EvidenceTable, {
          headers: [
            "Seed",
            "Training images",
            "Hazard class",
            "Detected",
            "Missed",
            "Recall",
          ],
          rows: data.per_class.map((r) => [
            r.seed,
            r.training_images,
            r.label,
            r.tp,
            r.fn,
            percent(r.recall),
          ]),
        }),
      ),
      h(
        "p",
        { className: "note" },
        "Previously inspected data and fixed training subsets: repeated coreset seeds are not an independent test set. The live model remains the recovered 2,400-image v1 checkpoint.",
      ),
    );
  }
  if (study !== "temporal") return null;
  const rules = data.temporal_rows.filter((r) => r.model === "matched");
  const selected = data.robustness_rows.filter(
    (r) =>
      key(r) === rule && (r.schedule === schedule || r.condition === "clean"),
  );
  const delta = data.robustness.mean_persistent_delta;
  return h(
    "article",
    { className: "card confirmation-temporal" },
    h("h2", null, "How did smoothing affect video warnings?"),
    h(
      "p",
      null,
      "600 v3.1 normal fitting images, 2,801 normal calibration images and 2,700 frames from the existing 18 sequence windows. This is a separate model and study from the deployed v1 detector.",
    ),
    h(EvidenceTable, {
      headers: [
        "Rule",
        "False-HALT episodes",
        "Hazard frame recall",
        "Normal frame false-HALT rate",
        "Onset coverage",
        "Median delay (sampled frames)",
      ],
      rows: [data.temporal.raw, data.temporal.candidate].map((r, i) => [
        i ? "Median 5" : "Raw",
        r.false_halt_episodes,
        percent(r.halt_frame_recall),
        percent(r.halt_frame_false_positive_rate),
        percent(r.halt_detect),
        r.median_halt_delay ?? "Unavailable",
      ]),
    }),
    h(
      "p",
      { className: "note" },
      "Median 5 passes the planned criterion: 17 to 5 false-HALT episodes, all six onsets still detected, five fewer hazard frames detected and a median delay of two sampled frames. Six onsets do not establish deployment reliability; delays are not seconds or robot stopping time.",
    ),
    h(
      "details",
      null,
      h(
        "summary",
        null,
        "Compare all temporal rules and the source-data control",
      ),
      h(
        "p",
        { className: "note" },
        "source600: original-v1 memory with v3.1 calibration; matched: v3.1 memory; augmented: v3.1 memory with normal-image augmentation. Each model uses its own normal-validation thresholds.",
      ),
      h(EvidenceTable, {
        headers: [
          "Model",
          "Rule / window / alpha",
          "AUROC",
          "Recall",
          "False-HALT rate",
          "False-HALT episodes",
        ],
        rows: data.temporal_rows.map((r) => [
          r.model,
          key(r),
          percent(r.auroc),
          percent(r.halt_frame_recall),
          percent(r.halt_frame_false_positive_rate),
          r.false_halt_episodes,
        ]),
      }),
    ),
    h(
      "h3",
      null,
      "Augmentation: an improvement with an unacceptable recall cost",
    ),
    h(
      "p",
      null,
      `Not accepted for deployment. Across the six primary persistent blur/illumination conditions, mean AUROC changes by ${(delta.auroc * 100).toFixed(2)} percentage points, recall by ${(delta.halt_frame_recall * 100).toFixed(2)} points and false-HALT rate by ${(delta.halt_frame_false_positive_rate * 100).toFixed(2)} points. The recall loss exceeds the planned two-point limit.`,
    ),
    h(
      "p",
      { className: "note" },
      "The candidate uses the same normal source images, feature-candidate count and 6,144-vector memory budget. Occlusion remains visible below but was excluded from the primary criterion because it can hide the labelled hazard. Median smoothing of the augmented model also misses one of six onsets.",
    ),
    h(
      "label",
      null,
      "Confirmation corruption schedule ",
      h(
        "select",
        { value: schedule, onChange: (e: any) => setSchedule(e.target.value) },
        h("option", { value: "persistent" }, "Persistent"),
        h("option", { value: "burst" }, "Burst"),
      ),
    ),
    h(
      "label",
      null,
      "Confirmation scoring rule ",
      h(
        "select",
        { value: rule, onChange: (e: any) => setRule(e.target.value) },
        rules.map((r) => h("option", { key: key(r), value: key(r) }, key(r))),
      ),
    ),
    h(EvidenceTable, {
      headers: [
        "Condition",
        "Model",
        "AUROC",
        "Recall",
        "False-HALT rate",
        "F1",
      ],
      rows: selected.map((r) => [
        r.condition,
        r.model,
        percent(r.auroc),
        percent(r.halt_frame_recall),
        percent(r.halt_frame_false_positive_rate),
        percent(r.halt_f1),
      ]),
    }),
    h(
      "p",
      { className: "note" },
      "All 340 robustness rows were recomputed from saved scores. These retrospective experiments do not establish independent recording-level generalisation. No candidate was automatically deployed.",
    ),
  );
}

function ResultsOverview({ data }: { data: ConfirmationData }) {
  const mean = (
    count: number,
    metric: "recall" | "false_positive_rate" | "f1",
  ) => {
    const rows = data.seed_rows.filter((r) => r.training_images === count);
    return rows.reduce((sum, r) => sum + r[metric], 0) / rows.length;
  };
  const compare = (
    title: string,
    metric: "recall" | "false_positive_rate" | "f1",
  ) =>
    h(
      "div",
      { className: "overview-measure", key: metric },
      h("h3", null, title),
      [600, 2400].map((count) =>
        h(
          "div",
          { className: "overview-bar", key: count },
          h("span", null, `${count.toLocaleString()} images`),
          h(
            "span",
            { className: "overview-track", "aria-hidden": true },
            h("span", {
              style: { width: `${mean(count, metric) * 100}%` },
              className: count === 2400 ? "expanded" : "baseline",
            }),
          ),
          h("strong", null, `${(mean(count, metric) * 100).toFixed(2)}%`),
        ),
      ),
    );
  return h(
    "section",
    { className: "card results-overview", "aria-label": "Results at a glance" },
    h("h2", null, "Key findings"),
    h(
      "p",
      null,
      "Learning from more clear corridors helped PatchCore find more hazards. It also raised more false alarms.",
    ),
    h(
      "div",
      { className: "overview-grid" },
      h(
        "div",
        null,
        h("h3", null, "Corridor training size"),
        compare("Hazards detected (recall)", "recall"),
        compare("False alarm rate", "false_positive_rate"),
        compare("F1 score", "f1"),
        h(
          "p",
          { className: "note" },
          "Three runs on the same 17,971 test images. Both models stored 6,144 visual patterns.",
        ),
      ),
      h(
        "div",
        null,

        h(
          "h3",
          null,
          `${data.temporal.raw.false_halt_episodes} to ${data.temporal.candidate.false_halt_episodes} false stop alerts`,
        ),
        h(
          "p",
          null,
          `In a separate video study (v3.1), combining five recent scores still detected all six hazard starts. The share of hazard frames detected fell from ${(data.temporal.raw.halt_frame_recall * 100).toFixed(2)}% to ${(data.temporal.candidate.halt_frame_recall * 100).toFixed(2)}%. The typical warning arrived after ${data.temporal.candidate.median_halt_delay} sampled frames.`,
        ),
        h(
          "p",
          { className: "note" },
          "Each continuous false alert counted once across 18 video segments.",
        ),

        h("h3", null, "Small carpet defects"),
        h(
          "p",
          null,
          "The model flagged 33 of 34 images with small defects. In only 22 did the heatmap peak fall inside the defect.",
        ),
      ),
    ),
    h(
      "details",
      { className: "metric-guide" },
      h("summary", null, "What do the metrics mean?"),
      h(EvidenceTable, {
        headers: ["Measure", "Plain-language meaning", "How to read it"],
        rows: [
          [
            "Recall",
            "Of the real anomalies, how many were detected?",
            "Higher is better; read alongside false alarms.",
          ],
          [
            "False-positive rate",
            "Of the normal images, how many were wrongly flagged?",
            "Lower is better; its denominator is normal images.",
          ],
          [
            "Precision",
            "Of the flagged images, how many really were anomalies?",
            "Higher is better; depends on how common anomalies are.",
          ],
          [
            "F1",
            "One score balancing precision and recall.",
            "Higher is better, but does not show all error costs.",
          ],
          [
            "AUROC",
            "How well scores rank anomalies above normal images across thresholds.",
            "0.5 is chance ranking; 1.0 is perfect ranking. It is not accuracy.",
          ],
          [
            "Average precision",
            "How well ranked alerts retain precision as more anomalies are detected.",
            "Higher is better; compare on the same test population.",
          ],
          [
            "Pixel AUROC / AUPRO",
            "Pixel ranking / overlap with annotated defect regions.",
            "Higher is better; AUPRO comparisons need the same false-positive limit.",
          ],
          [
            "IoU",
            "Overlap between predicted and annotated defect areas, divided by their union.",
            "Higher is better; broad heatmaps can have poor IoU.",
          ],
          [
            "Onset coverage / delay",
            "How many hazard beginnings are detected, and how many sampled frames it takes.",
            "Report missed onsets as well as delay; frames are not seconds.",
          ],
          [
            "Anomaly score",
            "Distance from the model's learned normal appearance.",
            "Not a probability; scores from different models cannot be directly compared.",
          ],
        ],
      }),
    ),
    h(
      "p",
      { className: "note" },
      "Live inspection uses the 2,400-image corridor model. Its individual results can differ from the three-run averages above.",
    ),
  );
}

function Findings() {
  const [study, setStudy] = useState("corridors");
  const [data, setData] = useState<StudyData | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    fetch("/static/findings.json")
      .then((r) => {
        if (!r.ok) throw new Error("Study evidence unavailable");
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(String(e)));
  }, []);
  const options = [
    ["corridors", "Corridors", "17,971 images (v1)"],
    ["v3", "Robot study (v3.1)", "Separate release / 5,341 test frames"],

    ["transfer", "Factory and tunnel", "Hazards&Robots v1 / transfer subsets"],
    ["temporal", "Video and camera changes", "Selected windows / 2,700 frames"],
    ["industrial", "Industrial defects", "Bottle, cable, carpet / 350 images"],
  ];
  return h(
    "div",
    { className: "study-hub" },
    data?.confirmation ? h(ResultsOverview, { data: data.confirmation }) : null,
    h(
      "details",
      { className: "card dataset-map" },
      h("summary", null, "Which datasets and models are being compared?"),
      h(
        "p",
        null,
        "Each row uses a different set of test images. Compare models within the same row.",
      ),
      h(EvidenceTable, {
        headers: [
          "Evaluation population",
          "Autoencoder",
          "PatchCore WRN50",
          "DINOv2 memory",
          "CLIP feature baseline",
        ],
        rows: [
          [
            "Robot v1 / 17,971 test identities",
            "Adapted baseline",
            "256/512 px; 600 / 1,200 / 2,400 normals",
            "3 seeds",
            "Not in this full test",
          ],
          [
            "Robot v3.1 / 5,341 test images",
            "Not evaluated",
            "512 px",
            "3 seeds",
            "Not evaluated",
          ],
          [
            "Robot v1 / transfer subsets",
            "Not in this study",
            "Evaluated",
            "Not evaluated",
            "Evaluated",
          ],
          [
            "MVTec / bottle, cable, carpet",
            "Not evaluated",
            "Separate model per category",
            "Not evaluated",
            "Not evaluated",
          ],
        ],
      }),
      h(
        "p",
        { className: "note" },
        "Video smoothing combines recent scores. The industrial study uses a separate PatchCore model for each product.",
      ),
    ),
    h(
      "nav",
      { className: "study-nav", "aria-label": "Evaluation studies" },
      options.map(([id, title, sub]) =>
        h(
          "button",
          {
            key: id,
            "aria-pressed": study === id,
            onClick: () => setStudy(id),
          },
          h("strong", null, title),
          h("small", null, sub),
        ),
      ),
    ),
    h(
      "div",
      { className: "dataset-guide" },
      h(
        "strong",
        null,
        study === "industrial"
          ? "Dataset: MVTec AD / industrial objects and textures"
          : "Dataset: Hazards&Robots / robot-camera scenes",
      ),
      h(
        "p",
        null,
        study === "industrial"
          ? "Each category has its own model. We tested 83 bottle images, 150 cable images and 117 carpet images. The marked defect areas let us check where the model focused."
          : study === "v3"
            ? "Both models learned and were tested on version 3.1. DINOv2 detected more hazards on average, but one of its three runs raised more false alarms than PatchCore."
            : study === "corridors"
              ? "We compared 600, 1,200 and 2,400 normal training images. We used 2,040 separate normal images to set alert thresholds and tested every model on the same 17,971 frames."
              : study === "transfer"
                ? "The models learned from corridors. In the factory and tunnel tests, both flagged every normal image at the original thresholds."
                : "We tested how blur, lighting changes and blocked views affect warnings across 2,700 video frames. The results below distinguish the original corridor model from the model trained on version 3.1.",
      ),
    ),
    data?.confirmation
      ? h(ConfirmationFindings, { data: data.confirmation, study })
      : null,
    error
      ? h("p", { role: "alert" }, error)
      : study === "v3"
        ? data?.consistent_release
          ? h(MatchedRelease, { data: data.consistent_release })
          : h("p", { role: "status" }, "Loading matched-release evidence...")
        : study === "corridors"
          ? h(CorridorFindings)
          : study === "industrial"
            ? h(
                "section",
                { className: "study-content" },
                h(IndustrialFindings),
              )
            : data
              ? h(OtherStudies, { kind: study, data })
              : h("p", { role: "status" }, "Loading study evidence..."),
  );
}

function CorridorFindings() {
  const [data, setData] = useState<FindingsData | null>(null);
  const [error, setError] = useState("");
  const [metric, setMetric] = useState<Metric>("recall");
  const [hazard, setHazard] = useState("Human");
  useEffect(() => {
    fetch("/static/findings.json")
      .then((r) => {
        if (!r.ok) throw new Error("Findings unavailable");
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(String(e)));
  }, []);
  if (error)
    return h("section", { className: "research-shell", role: "alert" }, error);
  if (!data)
    return h(
      "section",
      { className: "research-shell", role: "status" },
      "Loading verified findings...",
    );
  const low = data.models[0],
    pc = data.models[1],
    dino = data.models[2],
    higher = data.models[3];
  const chosen = data.classes.find((c) => c.name === hazard)!;
  const titles: Record<Metric, string> = {
    auroc: "Ranking quality (AUROC)",
    recall: "Hazards detected",
    false_positive_rate: "Normal frames falsely flagged",
    precision: "Precision: flagged frames that are hazardous",
    f1: "F1: precision and recall balance",
    miss_rate: "Missed-hazard rate",
    average_precision: "Average precision (PR ranking)",
  };
  const fmt = (v: number) =>
    ["auroc", "average_precision"].includes(metric) ? v.toFixed(4) : percent(v);
  const metricHelp: Record<Metric, string> = {
    auroc:
      "Higher is better. AUROC measures ranking across thresholds, not percentage accuracy.",
    recall:
      "Higher is better. Recall is the fraction of labelled hazard frames detected.",
    false_positive_rate:
      "Lower is better. Fraction of normal frames incorrectly flagged.",
    precision:
      "Higher is better. Of the frames flagged, how many were actually labelled hazardous? Depends on test prevalence.",
    f1: "Higher is better. Harmonic mean of precision and recall at the stated threshold; it does not measure true negatives.",
    miss_rate:
      "Lower is better. Fraction of labelled hazardous frames missed (1 minus recall).",
    average_precision:
      "Higher is better. Summary of the precision-recall ranking curve, not accuracy. Hazard prevalence here is 46.6%.",
  };
  const counts = pc.runs[0];
  const candidate = data.sensitivity?.find((r) => r.policy === "val90");
  return h(
    "section",
    { className: "research-shell", "aria-label": "Research findings" },
    h(
      "div",
      { className: "stat-grid" },
      h(
        "article",
        { className: "stat-card" },
        h("span", null, "Shared test frames"),
        h("strong", null, data.test_frames.toLocaleString()),
        h("small", null, "9,591 normal / 8,380 hazardous"),
      ),
      h(
        "article",
        { className: "stat-card" },
        h("span", null, "Extra hazardous frames detected"),
        h(
          "strong",
          null,
          "+" + Math.round((pc.recall - low.recall) * data.hazard_frames),
        ),
        h("small", null, "600-image controls: 512px versus 256px"),
      ),
      h(
        "article",
        { className: "stat-card" },
        h("span", null, "Fewer normal frames falsely flagged"),
        h(
          "strong",
          null,
          Math.round(
            (low.false_positive_rate - pc.false_positive_rate) *
              data.normal_frames,
          ),
        ),
        h("small", null, "Same resolution comparison; higher compute cost"),
      ),
    ),
    h(
      "article",
      { className: "card model-comparison" },
      h("h2", null, "Autoencoder results on the same test images"),
      h(
        "p",
        null,
        "The adapted autoencoder and memory methods use the same 17,971 test identities and normal-validation p95 policy. This is a system comparison: training counts, image resolution and pretraining differ.",
      ),
      h(EvidenceTable, {
        headers: [
          "Method",
          "AUROC",
          "Average precision",
          "Accuracy",
          "Recall",
          "False alarms",
          "F1",
        ],
        rows: [data.autoencoder, ...data.models].map((m) => [
          m.name,
          percent(m.auroc),
          percent(m.average_precision),
          percent(m.accuracy),
          percent(m.recall),
          percent(m.false_positive_rate),
          percent(m.f1),
        ]),
      }),
      h(
        "p",
        { className: "note" },
        data.autoencoder.scope +
          " These are our reproduced/adapted measurements, not the paper's published benchmark numbers.",
      ),
    ),
    data.evaluation_review
      ? h(EvaluationFindings, { data: data.evaluation_review })
      : null,
    data.alarm_budget
      ? h(AlarmBudgetFindings, { data: data.alarm_budget })
      : null,
    data.appearance_controls
      ? h(AppearanceFindings, {
          data: data.appearance_controls,
          growth: data.training_growth,
        })
      : null,
    data.training_growth
      ? h(GrowthFindings, { data: data.training_growth })
      : null,
    data.deployed_temporal
      ? h(DeployedTemporalFindings, {
          data: data.deployed_temporal,
          review: data.final_evaluation,
        })
      : null,
    h(ResearchScenes),
    h(
      "p",
      { className: "population-summary" },
      "The 600-image PatchCore 512px control flags " +
        Math.round(pc.recall * data.hazard_frames).toLocaleString() +
        " of " +
        data.hazard_frames.toLocaleString() +
        " hazardous frames and falsely flags " +
        Math.round(
          pc.false_positive_rate * data.normal_frames,
        ).toLocaleString() +
        " of " +
        data.normal_frames.toLocaleString() +
        " normal frames. The 2,400-image deployed model is shown in the training-growth comparison.",
    ),
    h(
      "div",
      { className: "research-grid" },
      h(
        "article",
        { className: "card" },
        h("h2", null, "Compare alert thresholds"),
        h(
          "label",
          { className: "metric-select" },
          "Show metric ",
          h(
            "select",
            {
              value: metric,
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                setMetric(e.target.value as Metric),
            },
            Object.entries(titles).map(([v, label]) =>
              h("option", { value: v, key: v }, label),
            ),
          ),
        ),
        h("p", { className: "note" }, metricHelp[metric]),
        h(
          "div",
          {
            className: "bar-chart",
            role: "img",
            "aria-label":
              titles[metric] + " comparison; exact values listed on each bar",
          },
          data.models.map((m, i) =>
            h(
              "div",
              { className: "bar-row", key: m.name },
              h(
                "div",
                { className: "bar-label" },
                h("span", null, m.name),
                h("strong", null, fmt(m[metric])),
              ),
              h(
                "div",
                { className: "bar-track" },
                h("div", {
                  className: "bar-value color-" + i,
                  style: { width: m[metric] * 100 + "%" },
                }),
              ),
              h(
                "small",
                null,
                m.policy +
                  " / " +
                  (m.seeds === 3 ? "mean of 3 seeds" : "1 seed"),
              ),
            ),
          ),
        ),
        h(
          "p",
          { className: "note" },
          "Bars share a zero-to-one scale. Switching metrics does not change any threshold or rerun a model.",
        ),
      ),
      h(
        "article",
        { className: "card insight" },

        h("h3", null, "How resolution and alert thresholds affect results"),
        h(
          "p",
          null,
          "Increasing PatchCore resolution improves both detection and false alarms in the controlled comparison. It also costs more CPU time.",
        ),
        h(
          "p",
          null,
          "DINOv2 detects " +
            percent(dino.recall) +
            " of hazards, but falsely flags " +
            percent(dino.false_positive_rate) +
            " of normal frames. Its original overall success criterion failed.",
        ),
        h(
          "p",
          null,
          "The higher validation threshold reduces false alarms to " +
            percent(higher.false_positive_rate) +
            ", while detection falls to " +
            percent(higher.recall) +
            ". This is a trade-off, not a universal win.",
        ),
        h(
          "div",
          { className: "callout" },
          "The four scenes and live demo use the recovered 2,400-image model. The resolution and DINOv2 comparisons below retain their original 600-image controls. Temporal controls remain exploratory.",
        ),
      ),
    ),
    h(
      "div",
      { className: "research-grid" },
      h(
        "article",
        { className: "card" },
        h("h2", null, "Where does each model succeed?"),
        h(
          "label",
          { className: "metric-select" },
          "Hazard category ",
          h(
            "select",
            {
              value: hazard,
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                setHazard(e.target.value),
            },
            data.classes.map((c) =>
              h("option", { key: c.name, value: c.name }, c.name),
            ),
          ),
        ),
        h(
          "div",
          { className: "class-pair" },
          h(
            "div",
            null,
            h("span", null, "PatchCore 512px"),
            h("strong", null, percent(chosen.patchcore)),
            h("small", null, "Hazard recall"),
          ),
          h(
            "div",
            null,
            h("span", null, "DINOv2 / 3-seed mean"),
            h("strong", null, percent(chosen.dino)),
            h(
              "small",
              null,
              "Seed range " +
                percent(chosen.dino_min) +
                " to " +
                percent(chosen.dino_max),
            ),
          ),
        ),
        h(
          "p",
          null,
          chosen.dino > chosen.patchcore
            ? "DINOv2 detects more of this hazard at the measured operating points."
            : "DINOv2 detects fewer of this hazard. This failure must remain part of the conclusion.",
        ),
        h(
          "p",
          { className: "note" },
          "Both use their own normal-validation 95th percentile. Their false-alarm rates differ. Category AUROC: " +
            chosen.patchcore_auroc.toFixed(4) +
            " / " +
            chosen.dino_auroc.toFixed(4) +
            " (PatchCore / DINOv2).",
        ),
      ),
      h(
        "article",
        { className: "card" },
        h("h2", null, "How to read this study"),
        h(
          "ol",
          { className: "study-steps" },
          h(
            "li",
            null,
            "Fit both feature memories using the same 600 normal training images.",
          ),
          h(
            "li",
            null,
            "Use 2,040 normal validation images to set the stated percentile thresholds.",
          ),
          h(
            "li",
            null,
            "Evaluate the same 17,971 original Corridors test frames. Report gains and losses.",
          ),
        ),
        h(
          "p",
          { className: "note" },
          "The backbones, score definitions and input sizes differ. This is a system comparison, not an isolated backbone ablation. Adjacent video frames are correlated; seed ranges are not confidence intervals.",
        ),
        h(
          "div",
          { className: "pending" },
          h("strong", null, "Study status and remaining boundaries"),
          h("p", null, data.pending),
        ),
      ),
    ),
    h(
      "article",
      { className: "card error-analysis" },
      h("h2", null, "Correct decisions and errors with 600 training images"),
      h(
        "div",
        { className: "confusion-grid" },
        [
          ["Hazards detected (TP)", counts.tp],
          ["Hazards missed (FN)", counts.fn],
          ["Normal frames falsely flagged (FP)", counts.fp],
          ["Normal frames accepted (TN)", counts.tn],
        ].map(([label, count]) =>
          h(
            "div",
            { key: String(label) },
            h("span", null, String(label)),
            h("strong", null, Number(count).toLocaleString()),
          ),
        ),
      ),
      h(
        "p",
        null,
        "Precision " +
          percent(pc.precision) +
          " / F1 " +
          pc.f1.toFixed(4) +
          " / balanced accuracy " +
          percent(pc.balanced_accuracy) +
          " / MCC " +
          pc.mcc.toFixed(4) +
          ". These use the existing validation-p95 policy.",
      ),
      h(
        "p",
        { className: "note" },
        "Balanced accuracy gives normal and hazardous classes equal weight. MCC uses all four confusion counts: +1 is perfect, 0 indicates no correlation, and -1 is complete disagreement. These frame-level metrics do not establish recording independence.",
      ),
    ),
    candidate
      ? h(
          "article",
          { className: "card sensitivity-panel" },
          h(
            "h2",
            null,
            "Same model, fewer misses: a measured threshold trade-off",
          ),
          h(
            "p",
            null,
            "A single fixed candidate uses the 90th percentile of normal validation scores. The checkpoint, dataset and test scores are unchanged. No test-label threshold search was used.",
          ),
          h(
            "div",
            { className: "table-scroll" },
            h(
              "table",
              null,
              h(
                "thead",
                null,
                h(
                  "tr",
                  null,
                  [
                    "Policy",
                    "Hazards detected",
                    "False alarms",
                    "Precision",
                    "F1",
                  ].map((t) => h("th", { key: t }, t)),
                ),
              ),
              h(
                "tbody",
                null,
                data.sensitivity!.map((r) =>
                  h(
                    "tr",
                    { key: r.policy },
                    h(
                      "td",
                      null,
                      r.policy === "val95" ? "Existing p95" : "Candidate p90",
                    ),
                    h("td", null, percent(r.recall)),
                    h("td", null, percent(r.false_positive_rate)),
                    h("td", null, percent(r.precision)),
                    h("td", null, r.f1.toFixed(4)),
                  ),
                ),
              ),
            ),
          ),
          h(
            "p",
            null,
            candidate.tp -
              counts.tp +
              " additional hazardous frames detected, with " +
              (candidate.fp - counts.fp) +
              " additional normal false alarms. Misses fall from " +
              counts.fn.toLocaleString() +
              " to " +
              candidate.fn.toLocaleString() +
              ".",
          ),
          h(
            "p",
            { className: "callout" },
            "This improves sensitivity and F1, not every metric. AUROC and average precision are unchanged because the model's ranking has not changed. This is a threshold study of the 600-image control. The deployed 2,400-image model uses its own validation thresholds.",
          ),
        )
      : null,
    h(
      "details",
      { className: "card source-details" },
      h("summary", null, "Evidence, provenance and limitations"),
      h(
        "p",
        null,
        data.scope +
          ". Recording independence is unverified. Image-level metrics do not validate robot safety or pixel-level localisation.",
      ),
      h(
        "p",
        null,
        "Values are generated from preserved result tables, not from demo uploads. Rejected cross-release calibration is preserved in the archive; it is not an improved policy.",
      ),
      h(
        "ul",
        null,
        Object.keys(data.sources).map((name) => h("li", { key: name }, name)),
      ),
      h(
        "a",
        { href: "/static/findings.json", download: "verified_findings.json" },
        "Download the displayed values and source checksums",
      ),
    ),
  );
}

function ScoreTrace(props: { frames: ClipFrame[] }) {
  const frames = props.frames;
  if (!frames.length) return null;
  const width = 600,
    height = 160,
    pad = 20;
  const max =
    Math.max(
      ...frames.map((f) =>
        Math.max(f.score, f.temporal_score, f.thresholds.halt),
      ),
      1,
    ) * 1.12;
  const y = (v: number) => height - pad - (v / max) * (height - 2 * pad);
  const points = (key: "score" | "temporal_score") =>
    frames
      .map(
        (f, i) =>
          `${pad + (i / Math.max(1, frames.length - 1)) * (width - 2 * pad)},${y(f[key])}`,
      )
      .join(" ");
  return h(
    "div",
    { className: "score-trace" },
    h("h3", null, "Score evolution"),
    h(
      "svg",
      {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label":
          "Raw and smoothed anomaly scores across analysed clip frames, with Caution and Halt thresholds",
      },
      h("line", {
        x1: pad,
        x2: width - pad,
        y1: y(0),
        y2: y(0),
        stroke: "var(--line)",
      }),
      ...(["caution", "halt"] as const).map((key) =>
        h(
          "g",
          { key },
          h("line", {
            x1: pad,
            x2: width - pad,
            y1: y(frames[0].thresholds[key]),
            y2: y(frames[0].thresholds[key]),
            stroke: key === "halt" ? "var(--red)" : "var(--amber)",
            strokeDasharray: "5 4",
          }),
          h(
            "text",
            {
              x: pad,
              y: y(frames[0].thresholds[key]) - 4,
              fontSize: 10,
              fill: "var(--muted)",
            },
            key + " " + frames[0].thresholds[key].toFixed(1),
          ),
        ),
      ),
      h("polyline", {
        points: points("score"),
        fill: "none",
        stroke: "#9c91d5",
        strokeWidth: 2,
      }),
      h("polyline", {
        points: points("temporal_score"),
        fill: "none",
        stroke: "#16847a",
        strokeWidth: 3,
      }),
    ),
    h(
      "p",
      { className: "note" },
      "Purple: raw score. Teal: smoothed score. Left to right: analysed frames in order; not a live stream. The state timeline below also includes persistence and camera-quality checks.",
    ),
  );
}

function CameraCapture({
  onCapture,
  busy,
}: {
  onCapture: (files: File[]) => Promise<void>;
  busy: boolean;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const request = useRef(0);
  const [active, setActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  useEffect(
    () => () => {
      request.current += 1;
      stream.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );
  function stop() {
    request.current += 1;
    stream.current?.getTracks().forEach((track) => track.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    setActive(false);
    setStarting(false);
  }
  async function start() {
    const token = ++request.current;
    setStarting(true);
    setError("");
    try {
      if (!navigator.mediaDevices?.getUserMedia)
        throw new Error(
          "Camera access requires localhost or HTTPS and a supported browser.",
        );
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 } },
        audio: false,
      });
      if (token !== request.current) {
        media.getTracks().forEach((track) => track.stop());
        return;
      }
      stream.current = media;
      if (video.current) {
        video.current.srcObject = media;
        await video.current.play();
      }
      if (token !== request.current) {
        media.getTracks().forEach((track) => track.stop());
        return;
      }
      setActive(true);
    } catch (e) {
      if (token === request.current) {
        stop();
        setError(
          "Camera could not start. Check browser permission and camera availability. " +
            String(e),
        );
      }
    } finally {
      if (token === request.current) setStarting(false);
    }
  }
  async function capture() {
    const source = video.current;
    if (!source?.videoWidth) {
      setError("Wait for the camera preview before capturing.");
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = source.videoWidth;
    canvas.height = source.videoHeight;
    canvas.getContext("2d")?.drawImage(source, 0, 0);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.92),
    );
    if (!blob) {
      setError("Could not capture this frame.");
      return;
    }
    setError("");
    await onCapture([
      new File([blob], "camera-" + Date.now() + ".jpg", { type: "image/jpeg" }),
    ]);
  }
  return h(
    "section",
    { className: "camera-capture", "aria-label": "Camera capture" },
    h("h3", null, "Optional camera check"),
    h(
      "p",
      null,
      "Preview your camera, then capture one frame for the selected model. This is exploratory: a webcam view may differ from the training environment. It is not continuous or real-time hazard detection.",
    ),
    h(
      "div",
      { className: "demo-toolbar" },
      h(
        "button",
        { disabled: active || starting, onClick: start },
        starting ? "Requesting camera..." : "Start camera",
      ),
      h(
        "button",
        { disabled: !active || busy, onClick: capture },
        "Capture and inspect frame",
      ),
      h(
        "button",
        { disabled: !active && !starting, onClick: stop },
        "Stop camera",
      ),
    ),
    h("video", {
      ref: video,
      autoPlay: true,
      muted: true,
      playsInline: true,
      hidden: !active,
      "aria-label": "Camera preview",
    }),
    h(
      "p",
      { role: "status", className: "note" },
      active
        ? "Camera on. Only the still image you capture is sent for analysis."
        : "Camera off. Allow camera access to capture a still image.",
    ),
    error ? h("p", { role: "alert" }, error) : null,
  );
}

interface ReplayFrame {
  case: DemoCase;
  prediction: FrameResult;
}
type Variants = Record<string, ReplayFrame>;
const sceneNames: Record<string, string> = {
  "robot-14900": "Person nearby",
  "robot-15950": "Person at middle distance",
  v15100: "Person farther away",
  "bottle-1": "Large break",
  "cable-1": "Bent wire",
  "carpet-1": "Colour defect",
};
function sceneName(c: DemoCase) {
  return sceneNames[c.id] || c.title.replace(/ \/ (\d+)$/, " #$1");
}
function App() {
  const [view, setView] = useState<"inspect" | "results">("inspect");
  const [clip, setClip] = useState<ClipResult | null>(null);
  const [selected, setSelected] = useState(0);
  const [options, setOptions] = useState<ClipOptions>({
    method: "raw",
    window: 5,
    alpha: 0.3,
    caution_frames: 1,
    halt_frames: 1,
    release_frames: 1,
    frame_step: 3,
    max_frames: 60,
  });
  function selectFrame(index: number, data = clip) {
    if (!data || index < 0 || index >= data.frames.length) return;
    setSelected(index);
    setResult(data.frames[index]);
  }
  async function analyseClip(file: File | undefined) {
    if (!file) return;
    setSaved(false);
    setBusy(true);
    setError("");
    setClip(null);
    setResult(null);
    setDemoCase(null);
    setProgress("Processing clip: " + file.name);
    try {
      const fd = new FormData();
      fd.append("file", file);
      Object.entries(options).forEach(([key, value]) =>
        fd.append(key, String(value)),
      );
      const response = await fetch("/predict/clip", {
        method: "POST",
        body: fd,
      });
      const data = await response.json();
      if (!response.ok)
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Invalid clip settings or upload",
        );
      setClip(data);
      selectFrame(0, data);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      setProgress("");
    }
  }
  function numericOption(
    key: Exclude<keyof ClipOptions, "method">,
    label: string,
    min: number,
    max: number,
    step = 1,
  ) {
    return h(
      "label",
      { key },
      label,
      h("input", {
        type: "number",
        min,
        max,
        step,
        value: options[key],
        disabled: busy,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
          setOptions({ ...options, [key]: Number(e.target.value) }),
      }),
    );
  }
  const [mock, setMock] = useState(false);
  const [liveModels, setLiveModels] = useState<LiveModel[]>([]);
  const [modelId, setModelId] = useState("");
  const [gallery, setGallery] = useState<Variants>({});
  const [saved, setSaved] = useState(false);
  const [filter, setFilter] = useState("All");
  const [reports, setReports] = useState<
    Record<
      string,
      {
        name: string;
        dataset: string;
        metrics: Record<string, string | number>;
      }
    >
  >({});
  const report = reports[modelId];
  const scenes = Object.values(gallery).map((x) => x.case);
  const [stateFilter, setStateFilter] = useState("");
  const displayed = scenes.filter(
    (c) => !stateFilter || sceneState(gallery[c.id].prediction) === stateFilter,
  );
  function sceneOrder(c: DemoCase) {
    if (c.id === "robot-16225") return 0;
    if (gallery[c.id].prediction.final_state === "CAUTION") return 1;
    if (c.annotation === 7) return 2;
    return c.truth === "Normal" ? 3 : 4;
  }
  const group = (c: DemoCase) =>
    c.tag === "Failure case" || c.id === "robot-6450"
      ? "Errors & warnings"
      : c.category;
  const groups = [
    "Corridors",
    "bottle",
    "cable",
    "carpet",
    "Errors & warnings",
  ];
  const [demoCase, setDemoCase] = useState<DemoCase | null>(null);
  const selectedModel = liveModels.find((m) => m.id === modelId);
  const canPredict = !selectedModel || selectedModel.available;
  const [result, setResult] = useState<FrameResult | null>(null);
  const [history, setHistory] = useState<RecentFrame[]>([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [opacity, setOpacity] = useState(0.55);
  const [showBox, setShowBox] = useState(true);

  useEffect(() => {
    Promise.all(
      ["presentation_replay", "scene_variants", "profile_results"].map(
        async (n) => {
          const r = await fetch("/static/" + n + ".json");
          if (!r.ok) throw Error(n + " unavailable");
          return r.json();
        },
      ),
    )
      .then(([base, extras, metrics]) => {
        setGallery({ ...base.frames, ...extras });
        setReports(metrics);
      })
      .catch((e) => setError(String(e)));
    fetch("/models")
      .then((r) => {
        if (!r.ok) throw new Error("Model catalogue unavailable");
        return r.json();
      })
      .then((data) => {
        setLiveModels(data.models);
        setMock(data.mock);
      })
      .catch((e) => setError(String(e)));
  }, []);

  async function analyse(fileList: FileList | File[] | null) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setSaved(false);
    setBusy(true);
    setError("");
    setClip(null);
    setResult(null);
    for (let i = 0; i < files.length; i++) {
      setProgress(
        "Frame " + (i + 1) + " of " + files.length + ": " + files[i].name,
      );
      try {
        const digest = Array.from(
          new Uint8Array(
            await crypto.subtle.digest("SHA-256", await files[i].arrayBuffer()),
          ),
        )
          .map((b) => b.toString(16).padStart(2, "0"))
          .join("");
        const known = scenes.find((item) => item.sha256 === digest) || null;
        const target =
          known && !known.compatible_models.includes(modelId)
            ? known.model_id
            : modelId;
        const profile = liveModels.find((item) => item.id === target);
        if (target && (!profile || !profile.available))
          throw new Error(
            "The matching model is unavailable. No substitute was used.",
          );
        setModelId(target);
        setDemoCase(known);
        const fd = new FormData();
        fd.append("file", files[i]);
        if (target) fd.append("model_id", target);
        const resp = await fetch("/predict", { method: "POST", body: fd });
        if (!resp.ok) {
          const body = await resp
            .json()
            .catch(() => ({ detail: resp.statusText }));
          throw new Error(body.detail || resp.statusText);
        }
        const data = await resp.json();
        data.name = files[i].name;
        setResult(data);
        setHistory((hs) =>
          [
            {
              name: files[i].name,
              score: data.score,
              state: data.decision_label || data.final_state,
              ms: data.latency_ms,
            },
            ...hs,
          ].slice(0, 12),
        );
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        break;
      }
    }
    setBusy(false);
    setProgress("");
  }

  async function example(file: string) {
    setSaved(false);
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/static/images/" + file);
      if (!response.ok) throw new Error("Example image unavailable");
      const blob = await response.blob();
      await analyse([new File([blob], file, { type: blob.type })]);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  const uploading = filter === "Upload photo";
  function selectSection(section: string, state = "") {
    setStateFilter(state);
    setFilter(section);
    setResult(null);
    setDemoCase(null);
    setSaved(false);
    setClip(null);
    setHistory([]);
    setError("");
    setModelId("");
  }
  function chooseDemo(item: DemoCase) {
    const target = item.model_id;
    setModelId(target);
    setDemoCase(item);
    setHistory([]);
    setError("");
    setClip(null);
    setSaved(true);
    setResult(gallery[item.id].prediction);
    requestAnimationFrame(() =>
      document
        .getElementById("inspection-stage")
        ?.scrollIntoView({ behavior: "smooth" }),
    );
  }
  const q = result && result.quality;
  return h(
    "div",
    null,
    h(
      "header",
      null,
      h("h1", null, "Visual Anomaly Detection for Robotic Perception"),
    ),
    h(
      "nav",
      { className: "view-nav", "aria-label": "Dashboard views" },
      h(
        "button",
        {
          className: view === "inspect" ? "active" : "",
          "aria-pressed": view === "inspect",
          onClick: () => setView("inspect"),
        },
        "Live inspection",
      ),
      h(
        "button",
        {
          className: view === "results" ? "active" : "",
          "aria-pressed": view === "results",
          onClick: () => setView("results"),
        },
        "Research findings",
      ),
    ),
    view === "results" ? h(Findings) : null,
    view === "inspect"
      ? h(
          "section",
          { className: "scene-library", id: "scenes" },
          h(
            "div",
            { className: "demo-toolbar" },
            ["All", ...groups].map((g) =>
              h(
                "button",
                {
                  key: g,
                  className: filter === g ? "active" : "",
                  "aria-pressed": filter === g,
                  disabled: busy,
                  onClick: () => selectSection(g),
                },
                g.charAt(0).toUpperCase() +
                  g.slice(1) +
                  " (" +
                  scenes.filter((c) => g === "All" || group(c) === g).length +
                  ")",
              ),
            ),
            h(
              "button",
              {
                disabled: busy,
                className: uploading ? "active" : "",
                "aria-pressed": uploading,
                onClick: () => selectSection("Upload photo"),
              },
              "Upload photo",
            ),
            !uploading &&
              h(
                "select",
                {
                  "aria-label": "Filter by prediction",
                  value: stateFilter,
                  disabled: busy,
                  onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                    selectSection(filter, e.target.value),
                },
                h("option", { value: "" }, "All predictions"),
                ["Normal", "Caution", "Anomalous"].map((label) => {
                  const count = scenes.filter(
                    (c) =>
                      (filter === "All" || group(c) === filter) &&
                      sceneState(gallery[c.id].prediction) === label,
                  ).length;
                  return h(
                    "option",
                    { key: label, value: label, disabled: count === 0 },
                    label + " (" + count + ")",
                  );
                }),
              ),
          ),
          groups
            .filter(
              (g) =>
                (filter === "All" || filter === g) &&
                displayed.some((c) => group(c) === g),
            )
            .map((g) =>
              h(
                "section",
                { key: g },
                h("h2", null, g.charAt(0).toUpperCase() + g.slice(1)),
                h(
                  "div",
                  { className: "scenario-grid" },
                  displayed
                    .filter((c) => group(c) === g)
                    .sort((a, b) => sceneOrder(a) - sceneOrder(b))
                    .map((c) =>
                      h(
                        "button",
                        {
                          className: "scenario-tile",
                          "aria-pressed": demoCase?.id === c.id,
                          key: c.id,
                          disabled: busy,
                          onClick: () => chooseDemo(c),
                        },
                        h("img", { src: "/static/images/" + c.file, alt: "" }),
                        h("strong", null, sceneName(c)),
                        h(
                          "small",
                          {
                            "data-state": gallery[c.id].prediction.final_state,
                          },
                          sceneState(gallery[c.id].prediction).toUpperCase() +
                            (c.category === "Corridors" &&
                            gallery[c.id].prediction.final_state === "HALT"
                              ? " / HALT"
                              : ""),
                        ),
                      ),
                    ),
                ),
              ),
            ),
        )
      : null,
    h(
      "main",
      {
        hidden: view !== "inspect" || (!uploading && !demoCase && !error),
        id: "inspection-stage",
        className: "inspection-layout",
      },
      h(
        "section",
        { className: "card live-model-picker", hidden: !uploading },
        h("h2", null, "Model and upload"),
        h(
          "p",
          { className: "note" },
          mock
            ? "Demo mode. New uploads use simulated predictions."
            : "Use a corridor model for robot images or choose the matching product for industrial inspection.",
        ),
        h(
          "label",
          null,
          "Live prediction model ",
          h(
            "select",
            {
              value: modelId,
              disabled: busy,
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) => {
                const nextModel = e.target.value;
                setSaved(false);
                setModelId(nextModel);
                if (demoCase && !demoCase.compatible_models.includes(nextModel))
                  setDemoCase(null);
                setResult(null);
                setClip(null);
                setHistory([]);
                setError("");
              },
            },
            h(
              "option",
              { value: "" },
              "Corridors / PatchCore 512 px / 2,400 training images",
            ),
            ["robot", "industrial"].map((domain) =>
              h(
                "optgroup",
                {
                  key: domain,
                  label:
                    domain === "robot"
                      ? "Other corridor models"
                      : "Industrial inspection",
                },
                liveModels
                  .filter((m) => m.dataset === domain)
                  .map((m) =>
                    h(
                      "option",
                      { key: m.id, value: m.id },
                      m.name + (m.available ? "" : " - weights unavailable"),
                    ),
                  ),
              ),
            ),
          ),
        ),
        h(
          "button",
          { disabled: busy, onClick: () => selectSection("All") },
          "Back to scenes",
        ),
        h("input", {
          "aria-label": "Upload images",
          type: "file",
          accept: "image/*",
          multiple: true,
          disabled: busy,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => {
            analyse(e.target.files);
            e.target.value = "";
          },
        }),
        !canPredict
          ? h(
              "p",
              { role: "alert" },
              "This model is unavailable. Select an installed model to upload an image.",
            )
          : null,
      ),
      h(
        "div",
        { className: "card" },
        demoCase
          ? h(
              "div",
              {
                className: "selected-scene",
                "aria-label": sceneName(demoCase),
              },

              h(
                "div",
                { className: "demo-toolbar" },
                h(
                  "button",
                  {
                    disabled: busy || !canPredict,
                    onClick: () => example(demoCase.file),
                  },
                  "Run with selected model",
                ),
                h(
                  "a",
                  {
                    href: "/static/images/" + demoCase.file,
                    download: demoCase.upload_name,
                  },
                  "Download this test image",
                ),
              ),
              h(
                "details",
                null,
                h("summary", null, "Image origin and test split"),
                h(
                  "p",
                  null,
                  demoCase.source_id +
                    " / label: " +
                    demoCase.truth +
                    " / " +
                    demoCase.license,
                ),
                h(
                  "a",
                  {
                    href: demoCase.source,
                    target: "_blank",
                    rel: "noreferrer",
                  },
                  "Dataset source",
                ),
              ),
            )
          : null,
        result
          ? h(
              "div",
              { className: "image-pair" },
              h(
                "figure",
                null,
                h("figcaption", null, "Model input"),
                h("img", {
                  alt: "Original model input",
                  src: "data:image/png;base64," + result.crop_png,
                }),
              ),
              h(
                "figure",
                null,
                h("figcaption", null, "Anomaly heatmap"),
                h(HeatCanvas, { result, opacity, showBox }),
              ),
            )
          : null,
        view === "inspect" && uploading
          ? h(CameraCapture, {
              busy: busy || !canPredict,
              onCapture: (files: File[]) => analyse(files),
            })
          : null,
        h(
          "details",
          { className: "clip-controls", hidden: !uploading || !!modelId },
          h("summary", null, "Analyse a video clip"),
          h(
            "p",
            { className: "note" },
            "Experimental controls. Each clip starts fresh. Persistence counts analysed frames, not seconds. Maximum upload: 50 MB.",
          ),
          h(
            "div",
            { className: "options" },
            h(
              "label",
              null,
              "Smoothing",
              h(
                "select",
                {
                  "aria-label": "Smoothing",
                  value: options.method,
                  disabled: busy,
                  onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                    setOptions({
                      ...options,
                      method: e.target.value as SmoothingMethod,
                    }),
                },
                ["raw", "mean", "median", "ema"].map((value) =>
                  h("option", { key: value, value }, value),
                ),
              ),
            ),
            numericOption("window", "Mean / median window", 1, 60),
            numericOption("alpha", "EMA alpha", 0.01, 1, 0.01),
            numericOption("caution_frames", "Caution persistence", 1, 30),
            numericOption("halt_frames", "Halt persistence", 1, 30),
            numericOption("release_frames", "Release persistence", 1, 30),
            numericOption("frame_step", "Every Nth frame", 1, 30),
            numericOption("max_frames", "Frames to analyse", 1, 120),
          ),
          h("input", {
            type: "file",
            accept: ".mp4,.avi,.mov,.mkv,.webm",
            disabled: busy,
            "aria-label": "Upload video clip",
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => {
              analyseClip(e.target.files?.[0]);
              e.target.value = "";
            },
          }),
        ),
        busy
          ? h(
              "div",
              { className: "note", role: "status" },
              "Analysing... " + progress,
            )
          : null,
        clip
          ? h(
              "section",
              { className: "clip-controls", "aria-label": "Clip timeline" },
              h("h2", null, "Clip timeline"),
              h(ScoreTrace, { frames: clip.frames }),
              h(
                "p",
                { className: "note" },
                clip.sampled_frames +
                  " analysed frames. " +
                  Object.entries(clip.state_counts)
                    .map(([state, count]) => state + ": " + count)
                    .join(" | "),
              ),
              h(
                "div",
                { className: "timeline" },
                clip.frames.map((frame, index) =>
                  h(
                    "button",
                    {
                      key: index,
                      className: frame.final_state,
                      "aria-label":
                        "Source frame " +
                        frame.source_frame_index +
                        ": " +
                        frame.final_state,
                      "aria-pressed": selected === index,
                      onClick: () => selectFrame(index),
                    },
                    index + 1,
                  ),
                ),
              ),
              h(
                "label",
                null,
                "Selected frame ",
                h("input", {
                  type: "range",
                  min: 0,
                  max: clip.frames.length - 1,
                  value: selected,
                  onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                    selectFrame(Number(e.target.value)),
                }),
              ),
              h(
                "p",
                { className: "note" },
                "Source frame " +
                  clip.frames[selected].source_frame_index +
                  (clip.frames[selected].timestamp_s === null
                    ? " - time unavailable"
                    : " - approximately " +
                      clip.frames[selected].timestamp_s.toFixed(2) +
                      " s"),
              ),
              clip.truncated
                ? h(
                    "p",
                    { className: "note" },
                    "Stopped at the selected frame limit; the rest of the clip was not analysed.",
                  )
                : null,
              clip.decode_incomplete
                ? h(
                    "p",
                    { className: "err" },
                    "Decoding ended before the reported frame count. Results may be incomplete.",
                  )
                : null,
              h("p", { className: "note" }, clip.policy_note),
            )
          : null,
        h(
          "div",
          { className: "row", hidden: !result },
          h(
            "label",
            null,
            "Heatmap opacity ",
            h("input", {
              type: "range",
              min: 0,
              max: 1,
              step: 0.05,
              value: opacity,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setOpacity(parseFloat(e.target.value)),
            }),
          ),
          h(
            "label",
            null,
            h("input", {
              type: "checkbox",
              checked: showBox,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setShowBox(e.target.checked),
            }),
            " Show anomalous region",
          ),
        ),
        error ? h("div", { className: "err" }, error) : null,
        h(
          "div",
          { className: "note" },
          result
            ? "Warmer colours show larger differences from normal. The box estimates the affected area."
            : null,
        ),
      ),
      h(
        "div",
        { className: "stack" },
        h(
          "div",
          { className: "card" },
          h(
            "h2",
            null,
            saved
              ? "Recorded prediction"
              : mock
                ? "Synthetic prediction"
                : "Fresh prediction",
          ),
          report && result
            ? h(
                "div",
                null,
                h("strong", null, report.name),
                h("p", null, report.dataset),
                h(
                  "details",
                  null,
                  h("summary", null, "How this model works"),
                  h(
                    "p",
                    null,
                    modelId.startsWith("robot_dino")
                      ? "DINOv2 describes each region using visual features. Regions unlike normal examples raise the score."
                      : "PatchCore compares small regions with stored examples of normal appearance. Unfamiliar regions raise the score.",
                  ),
                ),
              )
            : null,
          demoCase
            ? h(
                "p",
                { className: "truth-label" },
                "Dataset label: " + demoCase.truth,
              )
            : null,
          h(StateCard, { result: result }),
          result && demoCase
            ? h(
                "div",
                { className: "decision-explanation", "aria-live": "polite" },

                h(
                  "p",
                  null,
                  demoCase.truth === "Normal"
                    ? result.state === "HALT"
                      ? "False alarm. The model flagged a normal image."
                      : result.final_state === "CAUTION"
                        ? "The scene is normal, but the system raised a warning."
                        : "Correct. The model recognised a normal scene."
                    : result.state === "HALT"
                      ? "Anomaly detected. Check where the heatmap is strongest."
                      : "Missed anomaly. The score stayed below the detection threshold.",
                ),
                h(
                  "p",
                  { className: "note" },
                  result.quality.flags.length && !result.decision_kind
                    ? "Camera warning: " +
                        result.quality.flags.join(", ") +
                        ". This warning comes from image quality."
                    : "Scene names come from the dataset or a reviewer.",
                ),
              )
            : null,
          result && !result.decision_kind
            ? h(
                "p",
                { className: "note" },
                "Recommendations only. No robot is connected.",
              )
            : null,
          result ? h(Gauge, { result: result }) : null,
        ),
        result
          ? h(
              "div",
              { className: "inspection-details" },
              h(
                "section",
                { className: "card" },
                h("h2", null, "Frame details"),
                result?.decision_kind
                  ? h(
                      "div",
                      { className: "kv" },
                      h("span", null, "Raw anomaly score"),
                      h("span", null, result.score.toFixed(6)),
                      h("span", null, "Calibrated threshold"),
                      h("span", null, result.thresholds.halt.toFixed(6)),
                      h("span", null, "Model"),
                      h("span", null, result.model_name),
                      h("span", null, "Checkpoint"),
                      h(
                        "span",
                        null,
                        result.checkpoint_verified
                          ? "Verified"
                          : "Synthetic mock",
                      ),
                      h("span", null, "Prediction time"),
                      h("span", null, `${Math.round(result.latency_ms)} ms`),
                    )
                  : result
                    ? h(
                        "div",
                        { className: "kv" },
                        h("span", null, "Raw anomaly score"),
                        h("span", null, result.score.toFixed(2)),
                        h("span", null, "Raw score state"),
                        h("span", null, result.state),
                        h("span", null, "Smoothed score"),
                        h("span", null, result.temporal_score.toFixed(2)),
                        h("span", null, "Smoothed score state"),
                        h("span", null, result.temporal_state),
                        h("span", null, "FSM state"),
                        h("span", null, result.fsm_state),
                        h("span", null, "Inference time"),
                        h("span", null, Math.round(result.latency_ms) + " ms"),
                      )
                    : null,
              ),
              report && result
                ? h(
                    "section",
                    { className: "card study-context" },
                    h("h2", null, "Full test set"),
                    h(
                      "div",
                      { className: "kv" },
                      Object.entries(report.metrics).flatMap(([k, v]) => [
                        h("span", { key: k }, k),
                        h(
                          "b",
                          { key: k + "v" },
                          typeof v === "number"
                            ? v.toLocaleString("en-US", {
                                maximumFractionDigits: 4,
                              })
                            : v,
                        ),
                      ]),
                    ),
                  )
                : null,
              h(
                "div",
                { className: "card" },
                h("h2", null, "Camera health"),
                q
                  ? h(
                      "div",
                      null,
                      h(
                        "span",
                        {
                          className: "pill",
                          style: {
                            background:
                              q.camera_health === "ok"
                                ? "var(--green)"
                                : "var(--amber)",
                          },
                        },
                        result?.decision_kind
                          ? "Measurements only; no calibrated camera-warning policy"
                          : q.camera_health === "ok"
                            ? "within calibrated limits"
                            : "outside calibrated limits: " +
                              q.flags.join(", "),
                      ),
                      h(
                        "div",
                        { className: "kv", style: { marginTop: 10 } },
                        h("span", null, "Sharpness"),
                        h("span", null, q.sharpness.toFixed(1)),
                        h("span", null, "Blur ratio"),
                        h(
                          "span",
                          null,
                          q.blur_ratio !== undefined
                            ? q.blur_ratio.toFixed(2)
                            : "n/a",
                        ),
                        h("span", null, "Brightness"),
                        h("span", null, q.brightness.toFixed(1)),
                        h("span", null, "Dark area"),
                        h(
                          "span",
                          null,
                          (q.dark_fraction * 100).toFixed(1) + " %",
                        ),
                      ),
                    )
                  : h(
                      "div",
                      { className: "note" },
                      "Shown after the first frame.",
                    ),
              ),
            )
          : null,
        history.length
          ? h(
              "div",
              { className: "card recent-frames" },
              h("h2", null, "Recent frames"),
              h(
                "table",
                null,
                h(
                  "thead",
                  null,
                  h(
                    "tr",
                    null,
                    ["Frame", "Score", "State", "ms"].map((t) =>
                      h("th", { key: t }, t),
                    ),
                  ),
                ),
                h(
                  "tbody",
                  null,
                  history.map((x, i) =>
                    h(
                      "tr",
                      { key: i },
                      h("td", null, x.name),
                      h("td", null, x.score.toFixed(1)),
                      h(
                        "td",
                        null,
                        h("span", { className: "pill " + x.state }, x.state),
                      ),
                      h("td", null, Math.round(x.ms)),
                    ),
                  ),
                ),
              ),
            )
          : null,
      ),
    ),
  );
}

const rootElement = document.getElementById("root");
if (!rootElement) throw new Error("Dashboard root element is missing");
// React 18 UMD exposes client functions on ReactDOM; package types separate them.
const domClient = ReactDOM as typeof ReactDOM &
  Pick<typeof import("react-dom/client"), "createRoot">;
domClient.createRoot(rootElement).render(h(App));
