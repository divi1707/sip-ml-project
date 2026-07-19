const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, ImageRun,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  AlignmentType, PageOrientation
} = require("docx");
const fs = require("fs");

const OUT_DIR = "/home/claude/sip_ml_project/outputs";

function h1(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 150 } }); }
function h2(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 250, after: 120 } }); }
function p(text, opts = {}) { return new Paragraph({ children: [new TextRun({ text, ...opts })], spacing: { after: 120 } }); }
function bullet(text) { return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 80 } }); }

function image(path, width, height, caption) {
  const data = fs.readFileSync(path);
  return [
    new Paragraph({
      children: [new ImageRun({ data, type: "png", transformation: { width, height } })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 60 },
    }),
    new Paragraph({
      children: [new TextRun({ text: caption, italics: true, size: 20 })],
      alignment: AlignmentType.CENTER,
      spacing: { after: 200 },
    }),
  ];
}

function metricTable(rows, headers) {
  const headerRow = new TableRow({
    children: headers.map(hText => new TableCell({
      width: { size: Math.floor(9000 / headers.length), type: WidthType.DXA },
      shading: { fill: "2F5496", type: ShadingType.CLEAR },
      children: [new Paragraph({ children: [new TextRun({ text: hText, bold: true, color: "FFFFFF" })] })],
    })),
  });
  const dataRows = rows.map(r => new TableRow({
    children: r.map(cellText => new TableCell({
      width: { size: Math.floor(9000 / headers.length), type: WidthType.DXA },
      children: [new Paragraph({ text: String(cellText) })],
    })),
  }));
  return new Table({
    columnWidths: headers.map(() => Math.floor(9000 / headers.length)),
    rows: [headerRow, ...dataRows],
  });
}

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 } } }, // US Letter
    children: [
      new Paragraph({
        children: [new TextRun({ text: "ML-Based Mineral Discrimination from Spectral Induced Polarization (SIP) Data", bold: true, size: 36 })],
        spacing: { after: 100 },
      }),
      new Paragraph({
        children: [new TextRun({ text: "A machine learning pipeline for mineralization classification and Cole-Cole parameter estimation, applied to the sulfide vs. clay/graphite false-positive problem in mineral exploration.", italics: true, size: 24 })],
        spacing: { after: 300 },
      }),

      h1("1. Industry Motivation"),
      p("Spectral Induced Polarization (SIP) is one of the most widely used geophysical methods in mineral exploration, hydrogeophysics, and environmental site investigation. It measures the frequency-dependent complex resistivity of subsurface materials, which is diagnostic of mineral-fluid interface polarization effects."),
      p("In mining exploration specifically, SIP and related IP surveys are used to locate disseminated and massive sulfide mineralization (e.g. copper, gold-associated sulfides). A well-documented industry problem is that clay layers and graphite produce IP responses that closely resemble sulfide mineralization, leading to costly false-positive drill targets. Correctly discriminating these lookalikes from genuine economic mineralization directly affects exploration budgets and drill-target prioritization."),
      p("Traditional workflows fit a Cole-Cole model to each measured spectrum via nonlinear least-squares inversion, then interpret the fitted parameters (chargeability m, time constant tau, exponent c) manually or with empirical cutoffs. This project evaluates whether a machine learning pipeline can (a) classify mineralization type directly from the spectrum, and (b) estimate Cole-Cole parameters faster than classical inversion, without sacrificing accuracy."),

      h1("2. Data"),
      p("Real, proprietary SIP field/lab datasets are not publicly available at the volume needed to train a robust classifier. This project uses a physics-based synthetic dataset: 1,500 SIP spectra (300 per class) generated from the Cole-Cole model,"),
      p("rho*(w) = rho0 [ 1 - m (1 - 1 / (1 + (i w tau)^c)) ]", { italics: true }),
      p("across 40 log-spaced frequencies from 0.01 Hz to 1000 Hz, with realistic multiplicative amplitude noise (3%) and additive phase noise. Parameter ranges for each of five classes were set from typical values reported in the SIP mineral-exploration literature (e.g. studies on the Canadian Malartic gold deposit and general sulfide/clay/graphite discrimination reviews):"),
      bullet("Barren host rock — low chargeability, high resistivity"),
      bullet("Disseminated sulfide — moderate chargeability and time constant"),
      bullet("Massive sulfide — high chargeability, low resistivity, longer time constant"),
      bullet("Clay — moderate-high chargeability but low Cole-Cole exponent c (broad relaxation) — a classic sulfide look-alike"),
      bullet("Graphite — very high chargeability, very low c, short time constant — the other classic look-alike"),
      p("This is a limitation as well as a design choice: results demonstrate the pipeline and the discrimination concept, but a production model would need calibration against real lab or field SIP measurements before deployment.", { italics: true }),

      h1("3. Methodology"),
      h2("3.1 ML pipeline"),
      p("Two models were trained on the raw log-amplitude and phase spectrum (no upfront inversion needed):"),
      bullet("Classifier: Random Forest (300 trees) predicting one of 5 rock/mineralization classes"),
      bullet("Regressor: Random Forest predicting Cole-Cole parameters (m, log10(tau), c) directly from the spectrum"),
      p("A 75/25 train-test split was used, stratified by class."),
      h2("3.2 Classical inversion baseline"),
      p("For comparison, classical nonlinear least-squares Cole-Cole fitting (scipy curve_fit, bounded) was run on 200 held-out spectra to benchmark convergence rate, runtime, and parameter accuracy against the ML regressor."),

      h1("4. Results"),
      h2("4.1 Mineralization classification"),
      metricTable(
        [
          ["Barren host", "1.00", "1.00", "1.00"],
          ["Disseminated sulfide", "0.97", "1.00", "0.99"],
          ["Massive sulfide", "1.00", "1.00", "1.00"],
          ["Clay", "0.99", "0.96", "0.97"],
          ["Graphite", "0.99", "0.99", "0.99"],
        ],
        ["Class", "Precision", "Recall", "F1"]
      ),
      p(""),
      p("Overall test accuracy: 99%. Critically for the industry use case, the rate at which clay/graphite spectra were misclassified as sulfide (the costly false-positive direction) was 1.33% on held-out synthetic data.", { bold: false }),
      ...image(`${OUT_DIR}/confusion_matrix.png`, 380, 320, "Figure 1. Confusion matrix — mineralization classification on held-out test set."),

      h2("4.2 Cole-Cole parameter estimation: ML vs. classical inversion"),
      metricTable(
        [
          ["Chargeability (m)", "0.974", "0.0184"],
          ["log10(time constant)", "0.910", "0.2770"],
          ["Exponent (c)", "0.893", "0.0345"],
        ],
        ["Parameter", "R2 (ML)", "MAE (ML)"]
      ),
      p(""),
      metricTable(
        [
          ["Convergence rate", "100.0%", "100.0% (always returns a prediction)"],
          ["Time per spectrum", "8.2 ms", "0.18 ms"],
          ["Chargeability R2", "0.911 (converged subset only)", "0.974 (full test set)"],
        ],
        ["Metric", "Classical (curve-fit)", "ML (Random Forest)"]
      ),
      p(""),
      p("On this synthetic benchmark, the ML regressor was approximately 45x faster than classical nonlinear inversion and matched or slightly exceeded its accuracy on chargeability estimation, while also being applied uniformly to all spectra (no non-convergence risk). This speed advantage is the main practical case for an ML-assisted inversion step in a survey workflow processing thousands of stations."),
      ...image(`${OUT_DIR}/feature_importance.png`, 380, 300, "Figure 2. Top spectral features driving the classification decision."),

      h1("5. Discussion & Limitations"),
      bullet("All training/test data is synthetic and physics-based (Cole-Cole model), not measured. Real SIP data includes electrode effects, telluric noise, and geological heterogeneity not captured here."),
      bullet("Class parameter ranges were set from literature-typical values as an approximation, not fitted to a specific deposit."),
      bullet("The classical inversion baseline used a well-chosen initial guess and bounds; in practice, poor initial guesses on real noisy field data cause substantially more non-convergence than shown here — the real-world speed/robustness gap likely favors ML further."),
      bullet("Random Forest was chosen for interpretability and fast iteration; complex-valued neural networks have shown further gains on real SIP field data in recent literature and are a natural next step."),

      h1("6. Future Work"),
      bullet("Validate against real lab or field SIP measurements (e.g. rock samples with known mineralogy)"),
      bullet("Extend to complex-valued neural network architectures for direct complex-spectrum modeling"),
      bullet("Incorporate spatial context (borehole logs, adjacent survey stations) for 2D/3D discrimination maps"),
      bullet("Uncertainty quantification on ML parameter estimates (e.g. quantile regression) to support drill-target risk assessment"),

      h1("7. Deliverables"),
      bullet("Synthetic SIP data generator (Cole-Cole model, 5 classes, configurable noise)"),
      bullet("Classical inversion module (nonlinear curve-fit benchmark)"),
      bullet("Trained classifier and parameter-regressor models"),
      bullet("Interactive Streamlit demo app for spectrum generation and live prediction"),
      bullet("This report"),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("/home/claude/sip_ml_project/outputs/SIP_ML_Project_Report.docx", buf);
  console.log("Report written.");
});
