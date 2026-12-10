const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];


/* =========================================================
   MODEL NAMES
========================================================= */

const N = {
  custom_cnn: "Custom CNN",
  resnet18: "ResNet-18",
  resnet50: "ResNet-50",
  mobilenet_v2: "MobileNetV2",
  efficientnet_b0: "EfficientNet-B0",
  densenet121: "DenseNet-121"
};

const COL = {
  custom_cnn: "#2f6fdb",
  resnet18: "#e0489a",
  resnet50: "#d14d41",
  mobilenet_v2: "#e08a00",
  efficientnet_b0: "#8b5cf6",
  densenet121: "#1fa37a"
};

const LOW = ["params", "latency_ms", "train_time_s"];

const pct = (x, d = 1) =>
  (Number(x) * 100).toFixed(d) + "%";

const esc = s =>
  String(s ?? "").replace(/[&<>"]/g, c => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;"
  }[c]));


const api = async (url, options = {}) => {
  const token = sessionStorage.getItem("malariaScopeToken");

  const headers = new Headers(options.headers || {});

  // Attach JWT to protected API requests.
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  const response = await fetch(url, {
    ...options,
    headers
  });

  if (response.status === 401) {
    sessionStorage.removeItem("malariaScopeToken");
    sessionStorage.removeItem("malariaScopeUser");
    window.location.replace("/static/login.html");
    throw new Error("Session expired or authentication failed. Please log in again.");
  }

  if (!response.ok) {
    let detail = "";

    try {
      const data = await response.json();
      detail = data.detail || "";
    } catch (e) {}

    throw new Error(
      detail || response.statusText || "Request failed"
    );
  }

  return response.json();
};


/* =========================================================
   GLOBAL STATE
========================================================= */

const root = document.documentElement;

let files = [];
let urls = [];
let runs = [];
let cur = -1;

let seg = "proc";

let avail = [];
let results = [];
let charts = [];

let sortK = "f1";
let sortD = -1;


/* =========================================================
   TOAST
========================================================= */

function toast(message, error) {

  const t = $("#toast");

  if (!t) return;

  t.textContent = message;

  t.className =
    "show" +
    (error ? " err" : "");

  clearTimeout(toast.t);

  toast.t = setTimeout(() => {
    t.className = "";
  }, 3800);
}


/* =========================================================
   CSV DOWNLOAD
========================================================= */

function dl(name, rows) {

  const text = rows
    .map(row =>
      row.map(cell =>
        '"' +
        String(cell ?? "").replace(/"/g, '""') +
        '"'
      ).join(",")
    )
    .join("\n");

  const a = document.createElement("a");

  a.href = URL.createObjectURL(
    new Blob(
      [text],
      { type: "text/csv" }
    )
  );

  a.download = name;

  document.body.appendChild(a);
  a.click();
  a.remove();
}


/* =========================================================
   THEME
========================================================= */

try {

  root.dataset.theme =
    localStorage.getItem("theme") ||
    (
      matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light"
    );

} catch (e) {}


/*
   IMPORTANT:
   Check that #theme exists before using onclick.
*/

const themeBtn = $("#theme");

if (themeBtn) {

  themeBtn.onclick = () => {

    const d =
      root.dataset.theme === "dark"
        ? "light"
        : "dark";

    root.dataset.theme = d;

    try {
      localStorage.setItem("theme", d);
    } catch (e) {}

    if (charts.length) {
      drawCharts();
    }
  };
}


/* =========================================================
   TABS
========================================================= */

$$("nav button").forEach(button => {

  button.onclick = () => {

    $$("nav button").forEach(other => {

      other.setAttribute(
        "aria-selected",
        other === button
      );

    });

    $$(".tab").forEach(tab => {

      tab.classList.toggle(
        "on",
        tab.id === button.dataset.t
      );

    });

    if (button.dataset.t === "cmp") {

      loadCompare().catch(() => {

        const box = $("#cmpBody");

        if (box) {

          box.innerHTML =
            '<div class="empty err">' +
            'Cannot load results. Is the backend running?' +
            '</div>';

        }

      });

    }

  };

});


/* =========================================================
   INITIALIZATION
========================================================= */

async function init() {

  drawDrop();

  /*
     Initialize YOLO upload area too.
  */

  drawYoloDrop();

  try {

    const m =
      await api("/api/models");

    avail =
      Array.isArray(m.available)
        ? m.available
        : [];

    const modelSelect = $("#model");

    if (modelSelect) {

      modelSelect.innerHTML =
        '<option value="all">' +
        'All models (ensemble)' +
        '</option>' +

        (m.all || []).map(name =>

          `<option
            value="${esc(name)}"
            ${avail.includes(name) ? "" : "disabled"}>
            ${esc(N[name] || name)}
            ${avail.includes(name) ? "" : " (not trained)"}
          </option>`

        ).join("");

    }

    const resultData =
      await api("/api/results");

    results =
      Array.isArray(resultData.models)
        ? resultData.models
        : [];

  } catch (e) {

    toast(
      "Cannot reach backend. Start: uvicorn backend.app:app --reload --port 8000",
      true
    );

  }

  stats();
}


/* =========================================================
   BEST MODEL
========================================================= */

const best = () =>
  [...results]
    .sort(
      (a, b) =>
        Number(b.metrics?.f1 || 0) -
        Number(a.metrics?.f1 || 0)
    )[0];


/* =========================================================
   SUMMARY STATS
========================================================= */

function stats() {

  const box = $("#stats");

  if (!box) return;

  const b = best();

  const S = (label, value, small) =>

    `<div class="stat">
      <span>${label}</span>
      <b>${value}</b>
      <small>${small || "&nbsp;"}</small>
    </div>`;

  if (!avail.length) {

    box.innerHTML =
      '<div class="stat wide">' +
      '<span>No trained models yet</span>' +
      '<b>Run train.py</b>' +
      '<small>The image-processing view still works below.</small>' +
      '</div>';

    return;
  }

  let html =

    S(
      "Models trained",
      `${avail.length} / 6`,
      avail.map(n => N[n] || n).join(", ")
    );

  if (b) {

    html +=

      S(
        "Best model (F1)",
        N[b.name] || b.name,
        "F1 " +
        Number(b.metrics?.f1 || 0).toFixed(4)
      ) +

      S(
        "Accuracy",
        pct(b.metrics?.accuracy || 0, 2),
        "held-out test set"
      ) +

      S(
        "Recall",
        pct(b.metrics?.recall || 0, 2),
        "infected cells caught"
      );

  }

  box.innerHTML = html;
}


/* =========================================================
   CLASSIFICATION UPLOAD
========================================================= */

const drop = $("#drop");
const inp = $("#file");


function drawDrop() {

  if (!drop) return;

  if (files.length) {

    drop.innerHTML =

      `<div class="thumbs ${
        files.length === 1 ? "one" : ""
      }">

        ${urls.map((url, i) =>

          `<img
            src="${url}"
            alt="${esc(files[i]?.name || "image")}">
          `

        ).join("")}

      </div>`;

  } else {

    drop.innerHTML =

      '<div class="dz">' +

      '<svg viewBox="0 0 48 48" fill="none" ' +
      'stroke="currentColor" stroke-width="2.4" ' +
      'stroke-linecap="round" aria-hidden="true">' +

      '<circle cx="24" cy="24" r="17"/>' +
      '<circle cx="29" cy="19" r="6"/>' +
      '<path d="M24 46V36M19 40l5-5 5 5" />' +

      '</svg>' +

      '<b>Drop cell images here</b>' +

      '<span>' +
      'or click to browse, or paste with Ctrl+V.<br>' +
      'PNG / JPG, up to 12 images.' +
      '</span>' +

      '</div>';

  }
}


function addFiles(list) {

  const selected = [...list]
    .filter(file =>
      file.type &&
      file.type.startsWith("image/")
    )
    .slice(0, 12);

  if (!selected.length) {

    toast(
      "Choose PNG or JPG images.",
      true
    );

    return;
  }

  urls.forEach(url => {

    try {
      URL.revokeObjectURL(url);
    } catch (e) {}

  });

  files = selected;

  urls = selected.map(file =>
    URL.createObjectURL(file)
  );

  drawDrop();

  const button = $("#go");

  if (button) {

    button.disabled = false;

    button.textContent =
      selected.length > 1
        ? `Classify ${selected.length} images`
        : "Classify image";

  }
}


if (drop && inp) {

  drop.onclick = () => {
    inp.click();
  };


  drop.onkeydown = e => {

    if (
      e.key === "Enter" ||
      e.key === " "
    ) {

      e.preventDefault();

      inp.click();

    }

  };


  ["dragover", "dragenter"].forEach(eventName => {

    drop.addEventListener(
      eventName,
      e => {

        e.preventDefault();

        drop.classList.add("over");

      }
    );

  });


  ["dragleave", "drop"].forEach(eventName => {

    drop.addEventListener(
      eventName,
      e => {

        e.preventDefault();

        drop.classList.remove("over");

      }
    );

  });


  drop.addEventListener(
    "drop",
    e => {

      addFiles(
        e.dataTransfer.files
      );

    }
  );


  inp.onchange = () => {

    addFiles(inp.files);

    inp.value = "";

  };

}


/* =========================================================
   PASTE CLASSIFICATION IMAGE
========================================================= */

document.addEventListener(
  "paste",
  e => {

    const clipboardFiles = [
      ...(e.clipboardData
        ? e.clipboardData.files
        : [])
    ];

    if (clipboardFiles.length) {

      addFiles(clipboardFiles);

    }

  }
);


/* =========================================================
   CLASSIFICATION RESET
========================================================= */

const resetBtn = $("#reset");

if (resetBtn) {

  resetBtn.onclick = () => {

    urls.forEach(url => {

      try {
        URL.revokeObjectURL(url);
      } catch (e) {}

    });

    files = [];
    urls = [];
    runs = [];
    cur = -1;

    drawDrop();

    const go = $("#go");

    if (go) {

      go.disabled = true;

      go.textContent =
        "Classify image";

    }

    const histBox = $("#hist");

    if (histBox) {
      histBox.hidden = true;
    }

    const out = $("#out");

    if (out) {

      out.innerHTML =
        '<div class="empty">' +
        '<b>Ready when you are.</b><br>' +
        'Add one or more cell images on the left.' +
        '</div>';

    }

  };

}


/* =========================================================
   CLASSIFICATION
========================================================= */

const classifyBtn = $("#go");

if (classifyBtn) {

  classifyBtn.onclick = async () => {

    if (!files.length) {

      toast(
        "Choose an image first.",
        true
      );

      return;
    }

    classifyBtn.disabled = true;

    const out = $("#out");

    if (out) {

      out.innerHTML =
        '<div class="card skel"></div>' +
        '<div class="card skel"></div>';

    }

    let ok = 0;

    for (
      let i = 0;
      i < files.length;
      i++
    ) {

      classifyBtn.textContent =
        `Classifying ${i + 1}/${files.length}…`;

      const fd = new FormData();

      fd.append(
        "file",
        files[i]
      );

      fd.append(
        "model",
        $("#model")?.value || "all"
      );

      try {

        const data =
          await api(
            "/api/predict",
            {
              method: "POST",
              body: fd
            }
          );

        runs.push({
          name: files[i].name,
          url: urls[i],
          d: data
        });

        cur = runs.length - 1;

        ok++;

        view();

      } catch (e) {

        toast(
          `${files[i].name}: ${e.message}`,
          true
        );

      }

    }

    if (!ok) {

      if (out) {

        out.innerHTML =
          '<div class="empty err">' +
          'Classification failed. Check the backend.' +
          '</div>';

      }

    }

    classifyBtn.disabled = false;

    classifyBtn.textContent =
      "Classify again";

  };

}


/* =========================================================
   YOLO STATE
========================================================= */

let yoloFile = null;
let yoloUrl = null;


/* =========================================================
   YOLO ELEMENTS
========================================================= */

const yoloDrop = $("#yoloDrop");
const yoloInp = $("#yoloFile");
const yoloGo = $("#yoloGo");
const yoloReset = $("#yoloReset");
const yoloOut = $("#yoloOut");


/* =========================================================
   YOLO UPLOAD DISPLAY
========================================================= */

function drawYoloDrop() {

  if (!yoloDrop) return;

  if (yoloFile && yoloUrl) {

    yoloDrop.classList.add("has-image");

    yoloDrop.innerHTML =

      `<img
        src="${yoloUrl}"
        alt="${esc(yoloFile.name)}"
        style="
          max-width:100%;
          max-height:220px;
          object-fit:contain;
          border-radius:12px;
        "
      />`;

    if (yoloGo) {
      yoloGo.disabled = false;
    }

  } else {

    yoloDrop.classList.remove("has-image");

    yoloDrop.innerHTML =

      '<div class="dz">' +

      '<svg viewBox="0 0 48 48" fill="none" ' +
      'stroke="currentColor" stroke-width="2.4" ' +
      'stroke-linecap="round" aria-hidden="true">' +

      '<circle cx="24" cy="24" r="17"/>' +
      '<circle cx="29" cy="19" r="6"/>' +
      '<path d="M24 46V36M19 40l5-5 5 5" />' +

      '</svg>' +

      '<b>Drop image here</b>' +

      '<span>or click to browse.<br>PNG / JPG</span>' +

      '</div>';

    if (yoloGo) {
      yoloGo.disabled = true;
    }

  }
}


/* =========================================================
   YOLO ADD IMAGE
========================================================= */

function addYoloFile(file) {

  if (!file) return;

  if (
    !file.type ||
    !file.type.startsWith("image/")
  ) {

    toast(
      "Choose a PNG or JPG image.",
      true
    );

    return;
  }

  if (yoloUrl) {

    try {
      URL.revokeObjectURL(yoloUrl);
    } catch (e) {}

  }

  yoloFile = file;

  yoloUrl =
    URL.createObjectURL(file);

  drawYoloDrop();

  if (yoloOut) {

    yoloOut.innerHTML =
      '<div class="empty">' +
      '<b>Image ready.</b><br>' +
      'Click "Detect objects" to run YOLO.' +
      '</div>';

  }
}


/* =========================================================
   YOLO UPLOAD CLICK / DRAG DROP
========================================================= */

if (yoloDrop && yoloInp) {

  yoloDrop.onclick = () => {

    yoloInp.click();

  };


  yoloDrop.onkeydown = e => {

    if (
      e.key === "Enter" ||
      e.key === " "
    ) {

      e.preventDefault();

      yoloInp.click();

    }

  };


  ["dragover", "dragenter"].forEach(eventName => {

    yoloDrop.addEventListener(
      eventName,
      e => {

        e.preventDefault();

        yoloDrop.classList.add("over");

      }
    );

  });


  ["dragleave", "drop"].forEach(eventName => {

    yoloDrop.addEventListener(
      eventName,
      e => {

        e.preventDefault();

        yoloDrop.classList.remove("over");

      }
    );

  });


  yoloDrop.addEventListener(
    "drop",
    e => {

      const dropped =
        e.dataTransfer.files;

      if (dropped.length) {

        addYoloFile(
          dropped[0]
        );

      }

    }
  );


  yoloInp.onchange = () => {

    if (yoloInp.files.length) {

      addYoloFile(
        yoloInp.files[0]
      );

    }

    yoloInp.value = "";

  };

}


/* =========================================================
   YOLO DETECTION
========================================================= */

if (yoloGo) {

  yoloGo.onclick = async () => {

    if (!yoloFile) {

      toast(
        "Choose an image first.",
        true
      );

      return;
    }

    yoloGo.disabled = true;

    yoloGo.textContent =
      "Detecting…";

    if (yoloOut) {

      yoloOut.innerHTML =
        '<div class="card skel"></div>';

    }

    try {

      const fd =
        new FormData();

      fd.append(
        "file",
        yoloFile
      );

      const data =
        await api(
          "/api/detect",
          {
            method: "POST",
            body: fd
          }
        );

      renderYoloResult(data);

    } catch (e) {

      if (yoloOut) {

        yoloOut.innerHTML =
          '<div class="empty err">' +
          '<b>YOLO detection failed.</b><br>' +
          esc(e.message) +
          '</div>';

      }

      toast(
        e.message,
        true
      );

    }

    yoloGo.disabled = false;

    yoloGo.textContent =
      "Detect objects";

  };

}


/* =========================================================
   YOLO RESULT + BOUNDING BOXES
========================================================= */

function renderYoloResult(data) {

  const detections =
    Array.isArray(data?.detections)
      ? data.detections
      : [];

  if (!yoloOut) return;


  if (!detections.length) {

    yoloOut.innerHTML =

      `<div class="card yolo-result">

        <h3>YOLO Detection Result</h3>

        <span class="yolo-count">
          0 objects detected
        </span>

        <div class="yolo-empty">
          No objects were detected above the confidence threshold.
        </div>

      </div>`;

    return;
  }


  /* Count classes */

  const counts = {};

  detections.forEach(item => {

    const name =
      item.class_name || "unknown";

    counts[name] =
      (counts[name] || 0) + 1;

  });


  /* Summary chips */

  const summary =
    Object.entries(counts)
      .map(([name, count]) =>

        `<span class="chip good">
          ${esc(name)} × ${count}
        </span>`

      )
      .join(" ");


  /* Detection list */

  const rows =
    detections
      .map((item, index) =>

        `<div class="yolo-item" data-yolo-index="${index}" role="button" tabindex="0" title="View this detected cell">

          <span class="yolo-class">
            ${index + 1}.
            ${esc(item.class_name || "unknown")}
          </span>

          <span class="yolo-confidence">
            ${pct(
              Number(item.confidence || 0),
              1
            )}
          </span>

        </div>`

      )
      .join("");


  /*
     IMPORTANT:
     Canvas sits directly over the image.
  */

  yoloOut.innerHTML =

    `<div class="card yolo-result">

      <div class="row">

        <h3>
          YOLO Detection Result
        </h3>

        <span class="yolo-count">
          ${detections.length}
          objects detected
        </span>

      </div>


      <div style="
        display:flex;
        flex-wrap:wrap;
        gap:8px;
        margin-bottom:18px;
      ">

        ${summary}

      </div>


      <div class="yolo-canvas-wrap">

        <img
          id="yoloResultImage"
          src="${yoloUrl}"
          alt="YOLO detection image"
          class="yolo-preview"
        >

        <canvas
          id="yoloCanvas">
        </canvas>

      </div>


      <h3 class="mt">
        Detected objects
      </h3>


      <div class="yolo-list">

        ${rows}

      </div>

      <section class="yolo-crop-panel" aria-label="Individual cell crop viewer">
        <div class="yolo-crop-heading">
          <div>
            <h3>Individual Cell Viewer</h3>
            <p class="note">Select a bounding box or detection to inspect its crop.</p>
          </div>
          <span id="yoloCropCounter" class="yolo-count">Cell 1 of ${detections.length}</span>
        </div>

        <div class="yolo-crop-image-wrap">
          <canvas id="yoloCropCanvas"></canvas>
        </div>

        <div class="yolo-crop-details">
          <span id="yoloCropClass">Select a detected cell</span>
          <span id="yoloCropConfidence"></span>
        </div>

        <div class="yolo-crop-actions">
          <button type="button" class="btn secondary" id="yoloCropPrev">Previous</button>
          <button type="button" class="btn" id="yoloCropNext">Next</button>
        </div>
      </section>

      <p class="note">
        Bounding boxes show objects located by YOLO11n.
        Detection results are for research and teaching use only.
      </p>

    </div>`;


  const image =
    $("#yoloResultImage");

  const canvas =
    $("#yoloCanvas");

  if (!image || !canvas)
    return;


  function drawBoxes() {

    if (
      !image.naturalWidth ||
      !image.naturalHeight
    )
      return;


    /*
       Canvas uses the original image dimensions.
       YOLO coordinates are also based on the original image.
    */

    canvas.width =
      image.naturalWidth;

    canvas.height =
      image.naturalHeight;


    const ctx =
      canvas.getContext("2d");

    if (!ctx)
      return;


    ctx.clearRect(
      0,
      0,
      canvas.width,
      canvas.height
    );


    detections.forEach(item => {

      if (
        !Array.isArray(item.box) ||
        item.box.length !== 4
      )
        return;


      const [
        x1,
        y1,
        x2,
        y2
      ] = item.box;


      const width =
        x2 - x1;

      const height =
        y2 - y1;


      /* Bounding rectangle */

      ctx.strokeStyle =
        "#ff2020";

      ctx.lineWidth =
        Math.max(
          2,
          canvas.width / 400
        );

      ctx.strokeRect(
        x1,
        y1,
        width,
        height
      );


      /* Label */

      const label =
        `${item.class_name || "object"} ` +
        `${(
          Number(item.confidence || 0) * 100
        ).toFixed(1)}%`;


      ctx.font =
        "bold 16px Arial";


      const textWidth =
        ctx.measureText(label).width;

      const labelHeight = 24;


      ctx.fillStyle =
        "#ff2020";


      ctx.fillRect(
        x1,
        Math.max(
          0,
          y1 - labelHeight
        ),
        textWidth + 12,
        labelHeight
      );


      ctx.fillStyle =
        "#ffffff";


      ctx.fillText(
        label,
        x1 + 6,
        Math.max(
          17,
          y1 - 6
        )
      );

    });

  }


  const cropCanvas = $("#yoloCropCanvas");
  const cropCtx = cropCanvas?.getContext("2d");
  const cropClass = $("#yoloCropClass");
  const cropConfidence = $("#yoloCropConfidence");
  const cropCounter = $("#yoloCropCounter");
  const prevButton = $("#yoloCropPrev");
  const nextButton = $("#yoloCropNext");
  const detectionRows = [...yoloOut.querySelectorAll("[data-yolo-index]")];

  let selectedIndex = 0;

  function selectYoloDetection(index) {
    if (!image.naturalWidth || !image.naturalHeight || !cropCanvas || !cropCtx)
      return;

    selectedIndex = (index + detections.length) % detections.length;

    const item = detections[selectedIndex];
    if (!Array.isArray(item.box) || item.box.length !== 4) return;

    let [x1, y1, x2, y2] = item.box.map(Number);
    if (![x1, y1, x2, y2].every(Number.isFinite)) return;

    x1 = Math.max(0, Math.min(image.naturalWidth, x1));
    y1 = Math.max(0, Math.min(image.naturalHeight, y1));
    x2 = Math.max(0, Math.min(image.naturalWidth, x2));
    y2 = Math.max(0, Math.min(image.naturalHeight, y2));

    const boxWidth = x2 - x1;
    const boxHeight = y2 - y1;
    if (boxWidth <= 0 || boxHeight <= 0) return;

    // Add a small margin around the detected cell.
    const padX = boxWidth * 0.10;
    const padY = boxHeight * 0.10;

    const sx = Math.max(0, x1 - padX);
    const sy = Math.max(0, y1 - padY);
    const ex = Math.min(image.naturalWidth, x2 + padX);
    const ey = Math.min(image.naturalHeight, y2 + padY);

    const sourceWidth = ex - sx;
    const sourceHeight = ey - sy;

    // Keep the preview canvas at a manageable resolution.
    const scale = Math.min(700 / sourceWidth, 700 / sourceHeight, 1);
    cropCanvas.width = Math.max(1, Math.round(sourceWidth * scale));
    cropCanvas.height = Math.max(1, Math.round(sourceHeight * scale));

    cropCtx.clearRect(0, 0, cropCanvas.width, cropCanvas.height);
    cropCtx.drawImage(
      image,
      sx, sy, sourceWidth, sourceHeight,
      0, 0, cropCanvas.width, cropCanvas.height
    );

    cropClass.textContent = item.class_name || "Unknown cell";
    cropConfidence.textContent =
      `${(Number(item.confidence || 0) * 100).toFixed(1)}% confidence`;

    cropCounter.textContent =
      `Cell ${selectedIndex + 1} of ${detections.length}`;

    detectionRows.forEach((row, rowIndex) => {
      row.classList.toggle("selected", rowIndex === selectedIndex);
      row.setAttribute("aria-pressed", String(rowIndex === selectedIndex));
    });

    // Redraw boxes and highlight the selected detection in cyan.
    drawBoxes();
    const ctx = canvas.getContext("2d");
    const [bx1, by1, bx2, by2] = item.box.map(Number);
    ctx.strokeStyle = "#00d9ff";
    ctx.lineWidth = Math.max(3, canvas.width / 250);
    ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
  }

  detectionRows.forEach(row => {
    const choose = () => selectYoloDetection(Number(row.dataset.yoloIndex));

    row.addEventListener("click", choose);
    row.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        choose();
      }
    });
  });

  // Convert the displayed click position into original-image coordinates.
  canvas.addEventListener("click", event => {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const x = (event.clientX - rect.left) * canvas.width / rect.width;
    const y = (event.clientY - rect.top) * canvas.height / rect.height;

    for (let i = detections.length - 1; i >= 0; i--) {
      const box = detections[i].box;
      if (!Array.isArray(box) || box.length !== 4) continue;

      const [x1, y1, x2, y2] = box.map(Number);
      if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
        selectYoloDetection(i);
        break;
      }
    }
  });

  prevButton?.addEventListener("click", () => {
    selectYoloDetection(selectedIndex - 1);
  });

  nextButton?.addEventListener("click", () => {
    selectYoloDetection(selectedIndex + 1);
  });

  if (image.complete && image.naturalWidth) {
    drawBoxes();
    selectYoloDetection(0);
  } else {
    image.onload = () => {
      drawBoxes();
      selectYoloDetection(0);
    };
  }

}


/* =========================================================
   YOLO RESET
========================================================= */

if (yoloReset) {

  yoloReset.onclick = () => {

    if (yoloUrl) {

      try {
        URL.revokeObjectURL(yoloUrl);
      } catch (e) {}

    }

    yoloFile = null;
    yoloUrl = null;

    drawYoloDrop();

    if (yoloOut) {

      yoloOut.innerHTML =
        '<div class="empty">' +
        '<b>Ready for detection.</b><br>' +
        'Upload a blood-smear image to detect and locate objects.' +
        '</div>';

    }

  };

}


/* =========================================================
   CARE INFORMATION
========================================================= */

function care(e) {

  if (!e || e.label !== "Parasitized") {

    return `
      <div class="card care neg">

        <h3>
          Result: no parasite seen in this cell
        </h3>

        <p class="mt">
          One cell is not a diagnosis.
          If you have symptoms or concern about malaria,
          seek appropriate medical testing from a qualified
          healthcare professional.
        </p>

        <p class="note">
          Research tool only. This result must not replace
          clinical microscopy or laboratory testing.
        </p>

      </div>
    `;
  }


  return `
    <div class="card care">

      <div class="row">

        <h3>
          Parasite detected: what to do next
        </h3>

        <span class="chip warn">
          General information, not a prescription
        </span>

      </div>

      <ul>

        <li>
          <b>Get it confirmed.</b>
          This tool classifies an image and cannot diagnose malaria.
          A qualified healthcare professional should confirm the result.
        </li>

        <li>
          <b>Seek medical care promptly.</b>
          Appropriate treatment depends on the confirmed infection,
          parasite species and individual circumstances.
        </li>

        <li>
          <b>Do not self-medicate.</b>
          Do not use leftover medicines without medical advice.
        </li>

      </ul>

      <p class="note">
        This application is a research and teaching tool,
        not a medical device.
      </p>

    </div>
  `;
}


/* =========================================================
   CLASSIFICATION RESULT VIEW
========================================================= */

function view() {

  const r = runs[cur];

  if (!r)
    return;


  const d = r.d;

  const ensemble =
    d.ensemble;

  const predictions =
    Array.isArray(d.predictions)
      ? d.predictions
      : [];

  const pipeline =
    d.pipeline || {};

  let html = "";


  if (ensemble) {

    const infected =
      ensemble.label === "Parasitized";

    const agree =
      predictions.filter(
        x =>
          x.label === ensemble.label
      ).length;

    const low =
      Number(ensemble.confidence || 0) < 0.8 ||
      (
        predictions.length > 0 &&
        agree < predictions.length
      );


    const C =
      2 * Math.PI * 44;


    html +=

      `<div class="card verdict ${
        infected ? "inf" : "ok"
      }">

        <svg
          class="ring"
          viewBox="0 0 100 100"
          role="img"
          aria-label="Confidence ${pct(
            ensemble.confidence || 0
          )}">

          <circle
            cx="50"
            cy="50"
            r="44"
          />

          <circle
            class="v"
            cx="50"
            cy="50"
            r="44"
            stroke-dasharray="${
              C * Number(
                ensemble.confidence || 0
              )
            } ${C}"
            transform="rotate(-90 50 50)"
          />

          <text
            x="50"
            y="58"
            text-anchor="middle">
            ${Math.round(
              Number(
                ensemble.confidence || 0
              ) * 100
            )}%
          </text>

        </svg>


        <div>

          <div class="lab">
            ${esc(ensemble.label)}
          </div>

          <p>
            ${
              predictions.length > 1
                ? `${agree} of ${predictions.length} models agree`
                : (
                    N[predictions[0]?.model] ||
                    predictions[0]?.model ||
                    "Model"
                  )
            }

            · ${esc(r.name)}

          </p>


          ${
            low
              ? '<span class="chip warn">Review manually</span>'
              : `<span class="chip good">
                  ${
                    predictions.length > 1
                      ? "Models agree"
                      : "Confident"
                  }
                </span>`
          }

        </div>


        <img
          class="thumb"
          src="${r.url}"
          alt="Uploaded cell">

      </div>`;


    html += care(ensemble);


    html +=

      `<div class="card">

        <h3>
          Class probabilities
        </h3>

        <div class="mt">

          ${
            Object.entries(
              ensemble.probs || {}
            )
            .map(([key, value]) =>

              `<div class="pb two">

                <span>
                  ${esc(key)}
                </span>

                <div class="bar">

                  <i
                    class="${
                      key === "Parasitized"
                        ? "b"
                        : "g"
                    }"
                    style="
                      width:${Number(value) * 100}%
                    ">
                  </i>

                </div>

                <b>
                  ${pct(value)}
                </b>

              </div>`

            ).join("")
          }

        </div>`;


    if (predictions.length > 1) {

      html +=

        `<h3 class="mt">
          Per-model votes
        </h3>

        <div style="margin-top:8px">

          ${
            predictions.map(q =>

              `<div class="pb">

                <span>
                  ${esc(
                    N[q.model] ||
                    q.model
                  )}
                </span>

                <div
                  class="bar"
                  title="P(Parasitized)">

                  <i
                    class="b"
                    style="
                      width:${
                        Number(
                          q.probs?.Parasitized || 0
                        ) * 100
                      }%
                    ">
                  </i>

                </div>

                <span
                  class="chip ${
                    q.label === "Parasitized"
                      ? "bad"
                      : "good"
                  }">

                  ${esc(q.label)}

                </span>

                <small>
                  ${esc(q.ms)} ms
                </small>

              </div>`

            ).join("")
          }

        </div>

        <p class="note">
          Bars show each model's probability of Parasitized.
        </p>`;

    }


    html += `</div>`;

  } else {

    html +=
      '<div class="empty">' +
      'No trained models found.' +
      '</div>';

  }


  /* =====================================================
     ANALYSIS / GRAD-CAM
  ===================================================== */

  const cam =
    seg === "cam" &&
    predictions.length > 0;


  let items = [];


  if (cam) {

    items =
      predictions.map(q => [
        N[q.model] || q.model,
        q.cam
      ]);

  } else {

    items =
      Array.isArray(pipeline.stages)
        ? pipeline.stages.map(stage => [
            stage.name,
            stage.img
          ])
        : [];

  }


  html +=

    `<div class="card">

      <div class="row">

        <h3>
          Analysis
        </h3>

        <div class="seg">

          <button
            data-seg="proc"
            aria-pressed="${!cam}">
            Image processing
          </button>

          ${
            predictions.length
              ? `<button
                  data-seg="cam"
                  aria-pressed="${cam}">
                  Grad-CAM
                </button>`
              : ""
          }

        </div>

      </div>


      <div class="strip">

        ${
          items.map(([name, image]) =>

            `<figure>

              <img
                data-zoom
                tabindex="0"
                src="${image}"
                alt="${esc(name)}">

              ${esc(name)}

            </figure>`

          ).join("")
        }

      </div>


      <p class="note">

        ${
          cam
            ? "Warm colours mark regions that pushed each model towards its prediction."
            : (
                pipeline.stain_ratio != null
                  ? `Stain-dense area ${
                      (
                        Number(
                          pipeline.stain_ratio
                        ) * 100
                      ).toFixed(1)
                    }% of the cell. Illustration only.`
                  : "Image-processing stages are shown here."
              )
        }

        Click an image to zoom.

      </p>

    </div>`;


  const out = $("#out");

  if (out) {
    out.innerHTML = html;
  }

  hist();
}


/* =========================================================
   HISTORY
========================================================= */

function hist() {

  const element = $("#hist");

  if (!element)
    return;


  element.hidden =
    !runs.length;


  if (!runs.length)
    return;


  element.innerHTML =

    `<div class="row">

      <h3>
        Session history (${runs.length})
      </h3>

      <div class="acts">

        <button
          class="ghost"
          id="csv">
          Export CSV
        </button>

        <button
          class="ghost"
          id="prt">
          Print report
        </button>

      </div>

    </div>


    <div class="wrap">

      <table>

        <tr>

          <th></th>
          <th>Image</th>
          <th>Verdict</th>
          <th class="num">Confidence</th>
          <th class="num">Models</th>

        </tr>


        ${
          runs.map((run, index) => {

            const ensemble =
              run.d?.ensemble;

            return `

              <tr
                data-i="${index}"
                tabindex="0"
                class="${
                  index === cur
                    ? "sel"
                    : ""
                }">

                <td>

                  <img
                    class="mini"
                    src="${run.url}"
                    alt="">

                </td>


                <td>
                  ${esc(run.name)}
                </td>


                <td>

                  ${
                    ensemble
                      ? `<span class="chip ${
                          ensemble.label === "Parasitized"
                            ? "bad"
                            : "good"
                        }">

                          ${esc(
                            ensemble.label
                          )}

                        </span>`
                      : "–"
                  }

                </td>


                <td class="num">

                  ${
                    ensemble
                      ? pct(
                          ensemble.confidence
                        )
                      : "–"
                  }

                </td>


                <td class="num">

                  ${
                    Array.isArray(
                      run.d?.predictions
                    )
                      ? run.d.predictions.length
                      : 0
                  }

                </td>

              </tr>
            `;

          }).join("")
        }

      </table>

    </div>`;


  const printButton =
    $("#prt");

  
if (printButton) {

  printButton.onclick = async () => {

    const currentRun = runs[cur];

    if (!currentRun) {
      window.print();
      return;
    }

    try {

      // Reuse an existing QR registration if available.
      if (!currentRun.verification) {

        const d = currentRun.d || {};
        const ensemble = d.ensemble || {};

        if (
          !ensemble.label ||
          !Number.isFinite(Number(ensemble.confidence))
        ) {
          throw new Error("Invalid report data.");
        }

        const payload = {
          label: ensemble.label,
          confidence: Number(ensemble.confidence),

          predictions: (
            Array.isArray(d.predictions)
              ? d.predictions
              : []
          ).map(p => ({
            model: String(p.model || "Unknown"),
            label: String(p.label || "Unknown"),
            confidence:
              p.confidence == null
                ? null
                : Number(p.confidence)
          }))
        };

        currentRun.verification = await api(
          "/api/reports/verification",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
          }
        );
      }

      const verification = currentRun.verification;

      let section = document.getElementById(
        "reportVerification"
      );

      if (!section) {

        section = document.createElement("div");
        section.id = "reportVerification";

        section.style.cssText =
          "margin:24px auto;padding:20px;" +
          "text-align:center;border:1px solid #ccc;" +
          "border-radius:12px;";

        const heading = document.createElement("h3");
        heading.textContent = "Report Verification";

        const image = document.createElement("img");
        image.src = verification.qr_code;
        image.alt = "Report verification QR code";
        image.width = 160;
        image.height = 160;

        const link = document.createElement("a");
        link.href = verification.verification_url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "Verify this report";

        const disclaimer = document.createElement("p");
        disclaimer.textContent =
          "Research and educational use only. " +
          "Not a clinically validated diagnosis.";

        section.append(
          heading,
          image,
          document.createElement("br"),
          link,
          disclaimer
        );

        const out = $("#out");

        if (out) {
          out.appendChild(section);
        }

        if (!image.complete) {
          await new Promise(resolve => {
            image.onload = resolve;
            image.onerror = resolve;
          });
        }
      }

      window.print();

    } catch (error) {

      console.error(
        "QR verification registration failed:",
        error
      );

      alert(
        "QR verification could not be generated. " +
        "The report will still be printed normally."
      );

      window.print();
    }
  };

}



  const csvButton =
    $("#csv");

  if (csvButton) {

    csvButton.onclick = () => {

      const names =
        Object.keys(N)
          .filter(name =>
            runs.some(run =>
              Array.isArray(
                run.d?.predictions
              ) &&
              run.d.predictions.some(
                prediction =>
                  prediction.model === name
              )
            )
          );


      dl(
        "predictions.csv",
        [

          [
            "image",
            "verdict",
            "confidence",
            ...names.flatMap(name => [
              N[name] + " label",
              N[name] + " conf"
            ])
          ],

          ...runs.map(run => {

            const ensemble =
              run.d?.ensemble;

            return [

              run.name,

              ensemble
                ? ensemble.label
                : "",

              ensemble
                ? Number(
                    ensemble.confidence
                  ).toFixed(4)
                : "",

              ...names.flatMap(name => {

                const prediction =
                  run.d?.predictions?.find(
                    item =>
                      item.model === name
                  );

                return prediction
                  ? [
                      prediction.label,
                      Number(
                        prediction.confidence
                      ).toFixed(4)
                    ]
                  : ["", ""];

              })

            ];

          })

        ]
      );

    };

  }

}


/* =========================================================
   LIGHTBOX
========================================================= */

function lb(src, alt) {

  const lightbox =
    $("#lb");

  if (!lightbox)
    return;

  const image =
    lightbox.querySelector("img");

  if (!image)
    return;

  image.src = src;
  image.alt = alt || "";

  lightbox.hidden = false;
}


const lightbox =
  $("#lb");

if (lightbox) {

  lightbox.onclick = () => {

    lightbox.hidden = true;

  };

}


/* =========================================================
   DELEGATED CLICKS
========================================================= */

document.addEventListener(
  "click",
  e => {

    const segment =
      e.target.closest("[data-seg]");

    if (segment) {

      seg =
        segment.dataset.seg;

      view();

      return;
    }


    const zoom =
      e.target.closest("[data-zoom]");

    if (zoom) {

      lb(
        zoom.src,
        zoom.alt
      );

      return;
    }


    const row =
      e.target.closest(
        "#hist tr[data-i]"
      );

    if (row) {

      cur =
        Number(row.dataset.i);

      view();

      const out =
        $("#out");

      if (out) {

        out.scrollIntoView({
          behavior: "smooth",
          block: "start"
        });

      }

      return;
    }


    const sortButton =
      e.target.closest(".sortb");

    if (sortButton) {

      const key =
        sortButton.dataset.k;

      if (sortK === key) {

        sortD *= -1;

      } else {

        sortK = key;

        sortD =
          (
            key === "name" ||
            LOW.includes(key)
          )
            ? 1
            : -1;

      }

      table();

    }

  }
);


/* =========================================================
   KEYBOARD
========================================================= */

document.addEventListener(
  "keydown",
  e => {

    if (e.key === "Escape") {

      const lightbox =
        $("#lb");

      if (lightbox) {
        lightbox.hidden = true;
      }

    }


    if (e.key === "Enter") {

      const target =
        e.target;


      if (
        target.hasAttribute &&
        target.hasAttribute("data-zoom")
      ) {

        lb(
          target.src,
          target.alt
        );

      } else if (
        target.matches &&
        target.matches(
          "#hist tr[data-i]"
        )
      ) {

        target.click();

      }

    }

  }
);


/* =========================================================
   MODEL COMPARISON
========================================================= */

const COLS = [

  ["name", "Model"],
  ["accuracy", "Accuracy"],
  ["precision", "Precision"],
  ["recall", "Recall"],
  ["f1", "F1"],
  ["roc_auc", "AUC"],
  ["params", "Params"],
  ["latency_ms", "Latency"],
  ["train_time_s", "Train time"]

];


const val = (model, key) => {

  if (key === "name") {

    return (
      N[model.name] ||
      model.name
    );

  }

  if (
    model.metrics &&
    key in model.metrics
  ) {

    return model.metrics[key];

  }

  return model[key];

};


const fmt = (key, value) => {

  if (value == null)
    return "–";

  if (key === "params") {

    return (
      Number(value) / 1e6
    ).toFixed(2) + " M";

  }

  if (key === "latency_ms") {

    return Number(value) + " ms";

  }

  if (key === "train_time_s") {

    return Math.round(
      Number(value)
    ) + " s";

  }

  return Number(value).toFixed(4);

};


/* =========================================================
   LOAD COMPARISON
========================================================= */

async function loadCompare() {

  const data =
    await api("/api/results");

  results =
    Array.isArray(data.models)
      ? data.models
      : [];

  stats();

  renderCompare();
}


/* =========================================================
   RENDER COMPARISON
========================================================= */


/* =========================================================
   RENDER COMPARISON
========================================================= */

function renderCompare() {

  const box = $("#cmpBody");

  if (!box)
    return;


  if (!results.length) {

    box.innerHTML =
      '<div class="empty">' +
      '<b>No evaluation results yet.</b><br>' +
      'Run python train.py.' +
      '</div>';

    return;
  }


  const models =
    [...results]
      .sort(
        (a, b) =>
          Number(b.metrics?.f1 || 0) -
          Number(a.metrics?.f1 || 0)
      );


  // Only models with valid 2 × 2 confusion matrices.
  const cmModels =
    models.filter(model =>
      Array.isArray(model.confusion_matrix) &&
      model.confusion_matrix.length === 2 &&
      model.confusion_matrix.every(row =>
        Array.isArray(row) && row.length === 2
      )
    );


  box.innerHTML =

    `<div class="podium">

      ${
        models.slice(0, 3)
          .map((model, index) =>

            `<div class="card pod">

              <span class="rk">
                #${index + 1}
              </span>

              <h3>
                ${esc(
                  N[model.name] ||
                  model.name
                )}
              </h3>

              <p>
                F1 <b>
                  ${Number(
                    model.metrics?.f1 || 0
                  ).toFixed(4)}
                </b>

                · Acc <b>
                  ${pct(
                    model.metrics?.accuracy || 0
                  )}
                </b>

                · Recall <b>
                  ${pct(
                    model.metrics?.recall || 0
                  )}
                </b>

              </p>

            </div>`

          ).join("")
      }

    </div>


    <div class="card">

      <div class="row">

        <h3>
          Full comparison
        </h3>

        <button
          class="ghost"
          id="ccsv">
          Export CSV
        </button>

      </div>

      <div
        class="wrap"
        id="tbl">
      </div>

    </div>


    <!-- CONFUSION MATRIX -->

    <div class="card" id="confusionCard">

      <div class="row">

        <div>

          <h3>
            Confusion Matrix
          </h3>

          <p class="muted">
            Actual vs predicted classification results
          </p>

        </div>

        <select id="cmModel">

          ${
            cmModels.map(model => `

              <option value="${esc(model.name)}">
                ${esc(N[model.name] || model.name)}
              </option>

            `).join("")
          }

        </select>

      </div>

      <div id="cmContent"></div>

    </div>


    <div class="charts">

      <div class="card">

        <h3>
          Metrics
        </h3>

        <div class="ch">
          <canvas id="c1"></canvas>
        </div>

      </div>


      <div class="card">

        <h3>
          ROC curves
        </h3>

        <div class="ch">
          <canvas id="c2"></canvas>
        </div>

      </div>


      <div class="card">

        <h3>
          Validation accuracy per epoch
        </h3>

        <div class="ch">
          <canvas id="c3"></canvas>
        </div>

      </div>

    </div>`;


  // =========================================
  // CONFUSION MATRIX DISPLAY
  // =========================================

  const cmSelect = $("#cmModel");
  const cmContent = $("#cmContent");


  function drawConfusionMatrix() {

    if (!cmContent)
      return;


    if (!cmModels.length) {

      cmContent.innerHTML =
        '<div class="empty">' +
        'No confusion matrix data available.' +
        '</div>';

      return;
    }


    const selectedModel =
      cmModels.find(model =>
        model.name === cmSelect?.value
      ) || cmModels[0];


    const matrix =
      selectedModel.confusion_matrix;


    if (
      !Array.isArray(matrix) ||
      matrix.length !== 2 ||
      !matrix.every(row =>
        Array.isArray(row) &&
        row.length === 2 &&
        row.every(value =>
          Number.isFinite(Number(value))
        )
      )
    ) {

      cmContent.innerHTML =
        '<div class="empty err">' +
        'Invalid confusion matrix data.' +
        '</div>';

      return;
    }


    const values = [
      Number(matrix[0][0]),
      Number(matrix[0][1]),
      Number(matrix[1][0]),
      Number(matrix[1][1])
    ];


    const total =
      values.reduce(
        (sum, value) => sum + value,
        0
      );


    const correct =
      values[0] + values[3];


    const incorrect =
      values[1] + values[2];


    const accuracy =
      total > 0
        ? (correct / total * 100).toFixed(2)
        : "0.00";


    cmContent.innerHTML = `

      <div class="cm-summary">

        <div>
          <span>Total samples</span>
          <b>${total}</b>
        </div>

        <div>
          <span>Correct predictions</span>
          <b>${correct}</b>
        </div>

        <div>
          <span>Incorrect predictions</span>
          <b>${incorrect}</b>
        </div>

        <div>
          <span>Matrix accuracy</span>
          <b>${accuracy}%</b>
        </div>

      </div>


      <div class="wrap">

        <table class="cm-table">

          <thead>

            <tr>

              <th>
                Actual / Predicted
              </th>

              <th>
                Parasitized
              </th>

              <th>
                Uninfected
              </th>

            </tr>

          </thead>


          <tbody>

            <tr>

              <th>
                Parasitized
              </th>

              <td class="cm-correct">
                <b>${values[0]}</b>
              </td>

              <td class="cm-error">
                <b>${values[1]}</b>
              </td>

            </tr>


            <tr>

              <th>
                Uninfected
              </th>

              <td class="cm-error">
                <b>${values[2]}</b>
              </td>

              <td class="cm-correct">
                <b>${values[3]}</b>
              </td>

            </tr>

          </tbody>

        </table>

      </div>


      <p class="note">

        Model:
        <b>${esc(
          N[selectedModel.name] ||
          selectedModel.name
        )}</b>.

        Rows represent actual classes.
        Columns represent predicted classes.
        Correct predictions are highlighted in green;
        incorrect predictions are highlighted in red.

      </p>

    `;

  }


  if (cmSelect) {

    cmSelect.addEventListener(
      "change",
      drawConfusionMatrix
    );

  }


  drawConfusionMatrix();


  // =========================================
  // EXISTING COMPARISON FEATURES
  // =========================================

  table();

  drawCharts();


  const csv = $("#ccsv");


  if (csv) {

    csv.onclick = () => {

      dl(
        "model_comparison.csv",
        [

          COLS.map(
            column => column[1]
          ),

          ...models.map(model =>

            COLS.map(([key]) =>

              key === "name"
                ? (
                    N[model.name] ||
                    model.name
                  )
                : fmt(
                    key,
                    val(model, key)
                  )

            )

          )

        ]
      );

    };

  }

}

/* =========================================================
   COMPARISON TABLE
========================================================= */

function table() {

  const tableBox =
    $("#tbl");

  if (!tableBox)
    return;


  const rows =
    [...results].sort(
      (a, b) => {

        const x =
          val(a, sortK);

        const y =
          val(b, sortK);

        return (
          x > y
            ? 1
            : x < y
              ? -1
              : 0
        ) * sortD;

      }
    );


  const bestValues = {};


  COLS.slice(1).forEach(
    ([key]) => {

      const values =
        results
          .map(model =>
            Number(
              val(model, key)
            )
          )
          .filter(
            value =>
              Number.isFinite(value)
          );

      if (!values.length)
        return;

      bestValues[key] =
        LOW.includes(key)
          ? Math.min(...values)
          : Math.max(...values);

    }
  );


  tableBox.innerHTML =

    `<table>

      <tr>

        ${
          COLS.map(([key, label]) =>

            `<th class="${
              key === "name"
                ? ""
                : "num"
            }">

              <button
                class="sortb"
                data-k="${key}"
                aria-label="Sort by ${label}">

                ${label}

                ${
                  key === sortK
                    ? (
                        sortD < 0
                          ? " ↓"
                          : " ↑"
                      )
                    : ""
                }

              </button>

            </th>`

          ).join("")
        }

      </tr>


      ${
        rows.map(model =>

          `<tr>

            <td>
              <b>
                ${esc(
                  N[model.name] ||
                  model.name
                )}
              </b>
            </td>

            ${
              COLS.slice(1)
                .map(([key]) => {

                  const value =
                    val(model, key);

                  return `

                    <td
                      class="num ${
                        Number(value) ===
                        bestValues[key]
                          ? "best"
                          : ""
                      }">

                      ${fmt(
                        key,
                        value
                      )}

                    </td>`;

                })
                .join("")
            }

          </tr>`

        ).join("")
      }

    </table>`;

}


/* =========================================================
   CHARTS
========================================================= */

function drawCharts() {

  const c1 = $("#c1");

  if (!c1)
    return;


  charts.forEach(chart => {

    try {
      chart.destroy();
    } catch (e) {}

  });

  charts = [];


  if (
    typeof Chart === "undefined"
  ) {

    return;

  }


  const computed =
    getComputedStyle(root);


  Chart.defaults.color =
    computed
      .getPropertyValue("--mute")
      .trim();


  Chart.defaults.borderColor =
    computed
      .getPropertyValue("--line")
      .trim();


  Chart.defaults.font.family =
    '"IBM Plex Sans", system-ui, sans-serif';


  const models =
    [...results]
      .sort(
        (a, b) =>
          Number(b.metrics?.f1 || 0) -
          Number(a.metrics?.f1 || 0)
      );


  if (!models.length)
    return;


  const K =
    COLS.slice(1, 6);


  const base = {

    maintainAspectRatio: false,

    plugins: {

      legend: {
        position: "bottom",

        labels: {
          boxWidth: 12,
          boxHeight: 12
        }

      }

    }

  };


  const metricValues =
    models.flatMap(model =>
      K.map(
        ([key]) =>
          Number(
            model.metrics?.[key] || 0
          )
      )
    );


  const low =
    metricValues.length
      ? Math.max(
          0,
          Math.min(
            ...metricValues
          ) - 0.03
        )
      : 0;


  const chart1 =
    new Chart(
      c1,
      {

        type: "bar",

        data: {

          labels:
            K.map(
              key => key[1]
            ),

          datasets:
            models.map(model => ({

              label:
                N[model.name] ||
                model.name,

              data:
                K.map(
                  ([key]) =>
                    Number(
                      model.metrics?.[key] || 0
                    )
                ),

              backgroundColor:
                COL[model.name] ||
                "#777",

              borderRadius: 4

            }))

        },

        options: {

          ...base,

          scales: {

            y: {
              min: low,
              max: 1
            }

          }

        }

      }
    );


  charts.push(chart1);


  const c2 =
    $("#c2");


  if (c2) {

    const chart2 =
      new Chart(
        c2,
        {

          type: "scatter",

          data: {

            datasets:
              models
                .filter(
                  model =>
                    model.roc &&
                    Array.isArray(
                      model.roc.fpr
                    ) &&
                    Array.isArray(
                      model.roc.tpr
                    )
                )
                .map(model => ({

                  label:
                    `${N[model.name] || model.name} (${
                      Number(
                        model.metrics?.roc_auc || 0
                      ).toFixed(3)
                    })`,

                  data:
                    model.roc.fpr.map(
                      (x, i) => ({

                        x,

                        y:
                          model.roc.tpr[i]

                      })
                    ),

                  showLine: true,

                  pointRadius: 0,

                  borderWidth: 2,

                  borderColor:
                    COL[model.name] ||
                    "#777"

                }))

          },

          options: {

            ...base,

            scales: {

              x: {
                min: 0,
                max: 1,

                title: {
                  display: true,
                  text: "False positive rate"
                }

              },

              y: {
                min: 0,
                max: 1,

                title: {
                  display: true,
                  text: "True positive rate"
                }

              }

            }

          }

        }
      );


    charts.push(chart2);

  }


  const c3 =
    $("#c3");


  if (
    c3 &&
    models.some(
      model =>
        Array.isArray(model.history)
    )
  ) {

    const firstHistory =
      models.find(
        model =>
          Array.isArray(model.history) &&
          model.history.length
      )?.history || [];


    const chart3 =
      new Chart(
        c3,
        {

          type: "line",

          data: {

            labels:
              firstHistory.map(
                item => item.epoch
              ),

            datasets:
              models
                .filter(
                  model =>
                    Array.isArray(
                      model.history
                    )
                )
                .map(model => ({

                  label:
                    N[model.name] ||
                    model.name,

                  data:
                    model.history.map(
                      item =>
                        item.val_acc
                    ),

                  borderColor:
                    COL[model.name] ||
                    "#777",

                  backgroundColor:
                    COL[model.name] ||
                    "#777",

                  tension: 0.25,

                  pointRadius: 2

                }))

          },

          options: {

            ...base,

            scales: {

              x: {

                title: {
                  display: true,
                  text: "Epoch"
                }

              }

            }

          }

        }
      );


    charts.push(chart3);

  }

}


/* =========================================================
   BEFORE PRINT
========================================================= */

addEventListener(
  "beforeprint",
  () => {

    $$("details").forEach(
      detail => {
        detail.open = true;
      }
    );

  }
);
document.addEventListener("DOMContentLoaded", async () => {
  const adminLink = document.getElementById("adminNavLink");
  const token = sessionStorage.getItem("malariaScopeToken");

  console.log("Admin button found:", !!adminLink);
  console.log("Token exists:", !!token);

  if (!adminLink || !token) return;

  try {
    const response = await fetch("/api/auth/me", {
      headers: {
        Authorization: `Bearer ${token}`
      }
    });

    const data = await response.json();
    console.log("Current user:", data);

    const user = data.user || data;

    if (response.ok && user.role === "admin") {
      adminLink.hidden = false;
      console.log("Admin Dashboard button enabled");
    }
  } catch (error) {
    console.error("Admin check failed:", error);
  }
});


/* =========================================================
   START APPLICATION
========================================================= */

init();