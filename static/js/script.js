const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone"), fileInput = $("fileInput"), preview = $("preview");
let selectedFile = null;

function showError(msg) { $("error").textContent = msg; $("error").hidden = !msg; }

function showResult(show) {
  $("result").hidden = !show;
  $("placeholder").hidden = show;
  $("loader").hidden = true;
}

function setFile(file) {
  showError("");
  if (!file) return;
  if (!/\.(png|jpe?g|bmp)$/i.test(file.name)) { showError("Please choose a PNG, JPG or BMP image."); return; }
  if (file.size > 10 * 1024 * 1024) { showError("File is larger than 10 MB."); return; }
  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false; $("dropText").hidden = true;
  $("predictBtn").disabled = false;
  showResult(false);
}

function reset() {
  selectedFile = null; fileInput.value = "";
  preview.hidden = true; preview.removeAttribute("src"); $("dropText").hidden = false;
  $("predictBtn").disabled = true; showError(""); showResult(false);
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter") fileInput.click(); });
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("resetBtn").addEventListener("click", reset);
$("anotherBtn").addEventListener("click", () => { reset(); fileInput.click(); });

$("predictBtn").addEventListener("click", async () => {
  if (!selectedFile) return;
  showError(""); $("result").hidden = true; $("placeholder").hidden = true; $("loader").hidden = false;
  $("predictBtn").disabled = true;
  const form = new FormData(); form.append("file", selectedFile);
  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed.");
    render(data);
  } catch (err) {
    $("loader").hidden = true; $("placeholder").hidden = false;
    showError(err.message);
  } finally {
    $("predictBtn").disabled = false;
  }
});

function render(d) {
  $("disease").textContent = d.label;
  $("confidence").textContent = d.confidence.toFixed(2) + "%";
  const bars = $("bars"); bars.innerHTML = "";
  Object.entries(d.probabilities).sort((a, b) => b[1] - a[1]).forEach(([name, p], i) => {
    const row = document.createElement("div"); row.className = "bar-row";
    row.innerHTML = `<div class="bar-top"><span>${name}</span><span>${p.toFixed(2)}%</span></div>
      <div class="bar-bg"><div class="bar-fill ${i === 0 ? "top" : ""}"></div></div>`;
    bars.appendChild(row);
    requestAnimationFrame(() => { row.querySelector(".bar-fill").style.width = p + "%"; });
  });
  showResult(true);
}
