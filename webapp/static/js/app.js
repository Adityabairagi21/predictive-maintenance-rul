/* LIFESPAN · client behaviour: charts, navigation, uploads, safe confirmations, dependent selects. */
(function () {
  "use strict";
  const CONFIG = { displayModeBar: false, responsive: true };

  function renderCharts(root) {
    (root || document).querySelectorAll(".chart[data-fig]").forEach(function (el) {
      if (el.dataset.rendered || !window.Plotly) return;
      try {
        const fig = JSON.parse(el.dataset.fig);
        Plotly.newPlot(el, fig.data, fig.layout, CONFIG);
        el.dataset.rendered = "1";
      } catch (e) { el.innerHTML = '<p class="muted small p-3">Chart unavailable.</p>'; }
    });
  }

  function navigation() {
    document.querySelectorAll("[data-nav-toggle]").forEach(function (b) {
      b.addEventListener("click", function () { document.body.classList.toggle("nav-open"); });
    });
    const scrim = document.querySelector(".scrim");
    if (scrim) scrim.addEventListener("click", function () { document.body.classList.remove("nav-open"); });
  }

  function flashes() {
    document.querySelectorAll(".flash .close-x").forEach(function (b) {
      b.addEventListener("click", function () { b.closest(".flash").remove(); });
    });
  }

  // Two-step confirmation without a blocking browser dialog: first click arms, second click submits.
  function armedButtons() {
    document.querySelectorAll("[data-confirm]").forEach(function (btn) {
      const original = btn.innerHTML;
      let timer;
      btn.addEventListener("click", function (e) {
        if (btn.classList.contains("armed")) return;
        e.preventDefault();
        btn.classList.add("armed");
        btn.innerHTML = btn.dataset.confirm;
        clearTimeout(timer);
        timer = setTimeout(function () { btn.classList.remove("armed"); btn.innerHTML = original; }, 4000);
      });
    });
  }

  function dropzones() {
    document.querySelectorAll(".dropzone").forEach(function (zone) {
      const input = zone.querySelector("input[type=file]");
      const label = zone.querySelector("[data-file-label]");
      const show = function () { if (input.files.length && label) { label.textContent = input.files[0].name; label.classList.add("file-chosen"); } };
      input.addEventListener("change", show);
      ["dragenter", "dragover"].forEach(function (ev) { zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.add("drag"); }); });
      ["dragleave", "drop"].forEach(function (ev) { zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.remove("drag"); }); });
      zone.addEventListener("drop", function (e) { if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; show(); } });
    });
  }

  // Prediction workspace: changing the dataset reloads; changing the engine refreshes the cycle list.
  function workspace() {
    const form = document.querySelector("[data-workspace]");
    if (!form) return;
    const ds = form.querySelector("[name=dataset_id]");
    const eng = form.querySelector("[name=engine_id]");
    const cyc = form.querySelector("[name=cycle]");
    const cycOut = form.querySelector("[data-cycle-out]");
    ds.addEventListener("change", function () { window.location = form.dataset.base + "?dataset_id=" + ds.value; });
    eng.addEventListener("change", function () {
      fetch(form.dataset.cyclesUrl.replace("__DS__", ds.value).replace("__E__", eng.value), { credentials: "same-origin" })
        .then(function (r) { return r.json(); })
        .then(function (d) {
          cyc.innerHTML = "";
          d.cycles.forEach(function (c) { const o = document.createElement("option"); o.value = c; o.textContent = c; cyc.appendChild(o); });
          cyc.value = d.cycles[d.cycles.length - 1];
          if (cycOut) cycOut.textContent = d.cycles.length;
        });
    });
  }

  function gauges() {
    document.querySelectorAll(".gauge span[data-w]").forEach(function (g) {
      requestAnimationFrame(function () { g.style.width = g.dataset.w + "%"; });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    navigation(); flashes(); armedButtons(); dropzones(); workspace(); gauges(); renderCharts();
    document.querySelectorAll('[data-bs-toggle="tab"]').forEach(function (t) {
      t.addEventListener("shown.bs.tab", function () {
        document.querySelectorAll(".chart[data-rendered]").forEach(function (el) { Plotly.Plots.resize(el); });
      });
    });
  });
})();
