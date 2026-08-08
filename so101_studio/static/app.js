"use strict";

// SO-101 Studio front end.
//
// The server owns all real state; this file polls it and posts commands. The one
// exception is the macro currently being edited, which lives here until saved --
// otherwise a poll landing mid-keystroke would overwrite what you were typing.

const $ = (id) => document.getElementById(id);

let S = null;                    // latest server snapshot
let editor = { name: "", repeat: 1, steps: [], dirty: false };
let slidersBuilt = false;
let holdingSlider = false;
let viewerSrcSet = false;

// ------------------------------------------------------------------ rebuild guards
//
// The lists below are built by clearing a container and recreating its children.
// At a 120 ms poll that quietly destroys whatever the user is touching: a native
// <select> popup belongs to its element, so replacing the element snaps the menu
// shut, and a button press is lost whenever mousedown and mouseup land on two
// different nodes. So a list is rebuilt only when its own contents actually
// changed, and never while the focus sits inside it.

const signatures = {};

function unchanged(key, value) {
  if (signatures[key] === value) return true;
  signatures[key] = value;
  return false;
}

function focusInside(el) {
  const active = document.activeElement;
  return !!active && active !== document.body && el.contains(active);
}

// ------------------------------------------------------------------ transport

async function post(cmd, extra = {}) {
  const res = await fetch("/command", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cmd, ...extra }),
  });
  const data = await res.json().catch(() => ({}));
  if (data && data.joints) { S = data; render(); }
  if (!res.ok) {
    let message = data.error || `${cmd} failed`;
    // The page is served fresh from disk on every reload; the Python is not. Say so,
    // because "unknown command" on its own reads like a bug in the page.
    if (message.includes("unknown command")) {
      message += " — the running server is older than this page. Restart it.";
    }
    toast(message);
    return null;
  }
  return data;
}

async function poll() {
  try {
    const res = await fetch("/state");
    if (res.ok) { S = await res.json(); render(); }
  } catch { /* server gone; the next tick retries */ }
}

let toastTimer = null;
function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 5000);
}

// ------------------------------------------------------------------ render

function render() {
  if (!S) return;
  renderConnection();
  renderPoses();
  renderSliders();
  renderMotion();
  renderShaper();
  renderEffort();
  renderGrip();
  renderMacroSelect();
  renderSteps();
  renderReadouts();
  renderRun();
  renderLog();

  if (!viewerSrcSet && S.meshcat_url) {
    viewerSrcSet = true;
    $("viewer").src = S.meshcat_url;
  } else if (!S.meshcat_url) {
    $("viewer").hidden = true;
    $("no3d").hidden = false;
  }
}

function renderConnection() {
  $("armdot").classList.toggle("on", S.connected);
  $("armlabel").textContent = S.connected ? `connected ${S.port}` : "not connected";
  $("connectbtn").textContent = S.connected ? "Disconnect" : "Connect";
  $("portinput").hidden = S.connected;

  const tq = $("torquebtn");
  tq.disabled = !S.connected;
  tq.textContent = S.torque ? "Release torque" : "Hold torque";

  $("mirrorbox").disabled = !S.connected;
  $("mirrorbox").checked = S.mirror;

  $("recordhint").textContent = S.connected
    ? "Captures the real arm's current angles."
    : "Captures the virtual arm. Connect to capture real angles.";
}

function renderPoses() {
  const names = Object.keys(S.poses);
  $("posecount").textContent = names.length ? `(${names.length})` : "";
  const ul = $("poselist");

  const sig = names.map((n) => `${n}:${(S.poses[n].ee_xyz_m || []).join()}`).join("|");
  if (focusInside(ul) || unchanged("poses", sig)) return;

  ul.innerHTML = "";
  if (!names.length) {
    ul.innerHTML = `<li><span class="pmeta">no poses yet</span></li>`;
    return;
  }
  for (const name of names) {
    const p = S.poses[name];
    const li = document.createElement("li");

    const label = document.createElement("span");
    label.className = "pname";
    label.textContent = name;
    label.title = "Show this pose on the virtual arm";
    label.onclick = () => post("preview_pose", { name });

    const meta = document.createElement("span");
    meta.className = "pmeta";
    if (p.ee_xyz_m) {
      const [x, y, z] = p.ee_xyz_m;
      meta.textContent = `${(x * 100).toFixed(0)}, ${(y * 100).toFixed(0)}, ${(z * 100).toFixed(0)} cm`;
    }

    const del = document.createElement("button");
    del.className = "x";
    del.textContent = "×";
    del.title = `Delete pose "${name}"`;
    del.onclick = async () => {
      if (!confirm(`Delete pose "${name}"? Re-teaching means posing the arm by hand again.`)) return;
      const out = await post("delete_pose", { name });
      // The server refuses when a macro still references it; ask once, then force.
      if (!out && confirm(`"${name}" is used by a macro. Delete anyway?`)) {
        await post("delete_pose", { name, force: true });
      }
    };

    li.append(label, meta, del);
    ul.appendChild(li);
  }
}

function renderSliders() {
  const box = $("sliders");
  if (!slidersBuilt) {
    box.innerHTML = "";
    S.joint_names.forEach((joint, i) => {
      const [lo, hi] = S.joint_limits[joint];
      const row = document.createElement("div");
      row.className = "slider";
      row.innerHTML = `<label title="${joint}">${joint.replace(/_/g, " ")}</label>`;

      const range = document.createElement("input");
      range.type = "range";
      range.min = lo; range.max = hi; range.step = 0.1;
      range.value = S.q[i];
      range.dataset.index = i;
      range.onpointerdown = () => { holdingSlider = true; };
      range.oninput = () => {
        const values = S.q.slice();
        values[i] = parseFloat(range.value);
        S.q = values;
        row.querySelector("output").textContent = `${parseFloat(range.value).toFixed(1)}°`;
        queueJog(values);
      };

      const out = document.createElement("output");
      out.textContent = `${S.q[i].toFixed(1)}°`;
      row.append(range, out);
      box.appendChild(row);
    });
    slidersBuilt = true;
    return;
  }

  if (holdingSlider) return;   // do not fight the user's hand
  box.querySelectorAll("input[type=range]").forEach((range) => {
    const i = +range.dataset.index;
    range.value = S.q[i];
    range.parentElement.querySelector("output").textContent = `${S.q[i].toFixed(1)}°`;
    range.disabled = S.run && S.run.active;
  });
}

// Released anywhere, not just back on the track. Listening on the slider itself
// misses a release that lands off it, which left every slider frozen against
// server updates for the rest of the session.
document.addEventListener("pointerup", () => { holdingSlider = false; });
document.addEventListener("pointercancel", () => { holdingSlider = false; });

// Sliders fire far faster than the arm needs; coalesce to one command per frame.
let jogPending = null;
function queueJog(values) {
  jogPending = values;
  if (queueJog.scheduled) return;
  queueJog.scheduled = true;
  requestAnimationFrame(async () => {
    queueJog.scheduled = false;
    const v = jogPending;
    jogPending = null;
    if (v) await post("set_joints", { values: v });
  });
}

function renderMotion() {
  const m = S.motion;
  // A long-running server can be older than the page it just served, since the
  // static files reload on refresh and the Python does not. Hide the panel rather
  // than offer a control the server will reject.
  $("motionpanel").hidden = !m;
  if (!m) return;
  const box = $("motion");
  // Same rule as every other input here: never overwrite what is being typed.
  if (focusInside(box)) return;
  $("mvel").value = m.vel;
  $("maccel").value = m.accel;
  $("mjerk").value = m.jerk;
  $("msmooth").checked = m.smooth;
  const busy = !!(S.run && S.run.active);
  box.querySelectorAll("input").forEach((i) => { i.disabled = busy; });
}

async function sendMotion() {
  const out = await post("set_motion", {
    vel: parseFloat($("mvel").value),
    accel: parseFloat($("maccel").value),
    jerk: parseFloat($("mjerk").value),
    smooth: $("msmooth").checked,
  });
  if (!out) {
    // Rejected. Blur first, or the focus guard leaves the refused number on screen
    // looking like the limit in force.
    document.activeElement?.blur();
    renderMotion();
  }
  return out;
}
["mvel", "maccel", "mjerk", "msmooth"].forEach((id) => {
  $(id).onchange = sendMotion;
});

function renderShaper() {
  const sh = S.shaper;
  $("shaperpanel").hidden = !sh;
  if (!sh) return;
  const box = $("shaper");
  if (focusInside(box)) return;

  const sel = $("skind");
  const want = sh.enabled ? sh.kind : "off";
  const options = ["off", ...(sh.kinds || [])];
  if (sel.options.length !== options.length) {
    sel.innerHTML = "";
    for (const k of options) {
      const o = document.createElement("option");
      o.value = k;
      o.textContent = k === "off" ? "off" : k.toUpperCase();
      sel.appendChild(o);
    }
  }
  sel.value = want;
  $("sfreq").value = sh.freq_hz;
  $("sdamp").value = sh.damping;

  const table = $("shaperresidual");
  table.hidden = !sh.enabled || !(sh.residual || []).length;
  if (!table.hidden) {
    table.querySelector("tbody").innerHTML = sh.residual
      .map(([hz, pct]) => {
        const cls = pct < 10 ? "good" : pct < 30 ? "warn" : "bad";
        return `<tr><td>${hz} Hz</td><td class="${cls}">${pct}%</td></tr>`;
      })
      .join("");
  }
  $("shaperhint").textContent = sh.enabled
    ? `Adds ${Math.round(sh.adds_ms)} ms to every move. A payload lowers the real `
      + `frequency, so pick a shaper that still works to the left of the tuned row.`
    : "Cancels the ringing left after a move. Costs about half a period per move.";

  const busy = !!(S.run && S.run.active);
  box.querySelectorAll("input, select").forEach((i) => { i.disabled = busy; });
}

async function sendShaper() {
  const kind = $("skind").value;
  const out = await post("set_shaper", {
    enabled: kind !== "off",
    kind: kind === "off" ? undefined : kind,
    freq_hz: parseFloat($("sfreq").value),
    damping: parseFloat($("sdamp").value),
  });
  if (!out) { document.activeElement?.blur(); renderShaper(); }
  return out;
}
["skind", "sfreq", "sdamp"].forEach((id) => { $(id).onchange = sendShaper; });

let effortBuilt = false;

function renderEffort() {
  const e = S.effort;
  // Same version-skew rule as the other panels: an older server does not send this,
  // and an empty box would read as "no load" rather than "not asked".
  $("effortpanel").hidden = !e;
  if (!e) return;

  const box = $("effortbars");
  const hint = $("efforthint");

  if (!S.connected) {
    box.innerHTML = "";
    effortBuilt = false;
    hint.textContent =
      "Needs the real arm. A simulated one has no weight, friction or payload to strain against.";
    return;
  }
  if (e.error) {
    box.innerHTML = "";
    effortBuilt = false;
    hint.textContent = `Could not read load: ${e.error}`;
    return;
  }
  if (S.run && S.run.active) {
    hint.textContent = "Paused during a run — sampling would steal bus time from the motion.";
  } else {
    hint.textContent =
      "The servo's own effort measure, scaled to the load at which its overload "
      + "protection latches. Not a calibrated force.";
  }

  const joints = S.joint_names.filter((j) => e.joints[j]);
  if (!joints.length) return;

  if (!effortBuilt) {
    box.innerHTML = "";
    for (const joint of joints) {
      const row = document.createElement("div");
      row.className = "effort";
      row.dataset.joint = joint;
      row.innerHTML =
        `<label title="${joint}">${joint.replace(/_/g, " ")}</label>`
        + `<div class="track"><div class="fill"></div></div><output></output>`;
      box.appendChild(row);
    }
    effortBuilt = true;
  }

  for (const row of box.children) {
    const r = e.joints[row.dataset.joint];
    if (!r) continue;
    const cls = r.strain >= 1 ? "bad" : r.strain >= 0.8 ? "warn" : "";
    const fill = row.querySelector(".fill");
    fill.style.width = `${Math.min(100, r.strain * 100).toFixed(0)}%`;
    fill.className = `fill ${cls}`;
    const out = row.querySelector("output");
    const faults = r.faults || [];
    // A fault the servo is already reporting beats any number about how close it is
    // to one — that prediction has already come true.
    out.textContent = faults.length
      ? faults[0].toUpperCase()
      : r.current_ma === null
        ? `${Math.abs(r.load).toFixed(0)}%`
        : `${Math.round(r.current_ma)} mA`;
    out.className = faults.length ? "bad" : cls;
    if (faults.length) fill.className = "fill bad";
    const bits = [`${Math.abs(r.load).toFixed(1)}% of torque, overload trips at ${r.overload}%`];
    if (r.temp_c !== null && r.temp_c !== undefined) bits.push(`${r.temp_c}°C`);
    if (faults.length) bits.push(`fault: ${faults.join(", ")}`);
    out.title = bits.join(" · ");
  }

  const hottest = joints
    .map((j) => e.joints[j].temp_c)
    .filter((t) => t !== null && t !== undefined);
  if (hottest.length) {
    hint.textContent += ` Hottest servo ${Math.max(...hottest)}°C.`;
  }
}

function renderGrip() {
  const f = S.force;
  $("gripsettings").hidden = !f;
  if (!f) return;
  const box = $("grip");
  if (focusInside(box)) return;
  $("fguard").value = f.guard;
  $("fhold").value = f.hold;
  $("fgriptq").value = f.grip_torque;
  $("farmtq").value = f.arm_torque;
  // The floors come from the server, so the spinner cannot walk into a value it
  // would then reject.
  $("fgriptq").min = f.min_grip_torque;
  $("farmtq").min = f.min_arm_torque;

  // What the servos actually granted, which is not always what was asked for: the
  // EEPROM Max_Torque_Limit is the lower ceiling, and lerobot writes the gripper's
  // down to 50% on every connect. Reporting the request instead would overstate the
  // force the arm can apply.
  const short = [
    ["grip", f.granted_grip_torque, f.grip_torque],
    ["arm", f.granted_arm_torque, f.arm_torque],
  ].filter(([, granted, want]) => granted !== null && granted !== undefined && granted < want - 0.5);

  $("griphint").textContent = short.length
    ? short.map(([n, granted, want]) =>
        `${n} asked ${Math.round(want)}% but the servo grants ${Math.round(granted)}%`).join("; ")
      + " — its Max_Torque_Limit is the lower ceiling."
    : S.connected
      ? "Torque ceilings reset when the arm is powered off, and are re-applied on connect."
      : "Applied to the servos on connect. Guard and firmness apply to live runs only.";
  const busy = !!(S.run && S.run.active);
  box.querySelectorAll("input").forEach((i) => { i.disabled = busy; });
}

async function sendGrip() {
  const out = await post("set_force", {
    guard: parseFloat($("fguard").value),
    hold: parseFloat($("fhold").value),
    grip_torque: parseFloat($("fgriptq").value),
    arm_torque: parseFloat($("farmtq").value),
  });
  if (!out) { document.activeElement?.blur(); renderGrip(); }
  return out;
}
["fguard", "fhold", "fgriptq", "farmtq"].forEach((id) => { $(id).onchange = sendGrip; });

function renderMacroSelect() {
  const sel = $("macroselect");
  const names = Object.keys(S.macros);
  const want = editor.name;

  if (!want && names.length) { loadMacro(names[0]); return; }
  if (focusInside(sel) || unchanged("macros", `${names.join("|")} ${want} ${editor.dirty}`)) return;

  sel.innerHTML = "";
  if (!names.length) {
    sel.innerHTML = `<option value="">— no macros —</option>`;
  }
  for (const name of names) {
    const opt = document.createElement("option");
    opt.value = name; opt.textContent = name + (editor.dirty && name === want ? " •" : "");
    sel.appendChild(opt);
  }
  if (want && !names.includes(want)) {
    const opt = document.createElement("option");
    opt.value = want; opt.textContent = want + " (new)";
    sel.appendChild(opt);
  }
  sel.value = want;
}

function loadMacro(name) {
  const m = S.macros[name];
  editor = {
    name,
    repeat: m ? m.repeat : 1,
    steps: m ? JSON.parse(JSON.stringify(m.steps)) : [],
    dirty: false,
  };
  $("repeatinput").value = editor.repeat;
  renderMacroSelect();
  renderSteps(true);
}

// `force` comes from a direct edit, where the list must redraw even though the
// user's focus is still on the button or menu that caused the change.
function renderSteps(force = false) {
  const ol = $("steplist");
  const poseNames = Object.keys(S.poses);
  const sig = JSON.stringify([editor.name, editor.steps, poseNames]);
  if (!force && (focusInside(ol) || unchanged("steps", sig))) return applyStepHighlight();
  signatures.steps = sig;

  ol.innerHTML = "";
  if (!editor.steps.length) {
    ol.innerHTML = `<li class="empty">no steps — add one below</li>`;
    return;
  }

  editor.steps.forEach((step, i) => {
    const li = document.createElement("li");

    const kind = document.createElement("span");
    kind.className = "kind";
    kind.textContent = step.kind;
    li.appendChild(kind);

    if (step.kind === "goto") {
      const sel = document.createElement("select");
      sel.className = "grow";
      for (const n of poseNames) {
        const o = document.createElement("option");
        o.value = n; o.textContent = n;
        sel.appendChild(o);
      }
      if (!poseNames.includes(step.pose)) {
        const o = document.createElement("option");
        o.value = step.pose || ""; o.textContent = `${step.pose || "?"} (missing)`;
        sel.appendChild(o);
      }
      sel.value = step.pose || "";
      sel.onchange = () => { step.pose = sel.value; markDirty(); };
      li.appendChild(sel);
      li.appendChild(durationInput(step));

    } else if (step.kind === "grip") {
      const sel = document.createElement("select");
      sel.className = "grow";
      for (const v of ["close", "open", "custom"]) {
        const o = document.createElement("option");
        o.value = v; o.textContent = v;
        sel.appendChild(o);
      }
      const isNamed = step.value === "open" || step.value === "close";
      sel.value = isNamed ? step.value : "custom";
      sel.onchange = () => {
        step.value = sel.value === "custom" ? 45 : sel.value;
        // Switching to or from "custom" adds or drops the angle box beside it.
        markDirty(); renderSteps(true);
      };
      li.appendChild(sel);

      if (!isNamed) {
        const num = document.createElement("input");
        num.type = "number"; num.className = "num";
        num.min = 0; num.max = 100; num.step = 1;
        num.value = Number(step.value) || 0;
        num.onchange = () => { step.value = parseFloat(num.value); markDirty(); };
        li.appendChild(num);
      }

      // Only a close can fail to find something. Offering the guard on an open step
      // invites checking it, and the run then aborts on a step that worked.
      const opens = step.value === "open";
      const guard = document.createElement("label");
      guard.className = "stopempty";
      guard.title = opens
        ? "Only applies to closing the jaws — there is nothing to grab when opening"
        : "Halt the macro if the jaws close on nothing (needs a connected arm)";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.disabled = opens;
      box.checked = !!step.stop_if_empty && !opens;
      box.onchange = () => { step.stop_if_empty = box.checked; markDirty(); };
      guard.append(box, document.createTextNode("guard"));
      if (opens) guard.classList.add("off");
      li.appendChild(guard);
      li.appendChild(durationInput(step));

    } else {
      const num = document.createElement("input");
      num.type = "number"; num.className = "num grow";
      num.min = 0; num.max = 300; num.step = 0.1;
      num.value = step.seconds ?? 0;
      num.onchange = () => { step.seconds = parseFloat(num.value); markDirty(); };
      const unit = document.createElement("span");
      unit.className = "pmeta"; unit.textContent = "s";
      li.append(num, unit);
    }

    li.append(
      moveButton(i, -1, "▲"),
      moveButton(i, +1, "▼"),
      removeButton(i),
    );
    ol.appendChild(li);
  });
  applyStepHighlight();
}

// Which step is running changes several times a second. Repainting two class
// names keeps that off the rebuild path, so a run cannot disturb the editor.
function applyStepHighlight() {
  const run = S.run || {};
  if (!editor.steps.length) return;
  [...$("steplist").children].forEach((li, i) => {
    li.classList.toggle("active", !!run.active && run.step_index === i);
    li.classList.toggle("bad", !run.active && run.error_step === i);
  });
}

function durationInput(step) {
  const wrap = document.createElement("input");
  wrap.type = "number"; wrap.className = "num";
  wrap.min = 0.1; wrap.max = 60; wrap.step = 0.1;
  wrap.value = step.duration ?? 2;
  wrap.title = "seconds of travel";
  wrap.onchange = () => { step.duration = parseFloat(wrap.value); markDirty(); };
  return wrap;
}

function moveButton(i, delta, glyph) {
  const b = document.createElement("button");
  b.className = `mv ${delta < 0 ? "up" : "down"}`;
  b.textContent = glyph;
  b.disabled = (delta < 0 && i === 0) || (delta > 0 && i === editor.steps.length - 1);
  b.onclick = () => {
    const j = i + delta;
    [editor.steps[i], editor.steps[j]] = [editor.steps[j], editor.steps[i]];
    markDirty();
    renderSteps(true);
    // The row moved out from under the pointer. Put focus on the same arrow at
    // its new position so a step can be walked up a list without re-aiming.
    const arrow = $("steplist").children[j]?.querySelector(delta < 0 ? ".mv.up" : ".mv.down");
    if (arrow && !arrow.disabled) arrow.focus();
  };
  return b;
}

function removeButton(i) {
  const b = document.createElement("button");
  b.className = "rm"; b.textContent = "×";
  b.onclick = () => { editor.steps.splice(i, 1); markDirty(); renderSteps(true); };
  return b;
}

function markDirty() { editor.dirty = true; renderMacroSelect(); }

function renderReadouts() {
  const [x, y, z] = S.ee_xyz_m;
  $("rx").textContent = `${(x * 100).toFixed(1)} cm`;
  $("ry").textContent = `${(y * 100).toFixed(1)} cm`;
  $("rz").textContent = `${(z * 100).toFixed(1)} cm`;

  const c = $("rclear");
  if (S.clearance_mm === null) {
    c.textContent = "—"; c.className = "";
  } else {
    c.textContent = `${S.clearance_mm.toFixed(1)} mm`;
    c.className = S.clearance_mm < 0 ? "bad" : (S.clearance_mm < 5 ? "warn" : "");
  }
}

function renderRun() {
  const run = S.run || {};
  const live = run.active && run.live;

  $("livebanner").hidden = !live;
  document.title = live ? "● LIVE — SO-101 Studio" : "SO-101 Studio";

  $("dryrunbtn").hidden = run.active;
  $("liverunbtn").hidden = run.active;
  $("stopbtn").hidden = !run.active;
  $("liverunbtn").disabled = !S.connected;
  $("liverunbtn").title = S.connected ? "" : "Connect an arm first";

  $("progresswrap").hidden = !run.active;
  $("progressbar").style.width = `${(run.fraction || 0) * 100}%`;
}

function renderLog() {
  const box = $("log");
  const entries = S.log || [];
  // Rebuilding drops any text the user has selected, so only do it on a new line.
  if (unchanged("log", `${entries.length}:${entries.at(-1)?.message ?? ""}`)) return;

  const atBottom = box.parentElement.scrollTop + box.parentElement.clientHeight
    >= box.parentElement.scrollHeight - 8;
  box.innerHTML = entries
    .map((e) => `<div class="${e.level}"><span class="t">${e.t}</span>${escapeHtml(e.message)}</div>`)
    .join("");
  if (atBottom) box.parentElement.scrollTop = box.parentElement.scrollHeight;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// ------------------------------------------------------------------ actions

$("connectbtn").onclick = () => {
  if (S.connected) return post("disconnect");
  const port = $("portinput").value.trim();
  if (!port) return toast("Enter the arm's serial port first.");
  return post("connect", { port });
};

$("torquebtn").onclick = () => post("torque", { on: !S.torque });

$("mirrorbox").onchange = (e) => post("mirror", { on: e.target.checked });

$("recordbtn").onclick = async () => {
  const name = $("posename").value.trim();
  if (!name) return toast("Give the pose a name first.");
  if (S.poses[name] && !confirm(`Overwrite existing pose "${name}"?`)) return;
  const out = await post("record_pose", { name });
  if (out) $("posename").value = "";
};
$("posename").onkeydown = (e) => { if (e.key === "Enter") $("recordbtn").click(); };

$("macroselect").onchange = (e) => {
  if (editor.dirty && !confirm("Discard unsaved changes to this macro?")) {
    e.target.value = editor.name;
    return;
  }
  loadMacro(e.target.value);
};

$("newmacrobtn").onclick = () => {
  const name = prompt("New macro name:");
  if (!name) return;
  editor = { name: name.trim(), repeat: 1, steps: [], dirty: true };
  $("repeatinput").value = 1;
  renderMacroSelect(); renderSteps(true);
};

$("delmacrobtn").onclick = async () => {
  if (!editor.name || !S.macros[editor.name]) return;
  if (!confirm(`Delete macro "${editor.name}"?`)) return;
  await post("delete_macro", { name: editor.name });
  editor = { name: "", repeat: 1, steps: [], dirty: false };
  render();
};

document.querySelectorAll("[data-add]").forEach((btn) => {
  btn.onclick = () => {
    const kind = btn.dataset.add;
    const first = Object.keys(S.poses)[0] || "";
    if (kind === "goto") editor.steps.push({ kind, pose: first, duration: 2 });
    else if (kind === "grip") editor.steps.push({ kind, value: "close", duration: 1, stop_if_empty: false });
    else editor.steps.push({ kind, seconds: 0.5 });
    markDirty(); renderSteps(true);
  };
});

$("repeatinput").onchange = () => {
  editor.repeat = Math.max(1, parseInt($("repeatinput").value, 10) || 1);
  markDirty();
};

async function saveMacro() {
  if (!editor.name) { toast("Name the macro first (+)."); return false; }
  const out = await post("save_macro", {
    name: editor.name, repeat: editor.repeat, steps: editor.steps,
  });
  if (out) editor.dirty = false;
  return !!out;
}
$("savemacrobtn").onclick = saveMacro;

async function startRun(live) {
  if (!editor.name) return toast("Nothing to run.");
  // Running what is on screen rather than the last saved version is what anyone
  // expects, so save first and only run if that succeeded.
  if (editor.dirty && !(await saveMacro())) return;
  if (live) {
    const n = editor.steps.length * editor.repeat;
    if (!confirm(
      `Run "${editor.name}" on the REAL ARM?\n\n` +
      `${n} steps will execute and the arm will move.\n` +
      `Make sure its path is clear.`
    )) return;
  }
  await post("run", { macro: editor.name, live });
}

$("dryrunbtn").onclick = () => startRun(false);
$("liverunbtn").onclick = () => startRun(true);
$("stopbtn").onclick = () => post("stop");

// Space bar stops a live run without hunting for the button.
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && S && S.run && S.run.active && e.target.tagName !== "INPUT") {
    e.preventDefault();
    post("stop");
  }
});

// ------------------------------------------------------------------ boot

poll();
setInterval(poll, 120);
