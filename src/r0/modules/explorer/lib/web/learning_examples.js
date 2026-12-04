"use strict";
function evaluateLearningRow() {
  const x0 = Number($("learn-x0").value), x1 = Number($("learn-x1").value);
  const output = $("learn-route-result");
  if (!$("learn-x0").value.trim() || !$("learn-x1").value.trim() || !Number.isFinite(x0) || !Number.isFinite(x1)) {
    output.textContent = "Enter two finite example values."; return;
  }
  const left = x0 <= 0.25;
  const stump = left ? -2 : 3;
  const depthTwo = left ? (x1 <= 0.5 ? -2 : -1) : 3;
  const path = left ? `x0 ≤ 0.25 → x1 ${x1 <= 0.5 ? "≤" : ">"} 0.5` : "x0 > 0.25 → repeated test is false";
  output.textContent = `Example row (${x0}, ${x1}): stump = ${stump}; depth-two = ${depthTwo}. Path: ${path}.`;
}
$("learn-route").onclick = evaluateLearningRow;
evaluateLearningRow();
