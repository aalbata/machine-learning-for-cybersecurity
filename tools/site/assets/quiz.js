// Self-check quiz. Questions come from the JSON block on the page; the
// options are shuffled every time the page loads or the quiz is reset.
(function () {
  var data = JSON.parse(document.getElementById("quiz-data").textContent);
  var root = document.getElementById("quiz");

  function shuffled(n) {
    var a = [];
    for (var i = 0; i < n; i++) a.push(i);
    for (var j = n - 1; j > 0; j--) {
      var k = Math.floor(Math.random() * (j + 1));
      var t = a[j]; a[j] = a[k]; a[k] = t;
    }
    return a;
  }

  function el(tag, cls, htmlText) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (htmlText !== undefined) e.innerHTML = htmlText;  // trusted, built from the course sources
    return e;
  }

  function render() {
    root.innerHTML = "";
    data.forEach(function (q, qi) {
      var box = el("div", "q");
      var stem = el("div", "q-stem", "<p><b>" + (qi + 1) + ".</b></p>" + q.q);
      stem.id = "stem" + qi;
      box.setAttribute("role", "radiogroup");
      box.setAttribute("aria-labelledby", stem.id);
      box.appendChild(stem);
      var order = shuffled(q.options.length);
      order.forEach(function (oi) {
        var label = el("label");
        var input = document.createElement("input");
        input.type = "radio";
        input.name = "q" + qi;
        input.value = String(oi);
        label.appendChild(input);
        label.appendChild(el("span", "", q.options[oi]));
        box.appendChild(label);
      });
      root.appendChild(box);
    });
    var check = el("button", "", "Check answers");
    check.type = "button";
    check.addEventListener("click", grade);
    root.appendChild(check);
    if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([root]);
  }

  function grade() {
    var correct = 0;
    var boxes = root.querySelectorAll(".q");
    data.forEach(function (q, qi) {
      var box = boxes[qi];
      var chosen = box.querySelector("input:checked");
      box.querySelectorAll("label").forEach(function (label) {
        var input = label.querySelector("input");
        input.disabled = true;
        // The words repeat what the colors show, for readers who cannot tell the colors apart.
        if (Number(input.value) === q.answer) {
          label.classList.add("right");
          label.appendChild(el("span", "tag", "Right answer"));
        } else if (input.checked) {
          label.classList.add("wrong");
          label.appendChild(el("span", "tag", "Your answer"));
        }
      });
      var ok = chosen && Number(chosen.value) === q.answer;
      if (ok) correct++;
      box.appendChild(el("p", "verdict", ok ? "Correct." : (chosen ? "Not quite." : "Not answered.")));
      box.appendChild(el("div", "explain", q.explain));
    });
    root.querySelector("button").remove();
    var score = el("p", "score", "You answered " + correct + " of " + data.length + " correctly.");
    score.setAttribute("role", "status");
    root.appendChild(score);
    var again = el("button", "secondary", "Try again with the options reshuffled");
    again.type = "button";
    again.addEventListener("click", function () { render(); window.scrollTo(0, root.offsetTop - 80); });
    root.appendChild(again);
    if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([root]);
  }

  render();
})();
