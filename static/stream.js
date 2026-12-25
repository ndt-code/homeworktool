(() => {
  "use strict";

  // Typing effect. Providers send text in uneven lumps; this reveals it smoothly.
  // draw(text) receives a growing part of the text.
  function createTyper(draw) {
    const instant = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let target = "";
    let shown = 0;
    let timer = null;
    let finishing = null;

    // Hold back a formula until its closing $ has arrived, so raw LaTeX does not flash by
    function holdOpenFormula(text) {
      if ((text.match(/\$\$/g) || []).length % 2) return text.slice(0, text.lastIndexOf("$$"));
      const line = text.slice(text.lastIndexOf("\n") + 1);
      if ((line.replace(/\$\$/g, "").match(/(?<!\\)\$/g) || []).length % 2) return text.slice(0, text.lastIndexOf("$"));
      return text;
    }

    function stop() {
      clearInterval(timer);
      timer = null;
      if (finishing) finishing();
      finishing = null;
    }

    function tick() {
      const left = target.length - shown;
      if (left <= 0) {
        if (finishing) stop();
        return;
      }
      shown += instant ? left : Math.max(3, Math.ceil(left / (finishing ? 4 : 12)));
      draw(holdOpenFormula(target.slice(0, shown)));
    }

    return {
      push(text) {
        target = text;
        shown = Math.min(shown, text.length);
        timer ||= setInterval(tick, 45);
      },
      // Resolves once everything is on screen. The caller then draws the final text itself.
      finish() {
        if (!timer) return Promise.resolve();
        return new Promise((resolve) => {
          finishing = resolve;
          setTimeout(stop, 1200);
        });
      },
      cancel: stop,
    };
  }

  // Progress shown while waiting: elapsed time, plus what the model is thinking about if it tells us
  function createProgress(box) {
    const label = box.querySelector(".loading-label");
    const thoughts = box.querySelector(".thinking-text");
    let verb = "";
    let started = 0;
    let timer = null;
    const update = () => {
      label.textContent = `${verb}... ${Math.floor((Date.now() - started) / 1000)}s`;
    };
    return {
      start(text) {
        clearInterval(timer);
        verb = text;
        started = Date.now();
        thoughts.textContent = "";
        thoughts.classList.add("hidden");
        box.classList.remove("compact", "hidden");
        update();
        timer = setInterval(update, 500);
      },
      think(text) {
        verb = "Thinking";
        const clean = text.replace(/[*#`]/g, "").replace(/\s+/g, " ").trim();
        thoughts.textContent = clean.length > 260 ? `…${clean.slice(-260)}` : clean;
        thoughts.classList.toggle("hidden", !clean);
        update();
      },
      // Text is arriving: keep only the small line with the Stop button
      write() {
        verb = "Writing";
        thoughts.classList.add("hidden");
        box.classList.add("compact");
        update();
      },
      stop() {
        clearInterval(timer);
        timer = null;
        box.classList.add("hidden");
      },
    };
  }

  window.ISearchStream = { createTyper, createProgress };
})();
