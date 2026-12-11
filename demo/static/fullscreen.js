(() => {
  "use strict";
  const button = document.getElementById("fullscreen-toggle");
  const root = document.body;
  const active = () => document.fullscreenElement || document.webkitFullscreenElement;

  function expand(enabled) {
    root.classList.toggle("monitor-expanded", enabled);
    const label = enabled ? "Thu nhỏ" : "Toàn màn hình";
    button.setAttribute("aria-pressed", String(enabled));
    button.setAttribute("aria-label", label);
    button.title = button.querySelector(".fullscreen-label").textContent = label;
  }

  button.addEventListener("click", () => {
    if (active()) {
      (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    } else if (root.classList.contains("monitor-expanded")) {
      expand(false);
    } else {
      // Keep the video and clickable feed together, including in embedded browsers.
      expand(true);
      const request = root.requestFullscreen || root.webkitRequestFullscreen;
      if (request) {
        try {
          const result = request.call(root);
          if (result) result.catch(() => expand(true));
        } catch {
          expand(true);
        }
      }
    }
  });
  for (const event of ["fullscreenchange", "webkitfullscreenchange"]) {
    document.addEventListener(event, () => expand(active() === root));
  }
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && !active() && root.classList.contains("monitor-expanded")
        && !document.querySelector("dialog[open]")) {
      expand(false);
      button.focus();
    }
  });
})();
