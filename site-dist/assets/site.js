const DEFAULT_METHODS = [
  "CogVideoX",
  "DynamiCrafter",
  "FlipSketch",
  "Live-Sketch",
  "MoSketch",
  "GroupSketch",
  "Ours",
];

const STAGE_COPY = {
  reconstruct: {
    index: "A—C",
    title: "Recover complete, animation-ready objects",
    body: "Instruction-conditioned reasoning localizes each object, decomposes the sketch into ordered layers, and completes geometry hidden behind occlusions.",
  },
  motion: {
    index: "A—C",
    title: "Plan motion, then preserve the drawing",
    body: "Object-level trajectories guide rigid and deformable motion while drift, smoothing, and acceleration objectives stabilize the final vector animation.",
  },
};

const normalizeMethod = (name) => name.toLowerCase().replace(/[^a-z0-9]/g, "");

class ComparisonGallery {
  constructor(root) {
    this.root = root;
    this.track = root.querySelector("[data-carousel-track]");
    this.viewport = root.querySelector("[data-carousel-viewport]");
    this.dots = root.querySelector("[data-carousel-dots]");
    this.picker = document.querySelector("[data-sample-picker]");
    this.inputMedia = document.querySelector("[data-input-media]");
    this.sampleName = document.querySelector("[data-sample-name]");
    this.resultCount = root.querySelector("[data-result-count]");
    this.index = 0;
    this.sampleIndex = 0;
    this.samples = [];
    this.dragStart = null;
    this.autoplay = null;
    this.bind();
  }

  bind() {
    this.root.querySelector("[data-prev]").addEventListener("click", () => this.go(this.index - 1));
    this.root.querySelector("[data-next]").addEventListener("click", () => this.go(this.index + 1));
    this.root.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") this.go(this.index - 1);
      if (event.key === "ArrowRight") this.go(this.index + 1);
    });
    this.viewport.addEventListener("pointerdown", (event) => {
      this.dragStart = event.clientX;
      this.viewport.classList.add("is-dragging");
      this.viewport.setPointerCapture(event.pointerId);
    });
    this.viewport.addEventListener("pointerup", (event) => {
      if (this.dragStart !== null) {
        const delta = event.clientX - this.dragStart;
        if (Math.abs(delta) > 45) this.go(this.index + (delta < 0 ? 1 : -1));
      }
      this.dragStart = null;
      this.viewport.classList.remove("is-dragging");
    });
    this.viewport.addEventListener("pointercancel", () => {
      this.dragStart = null;
      this.viewport.classList.remove("is-dragging");
    });
    this.root.addEventListener("mouseenter", () => this.stopAutoplay());
    this.root.addEventListener("mouseleave", () => this.startAutoplay());
    window.addEventListener("resize", () => this.update(false));
  }

  async init() {
    try {
      const response = await fetch("comparisons/manifest.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`Manifest returned ${response.status}`);
      const data = await response.json();
      this.samples = Array.isArray(data.samples) ? data.samples : [];
    } catch (error) {
      console.warn("Comparison manifest unavailable; using the built-in mock sample.", error);
    }

    if (!this.samples.length) {
      this.samples = [{ id: "mock-study", title: "Mock study", input: "comparisons/mock-study/input.svg", results: [] }];
    }
    this.renderPicker();
    this.renderSample(0);
  }

  renderPicker() {
    this.picker.replaceChildren(...this.samples.map((sample, index) => {
      const button = document.createElement("button");
      button.className = `sample-button${index === this.sampleIndex ? " is-active" : ""}`;
      button.type = "button";
      button.textContent = sample.title || sample.id || `Sample ${index + 1}`;
      button.addEventListener("click", () => this.renderSample(index));
      return button;
    }));
    this.picker.hidden = this.samples.length < 2;
  }

  prepareResults(sample) {
    const discovered = Array.isArray(sample.results) ? sample.results : [];
    const byName = new Map(discovered.map((item) => [normalizeMethod(item.method || ""), item]));
    const defaults = DEFAULT_METHODS.map((method) => byName.get(normalizeMethod(method)) || { method, mock: true });
    const additional = discovered.filter((item) => !DEFAULT_METHODS.some((method) => normalizeMethod(method) === normalizeMethod(item.method || "")));
    return [...defaults, ...additional];
  }

  renderSample(index) {
    this.sampleIndex = index;
    this.index = 0;
    const sample = this.samples[index];
    const results = this.prepareResults(sample);
    this.results = results;
    this.sampleName.textContent = sample.title || sample.id || `Sample ${index + 1}`;
    this.inputMedia.replaceChildren();
    if (sample.input) {
      const image = document.createElement("img");
      image.src = sample.input;
      image.alt = `Input sketch for ${this.sampleName.textContent}`;
      image.loading = "lazy";
      this.inputMedia.append(image);
    } else {
      this.inputMedia.innerHTML = '<div class="mock-animation" aria-label="Mock input sketch"><span class="mock-path"></span></div>';
    }

    this.track.replaceChildren(...results.map((result, resultIndex) => this.createCard(result, resultIndex)));
    this.dots.replaceChildren(...results.map((result, resultIndex) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `carousel-dot${resultIndex === 0 ? " is-active" : ""}`;
      button.setAttribute("aria-label", `Show ${result.method}`);
      button.addEventListener("click", () => this.go(resultIndex));
      return button;
    }));
    this.resultCount.textContent = `${results.length} methods`;
    [...this.picker.children].forEach((button, buttonIndex) => button.classList.toggle("is-active", buttonIndex === index));
    this.update(false);
    this.startAutoplay();
  }

  createCard(result, index) {
    const card = document.createElement("article");
    card.className = `result-card${normalizeMethod(result.method) === "ours" ? " is-ours" : ""}`;
    const inner = document.createElement("div");
    inner.className = "result-card-inner";
    const media = document.createElement("div");
    media.className = "result-media";

    if (result.src && !result.mock) {
      const image = document.createElement("img");
      image.src = result.src;
      image.alt = `${result.method} animation result`;
      image.loading = index < 2 ? "eager" : "lazy";
      image.decoding = "async";
      media.append(image);
    } else {
      media.innerHTML = `<div class="mock-animation" style="animation-delay: ${index * -0.27}s"><span class="mock-path"></span><span class="mock-badge">Mock preview</span></div>`;
    }

    const meta = document.createElement("div");
    meta.className = "result-meta";
    const method = document.createElement("strong");
    method.textContent = result.method;
    const status = document.createElement("span");
    status.textContent = result.mock ? "GIF coming soon" : "GIF result";
    meta.append(method, status);
    inner.append(media, meta);
    card.append(inner);
    return card;
  }

  visibleCards() {
    return window.matchMedia("(min-width: 981px)").matches ? 2 : 1;
  }

  go(index) {
    const max = Math.max(0, this.results.length - this.visibleCards());
    this.index = index < 0 ? max : index > max ? 0 : index;
    this.update();
  }

  update(animate = true) {
    const visible = this.visibleCards();
    const max = Math.max(0, this.results.length - visible);
    this.index = Math.min(this.index, max);
    this.track.style.transitionDuration = animate ? "" : "0s";
    this.track.style.transform = `translate3d(-${this.index * (100 / visible)}%, 0, 0)`;
    [...this.dots.children].forEach((dot, dotIndex) => dot.classList.toggle("is-active", dotIndex === this.index));
  }

  startAutoplay() {
    this.stopAutoplay();
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    this.autoplay = window.setInterval(() => this.go(this.index + 1), 4200);
  }

  stopAutoplay() {
    window.clearInterval(this.autoplay);
  }
}

const initPage = () => {
  document.querySelector("[data-year]").textContent = new Date().getFullYear();
  const header = document.querySelector("[data-header]");
  const glow = document.querySelector(".pointer-glow");

  window.addEventListener("scroll", () => header.classList.toggle("is-scrolled", window.scrollY > 24), { passive: true });
  window.addEventListener("pointermove", (event) => {
    glow.style.left = `${event.clientX}px`;
    glow.style.top = `${event.clientY}px`;
    document.querySelectorAll("[data-parallax]").forEach((item) => {
      const amount = Number(item.dataset.parallax);
      item.style.transform = `translate(${(event.clientX - innerWidth / 2) * amount}px, ${(event.clientY - innerHeight / 2) * amount}px)`;
    });
  }, { passive: true });

  const revealObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        revealObserver.unobserve(entry.target);
      }
    });
  }, { threshold: .12 });
  document.querySelectorAll(".reveal").forEach((item, index) => {
    item.style.transitionDelay = `${Math.min(index % 4, 3) * 70}ms`;
    revealObserver.observe(item);
  });

  const navLinks = [...document.querySelectorAll(".desktop-nav a")];
  const sectionObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      navLinks.forEach((link) => link.classList.toggle("is-active", link.hash === `#${entry.target.id}`));
    });
  }, { rootMargin: "-25% 0px -65%", threshold: 0 });
  navLinks.forEach((link) => {
    const section = document.querySelector(link.hash);
    if (section) sectionObserver.observe(section);
  });

  document.querySelectorAll("[data-stage]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-stage]").forEach((item) => {
        const selected = item === button;
        item.classList.toggle("is-active", selected);
        item.setAttribute("aria-selected", String(selected));
      });
      const copy = STAGE_COPY[button.dataset.stage];
      const detail = document.querySelector("[data-stage-detail]");
      detail.animate([{ opacity: .25, transform: "translateY(8px)" }, { opacity: 1, transform: "none" }], { duration: 360, easing: "ease-out" });
      detail.querySelector("span").textContent = copy.index;
      detail.querySelector("h3").textContent = copy.title;
      detail.querySelector("p").textContent = copy.body;
    });
  });

  const tilt = document.querySelector("[data-tilt]");
  tilt?.addEventListener("pointermove", (event) => {
    const rect = tilt.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width - .5;
    const y = (event.clientY - rect.top) / rect.height - .5;
    tilt.style.transform = `perspective(1200px) rotateX(${-y * 2.2}deg) rotateY(${x * 2.2}deg)`;
  });
  tilt?.addEventListener("pointerleave", () => { tilt.style.transform = ""; });

  const carousel = document.querySelector("[data-carousel]");
  if (carousel) new ComparisonGallery(carousel).init();
};

document.addEventListener("DOMContentLoaded", initPage);
