const METHOD_LABELS = {
  livesketch: "Live-Sketch",
  flipsketch: "FlipSketch",
  groupsketch: "GroupSketch",
  mosketch: "MoSketch",
  dynamicrafter: "DynamiCrafter",
  dynami: "DynamiCrafter",
  cogvideox: "CogVideoX",
  cogvideo: "CogVideoX",
  ours: "Ours",
};

const methodLabel = (value) => METHOD_LABELS[value.toLowerCase().replace(/[^a-z0-9]/g, "")] || value;

class ComparisonGallery {
  constructor(root, samples) {
    this.root = root;
    this.samples = samples;
    this.index = 0;
    this.row = root.querySelector("[data-result-row]");
    this.name = root.querySelector("[data-sample-name]");
    this.count = root.querySelector("[data-sample-count]");
    this.caption = root.querySelector("[data-sample-caption]");
    this.dots = root.querySelector("[data-sample-dots]");
    this.previous = root.querySelector("[data-prev]");
    this.next = root.querySelector("[data-next]");
    this.stage = root.querySelector(".gallery-stage");
    this.bind();
    this.renderDots();
    this.render(false);
  }

  bind() {
    this.previous.addEventListener("click", () => this.go(this.index - 1, -1));
    this.next.addEventListener("click", () => this.go(this.index + 1, 1));
    this.stage.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") this.go(this.index - 1, -1);
      if (event.key === "ArrowRight") this.go(this.index + 1, 1);
    });
  }

  renderDots() {
    this.dots.replaceChildren(...this.samples.map((sample, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample-dot";
      button.setAttribute("aria-label", `Show ${sample.title}`);
      button.addEventListener("click", () => this.go(index, index >= this.index ? 1 : -1));
      return button;
    }));
  }

  go(index, direction) {
    const length = this.samples.length;
    if (length < 2) return;
    this.index = (index + length) % length;
    this.render(true, direction);
  }

  render(animate = true, direction = 1) {
    const sample = this.samples[this.index];
    const media = [];
    if (sample.input) media.push({ label: "Input", src: sample.input, kind: "input" });
    media.push(...sample.results.map((result) => ({ ...result, label: methodLabel(result.method), kind: "result" })));

    this.name.textContent = sample.title;
    this.count.textContent = `${String(this.index + 1).padStart(2, "0")} / ${String(this.samples.length).padStart(2, "0")}`;
    this.caption.textContent = sample.caption || "Coming soon";
    this.row.style.setProperty("--media-count", Math.max(media.length, 1));
    this.row.replaceChildren(...media.map((item) => this.createCard(item)));
    [...this.dots.children].forEach((dot, index) => dot.classList.toggle("is-active", index === this.index));
    this.previous.disabled = this.samples.length < 2;
    this.next.disabled = this.samples.length < 2;

    if (animate && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      this.row.animate(
        [
          { opacity: 0, transform: `translateX(${direction * 28}px)` },
          { opacity: 1, transform: "translateX(0)" },
        ],
        { duration: 420, easing: "cubic-bezier(.22,.8,.3,1)" },
      );
    }
  }

  createCard(item) {
    const card = document.createElement("figure");
    card.className = `comparison-media-card${item.kind === "input" ? " is-input" : ""}${item.label === "Ours" ? " is-ours" : ""}`;
    const media = document.createElement("div");
    media.className = "comparison-media";
    const extension = item.src.split("?")[0].split(".").pop().toLowerCase();

    if (extension === "mp4" || extension === "webm") {
      const video = document.createElement("video");
      video.src = item.src;
      video.autoplay = true;
      video.loop = true;
      video.muted = true;
      video.playsInline = true;
      video.preload = "metadata";
      video.setAttribute("aria-label", `${item.label} animation result`);
      media.append(video);
    } else {
      const image = document.createElement("img");
      image.src = item.src;
      image.alt = item.kind === "input" ? "Input vector sketch" : `${item.label} animation result`;
      image.loading = "lazy";
      image.decoding = "async";
      media.append(image);
    }

    const caption = document.createElement("figcaption");
    const label = document.createElement("strong");
    label.textContent = item.label;
    const type = document.createElement("span");
    type.textContent = item.kind === "input" ? "Source sketch" : "Animated output";
    caption.append(label, type);
    card.append(media, caption);
    return card;
  }
}

const initializeGalleries = async () => {
  let data;
  try {
    const response = await fetch("comparisons/manifest.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`Manifest returned ${response.status}`);
    data = await response.json();
  } catch (error) {
    console.error("Unable to load comparison data.", error);
    document.querySelectorAll("[data-gallery]").forEach((gallery) => {
      gallery.innerHTML = '<p class="gallery-error">Comparison data could not be loaded.</p>';
    });
    return;
  }

  document.querySelectorAll("[data-gallery]").forEach((gallery) => {
    const samples = data.groups?.[gallery.dataset.gallery] || [];
    if (samples.length) new ComparisonGallery(gallery, samples);
    else gallery.hidden = true;
  });
};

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
  }, { threshold: .1 });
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

  const stageVisual = document.querySelector("[data-stage-visual]");
  document.querySelectorAll("[data-stage]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-stage]").forEach((item) => {
        const selected = item === button;
        item.classList.toggle("is-active", selected);
        item.setAttribute("aria-selected", String(selected));
      });
      if (stageVisual) {
        stageVisual.dataset.stageVisual = button.dataset.stage;
        stageVisual.setAttribute("aria-labelledby", button.id);
      }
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

  initializeGalleries();
};

document.addEventListener("DOMContentLoaded", initPage);
