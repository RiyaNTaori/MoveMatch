const grid = document.getElementById("grid");
const genreSelect = document.getElementById("genre");
const levelSelect = document.getElementById("level");
const countLabel = document.getElementById("count");

const LEVEL_ORDER = { Beginner: 0, Advanced: 1 };

function formatDuration(s) {
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return m ? `${m}:${String(sec).padStart(2, "0")}` : `${sec}s`;
}

function render(clips) {
  const genre = genreSelect.value;
  const level = levelSelect.value;
  const shown = clips.filter((c) => (!genre || c.genre === genre) && (!level || c.level === level));
  countLabel.textContent = `${shown.length} routine${shown.length === 1 ? "" : "s"}`;
  grid.replaceChildren(...shown.map((c) => {
    const card = document.createElement("a");
    card.className = "card";
    card.href = `practice.html?id=${encodeURIComponent(c.id)}`;
    card.innerHTML = `
      <img loading="lazy" alt="">
      <div class="info">
        <div class="genre"></div>
        <div class="meta">
          <span class="badge ${c.level === "Advanced" ? "advanced" : ""}"></span>
          <span class="details"></span>
        </div>
      </div>`;
    card.querySelector("img").src = c.thumb;
    card.querySelector(".genre").textContent = c.genre;
    card.querySelector(".badge").textContent = c.level;
    card.querySelector(".details").textContent =
      `${formatDuration(c.duration_s)} · ${c.choreo}${c.dancer ? ` · dancer ${c.dancer.replace("d", "")}` : ""}`;
    return card;
  }));
}

async function main() {
  const library = await (await fetch("data/library.json")).json();
  const clips = library.clips.slice().sort((a, b) =>
    (LEVEL_ORDER[a.level] ?? 9) - (LEVEL_ORDER[b.level] ?? 9) || a.genre.localeCompare(b.genre) || a.id.localeCompare(b.id));

  for (const g of [...new Set(clips.map((c) => c.genre))].sort()) genreSelect.add(new Option(g, g));
  for (const l of [...new Set(clips.map((c) => c.level))].sort((a, b) => (LEVEL_ORDER[a] ?? 9) - (LEVEL_ORDER[b] ?? 9))) {
    levelSelect.add(new Option(l, l));
  }
  genreSelect.onchange = levelSelect.onchange = () => render(clips);
  render(clips);
}

main().catch((err) => {
  grid.textContent = `Could not load the library (${err.message}). Run "python serve.py" from the project folder.`;
});
