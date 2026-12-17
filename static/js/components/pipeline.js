// js/components/pipeline.js — Renderer timeline tahapan pipeline dengan animasi berurutan
function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function renderPipeline(container, stages, animate = true) {
  if (!container) return;
  container.innerHTML = stages
    .map(
      (s) => `
      <div class="stage-card" data-step="${s.step}">
        <div class="stage-head">
          <span class="stage-num">${s.step}</span>
          <span class="stage-title">${escapeHtml(s.name)}</span>
        </div>
        <div class="stage-body">${escapeHtml(typeof s.detail === 'string' ? s.detail : JSON.stringify(s.detail))}</div>
      </div>`
    )
    .join('');

  const cards = container.querySelectorAll('.stage-card');
  cards.forEach((card, idx) => {
    if (animate) {
      setTimeout(() => card.classList.add('active'), 85 * idx);
    } else {
      card.classList.add('active');
    }
  });
}
