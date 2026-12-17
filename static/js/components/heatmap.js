// js/components/heatmap.js — Visualisasi matriks attention interaktif + token chips
function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function renderHeatmap(container, tokenContainer, tooltipEl, att) {
  if (!container) return;
  if (!att || !att.source_tokens || !att.weights || !att.weights.length) {
    container.innerHTML = '<span style="font-size:12.5px; color:var(--text-muted);">Visualisasi attention tersedia pada mode BiLSTM + Attention atau Pratinjau.</span>';
    if (tokenContainer) tokenContainer.innerHTML = '';
    if (tooltipEl) tooltipEl.textContent = '';
    return;
  }

  // Interactive source token chips
  if (tokenContainer) {
    tokenContainer.innerHTML = att.source_tokens
      .map((t, idx) => `<button type="button" class="tok-chip" data-col="${idx}">${escapeHtml(t)}</button>`)
      .join('');
  }

  let html = '<table class="heatmap"><thead><tr><th>Target \\ Sumber</th>';
  att.source_tokens.forEach((tok, ci) => {
    html += `<th data-col="${ci}">${escapeHtml(tok)}</th>`;
  });
  html += '</tr></thead><tbody>';

  att.target_tokens.forEach((tt, ri) => {
    html += `<tr><th data-row="${ri}">${escapeHtml(tt)}</th>`;
    (att.weights[ri] || []).forEach((w, ci) => {
      const alpha = Math.min(0.92, Math.max(0.06, w));
      const color = alpha > 0.48 ? '#ffffff' : 'inherit';
      html += `<td data-row="${ri}" data-col="${ci}" data-w="${w.toFixed(3)}" style="background:rgba(79,70,229,${alpha});color:${color};">${w.toFixed(2)}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table>';
  container.innerHTML = html;

  const highlightColumn = (colIdx) => {
    container.querySelectorAll('td').forEach((td) => {
      td.classList.toggle('highlight', Number(td.dataset.col) === colIdx);
    });
    if (tokenContainer) {
      tokenContainer.querySelectorAll('.tok-chip').forEach((chip) => {
        chip.classList.toggle('active', Number(chip.dataset.col) === colIdx);
      });
    }
    if (tooltipEl && colIdx >= 0) {
      tooltipEl.textContent = `Token sumber disorot: "${att.source_tokens[colIdx]}"`;
    }
  };

  if (tokenContainer) {
    tokenContainer.querySelectorAll('.tok-chip').forEach((chip) => {
      chip.addEventListener('click', () => highlightColumn(Number(chip.dataset.col)));
    });
  }

  container.querySelectorAll('td').forEach((td) => {
    td.addEventListener('mouseenter', () => {
      const r = Number(td.dataset.row);
      const c = Number(td.dataset.col);
      td.classList.add('highlight');
      if (tooltipEl) {
        tooltipEl.textContent = `"${att.target_tokens[r]}" ← "${att.source_tokens[c]}" (bobot attention: ${td.dataset.w})`;
      }
    });
    td.addEventListener('mouseleave', () => td.classList.remove('highlight'));
  });
}
