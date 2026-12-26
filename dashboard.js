// Keep the local charts available when the Tableau service is unavailable.
const viz = document.querySelector('tableau-viz');
const hint = document.querySelector('.dashboard-hint');
const summary = document.querySelector('.data-summary');
const status = document.querySelector('[role=status]');
function fallback() {
  status.textContent = 'The interactive view is taking longer to load. You can explore the charts below or open Tableau Public.';
  summary.open = true;
}
const timer = setTimeout(fallback, 12000);
viz.addEventListener('firstinteractive', () => {
  clearTimeout(timer);
  viz.parentElement.classList.add('ready');
  status.hidden = true;
  hint.hidden = false;
});
import('https://public.tableau.com/javascripts/api/tableau.embedding.3.latest.min.js')
  .catch(() => { clearTimeout(timer); fallback(); });
