/**
 * Augury ML Analyst — Client-side Logic
 * Night Ops toggle + Terminal auto-scroll
 */

document.addEventListener('DOMContentLoaded', () => {
  // --- Night Ops Toggle ---
  const toggle = document.getElementById('nightOpsToggle');
  const icon = document.getElementById('nightOpsIcon');
  if (toggle) {
    // Restore saved preference
    const saved = localStorage.getItem('aegis-night-ops');
    if (saved === 'light') {
      document.body.classList.add('light-mode');
      toggle.checked = false;
      if (icon) icon.textContent = '☀️';
    } else {
      toggle.checked = true;
      if (icon) icon.textContent = '🌙';
    }

    toggle.addEventListener('change', () => {
      if (toggle.checked) {
        document.body.classList.remove('light-mode');
        localStorage.setItem('aegis-night-ops', 'dark');
        if (icon) icon.textContent = '🌙';
      } else {
        document.body.classList.add('light-mode');
        localStorage.setItem('aegis-night-ops', 'light');
        if (icon) icon.textContent = '☀️';
      }
    });
  }

  // --- Terminal Auto-Scroll ---
  const terminalBody = document.getElementById('terminalBody');
  if (terminalBody) {
    const observer = new MutationObserver(() => {
      terminalBody.scrollTop = terminalBody.scrollHeight;
    });
    observer.observe(terminalBody, { childList: true, subtree: true });
    // Initial scroll to bottom
    terminalBody.scrollTop = terminalBody.scrollHeight;
  }
});
