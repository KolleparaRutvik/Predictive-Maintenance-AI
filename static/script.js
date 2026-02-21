// =====================================================
// PredictaFlow — Frontend Script
// =====================================================

document.addEventListener('DOMContentLoaded', () => {

  // ── Submit loading state ──────────────────────────
  const form   = document.getElementById('predictForm');
  const btn    = document.getElementById('submitBtn');

  if (form && btn) {
    form.addEventListener('submit', () => {
      btn.classList.add('loading');
      btn.querySelector('span:nth-child(2)').textContent = 'Analysing...';
    });
  }

  // ── Input live validation hints ───────────────────
  const thresholds = {
    tool_wear:        { warn: 180, crit: 210, max: 250 },
    rotational_speed: { warn: 2500, crit: 2800, max: 3000 },
    torque:           { warn: 60,  crit: 70,   max: 80  },
  };

  Object.entries(thresholds).forEach(([name, { warn, crit }]) => {
    const input = document.querySelector(`[name="${name}"]`);
    if (!input) return;

    input.addEventListener('input', () => {
      const val = parseFloat(input.value);
      input.style.borderColor = '';
      if (isNaN(val)) return;

      if (val >= crit) {
        input.style.borderColor = '#ef4444';
      } else if (val >= warn) {
        input.style.borderColor = '#f59e0b';
      } else {
        input.style.borderColor = '#22c55e';
      }
    });
  });

  // ── Animate health bar on load ────────────────────
  const healthFill = document.querySelector('.health-fill');
  if (healthFill) {
    const target = healthFill.style.width;
    healthFill.style.width = '0%';
    setTimeout(() => { healthFill.style.width = target; }, 200);
  }

  // ── Animate maintenance fill ──────────────────────
  const maintFill = document.querySelector('.maint-fill');
  if (maintFill) {
    const target = maintFill.style.width;
    maintFill.style.width = '0%';
    setTimeout(() => { maintFill.style.width = target; }, 300);
  }

  // ── Auto-scroll to results if present ────────────
  const resultBanner = document.querySelector('.result-banner');
  if (resultBanner) {
    setTimeout(() => {
      resultBanner.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 400);
  }

  // ── Failure alert pulse if critical ──────────────
  const criticalAlarms = document.querySelectorAll('.alarm-critical');
  if (criticalAlarms.length > 0) {
    document.title = `🚨 [${criticalAlarms.length} Alert] PredictaFlow`;
  }

});