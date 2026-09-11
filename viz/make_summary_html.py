"""
Build a single static HTML summary (viz/summary.html) that gathers the headline
figures and the verified headline metrics in one page.  Every number is read
from a real artifact under viz/artifacts/; every figure is one produced by the
plot scripts.  Nothing is hardcoded.

The page follows the viewer's theme: the palette is declared as tokens for
light, and redefined for dark under both the system preference and an explicit
data-theme stamp, so a reader on a dark system does not get a white sheet.

Usage:
    python3 viz/make_summary_html.py
"""

import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACTS = _SCRIPT_DIR / "artifacts"
FIGURES = _SCRIPT_DIR / "figures"


# A filename is not a caption. Each figure says what it shows, so the page
# reads without opening the scripts that made it.
CAPTIONS = {
    "validation_cf": "Solver skin friction against the Dean and Schoenherr "
                     "correlations",
    "posterior_predictive": "Posterior predictive check: full solves at "
                            "posterior samples against the observation",
    "posterior_corner": "Joint posterior over the calibrated coefficients",
    "convergence": "Sampler convergence: walker traces and autocorrelation",
    "surrogate": "Surrogate accuracy and residuals on held-out points",
    "prior_posterior": "What the data moved: prior against posterior marginal",
    "sensitivity": "Which coefficients the data constrains, from the ARD "
                   "lengthscales",
    "identifiability": "Posterior correlation, so non-identifiable directions "
                       "are visible",
}


def _caption(name):
    stem = name[:-4]
    for key, text in CAPTIONS.items():
        if stem.startswith(key):
            suffix = stem[len(key):].strip("_")
            return f"{text} ({suffix})" if suffix else text
    return stem.replace("_", " ")


def _load(path):
    p = ARTIFACTS / path
    return json.load(open(p)) if p.exists() else None


def main():
    cpp = _load("cpp_validation.json")
    bench = _load("surrogate_benchmark.json")
    ab = _load("a1_betaStar/summary.json")
    nw = _load("near_wall4/summary.json")

    rows = []
    if cpp:
        rows.append(("Solver validation, channel",
                     f"{cpp['channel']['rel_error_pct']:.1f}% vs Dean 1978",
                     "build/rans_sst --validate-channel"))
        rows.append(("Solver validation, flat plate",
                     f"{cpp['plate']['rel_error_pct']:.1f}% vs Schoenherr",
                     "build/rans_sst --validate-plate"))
    if bench:
        rows.append(("Surrogate speedup",
                     f"{bench['per_eval_speedup']:,.0f}x per evaluation "
                     f"({bench['surrogate_eval_per_s']:,.0f} eval/s vs "
                     f"{bench['cfd_s_per_solve']:.1f} s/solve)",
                     "surrogate_benchmark.json"))
    if ab:
        a1 = ab["posterior"]["a1"]; bs = ab["posterior"]["betaStar"]
        dg = ab["diagnostics"]
        rows.append(("Posterior (a1, beta*)",
                     f"a1 = {a1['mean']:.3f} +/- {a1['std']:.3f}, "
                     f"beta* = {bs['mean']:.3f} +/- {bs['std']:.3f}",
                     "a1_betaStar/summary.json"))
        rmax = max(dg["split_rhat"].values())
        rows.append(("MCMC convergence",
                     f"split-R-hat max {rmax:.3f}, acceptance {dg['acceptance_mean']:.2f}, "
                     f"{ab['budget']['n_posterior_samples']:,} samples",
                     "a1_betaStar/summary.json"))
    if nw:
        h = nw["surrogate"]
        rows.append(("Surrogate fidelity (sampling region)",
                     f"holdout RMSE {h['holdout_rmse_loglik']:.1f} log-lik units "
                     f"(n={h['n_holdout']})",
                     "near_wall4/summary.json"))
        C = nw["posterior_correlation"]["matrix"]
        rows.append(("Identifiability",
                     f"a1-beta* posterior correlation {C[0][1]:.2f} (ridge)",
                     "near_wall4/summary.json"))
        ls = h["ard_lengthscales"]
        inert = max(ls, key=ls.get)
        rows.append(("Sensitivity",
                     f"{inert} inert (ARD lengthscale {ls[inert]:,.0f})",
                     "near_wall4/summary.json"))

    figs = sorted(p.name for p in FIGURES.glob("*.png")) if FIGURES.exists() else []

    metric_rows = "\n".join(
        f"<tr><td>{k}</td><td><b>{v}</b></td><td class='src'>{s}</td></tr>"
        for k, v, s in rows)
    fig_blocks = "\n".join(
        f"<figure><img src='figures/{f}' alt='{_caption(f)}' loading='lazy'>"
        f"<figcaption>{_caption(f)}"
        f"<span class='file'>{f}</span></figcaption></figure>"
        for f in figs)

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bayesian calibration summary</title>
<style>
 :root {{
   color-scheme: light;
   --surface: #fcfcfb; --plane: #f9f9f7;
   --ink: #0b0b0b; --secondary: #52514e; --muted: #898781;
   --rule: #e1e0d9; --accent: #2a78d6;
 }}
 @media (prefers-color-scheme: dark) {{
   :root:not([data-theme="light"]) {{
     color-scheme: dark;
     --surface: #1a1a19; --plane: #0d0d0d;
     --ink: #ffffff; --secondary: #c3c2b7; --muted: #898781;
     --rule: #2c2c2a; --accent: #3987e5;
   }}
 }}
 :root[data-theme="dark"] {{
   color-scheme: dark;
   --surface: #1a1a19; --plane: #0d0d0d;
   --ink: #ffffff; --secondary: #c3c2b7; --muted: #898781;
   --rule: #2c2c2a; --accent: #3987e5;
 }}
 body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
        margin: 0; padding: 2.5rem 1.25rem 4rem; background: var(--plane);
        color: var(--ink); line-height: 1.55; }}
 main {{ max-width: 1080px; margin: 0 auto; }}
 h1 {{ font-size: 1.45rem; margin: 0 0 0.3rem; letter-spacing: -0.01em; }}
 h2 {{ font-size: 1.05rem; margin: 2.5rem 0 0.75rem; color: var(--ink); }}
 .sub {{ color: var(--secondary); margin: 0 0 1.75rem; max-width: 62ch; }}
 table {{ border-collapse: collapse; width: 100%; margin: 0 0 1rem;
         background: var(--surface); }}
 th {{ font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
      letter-spacing: 0.04em; color: var(--muted); }}
 td, th {{ border-bottom: 1px solid var(--rule); padding: 0.6rem 0.75rem;
          text-align: left; vertical-align: top; }}
 td b {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
 .src {{ color: var(--muted); font-family: ui-monospace, monospace;
        font-size: 0.8em; }}
 .note {{ color: var(--secondary); font-size: 0.9rem;
         border-left: 2px solid var(--accent); padding: 0.1rem 0 0.1rem 0.8rem;
         margin: 0 0 1.5rem; }}
 figure {{ margin: 0 0 2.25rem; background: var(--surface);
          border-radius: 8px; padding: 0.75rem; }}
 img {{ max-width: 100%; display: block; border-radius: 4px; }}
 figcaption {{ color: var(--ink); font-size: 0.9rem; margin-top: 0.6rem; }}
 .file {{ display: block; color: var(--muted); font-size: 0.78rem;
         font-family: ui-monospace, monospace; margin-top: 0.15rem; }}
</style></head><body><main>
<h1>Bayesian calibration for RANS turbulence models</h1>
<p class="sub">Headline metrics and figures from the calibration pipeline,
every one of them read back from a stored run rather than written in by
hand.</p>
<p class="note">Each value comes from an artifact under
<code>viz/artifacts/</code>. The producing file or command is in the right
column, so any row can be traced back to the run that made it.</p>
<h2>Verified metrics</h2>
<table>
<tr><th>Quantity</th><th>Value</th><th>Source</th></tr>
{metric_rows}
</table>
<h2>Figures</h2>
{fig_blocks}
</main></body></html>
"""
    out = _SCRIPT_DIR / "summary.html"
    out.write_text(html)
    print(f"  wrote {out}  ({len(rows)} metrics, {len(figs)} figures)")


if __name__ == "__main__":
    main()
