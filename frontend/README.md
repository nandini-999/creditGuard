# Credit Guard — React port

A React conversion of the original Streamlit "Credit Guard" fraud-detection
UI. Same backend, same endpoints, same six pages.

## Install

```bash
npm install react react-dom papaparse recharts
```

Drop this folder into a React app (Vite/CRA/Next — any of them work, it's
plain client-side React with no framework-specific APIs) and render:

```jsx
import FraudGuardDashboard from "./credit-guard-react/FraudGuardDashboard";

export default function App() {
  return <FraudGuardDashboard />;
}
```

## Backend contract (unchanged)

`API_URL` in `utils.js` is `http://127.0.0.1:8000`, same as the original.

| Endpoint | Method | Used by |
|---|---|---|
| `/fraud/health` | GET | health banner, Monitoring |
| `/fraud/predict` | POST (single transaction JSON) | Check Transaction |
| `/fraud/predict-batch` | POST (array of transaction JSON) | Batch Analysis |
| `/fraud/history` | GET | Transaction History |
| `/model-info` | GET | Model page |

## File layout

```
FraudGuardDashboard.jsx   # app shell: hero, nav, health polling, session monitoring state
utils.js                  # constants, fetch helper, sampling, metrics, CSV validation
fraud-guard.css           # theme
pages/
  DashboardPage.jsx
  CheckTransactionPage.jsx
  BatchAnalysisPage.jsx
  HistoryPage.jsx
  MonitoringPage.jsx
  ModelPage.jsx
```

## Bugs fixed vs. the Streamlit version

1. **Demo/Reset buttons silently stopped working.** Streamlit's
   `number_input(value=..., key=...)` ignores a new `value` once that widget
   `key` already has session state — so after the first render, "Load Demo
   Transaction" and "Reset" no longer updated the V1–V28 fields. React's
   controlled inputs don't have this footgun; the form is driven by one
   `singleForm` state object the buttons overwrite directly.
2. **Batch runs were invisible to Monitoring.** The original only pushed a
   response time and an activity-log row for single-transaction checks, even
   though batch runs also fed the `total`/`fraud` counters — so "Average
   Prediction Response" quietly measured only single-check latency while the
   transaction counter included bulk runs, and there was no audit trail for
   batch jobs at all. Fixed: batch latency is normalized per transaction and
   folded into the same average, and a summary row is logged.
3. **Batch API failures didn't count as errors.** `monitor_errors` was only
   incremented on single-transaction failures. Batch failures now increment
   it too.
4. **No client-side timeout on requests.** `requests(timeout=...)` protects
   the Python side, but nothing protected the Streamlit UI from a hung
   connection. All fetches here go through a `fetchWithTimeout` wrapper
   (`AbortController`), so a stuck backend surfaces an error instead of
   spinning forever.
5. **Unsafe sampling.** A couple of the pandas `.sample(n=...)` call sites
   didn't clamp `n` to the available row count, which raises inside pandas
   if you ask for more rows than exist. Every JS sampler here
   (`sampleN`/`shuffle` in `utils.js`) clamps to the population size.
6. **`Class` column wasn't validated.** The original ran `pd.to_numeric` on
   the 30 model features but never validated `Class`, so a non-numeric or
   out-of-range label would pass straight through and later crash the
   sklearn metric calls. `parseAndValidateCsv` now coerces `Class` to `{0,1}`
   and drops rows that don't parse, same as it does for the model features.
7. **Exported CSV vs. displayed columns could drift** (history export used
   raw field names while the on-screen table used renamed ones). The export
   here uses the same row objects the table renders, so they always match.

## Notes

- Model performance metrics (accuracy/precision/recall/F1) and the confusion
  matrix are computed client-side in `computeMetrics` (`utils.js`), replacing
  `sklearn`. Same `zero_division=0` semantics.
- CSV parsing/export uses `papaparse` (`Papa.parse` / `Papa.unparse`)
  in place of pandas' `read_csv`/`to_csv`.
- The fraud-distribution bar chart uses `recharts` in place of
  `st.bar_chart`.
