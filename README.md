![S$NEER shadow dashboard](sgd_neer_dashboard.png)

![Basket inference](sgd_basket_inference.png)

# SGD-NEER-shadow-model

Transparent shadow S$NEER model for studying Singapore dollar exchange-rate policy.

MAS manages the Singapore dollar against an undisclosed trade-weighted basket
(the S$NEER), inside an undisclosed policy band whose slope, width and centre
it adjusts in its Monetary Policy Statements. This project tries to
reverse-engineer both from public FX data.

## Interactive dashboard

`docs/` holds a static web page with an interactive version of the model:

- switch between basket-weight modes
- change the band width
- shift the centre level (every MAS re-centre moved up or down by a set %)
- edit the slope of each MAS policy move
- every number and chart updates live, including a sensitivity table

The page recomputes the policy band in the browser. On load it checks its
result against the Python numbers stored in `docs/data.json`, with no centre
shift and with a +1% shift, and logs the outcome to the console.

- **Refresh the data:** `python3 export_web.py`, which writes `docs/data.json`.
- **Preview locally:** `python3 -m http.server 8770 --directory docs`, then
  open http://localhost:8770.
- **Publish:** Cloudflare Pages deploys `docs/` from `main` on every push
  (see *Deployment* below).
- **Daily refresh:** `.github/workflows/update-data.yml` runs on weekdays at
  23:00 UTC (07:00 Singapore). It runs the tests, re-exports the data, and
  commits `docs/data.json` when the data changed ("Update dashboard data"
  commits). It can also be started by hand from the *Actions* tab.
- Live at https://neer.alvin-lim.com.

## What it does

1. **Reverse-engineers the basket** (`basket_inference.py`). A Frankel-Wei
   regression of weekly SGD returns on basket-currency returns, all measured
   in an outside numeraire (CHF). The coefficients are the implicit basket
   weights. The model reports full-sample OLS with standard errors and a
   rolling 104-week non-negative, sum-to-one estimate. The annualised
   intercept is a data-implied cross-check on the band slope.
2. **Builds the shadow index** (`SGD.py`). A chain-linked geometric index of
   SGD crosses. By default it uses the rolling inferred weights with a one-day
   lag, so there is no look-ahead.
3. **Draws a piecewise policy band** (`mps_calendar.py`, `policy_band.py`).
   The band follows the dated MAS policy calendar: slope changes on slope
   dates, and re-centring at the prevailing level on re-centre dates. After
   the last re-centre (October 2022) the band has no fitted parameters, so time
   spent outside it is a real test of the slope assumptions.

## Current findings (data to 22 Dec 2026)

Both columns use the MPS calendar; only the basket weights differ.

| | Hand-set weights | Inferred rolling weights (default) |
|---|---|---|
| Days outside ±2% band | 67% | 0.7% (9 days) |
| Latest position vs centre | +2.2% (above the band) | +1.5% (upper half) |

- The basket explains about 93% of weekly SGD moves over the full sample (R² 0.93), and about 97% over the latest 104-week window.
- USD (~21%) and EUR (~13–14%) carry the largest inferred weights. CNY is
  far below the 20% often assumed: about 8% over the full sample and about 3%
  in the latest window, partly because it moves closely with USD.
- The rolling weights show USD's weight rising through 2022, staying high to
  2024, and lower since 2025.
- **Since the October 2022 re-centre the proxy has not left the ±2% band.** It
  has stayed above the estimated centre throughout, by up to 1.95%. All 9 days
  outside the band fall between 22 June and 13 July 2022.
- The centre, width and slopes are still estimates. Days outside the band
  under other centres and widths:

  | Days outside band | ±2% | ±2.5% | ±3% |
  |---|---|---|---|
  | Centre −0.5% | 13% | 0.7% | 0% |
  | Centre as estimated | 0.7% | 0% | 0% |
  | Centre +0.5% | 0% | 0% | 0% |

- **A small centre shift still moves today's reading:** +1.5% with the centre
  as estimated, about +2.0% (at the upper edge) if the centre is 0.5% lower,
  and about +1.0% if it is 0.5% higher. A ±2.34% band would hold every day
  since January 2022.

## Accuracy notes

- MAS does not disclose the basket, weights, centre, slope or band width.
  Everything here is an estimate.
- Slopes in `mps_calendar.py` are analyst-style assumptions. The *direction*
  of each change, and whether MAS re-centred, follow
  [MAS's table of past decisions](https://www.mas.gov.sg/monetary-policy/past-monetary-policy-decisions),
  and `tests/test_models.py` pins the calendar to it up to October 2026. Mark a
  new row `verified=False` if it rests only on press reports.
- Restricted currencies (CNY, KRW, TWD, INR, IDR) use Yahoo quotes, which can
  be stale or noisy. One-day spikes above 2% that reverse the next day are
  removed (`fx_cleaning.py`); THB alone had more than 60 of them since 2022. The
  latest day cannot be checked this way, so a bad tick there stays until the
  next update.
- Weekly returns are used for the regression because Asian and Western FX
  closes are asynchronous.

## Configure

In `SGD.py`:

- `WEIGHT_MODE`: `"inferred_rolling"` (default), `"inferred_full"` or `"assumed"`
- `ROLLING_WINDOW_WEEKS`: regression window length
- `FIXED_BAND`: half-width of the estimated band
- `SENSITIVITY_WIDTHS`, `SENSITIVITY_OFFSETS`: band widths and centre shifts in
  the sensitivity table

## Run

```bash
pip install -r requirements.txt
python3 SGD.py
python3 -m pytest -q tests
```

Outputs:

- `sgd_neer_dashboard.png`: the index against the policy band
- `sgd_basket_inference.png`: rolling weights, OLS intervals, and slope cross-check

## Deployment

The interactive page in `docs/` is live at https://neer.alvin-lim.com
(Cloudflare Pages project `sgd-neer-shadow-model`, also at
sgd-neer-shadow-model.pages.dev). The landing page www.alvin-lim.com links
to it from the SGD-NEER case study.

Cloudflare Pages settings:

- Production branch: `main`, automatic deployments on
- Build command: none
- Build output directory: `docs`

Every push to `main`, including the daily "Update dashboard data" commits,
redeploys the site.
