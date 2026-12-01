from datetime import datetime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CSV_PATH = DATA_DIR / "historical_campaigns.csv"
DB_PATH = DATA_DIR / "marketing.duckdb"

PRODUCT_SKU = "AERO-ANC-01"
PRODUCT_NAME = "AeroBuds Pro ANC (Wireless Earbuds)"
UNIT_PRICE_INR = 2999.0


def _get_market_regime(
    week_of_year: int, rng: np.random.Generator
) -> tuple[str, float, str, str]:
  """Models realistic Indian D2C consumer electronics demand cycles, mega-sales,

  and stochastic competitor flash-sale shocks.
  """
  # Occasional competitor price-war shock (~8% of off-peak weeks)
  if week_of_year not in range(38, 48) and rng.random() < 0.08:
    return (
        f"Q{(week_of_year - 1) // 13 + 1}",
        0.87,
        "Competitor Flash Discount Shock",
        "Rival TWS brand price drop temporarily compressed conversion rate",
    )

  if 1 <= week_of_year <= 13:
    if week_of_year in (3, 4):
      return (
          "Q1",
          1.14,
          "Republic Day Electronics Sale",
          "Marketplace Republic Day sale spike for commuter earbuds",
      )
    return (
        "Q1",
        round(float(rng.uniform(0.95, 1.04)), 2),
        "Post-Holiday Commuter Baseline",
        "Steady fitness & daily metro commuter run-rate",
    )

  if 14 <= week_of_year <= 26:
    if week_of_year in (18, 19):
      return (
          "Q2",
          1.18,
          "Summer Travel & Prime/Summer Sale",
          "Flight/train travel ANC demand + mid-year marketplace event",
      )
    return (
        "Q2",
        round(float(rng.uniform(1.01, 1.09)), 2),
        "Summer Travel & College Ramp",
        "Student upgrade & summer vacation travel demand",
    )

  if 27 <= week_of_year <= 39:
    if week_of_year in (32, 33):
      return (
          "Q3",
          1.22,
          "Independence Day Freedom Sale",
          "August Freedom Sale + Monsoon WFH audio upgrades",
      )
    return (
        "Q3",
        round(float(rng.uniform(1.08, 1.18)), 2),
        "Monsoon WFH & Pre-Festive Teaser",
        "Indoor WFH calls & early Q4 retargeting pool build-up",
    )

  if 40 <= week_of_year <= 46:
    return (
        "Q4",
        round(float(rng.uniform(1.30, 1.44)), 2),
        "Diwali & Great Indian Festive Surge",
        "Peak festive gifting & YouTube tech creator unboxing surge",
    )

  return (
      "Q4",
      round(float(rng.uniform(1.08, 1.16)), 2),
      "Year-End Holiday Gifting",
      "December holiday & corporate year-end gifting",
  )


def generate_historical_telemetry(
    num_weeks: int = 260, seed: int = 42
) -> pd.DataFrame:
  """Generates 260 weeks (5 years: 2021-2025) of realistic, non-uniform D2C sales telemetry

  featuring YoY brand scaling, Gamma/Log-Normal spend dispersion, geometric Adstock carryover,
  exogenous competitor/sale shocks, and heteroscedastic market variance.
  """
  DATA_DIR.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(seed)

  start_date = datetime(2021, 1, 4)
  records = []

  prev_meta = 85_000.0
  prev_inf = 35_000.0

  for w in range(num_weeks):
    week_dt = start_date + timedelta(weeks=w)
    week_of_year = (w % 52) + 1
    year_idx = w // 52  # 0..4 (2021..2025)
    yoy_growth = 1.0 + (0.08 * year_idx)  # ~8% annual D2C brand growth

    quarter, seasonality_index, market_event, trend_driver = _get_market_regime(
        week_of_year, rng
    )

    # Realistic right-skewed Gamma/Log-Normal spend dispersion scaled by seasonal intent
    festive_boost = 1.25 if seasonality_index >= 1.25 else 1.0
    meta_spend = round(
        float(
            np.clip(
                rng.lognormal(mean=np.log(115_000 * yoy_growth), sigma=0.38),
                35_000.0,
                280_000.0,
            )
        ),
        2,
    )
    google_spend = round(
        float(
            np.clip(
                rng.lognormal(
                    mean=np.log(105_000 * yoy_growth * festive_boost),
                    sigma=0.32,
                ),
                45_000.0,
                260_000.0,
            )
        ),
        2,
    )
    influencer_spend = round(
        float(
            np.clip(
                rng.gamma(
                    shape=2.2,
                    scale=28_000.0 * yoy_growth * festive_boost,
                ),
                10_000.0,
                210_000.0,
            )
        ),
        2,
    )

    # Geometric Adstock carryover (30% residual awareness from prior week's Meta & Influencer spend)
    adstock_meta = 0.70 * meta_spend + 0.30 * prev_meta
    adstock_inf = 0.65 * influencer_spend + 0.35 * prev_inf
    adstock_lift_pct = round(
        ((adstock_meta + adstock_inf) / max(meta_spend + influencer_spend, 1.0))
        - 1.0,
        3,
    )

    prev_meta = meta_spend
    prev_inf = influencer_spend

    # Organic baseline grows gradually with brand equity
    base_organic_rev = round(140_000.0 * (1.0 + 0.04 * year_idx), 2)

    # Non-linear diminishing returns on Adstock-adjusted effective spend
    channel_contribution = seasonality_index * (
        145.0 * (adstock_meta**0.62)
        + 135.0 * (google_spend**0.65)
        + 95.0 * (adstock_inf**0.58)
    )

    # Heteroscedastic market noise (variance scales with campaign magnitude)
    noise_sigma = 18_000.0 + 0.045 * channel_contribution
    market_noise = float(rng.normal(loc=0.0, scale=noise_sigma))

    total_revenue = round(
        max(
            base_organic_rev * 0.85,
            base_organic_rev + channel_contribution + market_noise,
        ),
        2,
    )
    units_sold = int(round(total_revenue / UNIT_PRICE_INR))

    records.append({
        "week_id": w + 1,
        "week_date": week_dt.strftime("%Y-%m-%d"),
        "year": week_dt.year,
        "quarter": quarter,
        "week_of_year": week_of_year,
        "product_sku": PRODUCT_SKU,
        "product_name": PRODUCT_NAME,
        "unit_price_inr": UNIT_PRICE_INR,
        "market_event": market_event,
        "trend_driver": trend_driver,
        "meta_spend": meta_spend,
        "google_spend": google_spend,
        "influencer_spend": influencer_spend,
        "adstock_carryover": adstock_lift_pct,
        "seasonality_index": seasonality_index,
        "total_revenue": total_revenue,
        "units_sold": units_sold,
    })

  df = pd.DataFrame(records)
  df.to_csv(CSV_PATH, index=False)

  con = duckdb.connect(str(DB_PATH))
  con.execute("DROP TABLE IF EXISTS campaigns")
  con.execute("CREATE TABLE campaigns AS SELECT * FROM df")
  con.close()

  return df


if __name__ == "__main__":
  generated_df = generate_historical_telemetry(num_weeks=260, seed=42)
  print(
      f"Generated {len(generated_df)} weeks of variable {PRODUCT_NAME}"
      f" telemetry -> {CSV_PATH} & {DB_PATH}"
  )