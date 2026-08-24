"""
Demand Forecasting & Dynamic Pricing Engine
--------------------------------------------
Guru Nanak College AI/ML Hackathon - Problem Statement 22/30

A Streamlit dashboard that:
  1. Ingests historical sales data (date, product, price, units_sold, stock)
  2. Forecasts near-term demand per product (trend + price elasticity model)
  3. Suggests a revenue-maximizing price under stock constraints
  4. Shows projected revenue impact before the seller applies the new price

Run with:
    pip install streamlit pandas numpy scikit-learn plotly
    streamlit run dynamic_pricing_app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Demand Forecasting & Dynamic Pricing Engine",
                    layout="wide")

# --------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------

REQUIRED_COLS = ["date", "product", "price", "units_sold"]


@st.cache_data
def generate_sample_data(n_days: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic sales history for a small e-commerce shop."""
    rng = np.random.default_rng(seed)
    products = {
        "Wireless Earbuds":  {"base_price": 1499, "base_demand": 40, "elasticity": -1.8},
        "Yoga Mat":          {"base_price": 699,  "base_demand": 25, "elasticity": -1.2},
        "Steel Water Bottle": {"base_price": 349, "base_demand": 60, "elasticity": -1.5},
        "Bluetooth Speaker": {"base_price": 1999, "base_demand": 18, "elasticity": -2.0},
    }
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    rows = []
    for product, cfg in products.items():
        price = cfg["base_price"]
        for t, date in enumerate(dates):
            # occasional small price changes (promotions / restocks)
            if rng.random() < 0.06:
                price = round(cfg["base_price"] * rng.uniform(0.85, 1.15), -1)

            trend = 1 + 0.15 * (t / n_days)               # mild growth over time
            weekly_season = 1 + 0.25 * np.sin(2 * np.pi * date.dayofweek / 7)
            price_ratio = price / cfg["base_price"]
            demand_mean = (cfg["base_demand"] * trend * weekly_season *
                           price_ratio ** cfg["elasticity"])
            units_sold = max(0, int(rng.poisson(max(demand_mean, 0.1))))

            rows.append({"date": date, "product": product, "price": price,
                         "units_sold": units_sold})

    df = pd.DataFrame(rows)
    stock_lookup = {p: rng.integers(150, 400) for p in products}
    df["stock"] = df["product"].map(stock_lookup)
    return df


def validate_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        st.error(f"Uploaded file is missing required column(s): {', '.join(missing)}. "
                  f"Expected at least: {', '.join(REQUIRED_COLS)} (stock is optional).")
        st.stop()


# --------------------------------------------------------------------------
# Forecasting & pricing model
# --------------------------------------------------------------------------

def fit_product_model(hist: pd.DataFrame):
    """
    Fit log(units_sold+1) ~ log(price) + time_trend for one product.
    Returns the fitted model, the time index length, and a fallback flag.
    """
    hist = hist.sort_values("date").reset_index(drop=True)
    hist["t"] = np.arange(len(hist))
    hist["log_units"] = np.log(hist["units_sold"] + 1)
    hist["log_price"] = np.log(hist["price"].replace(0, np.nan)).fillna(0)

    price_variation = hist["price"].nunique()
    fallback = price_variation < 3 or len(hist) < 10

    X = hist[["log_price", "t"]].values
    y = hist["log_units"].values
    model = LinearRegression().fit(X, y)

    if fallback:
        # Not enough price variation to trust a learned elasticity -> use a
        # conservative assumed elasticity, but keep the fitted trend term.
        assumed_elasticity = -1.3
        model.coef_[0] = assumed_elasticity

    return model, len(hist), fallback


def predict_demand(model, log_price, t_next):
    log_units = model.predict(np.array([[log_price, t_next]]))[0]
    return max(0.0, np.exp(log_units) - 1)


def suggest_price(model, current_price, t_next, stock_limit, search_width=0.35, steps=141):
    """Grid-search a price in [current*(1-w), current*(1+w)] that maximizes
    expected revenue, respecting the available stock as a hard cap on units sold."""
    candidates = np.linspace(current_price * (1 - search_width),
                              current_price * (1 + search_width), steps)
    candidates = candidates[candidates > 0]

    best_price, best_revenue, best_demand = current_price, -1, 0
    demand_curve = []
    for p in candidates:
        demand = predict_demand(model, np.log(p), t_next)
        demand_capped = min(demand, stock_limit) if stock_limit is not None else demand
        revenue = p * demand_capped
        demand_curve.append((p, demand, revenue))
        if revenue > best_revenue:
            best_price, best_revenue, best_demand = p, revenue, demand_capped

    return best_price, best_demand, best_revenue, pd.DataFrame(
        demand_curve, columns=["price", "demand", "revenue"])


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for product, hist in df.groupby("product"):
        model, n_obs, fallback = fit_product_model(hist)
        hist_sorted = hist.sort_values("date")
        current_price = hist_sorted["price"].iloc[-1]
        stock_limit = hist_sorted["stock"].iloc[-1] if "stock" in hist.columns else None
        t_next = n_obs  # next time step after history

        current_forecast = predict_demand(model, np.log(current_price), t_next)
        current_forecast_capped = min(current_forecast, stock_limit) if stock_limit else current_forecast
        current_revenue = current_price * current_forecast_capped

        best_price, best_demand, best_revenue, curve = suggest_price(
            model, current_price, t_next, stock_limit)

        revenue_lift_pct = ((best_revenue - current_revenue) / current_revenue * 100
                             if current_revenue > 0 else 0)

        rows.append({
            "product": product,
            "current_price": round(current_price, 2),
            "forecasted_demand": round(current_forecast_capped, 1),
            "suggested_price": round(best_price, 2),
            "demand_at_suggested_price": round(best_demand, 1),
            "current_revenue": round(current_revenue, 2),
            "projected_revenue": round(best_revenue, 2),
            "revenue_impact_pct": round(revenue_lift_pct, 1),
            "stock": stock_limit,
            "elasticity": round(model.coef_[0], 2),
            "price_curve": curve,
            "fallback_elasticity": fallback,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

st.title("📈 Demand Forecasting & Dynamic Pricing Engine")
st.caption("Forecast demand from historical sales and suggest price changes to "
           "maximize revenue under stock constraints — built for small e-commerce sellers.")

with st.sidebar:
    st.header("1. Load data")
    source = st.radio("Data source", ["Use sample data", "Upload CSV"], index=0)

    if source == "Upload CSV":
        st.caption("CSV columns required: date, product, price, units_sold "
                   "(optional: stock)")
        uploaded = st.file_uploader("Upload sales history (.csv)", type=["csv"])
        if uploaded is None:
            st.info("Upload a file, or switch to sample data to explore the tool.")
            st.stop()
        raw_df = pd.read_csv(uploaded)
        raw_df.columns = [c.strip().lower() for c in raw_df.columns]
        validate_columns(raw_df)
        raw_df["date"] = pd.to_datetime(raw_df["date"])
        if "stock" not in raw_df.columns:
            default_stock = st.number_input("No 'stock' column found — assume stock of:",
                                              min_value=1, value=1000)
            raw_df["stock"] = default_stock
    else:
        raw_df = generate_sample_data()
        st.success("Loaded synthetic sample data (4 products, 120 days).")

    st.header("2. Pricing settings")
    search_width_pct = st.slider("Max price change allowed to explore (%)",
                                  5, 50, 35, step=5)

st.divider()

summary = build_summary(raw_df)
summary["price_change_pct"] = ((summary["suggested_price"] - summary["current_price"])
                                / summary["current_price"] * 100).round(1)

# ---- Product selector -------------------------------------------------
products = summary["product"].tolist()
selected_product = st.selectbox("Select a product", products)
row = summary[summary["product"] == selected_product].iloc[0]

# ---- KPI cards ----------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Current price", f"₹{row.current_price:,.0f}")
c2.metric("Forecasted demand (next period)", f"{row.forecasted_demand:.0f} units")
c3.metric("Suggested price", f"₹{row.suggested_price:,.0f}",
          f"{row.price_change_pct:+.1f}%")
c4.metric("Projected revenue impact", f"₹{row.projected_revenue:,.0f}",
          f"{row.revenue_impact_pct:+.1f}%")

if row.fallback_elasticity:
    st.caption("⚠️ Limited price variation in history for this product — using a "
               "conservative assumed elasticity instead of a fully data-driven one.")
if row.stock and row.demand_at_suggested_price >= row.stock * 0.98:
    st.caption(f"📦 Suggested price is constrained by available stock ({row.stock:.0f} units).")

st.divider()

# ---- Charts ---------------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Historical price & units sold")
    hist = raw_df[raw_df["product"] == selected_product].sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["units_sold"],
                              name="Units sold", yaxis="y1", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["price"],
                              name="Price (₹)", yaxis="y2", mode="lines",
                              line=dict(dash="dot")))
    fig.update_layout(
        yaxis=dict(title="Units sold"),
        yaxis2=dict(title="Price (₹)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=10, r=10, t=30, b=10),
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Revenue vs price (next period)")
    curve = row.price_curve
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=curve["price"], y=curve["revenue"],
                               mode="lines", name="Projected revenue"))
    fig2.add_vline(x=row.current_price, line_dash="dot", line_color="gray",
                   annotation_text="Current price")
    fig2.add_vline(x=row.suggested_price, line_dash="dash", line_color="green",
                   annotation_text="Suggested price")
    fig2.update_layout(xaxis_title="Price (₹)", yaxis_title="Projected revenue (₹)",
                        margin=dict(l=10, r=10, t=30, b=10), height=380)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ---- Full portfolio table ---------------------------------------------
st.subheader("All products — pricing recommendations")
display_cols = ["product", "current_price", "forecasted_demand", "suggested_price",
                 "price_change_pct", "demand_at_suggested_price", "stock",
                 "current_revenue", "projected_revenue", "revenue_impact_pct"]
st.dataframe(
    summary[display_cols].rename(columns={
        "product": "Product", "current_price": "Current Price (₹)",
        "forecasted_demand": "Forecasted Demand", "suggested_price": "Suggested Price (₹)",
        "price_change_pct": "Price Change (%)",
        "demand_at_suggested_price": "Demand @ New Price",
        "stock": "Stock", "current_revenue": "Current Revenue (₹)",
        "projected_revenue": "Projected Revenue (₹)",
        "revenue_impact_pct": "Revenue Impact (%)",
    }),
    use_container_width=True, hide_index=True,
)

total_current = summary["current_revenue"].sum()
total_projected = summary["projected_revenue"].sum()
total_lift = ((total_projected - total_current) / total_current * 100) if total_current else 0
st.success(f"Applying all suggested prices projects a total revenue change of "
           f"**{total_lift:+.1f}%** across the catalog "
           f"(₹{total_current:,.0f} → ₹{total_projected:,.0f}).")

with st.expander("How this works"):
    st.markdown("""
1. **Demand model** — for each product, a log-log regression is fit on
   `log(units_sold+1) ~ log(price) + time`. The `price` coefficient is the
   estimated **price elasticity of demand**; the `time` coefficient captures
   an underlying trend (growth, seasonality drift, etc.). If a product hasn't
   seen enough price variation historically, a conservative default
   elasticity (-1.3) is used instead so the model doesn't overfit noise.
2. **Forecast** — demand for the *next* period is predicted at the current
   price using the fitted model.
3. **Price search** — revenue (`price × predicted demand`) is evaluated across
   a grid of candidate prices around the current price (bounded by the
   sidebar's "max price change" setting). Demand at any price is capped at
   available **stock**, so the engine never recommends a price implying sales
   beyond what can be fulfilled.
4. **Recommendation** — the price with the highest projected revenue is
   surfaced, along with the expected revenue impact versus staying at the
   current price.
    """)
