import streamlit as st
import pandas as pd
import numpy as np
import os
import json
from databricks import sql as dbsql

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BharatBricks AgroAI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Connection helper ─────────────────────────────────────────────────────────
@st.cache_resource
def get_connection():
    try:
        return dbsql.connect(
            server_hostname=os.environ.get("DATABRICKS_HOST", ""),
            http_path=os.environ.get("DATABRICKS_HTTP_PATH", ""),
            access_token=os.environ.get("DATABRICKS_TOKEN", ""),
        )
    except Exception as e:
        st.error(f"Failed to connect to Databricks: {str(e)}")
        st.info("Environment variables: " + str({k: v[:20] + "..." if len(v) > 20 else v for k, v in os.environ.items() if 'DATABRICKS' in k}))
        return None

@st.cache_data(ttl=300)
def run_query(sql: str) -> pd.DataFrame:
    try:
        conn = get_connection()
        if conn is None:
            return pd.DataFrame()
        with conn.cursor() as cur:
            cur.execute(sql)
            result = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        return pd.DataFrame(result, columns=cols)
    except Exception as e:
        st.error(f"Query failed: {str(e)}")
        return pd.DataFrame()

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Sunflower_from_Silesia2.jpg/240px-Sunflower_from_Silesia2.jpg",
    width=120,
)
st.sidebar.title("BharatBricks AgroAI")
st.sidebar.caption("Powered by Databricks Lakehouse")

page = st.sidebar.radio(
    "Navigate",
    [
        "📊 Command Center",
        "🌱 Crop Recommendation",
        "📈 Yield Prediction & What-If",
        "🔬 Model & Experiments",
    ],
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: COMMAND CENTER
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Command Center":
    st.title("📊 Command Center")
    st.caption("Live insights powered by Delta Lake · agri_app_predictions table")

    # Sidebar filters
    states_df = run_query("SELECT DISTINCT State_Name FROM agri_app_predictions ORDER BY State_Name")
    seasons_df = run_query("SELECT DISTINCT Season FROM agri_app_predictions ORDER BY Season")
    all_states = ["All"] + states_df["State_Name"].tolist()
    all_seasons = ["All"] + seasons_df["Season"].tolist()

    sel_state = st.sidebar.selectbox("Filter by State", all_states)
    sel_season = st.sidebar.selectbox("Filter by Season", all_seasons)

    where_parts = []
    if sel_state != "All":
        where_parts.append(f"State_Name = '{sel_state}'")
    if sel_season != "All":
        where_parts.append(f"Season = '{sel_season}'")
    where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    kpi_df = run_query(f"""
        SELECT
            COUNT(*)                                        AS total_records,
            ROUND(AVG(Crop_Yield_kg_per_hectare), 2)        AS avg_actual_yield,
            ROUND(AVG(predicted_yield_kg_per_hectare), 2)   AS avg_predicted_yield,
            ROUND(MAX(predicted_yield_kg_per_hectare), 2)   AS max_predicted_yield,
            COUNT(DISTINCT Crop)                            AS unique_crops,
            COUNT(DISTINCT State_Name)                      AS unique_states
        FROM agri_app_predictions
        {where_clause}
    """)

    row = kpi_df.iloc[0]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Records", f"{int(row['total_records']):,}")
    c2.metric("Avg Actual Yield", f"{row['avg_actual_yield']} kg/ha")
    c3.metric("Avg Predicted Yield", f"{row['avg_predicted_yield']} kg/ha")
    c4.metric("Peak Predicted Yield", f"{row['max_predicted_yield']} kg/ha")
    c5.metric("Unique Crops", int(row['unique_crops']))
    c6.metric("States Covered", int(row['unique_states']))

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Top 10 Predicted Yield by Crop")
        top_crop_df = run_query(f"""
            SELECT Crop, ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS avg_yield
            FROM agri_app_predictions {where_clause}
            GROUP BY Crop ORDER BY avg_yield DESC LIMIT 10
        """)
        st.bar_chart(top_crop_df.set_index("Crop"))

    with col_b:
        st.subheader("Average Yield by Season")
        season_df = run_query(f"""
            SELECT Season, ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS avg_yield
            FROM agri_app_predictions {where_clause}
            GROUP BY Season ORDER BY avg_yield DESC
        """)
        st.bar_chart(season_df.set_index("Season"))

    st.subheader("Yield by State (Top 15)")
    state_df = run_query(f"""
        SELECT State_Name, ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS avg_yield
        FROM agri_app_predictions
        {where_clause}
        GROUP BY State_Name ORDER BY avg_yield DESC LIMIT 15
    """)
    st.bar_chart(state_df.set_index("State_Name"))

    st.subheader("Delta Lake Table Health")
    tbl_c1, tbl_c2, tbl_c3, tbl_c4 = st.columns(4)
    for col_widget, tbl in zip(
        [tbl_c1, tbl_c2, tbl_c3, tbl_c4],
        ["agri_bronze", "agri_silver", "agri_gold", "agri_app_predictions"]
    ):
        cnt = run_query(f"SELECT COUNT(*) AS n FROM {tbl}").iloc[0]["n"]
        col_widget.metric(tbl, f"{int(cnt):,} rows")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: CROP RECOMMENDATION
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🌱 Crop Recommendation":
    st.title("🌱 Crop Recommendation")
    st.caption("Input your field parameters and get top crop predictions from our Spark MLlib model")

    @st.cache_data(ttl=600)
    def get_distinct_values():
        states = run_query("SELECT DISTINCT State_Name FROM agri_gold ORDER BY State_Name")["State_Name"].tolist()
        seasons = run_query("SELECT DISTINCT Season FROM agri_gold ORDER BY Season")["Season"].tolist()
        soils = run_query("SELECT DISTINCT Soil_Type FROM agri_gold ORDER BY Soil_Type")["Soil_Type"].tolist()
        irr = run_query("SELECT DISTINCT Irrigation_Method FROM agri_gold ORDER BY Irrigation_Method")["Irrigation_Method"].tolist()
        tex = run_query("SELECT DISTINCT Soil_Texture FROM agri_gold ORDER BY Soil_Texture")["Soil_Texture"].tolist()
        return states, seasons, soils, irr, tex

    states, seasons, soils, irrigations, textures = get_distinct_values()

    with st.form("crop_form"):
        st.subheader("Field & Weather Parameters")
        c1, c2, c3 = st.columns(3)

        with c1:
            state = st.selectbox("State", states)
            season = st.selectbox("Season", seasons)
            soil_type = st.selectbox("Soil Type", soils)
            soil_texture = st.selectbox("Soil Texture", textures)
            irrigation = st.selectbox("Irrigation Method", irrigations)

        with c2:
            N = st.slider("Nitrogen (N)", 0, 200, 80)
            P = st.slider("Phosphorus (P)", 0, 200, 60)
            K = st.slider("Potassium (K)", 0, 200, 50)
            pH = st.slider("Soil pH", 3.5, 9.5, 6.5)
            organic_carbon = st.slider("Organic Carbon (%)", 0.1, 5.0, 1.5)

        with c3:
            rainfall = st.slider("Rainfall (mm)", 0, 3000, 800)
            humidity = st.slider("Humidity (%)", 0, 100, 65)
            temperature = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
            sunshine = st.slider("Sunshine Hours", 0.0, 15.0, 7.0)
            wind_speed = st.slider("Wind Speed (km/h)", 0.0, 50.0, 12.0)
            altitude = st.slider("Altitude (m)", 0, 3500, 300)

        submitted = st.form_submit_button("🔍 Recommend Crop", use_container_width=True)

    if submitted:
        with st.spinner("Querying predictions from Delta Lake..."):
            # Lookup similar records from prediction table
            safe_state = state.replace("'", "''")
            safe_season = season.replace("'", "''")
            safe_soil = soil_type.replace("'", "''")
            safe_irr = irrigation.replace("'", "''")
            safe_tex = soil_texture.replace("'", "''")

            result_df = run_query(f"""
                SELECT
                    predicted_crop,
                    ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS expected_yield,
                    COUNT(*) AS similar_records
                FROM agri_app_predictions
                WHERE
                    State_Name = '{safe_state}'
                    AND Season = '{safe_season}'
                    AND Soil_Type = '{safe_soil}'
                    AND N BETWEEN {N - 20} AND {N + 20}
                    AND rainfall BETWEEN {rainfall - 200} AND {rainfall + 200}
                GROUP BY predicted_crop
                ORDER BY expected_yield DESC
                LIMIT 5
            """)

        if result_df.empty:
            st.warning("No matching records found with those exact filters. Showing top crops for state/season instead.")
            result_df = run_query(f"""
                SELECT predicted_crop,
                       ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS expected_yield,
                       COUNT(*) AS similar_records
                FROM agri_app_predictions
                WHERE State_Name = '{safe_state}' AND Season = '{safe_season}'
                GROUP BY predicted_crop ORDER BY expected_yield DESC LIMIT 5
            """)

        st.subheader("Top Crop Recommendations")
        for i, row in result_df.iterrows():
            rank = i + 1
            medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"][i]
            with st.container():
                ca, cb, cc = st.columns([2, 2, 3])
                ca.metric(f"{medal} Rank {rank}", row["predicted_crop"])
                cb.metric("Expected Yield", f"{row['expected_yield']} kg/ha")
                cc.metric("Similar Records", f"{int(row['similar_records']):,}")

        st.divider()
        st.caption("Predictions sourced from Delta table agri_app_predictions (Spark MLlib RandomForestClassifier)")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: YIELD PREDICTION + WHAT-IF
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Yield Prediction & What-If":
    st.title("📈 Yield Prediction & What-If Simulator")
    st.caption("See predicted yield and simulate interventions using Delta table insights")

    @st.cache_data(ttl=600)
    def get_crops_states():
        crops = run_query("SELECT DISTINCT Crop FROM agri_gold ORDER BY Crop")["Crop"].tolist()
        states = run_query("SELECT DISTINCT State_Name FROM agri_gold ORDER BY State_Name")["State_Name"].tolist()
        seasons = run_query("SELECT DISTINCT Season FROM agri_gold ORDER BY Season")["Season"].tolist()
        return crops, states, seasons

    crops, states, seasons = get_crops_states()

    st.subheader("Base Scenario")
    col1, col2, col3 = st.columns(3)
    with col1:
        sel_crop = st.selectbox("Crop", crops)
        sel_state = st.selectbox("State", states)
        sel_season = st.selectbox("Season", seasons)
    with col2:
        base_fertilizer = st.slider("Fertilizer Used (kg)", 0.0, 500.0, 150.0)
        base_pesticide = st.slider("Pesticide (kg)", 0.0, 50.0, 10.0)
        base_rain = st.slider("Rainfall (mm)", 0, 3000, 800)
    with col3:
        base_temp = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
        base_humidity = st.slider("Humidity (%)", 0, 100, 65)
        base_moisture = st.slider("Soil Moisture (%)", 0.0, 100.0, 40.0)

    st.divider()
    st.subheader("🔧 What-If Intervention")
    st.caption("Adjust the sliders below to simulate a different scenario and compare outcomes")

    wc1, wc2 = st.columns(2)
    with wc1:
        fertilizer_delta = st.slider("Change Fertilizer by (%)", -50, 100, 10)
        pesticide_delta = st.slider("Change Pesticide by (%)", -50, 100, 0)
    with wc2:
        rain_delta = st.slider("Change Rainfall by (%)", -50, 50, 0)
        temp_delta = st.slider("Change Temperature by (°C)", -5.0, 5.0, 0.0)

    if st.button("⚡ Run Simulation", use_container_width=True):
        with st.spinner("Fetching from Delta and calculating..."):
            safe_crop = sel_crop.replace("'", "''")
            safe_state = sel_state.replace("'", "''")
            safe_season = sel_season.replace("'", "''")

            baseline_df = run_query(f"""
                SELECT
                    ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS baseline_yield,
                    ROUND(AVG(Crop_Yield_kg_per_hectare), 2) AS actual_avg_yield,
                    COUNT(*) AS records_matched
                FROM agri_app_predictions
                WHERE Crop = '{safe_crop}'
                  AND State_Name = '{safe_state}'
                  AND Season = '{safe_season}'
                  AND Fertilizer_Used_kg BETWEEN {base_fertilizer * 0.8} AND {base_fertilizer * 1.2}
            """)

            # Compute what-if yield from similar but adjusted records
            adj_fertilizer_low = base_fertilizer * (1 + fertilizer_delta / 100) * 0.8
            adj_fertilizer_high = base_fertilizer * (1 + fertilizer_delta / 100) * 1.2
            adj_rain_low = base_rain * (1 + rain_delta / 100) * 0.8
            adj_rain_high = base_rain * (1 + rain_delta / 100) * 1.2

            whatif_df = run_query(f"""
                SELECT
                    ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS whatif_yield,
                    COUNT(*) AS records_matched_whatif
                FROM agri_app_predictions
                WHERE Crop = '{safe_crop}'
                  AND Fertilizer_Used_kg BETWEEN {adj_fertilizer_low} AND {adj_fertilizer_high}
                  AND rainfall BETWEEN {adj_rain_low} AND {adj_rain_high}
            """)

        b_yield = baseline_df.iloc[0]["baseline_yield"] or 0
        w_yield = whatif_df.iloc[0]["whatif_yield"] or 0
        actual_avg = baseline_df.iloc[0]["actual_avg_yield"] or 0
        matched = baseline_df.iloc[0]["records_matched"]
        delta_yield = round(w_yield - b_yield, 2)
        delta_pct = round((delta_yield / b_yield * 100) if b_yield > 0 else 0, 1)

        st.divider()
        st.subheader("Simulation Results")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Baseline Predicted Yield", f"{b_yield} kg/ha")
        r2.metric("What-If Predicted Yield", f"{w_yield} kg/ha", delta=f"{delta_yield} kg/ha")
        r3.metric("Yield Change %", f"{delta_pct}%")
        r4.metric("Historical Actual Avg", f"{actual_avg} kg/ha")

        st.divider()
        st.subheader("Scenario Comparison")
        compare_data = {
            "Metric": ["Fertilizer (kg)", "Pesticide (kg)", "Rainfall (mm)", "Temperature (°C)", "Predicted Yield (kg/ha)"],
            "Baseline": [
                base_fertilizer,
                base_pesticide,
                base_rain,
                base_temp,
                b_yield,
            ],
            "What-If": [
                round(base_fertilizer * (1 + fertilizer_delta / 100), 1),
                round(base_pesticide * (1 + pesticide_delta / 100), 1),
                round(base_rain * (1 + rain_delta / 100), 1),
                round(base_temp + temp_delta, 1),
                w_yield,
            ],
        }
        compare_df = pd.DataFrame(compare_data)
        st.dataframe(compare_df, use_container_width=True)

        if delta_pct >= 5:
            st.success(f"Intervention is expected to IMPROVE yield by {delta_pct}%.")
        elif delta_pct <= -5:
            st.error(f"Intervention may REDUCE yield by {abs(delta_pct)}%.")
        else:
            st.info("Yield impact is minimal under this scenario.")

        # Sensitivity chart
        st.subheader("Yield Sensitivity by Fertilizer Level")
        fert_range_df = run_query(f"""
            SELECT
                ROUND(Fertilizer_Used_kg / 50) * 50 AS fert_bucket,
                ROUND(AVG(predicted_yield_kg_per_hectare), 2) AS avg_yield
            FROM agri_app_predictions
            WHERE Crop = '{safe_crop}' AND Season = '{safe_season}'
            GROUP BY fert_bucket
            ORDER BY fert_bucket
        """)
        if not fert_range_df.empty:
            st.line_chart(fert_range_df.set_index("fert_bucket"))

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: MODEL & EXPERIMENTS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔬 Model & Experiments":
    st.title("🔬 Model & Experiments")
    st.caption("Spark MLlib model metrics tracked in MLflow · Reproducible Lakehouse pipeline")

    meta_df = run_query("SELECT * FROM agri_model_meta")
    eval_df = run_query("SELECT * FROM agri_eval_summary")

    st.subheader("Registered MLflow Models")
    st.dataframe(meta_df, use_container_width=True)

    st.divider()
    st.subheader("Live Prediction Quality on Full Dataset")
    st.dataframe(eval_df, use_container_width=True)

    st.divider()
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.subheader("Crop Classifier Metrics")
        cls_row = meta_df[meta_df["model_name"] == "crop_classifier_rf"].iloc[0]
        st.metric("F1 Score", round(float(cls_row["f1"]), 4))
        st.metric("Accuracy", round(float(cls_row["accuracy"]), 4))
        st.caption(f"Run ID: `{cls_row['run_id']}`")
        st.caption(f"Model URI: `{cls_row['model_uri']}`")

    with col_m2:
        st.subheader("Yield Regressor Metrics")
        reg_row = meta_df[meta_df["model_name"] == "yield_regressor_gbt"].iloc[0]
        st.metric("RMSE", round(float(reg_row["rmse"]), 2))
        st.metric("MAE", round(float(reg_row["mae"]), 2))
        st.metric("R² Score", round(float(reg_row["r2"]), 4))
        st.caption(f"Run ID: `{reg_row['run_id']}`")
        st.caption(f"Model URI: `{reg_row['model_uri']}`")

    st.divider()
    st.subheader("Lakehouse Architecture")
    st.markdown("""
    | Layer | Delta Table | Role |
    |-------|-------------|------|
    | 🥉 Bronze | `agri_bronze` | Raw ingestion, no changes |
    | 🥈 Silver | `agri_silver` | Cleaned, trimmed, no nulls |
    | 🥇 Gold | `agri_gold` | Final feature-engineered set |
    | 🤖 Predictions | `agri_pred_crop` | Crop classification output |
    | 🤖 Predictions | `agri_pred_yield` | Yield regression output |
    | 📱 App | `agri_app_predictions` | Unified app table |
    | 📊 Eval | `agri_eval_summary` | Prediction quality summary |
    | 🏷️ Models | `agri_model_meta` | MLflow run IDs and URIs |
    """)

    st.divider()
    st.subheader("Delta Table Histories (Versioning Proof)")
    for tbl in ["agri_bronze", "agri_silver", "agri_gold", "agri_app_predictions"]:
        with st.expander(f"DESCRIBE HISTORY {tbl}"):
            hist_df = run_query(f"DESCRIBE HISTORY {tbl} LIMIT 5")
            st.dataframe(hist_df, use_container_width=True)

    st.divider()
    st.subheader("Technology Stack")
    st.markdown("""
    - **Delta Lake**: Bronze / Silver / Gold Lakehouse layers with full version history  
    - **Apache Spark / PySpark**: ETL and distributed feature engineering  
    - **Spark MLlib**: RandomForestClassifier + GBTRegressor pipelines  
    - **MLflow on Databricks**: Experiment tracking, metric logging, model artifact storage  
    - **Databricks Apps**: Native Streamlit deployment inside the Lakehouse  
    """)
