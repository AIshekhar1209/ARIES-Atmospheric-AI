
# ============================================================
# ARIES ATMOSPHERIC RESEARCH DASHBOARD
# Aryabhatta Research Institute of Observational Sciences
# Atmospheric Data Analysis + Machine Learning
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import csv
import io
import hashlib

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ARIES | Atmospheric Research Dashboard",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Official ARIES logo
ARIES_LOGO_URL = (
    "https://www.aries.res.in/sites/default/files/inline-images/logo1.png"
)

# ARIES brand colors
NAVY = "#263B80"
ORANGE = "#F47735"
LIGHT_BG = "#F4F7FC"


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
}

[data-testid="stSidebar"] {
    background-color: #172B49;
}

[data-testid="stSidebar"] * {
    color: white;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background-color: white !important;
    color: #172B49 !important;
    border: 1px solid #CBD5E1 !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background-color: #F8FAFC !important;
    border-radius: 10px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] small {
    color: #64748B !important;
}

.main-heading {
    color: #263B80;
    font-size: 32px;
    font-weight: 800;
}

.sub-heading {
    color: #64748B;
    font-size: 15px;
}

.section-heading {
    color: #263B80;
    font-size: 25px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

div.stButton > button[kind="primary"] {
    background-color: #263B80;
    border-color: #263B80;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. NASA POWER CSV LOADER
# ============================================================

def load_nasa_power_csv(file_bytes):

    # Decode uploaded file
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")

    lines = text.splitlines()

    header_row = None
    delimiter = ","

    # Detect actual table header
    for i, line in enumerate(lines):

        cleaned_line = line.strip()

        if not cleaned_line:
            continue

        # Remove optional comment prefix
        cleaned_line = cleaned_line.lstrip("#").strip()

        if not cleaned_line:
            continue

        try:
            comma_count = cleaned_line.count(",")
            tab_count = cleaned_line.count("\t")

            current_delimiter = (
                "\t" if tab_count > comma_count else ","
            )

            row = next(
                csv.reader(
                    [cleaned_line],
                    delimiter=current_delimiter
                )
            )

            columns = [
                str(x).strip().strip('"').upper()
                for x in row
            ]

            # Standard NASA POWER format
            if all(
                col in columns
                for col in ["YEAR", "MO", "DY"]
            ):
                header_row = i
                delimiter = current_delimiter
                break

            # Cleaned CSV format
            if "DATE" in columns:
                header_row = i
                delimiter = current_delimiter
                break

        except Exception:
            continue

    if header_row is None:
        raise ValueError(
            "NASA POWER CSV header not detected. "
            "Expected YEAR, MO, DY or DATE columns."
        )

    # Remove metadata before reading the table
    data_lines = lines[header_row:]

    if data_lines and data_lines[0].lstrip().startswith("#"):
        data_lines[0] = data_lines[0].lstrip().lstrip("#").strip()

    data_text = "\n".join(data_lines)

    df = pd.read_csv(
        io.StringIO(data_text),
        sep=delimiter,
        on_bad_lines="error"
    )

    # Standardize column names
    df.columns = [
        str(col).strip().strip('"').upper()
        for col in df.columns
    ]

    df.dropna(axis=1, how="all", inplace=True)

    # Create DATE column
    if "DATE" not in df.columns:

        required = ["YEAR", "MO", "DY"]

        if not all(col in df.columns for col in required):
            raise ValueError(
                "YEAR, MO and DY columns are missing."
            )

        date_parts = df[
            ["YEAR", "MO", "DY"]
        ].rename(
            columns={
                "YEAR": "year",
                "MO": "month",
                "DY": "day"
            }
        )

        df["DATE"] = pd.to_datetime(
            date_parts,
            errors="coerce"
        )

    else:

        # Handle YYYYMMDD numeric dates correctly
        date_text = df["DATE"].astype(str).str.strip()

        if date_text.str.fullmatch(r"\d{8}").all():

            df["DATE"] = pd.to_datetime(
                date_text,
                format="%Y%m%d",
                errors="coerce"
            )

        else:

            df["DATE"] = pd.to_datetime(
                df["DATE"],
                errors="coerce"
            )

    # Convert atmospheric parameters to numeric
    for col in df.columns:

        if col != "DATE":

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    # Replace NASA missing-value indicators
    df.replace(
        [-999, -999.0],
        np.nan,
        inplace=True
    )

    # Remove invalid records
    df.dropna(
        subset=["DATE"],
        inplace=True
    )

    df.drop_duplicates(
        subset=["DATE"],
        inplace=True
    )

    df = df.sort_values(
        "DATE"
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid observations found.")

    return df


# ============================================================
# 4. MAIN HEADER
# ============================================================

header_col1, header_col2 = st.columns([1.2, 5])

with header_col1:

    try:
        st.image(
            ARIES_LOGO_URL,
            width=220
        )
    except Exception:
        st.markdown("## ARIES")

with header_col2:

    st.markdown(
        '<div class="main-heading">'
        'Atmospheric Data Analysis & AI Dashboard'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-heading">'
        'Aryabhatta Research Institute of Observational Sciences'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Atmospheric Science | Data Analytics | Machine Learning"
    )

st.divider()


# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.image(
    ARIES_LOGO_URL,
    width=230
)

st.sidebar.markdown(
    "### Atmospheric Research Dashboard"
)

st.sidebar.caption(
    "Manora Peak, Nainital, Uttarakhand"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "RESEARCH NAVIGATION",
    [
        "Overview",
        "Atmospheric Data",
        "Visualization",
        "Correlation Analysis",
        "AI Prediction",
        "Feature Importance",
        "Dataset Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("UPLOAD DATASET")

uploaded_file = st.sidebar.file_uploader(
    "Upload NASA POWER CSV",
    type=["csv"],
    help="Upload your NASA POWER atmospheric dataset."
)

st.sidebar.caption(
    "Supported: NASA POWER CSV and cleaned CSV with DATE column."
)


# ============================================================
# 6. DATASET UPLOAD AND VALIDATION
# ============================================================

if uploaded_file is None:

    st.info(
        "Please upload your NASA POWER CSV "
        "using the sidebar to start the research analysis."
    )

    st.markdown("## Welcome to ARIES Research Dashboard")

    st.write(
        "This platform is designed for atmospheric "
        "observations analysis and machine learning research."
    )

    st.markdown("""
    ### Available Research Modules

    - Atmospheric observations
    - Temperature and humidity analysis
    - Solar radiation analysis
    - Atmospheric correlation analysis
    - Random Forest regression
    - Feature importance
    - Model evaluation
    - Dataset exploration
    """)

    st.stop()


try:

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.md5(
        file_bytes
    ).hexdigest()

    df = load_nasa_power_csv(file_bytes)

except Exception as e:

    st.error("Dataset loading failed.")

    st.code(str(e))

    st.warning(
        "Please upload a valid NASA POWER CSV file."
    )

    st.stop()


# Validate temperature
if "T2M" not in df.columns:

    st.error(
        "T2M temperature parameter not found."
    )

    st.write(
        "Available columns:",
        df.columns.tolist()
    )

    st.stop()


# Generate month feature
df["MO"] = df["DATE"].dt.month

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

# Exclude columns with no valid values
numeric_columns = [
    col for col in numeric_columns
    if df[col].notna().any()
]

if len(numeric_columns) == 0:

    st.error("No numeric atmospheric data found.")
    st.stop()


# Reset model results when dataset changes
if st.session_state.get("dataset_hash") != file_hash:

    for key in [
        "model",
        "model_results",
        "model_features",
        "model_importance",
        "model_metrics"
    ]:

        st.session_state.pop(key, None)

    st.session_state["dataset_hash"] = file_hash


# Sidebar upload information
st.sidebar.success("Dataset loaded successfully!")

st.sidebar.metric(
    "Total Records",
    f"{len(df):,}"
)

st.sidebar.caption(
    f"Start: {df['DATE'].min().date()}"
)

st.sidebar.caption(
    f"End: {df['DATE'].max().date()}"
)


# ============================================================
# 7. OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown(
        '<div class="section-heading">Research Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Overview of the uploaded atmospheric observations."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Observations",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Temperature",
        f"{df['T2M'].mean():.2f} °C"
    )

    if "RH2M" in df.columns:

        col3.metric(
            "Average Humidity",
            f"{df['RH2M'].mean():.2f} %"
        )

    else:

        col3.metric(
            "Average Humidity",
            "N/A"
        )

    if "PS" in df.columns:

        col4.metric(
            "Average Pressure",
            f"{df['PS'].mean():.2f} hPa"
        )

    else:

        col4.metric(
            "Average Pressure",
            "N/A"
        )

    st.divider()

    st.subheader("Research Information")

    st.markdown("""
    **Institution:** Aryabhatta Research Institute of Observational Sciences (ARIES)

    **Research Area:** Atmospheric Sciences

    **Project Focus:** AI-Based Atmospheric Dynamics Analysis
    Using Atmospheric Observations

    **Data Source:** Uploaded NASA POWER dataset

    **Machine Learning:** Random Forest Regression

    **Research Objectives:**

    1. Analyze atmospheric observations.
    2. Study variations in atmospheric parameters.
    3. Explore relationships between atmospheric variables.
    4. Identify important features using machine learning.
    5. Evaluate temperature prediction performance.
    """)

    st.subheader("Observation Period")

    st.write(
        f"{df['DATE'].min().date()} to "
        f"{df['DATE'].max().date()}"
    )

    st.subheader("Recent Observations")

    st.dataframe(
        df.tail(10),
        use_container_width=True
    )


# ============================================================
# 8. ATMOSPHERIC DATA
# ============================================================

elif page == "Atmospheric Data":

    st.markdown("## Atmospheric Parameter Analysis")

    parameters = [
        col for col in numeric_columns
        if col != "MO"
    ]

    selected_parameter = st.selectbox(
        "Select Atmospheric Parameter",
        parameters
    )

    selected_data = df[selected_parameter].dropna()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean",
        f"{selected_data.mean():.3f}"
    )

    c2.metric(
        "Maximum",
        f"{selected_data.max():.3f}"
    )

    c3.metric(
        "Minimum",
        f"{selected_data.min():.3f}"
    )

    c4.metric(
        "Standard Deviation",
        f"{selected_data.std():.3f}"
    )

    fig = px.line(
        df,
        x="DATE",
        y=selected_parameter,
        title=f"Daily {selected_parameter} Observations",
        markers=True,
        template="plotly_white"
    )

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title=selected_parameter,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df[parameters].describe().T,
        use_container_width=True
    )


# ============================================================
# 9. VISUALIZATION
# ============================================================

elif page == "Visualization":

    st.markdown("## Atmospheric Visualization")

    parameters = [
        col for col in numeric_columns
        if col != "MO"
    ]

    col1, col2 = st.columns(2)

    with col1:

        parameter1 = st.selectbox(
            "Select First Parameter",
            parameters,
            index=parameters.index("T2M")
        )

    with col2:

        default_index = (
            parameters.index("ALLSKY_SFC_SW_DWN")
            if "ALLSKY_SFC_SW_DWN" in parameters
            else 0
        )

        parameter2 = st.selectbox(
            "Select Second Parameter",
            parameters,
            index=default_index
        )

    fig1 = px.line(
        df,
        x="DATE",
        y=parameter1,
        title=f"{parameter1} Time Series",
        template="plotly_white"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    fig2 = px.line(
        df,
        x="DATE",
        y=parameter2,
        title=f"{parameter2} Time Series",
        template="plotly_white"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("Compare Two Parameters")

    compare_df = df[
        ["DATE", parameter1, parameter2]
    ].dropna()

    if len(compare_df) > 1:

        fig3 = px.scatter(
            compare_df,
            x=parameter1,
            y=parameter2,
            color=parameter1,
            title=f"{parameter1} vs {parameter2}",
            template="plotly_white"
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )


# ============================================================
# 10. CORRELATION ANALYSIS
# ============================================================

elif page == "Correlation Analysis":

    st.markdown("## Atmospheric Correlation Analysis")

    corr_columns = [
        col for col in numeric_columns
        if df[col].notna().sum() > 1
        and df[col].nunique() > 1
    ]

    if len(corr_columns) < 2:

        st.warning(
            "Not enough numeric parameters for correlation analysis."
        )

    else:

        corr = df[corr_columns].corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Atmospheric Parameter Correlation Heatmap",
            aspect="auto"
        )

        fig.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Correlation Matrix")

        st.dataframe(
            corr,
            use_container_width=True
        )

        st.info(
            "Correlation measures statistical association. "
            "It does not establish physical causation."
        )


# ============================================================
# 11. AI TEMPERATURE PREDICTION
# ============================================================

elif page == "AI Prediction":

    st.markdown("## AI-Based Temperature Prediction")

    st.write(
        "Random Forest Regression using atmospheric observations."
    )

    # Choose humidity feature
    humidity = None

    if (
        "QV2M" in df.columns
        and df["QV2M"].notna().any()
    ):

        humidity = "QV2M"

    elif (
        "RH2M" in df.columns
        and df["RH2M"].notna().any()
    ):

        humidity = "RH2M"

    # Candidate features
    candidate_features = [
        "ALLSKY_SFC_SW_DWN",
        humidity,
        "PS",
        "WS2M",
        "MO"
    ]

    features = []

    for col in candidate_features:

        if (
            col is not None
            and col in df.columns
            and df[col].notna().any()
            and df[col].nunique(dropna=True) > 1
        ):

            features.append(col)

    if len(features) < 2:

        st.error(
            "At least two valid atmospheric features are required."
        )

    else:

        ml_data = df[
            ["DATE", "T2M"] + features
        ].dropna(
            subset=["T2M"]
        ).sort_values(
            "DATE"
        ).reset_index(drop=True)

        split = int(
            len(ml_data) * 0.8
        )

        if split < 10 or len(ml_data) - split < 2:

            st.warning(
                "Insufficient observations for a reliable "
                "80:20 chronological train-test split."
            )

        else:

            X = ml_data[features]

            y = ml_data["T2M"]

            X_train = X.iloc[:split]
            X_test = X.iloc[split:]

            y_train = y.iloc[:split]
            y_test = y.iloc[split:]

            st.subheader("Model Configuration")

            st.write(
                "**Algorithm:** Random Forest Regressor"
            )

            st.write(
                "**Features:** " + ", ".join(features)
            )

            st.write(
                f"Training Records: {len(X_train)}"
            )

            st.write(
                f"Testing Records: {len(X_test)}"
            )

            if st.button(
                "Train Random Forest Model",
                type="primary"
            ):

                with st.spinner(
                    "Training model. Please wait..."
                ):

                    model = Pipeline([

                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median"
                            )
                        ),

                        (
                            "random_forest",
                            RandomForestRegressor(
                                n_estimators=200,
                                max_depth=8,
                                min_samples_leaf=2,
                                random_state=42,
                                n_jobs=-1
                            )
                        )

                    ])

                    model.fit(
                        X_train,
                        y_train
                    )

                    predictions = model.predict(
                        X_test
                    )

                    mae = mean_absolute_error(
                        y_test,
                        predictions
                    )

                    rmse = np.sqrt(
                        mean_squared_error(
                            y_test,
                            predictions
                        )
                    )

                    r2 = r2_score(
                        y_test,
                        predictions
                    )

                    baseline_predictions = np.full(
                        len(y_test),
                        y_train.mean()
                    )

                    baseline_mae = mean_absolute_error(
                        y_test,
                        baseline_predictions
                    )

                    results = pd.DataFrame({

                        "Date": ml_data["DATE"].iloc[split:].values,

                        "Actual Temperature": y_test.values,

                        "Predicted Temperature": predictions

                    })

                    importance_values = (
                        model.named_steps[
                            "random_forest"
                        ].feature_importances_
                    )

                    importance_df = pd.DataFrame({

                        "Parameter": features,

                        "Importance": importance_values

                    }).sort_values(
                        "Importance",
                        ascending=False
                    )

                    # Save results in session state
                    st.session_state["model"] = model

                    st.session_state["model_results"] = results

                    st.session_state["model_features"] = features

                    st.session_state["model_importance"] = importance_df

                    st.session_state["model_metrics"] = {

                        "MAE": mae,

                        "RMSE": rmse,

                        "R2": r2,

                        "Baseline MAE": baseline_mae

                    }

            # Show trained model results
            if "model_results" in st.session_state:

                results = st.session_state[
                    "model_results"
                ]

                metrics = st.session_state[
                    "model_metrics"
                ]

                st.success(
                    "Random Forest model training completed."
                )

                st.divider()

                st.subheader("Model Evaluation")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "MAE",
                    f"{metrics['MAE']:.3f} °C"
                )

                c2.metric(
                    "RMSE",
                    f"{metrics['RMSE']:.3f} °C"
                )

                c3.metric(
                    "R² Score",
                    f"{metrics['R2']:.3f}"
                )

                st.write(
                    f"Baseline MAE: "
                    f"{metrics['Baseline MAE']:.3f} °C"
                )

                st.caption(
                    "Baseline uses the training-set mean temperature. "
                    "Compare its MAE with model MAE."
                )

                st.subheader(
                    "Actual vs Predicted Temperature"
                )

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=results["Date"],
                        y=results["Actual Temperature"],
                        mode="lines+markers",
                        name="Actual Temperature"
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=results["Date"],
                        y=results["Predicted Temperature"],
                        mode="lines+markers",
                        name="Predicted Temperature"
                    )
                )

                fig.update_layout(
                    title="Actual vs Predicted Temperature",
                    xaxis_title="Date",
                    yaxis_title="Temperature (°C)",
                    template="plotly_white",
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                st.download_button(
                    "Download Prediction Results CSV",

                    data=results.to_csv(
                        index=False
                    ).encode("utf-8"),

                    file_name="ARIES_temperature_predictions.csv",

                    mime="text/csv"
                )

                if metrics["MAE"] < metrics["Baseline MAE"]:

                    st.success(
                        "Model MAE is lower than the baseline MAE."
                    )

                else:

                    st.warning(
                        "Model has not outperformed the baseline MAE."
                    )

                st.info(
                    "This is an experimental regression model. "
                    "Its results require further scientific validation "
                    "before operational forecasting."
                )


# ============================================================
# 12. FEATURE IMPORTANCE
# ============================================================

elif page == "Feature Importance":

    st.markdown("## Atmospheric Feature Importance")

    if "model_importance" not in st.session_state:

        st.info(
            "Please train the Random Forest model "
            "in the AI Prediction section first."
        )

    else:

        importance_df = st.session_state[
            "model_importance"
        ]

        fig = px.bar(
            importance_df.sort_values(
                "Importance",
                ascending=True
            ),
            x="Importance",
            y="Parameter",
            orientation="h",
            title="Random Forest Feature Importance",
            text="Importance",
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_title="Importance Score",
            yaxis_title="Atmospheric Parameter"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Feature Importance Table")

        st.dataframe(
            importance_df,
            use_container_width=True
        )

        st.info(
            "Feature importance indicates how much the fitted "
            "Random Forest relies on each feature. It does not "
            "prove physical causality or atmospheric dynamics."
        )


# ============================================================
# 13. DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":

    st.markdown("## Dataset Explorer")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Rows",
        f"{len(df):,}"
    )

    c2.metric(
        "Total Columns",
        len(df.columns)
    )

    c3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Uploaded Dataset")

    st.dataframe(
        df,
        use_container_width=True,
        height=450
    )

    st.subheader("Missing Value Analysis")

    missing_df = pd.DataFrame({

        "Parameter": df.columns,

        "Missing Values": [
            df[col].isnull().sum()
            for col in df.columns
        ],

        "Missing Percentage": [
            df[col].isnull().mean() * 100
            for col in df.columns
        ]

    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )

    st.download_button(

        "Download Cleaned Dataset",

        data=df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="ARIES_Cleaned_Atmospheric_Data.csv",

        mime="text/csv"

    )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        padding:20px;
        color:#64748B;
    ">

    <h3 style="color:#263B80;">ARIES</h3>

    <b>
    Aryabhatta Research Institute of Observational Sciences
    </b>

    <br>

    Manora Peak, Nainital, Uttarakhand, India

    <br><br>

    Atmospheric Data Analysis & AI Research Dashboard

    <br>

    Data Source: Uploaded NASA POWER Dataset

    <br>

    Machine Learning: Random Forest Regression

    <br><br>

    <small>
    Independent research project dashboard.
    Not an official ARIES institutional application.
    </small>

    </div>
    """,
    unsafe_allow_html=True
)
