import io

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

st.set_page_config(page_title="Data Analysis & ML App", layout="wide")


# ---------- Helper functions (no column names anywhere) ----------
def load_data(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


def split_column_types(df, max_categories=15):
    binary, categorical, numeric = [], [], []
    for col in df.columns:
        n = df[col].nunique(dropna=True)
        if n == 2:
            binary.append(col)
        elif (not pd.api.types.is_numeric_dtype(df[col])) or n <= max_categories:
            categorical.append(col)
        else:
            numeric.append(col)
    return binary, categorical, numeric


def iqr_bounds(series, k=1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def score_model(pipe, X_te, y_te, task, average="binary"):
    pred = pipe.predict(X_te)
    if task == "Classification":
        out = {
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, average=average, zero_division=0),
            "Recall": recall_score(y_te, pred, average=average, zero_division=0),
            "F1": f1_score(y_te, pred, average=average, zero_division=0),
        }
        if len(np.unique(y_te)) == 2:
            out["AUC"] = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
        return out
    mse = mean_squared_error(y_te, pred)
    return {"MAE": mean_absolute_error(y_te, pred), "MSE": mse,
            "RMSE": mse ** 0.5, "R2": r2_score(y_te, pred)}


# ---------- Sidebar: navigation and upload ----------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Data Explorer", "Data Cleaning", "Visualization", "Machine Learning", "Prediction", "Export"])
uploaded = st.sidebar.file_uploader(
    "Upload a CSV or Excel file", type=["csv", "xlsx", "xls"]
)

st.title("Data Analysis & Machine Learning App")

if uploaded is None:
    st.info("Upload a CSV or Excel file in the sidebar to begin.")
    st.stop()

# Load the file once and keep it in session_state, so it survives reruns
file_key = (uploaded.name, uploaded.size)
if st.session_state.get("file_key") != file_key:
    try:
        st.session_state["df"] = load_data(uploaded)
        st.session_state["file_key"] = file_key
        st.session_state["clean_df"] = st.session_state["df"].copy()
        st.session_state["clean_log"] = []
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        st.stop()

df = st.session_state["df"]

# ---------- Page: Data Explorer ----------
if page == "Data Explorer":
    st.header("Data Explorer")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    binary_cols, cat_cols, num_cols = split_column_types(df)
    st.subheader("Column types")
    st.write(f"**Binary ({len(binary_cols)}):** {', '.join(map(str, binary_cols)) or 'none'}")
    st.write(f"**Categorical ({len(cat_cols)}):** {', '.join(map(str, cat_cols)) or 'none'}")
    st.write(f"**Numeric ({len(num_cols)}):** {', '.join(map(str, num_cols)) or 'none'}")

    st.subheader("Columns and data types")
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique values": df.nunique(),
    })
    st.dataframe(info, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("First records")
        st.dataframe(df.head(), use_container_width=True)
    with right:
        st.subheader("Last records")
        st.dataframe(df.tail(), use_container_width=True)

    st.subheader("Descriptive statistics")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

# ---------- Page: Data Cleaning ----------
elif page == "Data Cleaning":
    st.header("Data Cleaning")
    work = st.session_state["clean_df"]
    log = st.session_state["clean_log"]
    _, _, num_cols = split_column_types(work)

    st.write(f"Current data: **{work.shape[0]:,} rows x {work.shape[1]} columns**")

    # --- Quality inspection ---
    st.subheader("Data quality")
    missing = work.isna().sum()
    missing = missing[missing > 0]
    c1, c2 = st.columns(2)
    c1.metric("Duplicate rows", int(work.duplicated().sum()))
    c2.metric("Columns with missing values", len(missing))
    if len(missing) > 0:
        st.dataframe(missing.rename("missing values"), use_container_width=True)
    if num_cols:
        rows = []
        for c in num_cols:
            low, high = iqr_bounds(work[c].dropna())
            n_out = int(((work[c] < low) | (work[c] > high)).sum())
            rows.append({
                "column": c,
                "lower bound": round(low, 2),
                "upper bound": round(high, 2),
                "outliers": n_out,
                "share": f"{n_out / max(len(work), 1):.1%}",
            })
        st.write("Outliers by the IQR rule:")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # --- Operations ---
    st.subheader("Cleaning operations")

    # 1. Duplicates
    if st.button("Remove duplicate rows"):
        before = len(work)
        work = work.drop_duplicates().reset_index(drop=True)
        log.append(f"Removed {before - len(work):,} duplicate rows")
        st.session_state["clean_df"] = work
        st.rerun()

    # 2. Missing values
    strategy = st.selectbox("Missing values strategy", [
        "Drop rows with missing values",
        "Fill numeric with median, text with most frequent",
        "Fill numeric with mean, text with most frequent",
    ])
    if st.button("Apply missing-value strategy"):
        work = work.copy()
        before = int(work.isna().sum().sum())
        if strategy.startswith("Drop"):
            work = work.dropna().reset_index(drop=True)
        else:
            stat = "median" if "median" in strategy else "mean"
            for c in work.columns:
                if pd.api.types.is_numeric_dtype(work[c]):
                    work[c] = work[c].fillna(getattr(work[c], stat)())
                else:
                    mode = work[c].mode()
                    if len(mode) > 0:
                        work[c] = work[c].fillna(mode.iloc[0])
        log.append(f"Missing values: {strategy} ({before:,} missing before)")
        st.session_state["clean_df"] = work
        st.rerun()

    # 3. Outliers
    out_cols = st.multiselect("Columns to treat for outliers", num_cols)
    out_action = st.radio(
        "Outlier action", ["Remove outlier rows", "Cap at the IQR bounds"], horizontal=True
    )
    if st.button("Apply outlier treatment") and out_cols:
        work = work.copy()
        before = len(work)
        if out_action.startswith("Remove"):
            keep = pd.Series(True, index=work.index)
            for c in out_cols:
                low, high = iqr_bounds(work[c].dropna())
                keep &= work[c].between(low, high) | work[c].isna()
            work = work[keep].reset_index(drop=True)
            log.append(f"Outliers: removed {before - len(work):,} rows ({', '.join(out_cols)})")
        else:
            for c in out_cols:
                low, high = iqr_bounds(work[c].dropna())
                work[c] = work[c].clip(low, high)
            log.append(f"Outliers: capped at IQR bounds ({', '.join(out_cols)})")
        st.session_state["clean_df"] = work
        st.rerun()

    # 4. Drop columns
    drop_cols = st.multiselect("Columns to drop (for example IDs)", list(work.columns))
    if st.button("Drop selected columns") and drop_cols:
        work = work.drop(columns=drop_cols)
        log.append(f"Dropped columns: {', '.join(drop_cols)}")
        st.session_state["clean_df"] = work
        st.rerun()

    # Reset and history
    if st.button("Reset to the original data"):
        st.session_state["clean_df"] = st.session_state["df"].copy()
        st.session_state["clean_log"] = []
        st.rerun()

    st.subheader("Cleaning history")
    if log:
        for i, step in enumerate(log, 1):
            st.write(f"{i}. {step}")
    else:
        st.write("No operations applied yet.")

# ---------- Page: Visualization ----------
elif page == "Visualization":
    st.header("Visualization")
    data = st.session_state["clean_df"]
    binary_cols, cat_cols, num_cols = split_column_types(data)
    category_cols = binary_cols + cat_cols
    numeric_cols = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]

    # Optional interactive filter
    with st.expander("Filter the data (optional)"):
        fcol = st.selectbox("Filter column", ["(none)"] + list(data.columns))
        if fcol != "(none)":
            if fcol in num_cols and data[fcol].min() < data[fcol].max():
                lo, hi = float(data[fcol].min()), float(data[fcol].max())
                chosen_range = st.slider("Keep values between", lo, hi, (lo, hi))
                data = data[data[fcol].between(*chosen_range)]
            else:
                options = sorted(data[fcol].dropna().unique(), key=str)
                chosen = st.multiselect("Keep values", options, default=options)
                data = data[data[fcol].isin(chosen)]
    st.caption(f"{len(data):,} rows used for the chart")

    def prepare_color(d, color):
        # Treat the color column as categories (0/1 flags would otherwise become a gradient)
        if color == "(none)":
            return d, None
        d = d.copy()
        d[color] = d[color].astype(str)
        return d, color

    chart = st.selectbox("Chart type", [
        "Histogram", "Box plot", "Scatter plot", "Bar chart (average)",
        "Count plot", "Pie chart", "Line chart", "Correlation heatmap",
    ])
    color_options = ["(none)"] + category_cols
    fig = None

    if chart == "Histogram" and numeric_cols:
        x = st.selectbox("Column", numeric_cols)
        d, color = prepare_color(data, st.selectbox("Color by", color_options))
        fig = px.histogram(d, x=x, color=color, nbins=40, barmode="overlay",
                           title=f"Distribution of {x}")

    elif chart == "Box plot" and numeric_cols:
        y = st.selectbox("Numeric column", numeric_cols)
        group = st.selectbox("Group by", color_options)
        d, group = prepare_color(data, group)
        fig = px.box(d, x=group, y=y, color=group, title=f"Spread of {y}")

    elif chart == "Scatter plot" and len(numeric_cols) >= 2:
        x = st.selectbox("X axis", numeric_cols)
        y = st.selectbox("Y axis", numeric_cols, index=1)
        d, color = prepare_color(data, st.selectbox("Color by", color_options))
        d = d.sample(min(len(d), 5000), random_state=42)
        st.caption("A random sample of up to 5,000 rows is plotted to keep the chart fast.")
        fig = px.scatter(d, x=x, y=y, color=color, opacity=0.6, title=f"{y} vs {x}")

    elif chart == "Bar chart (average)" and category_cols and numeric_cols:
        cat = st.selectbox("Category column", category_cols)
        num = st.selectbox("Numeric column", numeric_cols)
        g = data.groupby(cat)[num].mean().reset_index()
        fig = px.bar(g, x=cat, y=num, title=f"Average {num} by {cat}")
        fig.update_xaxes(type="category", categoryorder="category ascending")

    elif chart == "Count plot" and category_cols:
        cat = st.selectbox("Category column", category_cols)
        d, color = prepare_color(data, st.selectbox("Split by", color_options))
        fig = px.histogram(d, x=cat, color=color, barmode="group",
                           title=f"Number of rows per {cat}")
        fig.update_xaxes(type="category", categoryorder="category ascending")

    elif chart == "Pie chart" and category_cols:
        cat = st.selectbox("Category column", category_cols)
        counts = data[cat].value_counts()
        fig = px.pie(names=counts.index.astype(str), values=counts.values,
                     title=f"Share of each value in {cat}")

    elif chart == "Line chart" and numeric_cols:
        x = st.selectbox("X axis (sorted)", list(data.columns))
        y = st.selectbox("Y axis (average)", numeric_cols)
        g = data.groupby(x)[y].mean().reset_index()
        fig = px.line(g, x=x, y=y, markers=True, title=f"Average {y} by {x}")

    elif chart == "Correlation heatmap" and len(numeric_cols) >= 2:
        corr = data[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Correlation heatmap")
        fig.update_layout(height=700)

    if fig is None:
        st.warning("This chart needs columns of a type the data does not have.")
    else:
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (interactive HTML)", fig.to_html(),
                           file_name="chart.html", mime="text/html")

# ---------- Page: Machine Learning ----------
elif page == "Machine Learning":
    st.header("Machine Learning")
    data = st.session_state["clean_df"]

    target = st.selectbox("Target column (what to predict)", ["(select)"] + list(data.columns))
    if target == "(select)":
        st.info("Choose the column you want to predict.")
        st.stop()

    # Features: everything except the target and ID-like columns
    id_like = [c for c in data.columns if c != target and data[c].nunique() == len(data)
               and not pd.api.types.is_float_dtype(data[c])]
    candidates = [c for c in data.columns if c != target]
    features = st.multiselect("Feature columns", candidates,
                              default=[c for c in candidates if c not in id_like])
    if id_like:
        st.caption("Left out automatically (every value is unique, like an ID): "
                   + ", ".join(map(str, id_like)))
    st.caption("Remove any column that gives away the answer, such as a score column when "
               "predicting pass/fail. This is called data leakage and inflates the results.")

    # Problem type is detected from the target, and can be changed
    y_raw = data[target]
    looks_like_class = (not pd.api.types.is_numeric_dtype(y_raw)) or y_raw.nunique() <= 15
    task = st.radio("Problem type (detected automatically)", ["Classification", "Regression"],
                    index=0 if looks_like_class else 1, horizontal=True, key=f"task_{target}")

    c1, c2 = st.columns(2)
    test_size = c1.slider("Test set size (%)", 10, 40, 20)
    n_rows = c2.number_input("Maximum rows used (sampling keeps big datasets fast)",
                             min_value=min(500, len(data)), max_value=len(data),
                             value=min(len(data), 30000), step=1000)

    balance = False
    if task == "Classification":
        shares = y_raw.value_counts(normalize=True)
        if shares.min() < 0.3:
            st.warning(f"The classes are imbalanced (smallest class: {shares.min():.1%}). "
                       "Accuracy alone can mislead, so look at recall, F1 and AUC.")
        balance = st.checkbox("Balance class weights (Logistic Regression, Decision Tree, Random Forest)",
                              value=bool(shares.min() < 0.3))
        cw = "balanced" if balance else None
        model_defs = {
            "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight=cw), "Individual"),
            "Decision Tree": (DecisionTreeClassifier(max_depth=5, class_weight=cw, random_state=42), "Individual"),
            "KNN": (KNeighborsClassifier(n_neighbors=15), "Individual"),
            "Random Forest (bagging)": (RandomForestClassifier(n_estimators=100, max_depth=10, class_weight=cw, n_jobs=-1, random_state=42), "Ensemble"),
            "Gradient Boosting (boosting)": (HistGradientBoostingClassifier(random_state=42), "Ensemble"),
            "AdaBoost (boosting)": (AdaBoostClassifier(random_state=42), "Ensemble"),
        }
        main_metric = "F1"
    else:
        model_defs = {
            "Linear Regression": (LinearRegression(), "Individual"),
            "Decision Tree": (DecisionTreeRegressor(max_depth=5, random_state=42), "Individual"),
            "Random Forest (bagging)": (RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42), "Ensemble"),
            "Gradient Boosting (boosting)": (HistGradientBoostingRegressor(random_state=42), "Ensemble"),
        }
        main_metric = "R2"

    chosen = st.multiselect("Models to train", list(model_defs), default=list(model_defs))
    st.caption("KNN can be slow on large datasets; lower the maximum rows if training takes too long.")

    if st.button("Train and compare models"):
        if not features or not chosen:
            st.error("Select at least one feature and one model.")
            st.stop()
        d = data.dropna(subset=[target]).copy()
        if task == "Regression":
            d[target] = pd.to_numeric(d[target], errors="coerce")
            d = d.dropna(subset=[target])
        if len(d) > n_rows:
            d = d.sample(int(n_rows), random_state=42)

        X = d[features].copy()
        for c in X.columns:  # text columns: make every value a string so mixed types cannot crash
            if not pd.api.types.is_numeric_dtype(X[c]):
                X[c] = X[c].where(X[c].isna(), X[c].astype(str))

        classes = None
        if task == "Classification":
            ys = d[target]
            if pd.api.types.is_numeric_dtype(ys) and (ys.dropna() % 1 == 0).all():
                ys = ys.astype(int)
            encoder = LabelEncoder()
            y = encoder.fit_transform(ys.astype(str))
            classes = list(encoder.classes_)
            stratify = y if np.bincount(y).min() >= 2 else None
        else:
            y, stratify = d[target].values, None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size / 100, random_state=42, stratify=stratify)

        num_f = list(X.select_dtypes("number").columns)
        cat_f = [c for c in X.columns if c not in num_f]
        prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), num_f),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   max_categories=20, sparse_output=False))]), cat_f),
        ])

        average = "binary" if classes is not None and len(classes) == 2 else "weighted"
        rows, fitted = [], {}
        bar = st.progress(0.0, text="Training...")
        for i, name in enumerate(chosen):
            pipe = Pipeline([("prep", clone(prep)), ("model", clone(model_defs[name][0]))])
            pipe.fit(X_train, y_train)
            rows.append({"Model": name, "Type": model_defs[name][1],
                         **score_model(pipe, X_test, y_test, task, average)})
            fitted[name] = pipe
            bar.progress((i + 1) / len(chosen), text=f"Trained {name}")
        bar.empty()

        info = {}
        for c in features:
            if c in num_f:
                info[c] = {"kind": "num", "min": float(X_train[c].min()),
                           "max": float(X_train[c].max()), "median": float(X_train[c].median())}
            else:
                info[c] = {"kind": "cat", "options": sorted(X_train[c].dropna().unique())[:100]}
        st.session_state["ml"] = {
            "target": target, "task": task, "features": features, "classes": classes,
            "results": pd.DataFrame(rows), "models": fitted, "main_metric": main_metric,
            "X_test": X_test, "y_test": y_test, "info": info, "average": average,
            "n_train": len(X_train), "n_test": len(X_test),
        }

    ml = st.session_state.get("ml")
    if ml and ml["target"] == target and ml["task"] == task:
        res = ml["results"].sort_values(ml["main_metric"], ascending=False).reset_index(drop=True)
        metric = ml["main_metric"]
        st.subheader("Model comparison")
        st.caption(f"Trained on {ml['n_train']:,} rows, evaluated on {ml['n_test']:,} unseen rows.")
        st.dataframe(res.round(3), use_container_width=True)
        st.success(f"Best model by {metric}: **{res.loc[0, 'Model']}** ({res.loc[0, metric]:.3f})")

        ind, ens = res[res["Type"] == "Individual"], res[res["Type"] == "Ensemble"]
        if len(ind) and len(ens):
            diff = ens[metric].max() - ind[metric].max()
            st.write(f"Best ensemble {metric}: {ens[metric].max():.3f} | best individual model: "
                     f"{ind[metric].max():.3f} | difference: {diff:+.3f}. "
                     + ("The ensemble helped." if diff > 0.001 else "The ensemble did not clearly help."))

        st.subheader("Inspect a model")
        pick = st.selectbox("Model", list(res["Model"]))
        pipe, X_te, y_te = ml["models"][pick], ml["X_test"], ml["y_test"]
        pred = pipe.predict(X_te)

        if task == "Classification":
            labels = ml["classes"]
            cm = confusion_matrix(y_te, pred)
            left, right = st.columns(2)
            left.plotly_chart(px.imshow(cm, x=labels, y=labels, text_auto=True,
                                        color_continuous_scale="Blues",
                                        labels=dict(x="Predicted", y="Actual"),
                                        title="Confusion matrix"), use_container_width=True)
            if len(labels) == 2:
                fpr, tpr, _ = roc_curve(y_te, pipe.predict_proba(X_te)[:, 1])
                roc = px.line(x=fpr, y=tpr, labels=dict(x="False positive rate", y="True positive rate"),
                              title="ROC curve")
                roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
                right.plotly_chart(roc, use_container_width=True)
        else:
            k = min(len(y_te), 3000)
            idx = np.random.RandomState(42).choice(len(y_te), k, replace=False)
            fig = px.scatter(x=np.asarray(y_te)[idx], y=pred[idx], opacity=0.5,
                             labels=dict(x="Actual", y="Predicted"), title="Actual vs predicted")
            lo, hi = float(np.min(y_te)), float(np.max(y_te))
            fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash"))
            st.plotly_chart(fig, use_container_width=True)

        if st.button("Compute feature importance for this model"):
            k = min(len(y_te), 2000)
            sel = np.random.RandomState(42).choice(len(y_te), k, replace=False)
            imp = permutation_importance(pipe, X_te.iloc[sel], np.asarray(y_te)[sel],
                                         n_repeats=3, random_state=42, n_jobs=-1)
            imp_df = (pd.DataFrame({"feature": X_te.columns, "importance": imp.importances_mean})
                      .sort_values("importance", ascending=False).head(15))
            st.plotly_chart(px.bar(imp_df.iloc[::-1], x="importance", y="feature", orientation="h",
                                   title="Permutation importance (drop in score when a feature is shuffled)"),
                            use_container_width=True)

        buf = io.BytesIO()
        joblib.dump({"model": pipe, "features": ml["features"], "target": ml["target"],
                     "classes": ml["classes"]}, buf)
        st.download_button("Download this trained model (.joblib)", buf.getvalue(),
                           file_name="trained_model.joblib")

# ---------- Page: Prediction ----------
elif page == "Prediction":
    st.header("Prediction")
    ml = st.session_state.get("ml")
    if not ml:
        st.info("Train models on the Machine Learning page first.")
        st.stop()

    res = ml["results"].sort_values(ml["main_metric"], ascending=False).reset_index(drop=True)
    name = st.selectbox("Model", list(res["Model"]))
    pipe = ml["models"][name]
    target, classes = ml["target"], ml["classes"]
    st.write(f"Predicting **{target}**. Evaluation of this model on unseen data:")
    st.dataframe(res[res["Model"] == name].round(3), use_container_width=True)

    tab_one, tab_file = st.tabs(["Enter values", "Upload new data"])

    with tab_one:
        with st.form("predict_form"):
            values = {}
            cols = st.columns(3)
            for i, f in enumerate(ml["features"]):
                inf = ml["info"][f]
                with cols[i % 3]:
                    if inf["kind"] == "num":
                        values[f] = st.number_input(str(f), value=inf["median"], format="%g")
                    else:
                        values[f] = st.selectbox(str(f), inf["options"])
            submitted = st.form_submit_button("Predict")
        if submitted:
            row = pd.DataFrame([values])
            pred = pipe.predict(row)[0]
            if classes is not None:
                st.success(f"Predicted {target}: **{classes[int(pred)]}**")
                proba = pipe.predict_proba(row)[0]
                st.dataframe(pd.DataFrame({"class": classes, "probability": proba.round(3)}),
                             use_container_width=True)
            else:
                st.success(f"Predicted {target}: **{pred:,.3f}**")

    with tab_file:
        new_file = st.file_uploader("Upload a CSV or Excel file with the same feature columns",
                                    type=["csv", "xlsx", "xls"], key="pred_upload")
        if new_file is not None:
            try:
                new = load_data(new_file)
                missing_cols = [f for f in ml["features"] if f not in new.columns]
                if missing_cols:
                    st.error("The file is missing these feature columns: " + ", ".join(map(str, missing_cols)))
                else:
                    Xn = new[ml["features"]].copy()
                    for c in Xn.columns:
                        if not pd.api.types.is_numeric_dtype(Xn[c]):
                            Xn[c] = Xn[c].where(Xn[c].isna(), Xn[c].astype(str))
                    preds = pipe.predict(Xn)
                    out = new.copy()
                    out[f"predicted_{target}"] = np.array(classes)[preds.astype(int)] if classes is not None else preds
                    st.write(f"Predictions for {len(out):,} rows (first 100 shown):")
                    st.dataframe(out.head(100), use_container_width=True)
                    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                                       file_name="predictions.csv", mime="text/csv")
            except Exception as e:
                st.error(f"Could not make predictions: {e}")

# ---------- Page: Export ----------
elif page == "Export":
    st.header("Export & Download")
    work = st.session_state["clean_df"]
    log = st.session_state["clean_log"]
    ml = st.session_state.get("ml")

    st.subheader("Cleaned dataset")
    st.caption(f"{work.shape[0]:,} rows x {work.shape[1]} columns (after the cleaning steps applied so far)")
    st.download_button("Download as CSV", work.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_dataset.csv", mime="text/csv")
    if st.button("Prepare Excel file"):
        xl = io.BytesIO()
        work.to_excel(xl, index=False)
        st.download_button("Download as Excel", xl.getvalue(), file_name="cleaned_dataset.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    if ml:
        res = ml["results"].sort_values(ml["main_metric"], ascending=False).reset_index(drop=True)
        st.subheader("Model results")
        st.download_button("Download model comparison (CSV)", res.round(4).to_csv(index=False).encode("utf-8"),
                           file_name="model_results.csv", mime="text/csv")
        best = res.loc[0, "Model"]
        buf = io.BytesIO()
        joblib.dump({"model": ml["models"][best], "features": ml["features"],
                     "target": ml["target"], "classes": ml["classes"]}, buf)
        st.download_button(f"Download best trained model: {best} (.joblib)", buf.getvalue(),
                           file_name="best_model.joblib")

    st.subheader("Analysis report")
    orig = st.session_state["df"]
    lines = [
        "# Analysis report", "",
        f"File: {uploaded.name}",
        f"Original data: {orig.shape[0]:,} rows x {orig.shape[1]} columns",
        f"After cleaning: {work.shape[0]:,} rows x {work.shape[1]} columns",
        f"Missing values now: {int(work.isna().sum().sum()):,} | duplicate rows now: {int(work.duplicated().sum()):,}",
        "", "## Cleaning steps",
    ]
    lines += [f"{i}. {step}" for i, step in enumerate(log, 1)] or ["No cleaning operations were applied."]
    if ml:
        lines += ["", "## Machine learning", f"Target: {ml['target']} ({ml['task']})",
                  f"Features used: {len(ml['features'])}",
                  f"Training rows: {ml['n_train']:,} | test rows: {ml['n_test']:,}", "",
                  "Model comparison on the test set:", "", "```", res.round(3).to_string(index=False), "```", "",
                  f"Best model by {ml['main_metric']}: {res.loc[0, 'Model']} ({res.loc[0, ml['main_metric']]:.3f})"]
    report = "\n".join(lines)
    st.text_area("Report preview", report, height=300)
    st.download_button("Download report (Markdown)", report.encode("utf-8"),
                       file_name="analysis_report.md", mime="text/markdown")
    st.caption("Charts can be downloaded from the Visualization page.")