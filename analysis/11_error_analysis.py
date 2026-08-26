"""
다중선형회귀(v1, 12개 변수, 원본 거리/지역) 테스트 결과 오차 분석.
- data/processed/train.csv, data/processed/test.csv 를 읽는다 (04_train_test_split.py 실행 결과).
- 절대오차(|실제-예측|) 상위 20건을 표로 보여준다.
- 고객 지역(customer_state)별, 거리 구간(distance_km)별 데이터 수와 MAE를 비교한다.

실행: python analysis/11_error_analysis.py
필요 라이브러리: pandas, numpy, scikit-learn
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"
OUT_DIR = "outputs/tables"

NUMERIC_COLS = [
    "distance_km", "item_count", "seller_count", "total_price_brl",
    "total_freight_brl", "total_weight_kg", "total_volume_l", "purchase_hour",
]
CATEGORICAL_COLS = ["customer_state", "seller_state", "primary_category", "purchase_weekday"]
TARGET = "delivery_days"

DISTANCE_BINS = [0, 200, 400, 600, 1000, np.inf]
DISTANCE_LABELS = ["0-200km", "200-400km", "400-600km", "600-1000km", "1000km+"]


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_train = train_df[TARGET]
    X_test = test_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_test = test_df[TARGET]

    preprocessor = ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), CATEGORICAL_COLS),
    ])
    model = Pipeline([("preprocess", preprocessor), ("regressor", LinearRegression())])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    result_df = test_df[["order_id", "customer_state", "distance_km"]].copy()
    result_df["actual_delivery_days"] = y_test.values
    result_df["predicted_delivery_days"] = y_pred
    result_df["abs_error"] = (result_df["actual_delivery_days"] - result_df["predicted_delivery_days"]).abs()

    # --- 1) 절대오차 상위 20건 ---
    top20 = result_df.sort_values("abs_error", ascending=False).head(20).round(3)
    print("=== 절대오차 상위 20건 (다중선형회귀 v1, 테스트 데이터) ===")
    print(top20.to_string(index=False))
    top20.to_csv(f"{OUT_DIR}/top20_absolute_errors.csv", index=False, encoding="utf-8-sig")
    print()

    # --- 2) 고객 지역별 데이터 수 / MAE ---
    by_state = result_df.groupby("customer_state").agg(
        n=("abs_error", "size"),
        MAE=("abs_error", "mean"),
    ).round(3).sort_values("MAE", ascending=False)
    print("=== 고객 지역(customer_state)별 데이터 수 / MAE (테스트) ===")
    print(by_state.to_string())
    by_state.to_csv(f"{OUT_DIR}/error_by_customer_state.csv", encoding="utf-8-sig")
    print()

    # --- 3) 거리 구간별 데이터 수 / MAE ---
    result_df["distance_bin"] = pd.cut(
        result_df["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, right=False
    )
    by_distance = result_df.groupby("distance_bin", observed=True).agg(
        n=("abs_error", "size"),
        MAE=("abs_error", "mean"),
    ).round(3)
    n_missing_distance = result_df["distance_km"].isna().sum()
    print(f"=== 거리 구간별 데이터 수 / MAE (테스트, distance_km 결측 {n_missing_distance}건은 구간 집계에서 제외) ===")
    print(by_distance.to_string())
    by_distance.to_csv(f"{OUT_DIR}/error_by_distance_bin.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
