"""
개선 요소를 하나씩 떼어서 비교하는 ablation 비교표.
- 기준 모델(train 평균)
- distance_km 단순선형회귀
- 다중선형회귀: (원본) / (거리 로그만) / (지역 묶기만) / (거리 로그 + 지역 묶기)
- data/processed/train.csv, data/processed/test.csv 를 읽는다 (04_train_test_split.py 실행 결과).
- 수치형 결측치: 학습 데이터 중앙값, 범주형 결측치: 학습 데이터 최빈값으로 대체.
- 희소 지역(customer_state, seller_state, train 표본 수 < MIN_COUNT)은 '기타'로 묶는다 (해당 시).
- distance_km 로그 변환은 log1p 사용 (해당 시).

실행: python analysis/10_ablation_comparison.py
필요 라이브러리: pandas, numpy, scikit-learn
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"
OUT_TABLE = "outputs/tables/ablation_comparison.csv"

NUMERIC_COLS = [
    "distance_km", "item_count", "seller_count", "total_price_brl",
    "total_freight_brl", "total_weight_kg", "total_volume_l", "purchase_hour",
]
CATEGORICAL_COLS = ["customer_state", "seller_state", "primary_category", "purchase_weekday"]
REGION_COLS = ["customer_state", "seller_state"]
TARGET = "delivery_days"
MIN_COUNT = 100


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def group_rare_categories(train_col, test_col, min_count):
    counts = train_col.value_counts()
    keep = set(counts[counts >= min_count].index)
    train_grouped = train_col.where(train_col.isin(keep), "기타")
    test_grouped = test_col.where(test_col.isin(keep), "기타")
    return train_grouped, test_grouped


def run_multiple_regression(train_df, test_df, log_distance, group_regions):
    train_df = train_df.copy()
    test_df = test_df.copy()

    dist_median = train_df["distance_km"].median()
    train_df["distance_km"] = train_df["distance_km"].fillna(dist_median)
    test_df["distance_km"] = test_df["distance_km"].fillna(dist_median)
    if log_distance:
        train_df["distance_km"] = np.log1p(train_df["distance_km"])
        test_df["distance_km"] = np.log1p(test_df["distance_km"])

    if group_regions:
        for col in REGION_COLS:
            train_g, test_g = group_rare_categories(train_df[col], test_df[col], MIN_COUNT)
            train_df[col] = train_g
            test_df[col] = test_g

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
    return evaluate(y_test, y_pred)


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    results = []

    # 1) 기준 모델
    baseline_value = train_df[TARGET].mean()
    y_pred_baseline = np.full_like(test_df[TARGET], fill_value=baseline_value, dtype=float)
    results.append(("1. 기준 모델(train 평균)", *evaluate(test_df[TARGET], y_pred_baseline)))

    # 2) distance_km 단순선형회귀
    dist_median = train_df["distance_km"].median()
    X_train_dist = train_df[["distance_km"]].fillna(dist_median)
    X_test_dist = test_df[["distance_km"]].fillna(dist_median)
    simple_model = LinearRegression().fit(X_train_dist, train_df[TARGET])
    y_pred_simple = simple_model.predict(X_test_dist)
    results.append(("2. distance_km 단순선형회귀", *evaluate(test_df[TARGET], y_pred_simple)))

    # 3) 다중선형회귀 - 원본 (거리 로그 X, 지역 묶기 X)
    results.append(("3. 다중선형회귀 (원본)", *run_multiple_regression(train_df, test_df, log_distance=False, group_regions=False)))

    # 4) 다중선형회귀 - 거리 로그만
    results.append(("4. 다중선형회귀 (거리 로그만)", *run_multiple_regression(train_df, test_df, log_distance=True, group_regions=False)))

    # 5) 다중선형회귀 - 지역 묶기만
    results.append(("5. 다중선형회귀 (지역 묶기만)", *run_multiple_regression(train_df, test_df, log_distance=False, group_regions=True)))

    # 6) 다중선형회귀 - 거리 로그 + 지역 묶기
    results.append(("6. 다중선형회귀 (거리 로그 + 지역 묶기)", *run_multiple_regression(train_df, test_df, log_distance=True, group_regions=True)))

    comparison_df = pd.DataFrame(results, columns=["model", "MAE", "RMSE", "R2"]).round(3)
    print("=== 테스트 데이터 성능 비교 (전체) ===")
    print(comparison_df.to_string(index=False))

    comparison_df.to_csv(OUT_TABLE, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
