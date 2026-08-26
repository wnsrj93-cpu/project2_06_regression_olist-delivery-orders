"""
07_multiple_linear_regression.py 개선판.
- distance_km 을 log1p(distance_km) 로 로그 변환해서 사용한다 (0값 존재로 log1p 사용).
- customer_state, seller_state 의 희소 지역(학습 데이터 표본 수 < MIN_COUNT)을 '기타'로 묶는다.
  (묶을 카테고리 집합은 train 기준으로 결정하여 test에 동일 적용 -> 데이터 누출 방지)
- 수치형 결측치: 학습 데이터 중앙값, 범주형 결측치: 학습 데이터 최빈값으로 대체.
- 범주형 변수: 원-핫 인코딩(첫 범주 드롭).
- 개선 전(07) 다중회귀와 테스트 성능을 비교한다.

실행: python analysis/09_log_distance_grouped_regions.py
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
OUT_TABLE = "outputs/tables/model_comparison.csv"
OUT_COEF_TABLE = "outputs/tables/multiple_regression_coefficients_v2.csv"

NUMERIC_COLS = [
    "distance_km", "item_count", "seller_count", "total_price_brl",
    "total_freight_brl", "total_weight_kg", "total_volume_l", "purchase_hour",
]
CATEGORICAL_COLS = ["customer_state", "seller_state", "primary_category", "purchase_weekday"]
REGION_COLS = ["customer_state", "seller_state"]
TARGET = "delivery_days"
MIN_COUNT = 100  # 학습 데이터에서 이 값 미만인 지역은 '기타'로 묶음


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def group_rare_categories(train_col, test_col, min_count):
    counts = train_col.value_counts()
    keep = set(counts[counts >= min_count].index)
    n_train_grouped = (~train_col.isin(keep)).sum()
    n_test_grouped = (~test_col.isin(keep)).sum()
    train_grouped = train_col.where(train_col.isin(keep), "기타")
    test_grouped = test_col.where(test_col.isin(keep), "기타")
    return train_grouped, test_grouped, keep, n_train_grouped, n_test_grouped


def main():
    train_df = pd.read_csv(TRAIN_PATH).copy()
    test_df = pd.read_csv(TEST_PATH).copy()

    # --- 1) distance_km 로그 변환 (결측은 train 중앙값으로 먼저 대체 후 log1p) ---
    dist_median = train_df["distance_km"].median()
    train_df["distance_km"] = train_df["distance_km"].fillna(dist_median)
    test_df["distance_km"] = test_df["distance_km"].fillna(dist_median)
    print(f"[distance_km] 결측 -> train 중앙값 {dist_median:.3f}km 대체 후 log1p 변환")
    train_df["distance_km"] = np.log1p(train_df["distance_km"])
    test_df["distance_km"] = np.log1p(test_df["distance_km"])
    print()

    # --- 2) 희소 지역(customer_state, seller_state) '기타'로 묶기 ---
    print(f"[희소 지역 그룹화 기준] train 표본 수 < {MIN_COUNT} 인 지역 -> '기타'")
    for col in REGION_COLS:
        train_grouped, test_grouped, keep, n_tr, n_te = group_rare_categories(
            train_df[col], test_df[col], MIN_COUNT
        )
        dropped = sorted(set(train_df[col].unique()) - keep)
        print(f"- {col}: 유지 {len(keep)}개 / 기타로 묶인 지역 {len(dropped)}개 {dropped}")
        print(f"  '기타'로 대체된 행 수: train {n_tr}건, test {n_te}건")
        train_df[col] = train_grouped
        test_df[col] = test_grouped
    print()

    X_train = train_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_train = train_df[TARGET]
    X_test = test_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_test = test_df[TARGET]

    # --- 3) 다중선형회귀 (log distance + 지역 그룹화 반영) ---
    preprocessor = ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), CATEGORICAL_COLS),
    ])
    model = Pipeline([
        ("preprocess", preprocessor),
        ("regressor", LinearRegression()),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae, rmse, r2 = evaluate(y_test, y_pred)

    n_features = model.named_steps["preprocess"].transform(X_train.iloc[[0]]).shape[1]
    print(f"[다중회귀 v2] 입력 변수 12개(distance_km 로그 변환, 지역 그룹화) -> 최종 특성 수: {n_features}")
    print()
    print("=== 테스트 데이터 성능 (v2: log distance + 지역 그룹화) ===")
    print(f"MAE  : {mae:.3f}")
    print(f"RMSE : {rmse:.3f}")
    print(f"R^2  : {r2:.3f}")

    # --- 4) 개선 전(07_multiple_linear_regression.py, 원본 지역/거리) 모델과 비교 ---
    preprocessor_v1 = ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), CATEGORICAL_COLS),
    ])
    train_df_v1 = pd.read_csv(TRAIN_PATH)
    test_df_v1 = pd.read_csv(TEST_PATH)
    X_train_v1 = train_df_v1[NUMERIC_COLS + CATEGORICAL_COLS]
    X_test_v1 = test_df_v1[NUMERIC_COLS + CATEGORICAL_COLS]
    y_train_v1 = train_df_v1[TARGET]
    y_test_v1 = test_df_v1[TARGET]
    model_v1 = Pipeline([("preprocess", preprocessor_v1), ("regressor", LinearRegression())])
    model_v1.fit(X_train_v1, y_train_v1)
    y_pred_v1 = model_v1.predict(X_test_v1)
    mae1, rmse1, r21 = evaluate(y_test_v1, y_pred_v1)

    comparison_df = pd.DataFrame({
        "model": ["다중선형회귀 v1(원본 거리/지역)", "다중선형회귀 v2(log 거리 + 지역 그룹화)"],
        "MAE": [mae1, mae],
        "RMSE": [rmse1, rmse],
        "R2": [r21, r2],
    }).round(3)
    print()
    print("=== v1 vs v2 비교 ===")
    print(comparison_df.to_string(index=False))
    comparison_df.to_csv("outputs/tables/multiple_regression_v1_vs_v2.csv", index=False, encoding="utf-8-sig")

    # --- 5) 회귀 계수 표 저장 ---
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = model.named_steps["regressor"].coef_

    def parse_feature(name):
        if name.startswith("num__"):
            return name.removeprefix("num__"), "수치형", None
        raw = name.removeprefix("cat__")
        for col in CATEGORICAL_COLS:
            if raw.startswith(col + "_"):
                return col, "범주형", raw[len(col) + 1:]
        return raw, "범주형", None

    rows = [(*parse_feature(n), c) for n, c in zip(feature_names, coefs)]
    coef_df = pd.DataFrame(rows, columns=["변수", "유형", "범주(기준 대비)", "회귀계수"])
    coef_df["abs_coef"] = coef_df["회귀계수"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
    coef_df["회귀계수"] = coef_df["회귀계수"].round(4)

    print()
    print("=== distance_km(log) 계수 ===")
    print(coef_df[coef_df["변수"] == "distance_km"].to_string(index=False))
    print()
    print("=== 지역(customer_state, seller_state) 계수 ===")
    print(coef_df[coef_df["변수"].isin(REGION_COLS)].to_string(index=False))

    coef_df.to_csv(OUT_COEF_TABLE, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
