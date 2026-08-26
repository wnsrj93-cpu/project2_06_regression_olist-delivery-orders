"""
12개 예측 변수(variable_roles.csv의 '예측 변수')를 사용한 다중선형회귀.
- data/processed/train.csv, data/processed/test.csv 를 읽는다 (04_train_test_split.py 실행 결과).
- 수치형 결측치: 학습 데이터 중앙값으로 대체 (SimpleImputer, train으로 fit)
- 범주형 결측치: 학습 데이터 최빈값으로 대체 (SimpleImputer, train으로 fit)
- 범주형 변수: 원-핫 인코딩 (train 범주 기준으로 fit, 첫 범주는 기준범주로 drop, test의 미지 범주는 무시)
- 기준 모델(train 평균) / distance_km 단순회귀 / 다중회귀 세 모델의 테스트 성능을 한 표로 비교한다.
- 다중회귀 계수를 변수별로 정리해 표로 저장한다.

실행: python analysis/07_multiple_linear_regression.py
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
OUT_COEF_TABLE = "outputs/tables/multiple_regression_coefficients.csv"

NUMERIC_COLS = [
    "distance_km", "item_count", "seller_count", "total_price_brl",
    "total_freight_brl", "total_weight_kg", "total_volume_l", "purchase_hour",
]
CATEGORICAL_COLS = ["customer_state", "seller_state", "primary_category", "purchase_weekday"]
TARGET = "delivery_days"


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # --- 결측치 현황(대체 전) ---
    print("[결측치 현황 - train]")
    print(train_df[NUMERIC_COLS + CATEGORICAL_COLS].isna().sum().to_string())
    print()
    print("[결측치 현황 - test]")
    print(test_df[NUMERIC_COLS + CATEGORICAL_COLS].isna().sum().to_string())
    print()
    print("결측 처리 기준: 수치형 -> 학습 데이터 중앙값, 범주형 -> 학습 데이터 최빈값 (train으로 fit, test에 동일 적용)")
    print()

    X_train = train_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_train = train_df[TARGET]
    X_test = test_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_test = test_df[TARGET]

    # --- 1) 기준 모델: 학습 평균 ---
    baseline_value = y_train.mean()
    y_pred_baseline = np.full_like(y_test, fill_value=baseline_value, dtype=float)
    mae_b, rmse_b, r2_b = evaluate(y_test, y_pred_baseline)

    # --- 2) distance_km 단순선형회귀 ---
    dist_median = X_train["distance_km"].median()
    X_train_dist = X_train[["distance_km"]].fillna(dist_median)
    X_test_dist = X_test[["distance_km"]].fillna(dist_median)
    simple_model = LinearRegression().fit(X_train_dist, y_train)
    y_pred_simple = simple_model.predict(X_test_dist)
    mae_s, rmse_s, r2_s = evaluate(y_test, y_pred_simple)

    # --- 3) 다중선형회귀 (수치 8개 + 범주 4개 원-핫) ---
    preprocessor = ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), CATEGORICAL_COLS),
    ])
    multi_model = Pipeline([
        ("preprocess", preprocessor),
        ("regressor", LinearRegression()),
    ])
    multi_model.fit(X_train, y_train)
    y_pred_multi = multi_model.predict(X_test)
    mae_m, rmse_m, r2_m = evaluate(y_test, y_pred_multi)

    n_features = multi_model.named_steps["preprocess"].transform(X_train.iloc[[0]]).shape[1]
    print(f"[다중회귀] 입력 변수 12개 -> 원-핫 인코딩 후 최종 특성 수: {n_features}")
    print()

    # --- 비교 표 ---
    comparison_df = pd.DataFrame({
        "model": ["기준 모델(train 평균)", "distance_km 단순선형회귀", "다중선형회귀(12개 변수)"],
        "MAE": [mae_b, mae_s, mae_m],
        "RMSE": [rmse_b, rmse_s, rmse_m],
        "R2": [r2_b, r2_s, r2_m],
    }).round(3)

    print("=== 테스트 데이터 성능 비교 ===")
    print(comparison_df.to_string(index=False))

    comparison_df.to_csv(OUT_TABLE, index=False, encoding="utf-8-sig")

    # --- 회귀 계수 표 ---
    feature_names = multi_model.named_steps["preprocess"].get_feature_names_out()
    coefs = multi_model.named_steps["regressor"].coef_
    intercept = multi_model.named_steps["regressor"].intercept_

    def parse_feature(name):
        if name.startswith("num__"):
            return name.removeprefix("num__"), "수치형", None
        # 예: cat__customer_state_SP
        raw = name.removeprefix("cat__")
        for col in CATEGORICAL_COLS:
            if raw.startswith(col + "_"):
                return col, "범주형", raw[len(col) + 1:]
        return raw, "범주형", None

    rows = []
    for name, coef in zip(feature_names, coefs):
        variable, var_type, category = parse_feature(name)
        rows.append((variable, var_type, category, coef))

    coef_df = pd.DataFrame(rows, columns=["변수", "유형", "범주(기준 대비)", "회귀계수"])
    coef_df["abs_coef"] = coef_df["회귀계수"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
    coef_df["회귀계수"] = coef_df["회귀계수"].round(4)

    print()
    print(f"[절편(intercept)] {intercept:.3f}")
    print()
    print("=== 회귀 계수 (영향력 큰 순) - 수치형 변수 ===")
    print(coef_df[coef_df["유형"] == "수치형"].drop(columns="범주(기준 대비)").to_string(index=False))
    print()
    print("=== 회귀 계수 (영향력 큰 순) - 범주형 변수 상위 15개 ===")
    print(coef_df[coef_df["유형"] == "범주형"].head(15).to_string(index=False))

    coef_df.to_csv(OUT_COEF_TABLE, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
