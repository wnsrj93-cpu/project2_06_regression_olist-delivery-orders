"""
최종 채택 모델(거리 로그 변환만 적용한 다중선형회귀, ablation 비교표 4번)을 학습하고 저장한다.
- data/processed/train.csv 로 학습, data/processed/test.csv 로 평가.
- distance_km: 결측은 학습 데이터 중앙값으로 대체 후 log1p 변환.
- 그 외 수치형 결측: 학습 데이터 중앙값. 범주형 결측: 학습 데이터 최빈값.
- 범주형: 원-핫 인코딩(첫 범주 드롭, 미지 범주는 무시).
- 테스트 잔차(실제-예측)의 10%/90% 분위수를 '더 빠름/지연' 범위로 사용하기 위해 함께 저장한다.
- 원본 데이터에 위경도/주소가 없어 실거리 계산은 불가능하므로, 고객주-판매자주 조합별 학습 데이터 평균 거리를
  자동 계산용 조회표로 저장한다 (조합이 없으면 고객주 평균 -> 판매자주 평균 -> 전체 평균 순으로 대체).
- 학습된 파이프라인과 부가정보를 outputs/models/final_model.pkl 에 저장한다 (Streamlit 앱에서 로드).

실행: python analysis/12_train_final_model.py
필요 라이브러리: pandas, numpy, scikit-learn, joblib
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"
OUT_PATH = "outputs/models/final_model.pkl"

DISTANCE_COL = ["distance_km"]
OTHER_NUMERIC_COLS = [
    "item_count", "seller_count", "total_price_brl",
    "total_freight_brl", "total_weight_kg", "total_volume_l", "purchase_hour",
]
CATEGORICAL_COLS = ["customer_state", "seller_state", "primary_category", "purchase_weekday"]
TARGET = "delivery_days"


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_cols = DISTANCE_COL + OTHER_NUMERIC_COLS + CATEGORICAL_COLS
    X_train = train_df[feature_cols]
    y_train = train_df[TARGET]
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET]

    distance_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("distance", distance_pipeline, DISTANCE_COL),
        ("num", SimpleImputer(strategy="median"), OTHER_NUMERIC_COLS),
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
    ])
    model = Pipeline([("preprocess", preprocessor), ("regressor", LinearRegression())])
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)
    print("=== 최종 모델 테스트 성능 (거리 로그 변환만) ===")
    print(f"MAE  : {mae:.3f}")
    print(f"RMSE : {rmse:.3f}")
    print(f"R^2  : {r2:.3f}")

    # 테스트 잔차의 10%/90% 분위수 -> 예측 배송일에 더해 '더 빠름/지연' 범위로 사용
    residuals = y_test.values - y_pred_test
    residual_p10 = np.quantile(residuals, 0.10)
    residual_p90 = np.quantile(residuals, 0.90)
    print()
    print(f"[테스트 잔차(실제-예측) 10% 분위수] {residual_p10:.3f}일 (더 빠른 쪽)")
    print(f"[테스트 잔차(실제-예측) 90% 분위수] {residual_p90:.3f}일 (지연되는 쪽)")

    # 앱 입력폼 구성을 위한 참고값(학습 데이터 기준)
    category_options = {col: sorted(train_df[col].dropna().unique().tolist()) for col in CATEGORICAL_COLS}
    numeric_ranges = {
        col: (float(train_df[col].min()), float(train_df[col].max()), float(train_df[col].median()))
        for col in DISTANCE_COL + OTHER_NUMERIC_COLS
    }

    # --- 배송 거리 자동 계산용 조회표 (고객주-판매자주 조합별 학습 데이터 평균 거리) ---
    valid_distance = train_df.dropna(subset=["distance_km"])
    pair_distance_mean = (
        valid_distance.groupby(["customer_state", "seller_state"])["distance_km"].mean().to_dict()
    )
    customer_state_distance_mean = valid_distance.groupby("customer_state")["distance_km"].mean().to_dict()
    seller_state_distance_mean = valid_distance.groupby("seller_state")["distance_km"].mean().to_dict()
    overall_distance_mean = float(valid_distance["distance_km"].mean())
    print()
    print(f"[거리 자동계산 조회표] 고객주-판매자주 조합 {len(pair_distance_mean)}개, "
          f"조합 미존재 시 고객주 평균 -> 판매자주 평균 -> 전체 평균({overall_distance_mean:.1f}km) 순으로 대체")

    distance_lookup = {
        "pair_mean": {f"{c}|{s}": float(v) for (c, s), v in pair_distance_mean.items()},
        "customer_state_mean": {k: float(v) for k, v in customer_state_distance_mean.items()},
        "seller_state_mean": {k: float(v) for k, v in seller_state_distance_mean.items()},
        "overall_mean": overall_distance_mean,
    }

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "residual_p10": float(residual_p10),
        "residual_p90": float(residual_p90),
        "test_metrics": {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)},
        "category_options": category_options,
        "numeric_ranges": numeric_ranges,
        "distance_lookup": distance_lookup,
    }
    joblib.dump(artifact, OUT_PATH)
    print()
    print(f"[저장] {OUT_PATH}")


if __name__ == "__main__":
    main()
