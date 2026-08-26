"""
distance_km 하나만 사용한 단순선형회귀로 delivery_days를 예측한다.
- data/processed/train.csv, data/processed/test.csv 를 읽는다 (04_train_test_split.py 실행 결과).
- distance_km 결측치는 학습 데이터의 중앙값으로 대체한다 (train 중앙값을 test에도 동일 적용, 데이터 누출 방지).
- 100km 증가 시 예측 배송기간 변화량, 테스트 MAE/RMSE/R^2 을 출력한다.
- 산점도 + 회귀선을 outputs/figures/ 에 저장한다.

실행: python analysis/06_simple_linear_regression_distance.py
필요 라이브러리: pandas, numpy, matplotlib, scikit-learn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"
OUT_DIR = "outputs/figures"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # --- distance_km 결측치를 학습 데이터 중앙값으로 대체 ---
    distance_median = train_df["distance_km"].median()
    n_missing_train = train_df["distance_km"].isna().sum()
    n_missing_test = test_df["distance_km"].isna().sum()
    print(f"[결측 대체 기준] distance_km 결측 -> 학습 데이터 중앙값 {distance_median:.3f}km 로 대체")
    print(f"대체 건수: train {n_missing_train}건, test {n_missing_test}건")
    print()

    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["distance_km"] = train_df["distance_km"].fillna(distance_median)
    test_df["distance_km"] = test_df["distance_km"].fillna(distance_median)

    X_train = train_df[["distance_km"]]
    y_train = train_df["delivery_days"]
    X_test = test_df[["distance_km"]]
    y_test = test_df["delivery_days"]

    model = LinearRegression()
    model.fit(X_train, y_train)

    coef = model.coef_[0]
    intercept = model.intercept_
    change_per_100km = coef * 100
    print(f"[회귀식] delivery_days = {coef:.5f} * distance_km + {intercept:.3f}")
    print(f"distance_km 100km 증가 시 예측 배송기간 변화: {change_per_100km:+.3f}일")
    print()

    y_pred_test = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)

    print("=== 테스트 데이터 성능 ===")
    print(f"MAE  : {mae:.3f}")
    print(f"RMSE : {rmse:.3f}")
    print(f"R^2  : {r2:.3f}")

    # --- 기준 모델(학습 평균) 대비 비교 ---
    baseline_pred_value = train_df["delivery_days"].mean()
    y_pred_baseline = np.full_like(y_test, fill_value=baseline_pred_value, dtype=float)
    mae_base = mean_absolute_error(y_test, y_pred_baseline)
    rmse_base = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
    r2_base = r2_score(y_test, y_pred_baseline)

    comparison_df = pd.DataFrame({
        "model": ["기준 모델(train 평균)", "distance_km 단순선형회귀"],
        "MAE": [mae_base, mae],
        "RMSE": [rmse_base, rmse],
        "R2": [r2_base, r2],
    })
    comparison_df["MAE_개선"] = comparison_df["MAE"].iloc[0] - comparison_df["MAE"]
    comparison_df["RMSE_개선"] = comparison_df["RMSE"].iloc[0] - comparison_df["RMSE"]
    comparison_df["R2_개선"] = comparison_df["R2"] - comparison_df["R2"].iloc[0]

    print()
    print("=== 기준 모델 대비 비교 ===")
    print(comparison_df.round(3).to_string(index=False))

    comparison_df.round(3).to_csv(
        "outputs/tables/baseline_vs_distance_model.csv", index=False, encoding="utf-8-sig"
    )

    # --- 산점도 + 회귀선 ---
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(X_test["distance_km"], y_test, s=8, alpha=0.3, color="#55A868", label="테스트 데이터")

    x_line = np.linspace(X_test["distance_km"].min(), X_test["distance_km"].max(), 100).reshape(-1, 1)
    y_line = model.predict(pd.DataFrame(x_line, columns=["distance_km"]))
    ax.plot(x_line, y_line, color="#C44E52", linewidth=2, label="회귀선")

    ax.set_title("distance_km 단순선형회귀 (테스트 데이터)")
    ax.set_xlabel("distance_km (배송 거리, km)")
    ax.set_ylabel("delivery_days (배송 소요일수)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/distance_linear_regression.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
