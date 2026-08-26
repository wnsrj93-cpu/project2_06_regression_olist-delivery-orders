"""
기준(baseline) 모델: 학습 데이터의 delivery_days 평균을 모든 테스트 주문에 동일하게 적용.
- data/processed/train.csv, data/processed/test.csv 를 읽는다 (04_train_test_split.py 실행 결과).
- 테스트 데이터에 대해 MAE, RMSE, R^2 을 계산해 출력한다.

실행: python analysis/05_baseline_model.py
필요 라이브러리: pandas, numpy, scikit-learn
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    baseline_pred = train_df["delivery_days"].mean()
    y_true = test_df["delivery_days"]
    y_pred = np.full_like(y_true, fill_value=baseline_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"[기준 모델] train delivery_days 평균 = {baseline_pred:.3f} (모든 테스트 주문에 동일 적용)")
    print()
    print(f"MAE  : {mae:.3f}")
    print(f"RMSE : {rmse:.3f}")
    print(f"R^2  : {r2:.3f}")


if __name__ == "__main__":
    main()
