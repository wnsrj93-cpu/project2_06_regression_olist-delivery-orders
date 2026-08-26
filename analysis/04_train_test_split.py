"""
원본 데이터를 학습 80% / 테스트 20%로 무작위 분할한다.
- random_state=42 고정 (재실행 시 동일 분할 재현)
- data/raw 원본은 읽기만 하고 수정하지 않는다.
- 분할 결과(가공 데이터)는 data/processed/ 에 저장한다.

실행: python analysis/04_train_test_split.py
필요 라이브러리: pandas, scikit-learn
"""

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/raw/olist_delivery_orders_sample.csv"
OUT_DIR = "data/processed"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def main():
    df = pd.read_csv(RAW_PATH)

    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print(f"[분할 기준] test_size={TEST_SIZE}, random_state={RANDOM_STATE}")
    print(f"train 행 수: {len(train_df)}")
    print(f"test 행 수: {len(test_df)}")
    print()
    print(f"train delivery_days 평균: {train_df['delivery_days'].mean():.3f}")
    print(f"test  delivery_days 평균: {test_df['delivery_days'].mean():.3f}")

    train_df.to_csv(f"{OUT_DIR}/train.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(f"{OUT_DIR}/test.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
