"""
다중선형회귀 개선방향을 검토하기 위한 진단.
- delivery_days 분포의 왜곡도(skewness) 확인 (로그 변환 필요성 검토)
- 수치형 예측변수 간 상관행렬 확인 (다중공선성 여부 검토)
- 회귀계수가 크게 나온 범주형 값들의 학습 데이터 표본 수 확인 (표본 부족으로 인한 불안정성 검토)
- data/processed/train.csv 를 읽는다 (04_train_test_split.py 실행 결과). 원본은 읽기만 한다.

실행: python analysis/08_model_diagnostics.py
필요 라이브러리: pandas
"""

import pandas as pd

TRAIN_PATH = "data/processed/train.csv"

NUMERIC_COLS = [
    "distance_km", "item_count", "seller_count", "total_price_brl",
    "total_freight_brl", "total_weight_kg", "total_volume_l", "purchase_hour",
]

# 07_multiple_linear_regression.py 결과에서 회귀계수 절댓값이 컸던 범주들
CHECK_CATEGORIES = [
    ("primary_category", "office_furniture"),
    ("customer_state", "AL"),
    ("customer_state", "SE"),
    ("seller_state", "PE"),
    ("customer_state", "PI"),
    ("primary_category", "fixed_telephony"),
]


def main():
    df = pd.read_csv(TRAIN_PATH)

    # --- 1) delivery_days 왜곡도 ---
    dd = df["delivery_days"]
    skewness = dd.skew()
    print("=== delivery_days 왜곡도(skewness) ===")
    print(f"skewness: {skewness:.3f}  (0에 가까울수록 대칭, 양수이면 오른쪽 꼬리)")
    print()

    # --- 2) 수치형 변수 간 상관행렬 ---
    corr = df[NUMERIC_COLS].corr().round(2)
    print("=== 수치형 예측변수 상관행렬 ===")
    print(corr.to_string())
    print()

    # 상관계수 절댓값 0.5 이상인 쌍 추출 (다중공선성 후보)
    high_corr_pairs = []
    for i, c1 in enumerate(NUMERIC_COLS):
        for c2 in NUMERIC_COLS[i + 1:]:
            v = corr.loc[c1, c2]
            if abs(v) >= 0.5:
                high_corr_pairs.append((c1, c2, v))
    print("=== 상관계수 |r| >= 0.5 인 변수쌍 ===")
    if high_corr_pairs:
        for c1, c2, v in high_corr_pairs:
            print(f"{c1} - {c2}: {v}")
    else:
        print("없음")
    print()

    # --- 3) 극단적 계수를 만든 범주의 표본 수 ---
    print("=== 회귀계수 절댓값 상위 범주의 학습 데이터 표본 수 ===")
    for col, value in CHECK_CATEGORIES:
        n = (df[col] == value).sum()
        print(f"{col} = {value}: {n}건 (train 전체 {len(df)}건 중 {n / len(df) * 100:.2f}%)")


if __name__ == "__main__":
    main()
