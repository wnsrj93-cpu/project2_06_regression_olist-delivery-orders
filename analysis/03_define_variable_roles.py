"""
각 열을 식별자 / 목표 변수 / 예측에 사용할 변수 / 예측에서 제외할 변수로 분류한다.
- data/raw 원본은 읽기만 하고 수정하지 않는다.
- order_id, review_score는 사용자 지시로 모델 입력에서 제외한다.
- order_purchase_timestamp는 purchase_weekday/purchase_hour로 이미 파생되어 있어 원문 그대로는 제외한다.
- 결과 표는 outputs/tables/ 에 저장한다.

실행: python analysis/03_define_variable_roles.py
필요 라이브러리: pandas
"""

import pandas as pd

RAW_PATH = "data/raw/olist_delivery_orders_sample.csv"
OUT_DIR = "outputs/tables"

VARIABLE_ROLES = [
    ("order_id", "식별자", "주문 고유 식별자 — 식별자는 수치 예측변수로 사용하지 않음"),
    ("order_purchase_timestamp", "제외", "원문 타임스탬프 — purchase_weekday/purchase_hour로 이미 파생되어 중복"),
    ("delivery_days", "목표 변수", "예측 대상(구매~배송완료 소요일수)"),
    ("review_score", "제외", "배송 완료 이후(주문 이후)에 생성되는 정보 — 데이터 누출 방지를 위해 제외 (사용자 지정)"),
    ("customer_state", "예측 변수", "고객 거주 주 — 주문 시점에 이미 확정된 정보"),
    ("seller_state", "예측 변수", "판매자 소재 주 — 주문 시점에 이미 확정된 정보"),
    ("distance_km", "예측 변수", "배송 거리 — 주문 시점에 산출 가능"),
    ("item_count", "예측 변수", "주문 상품 개수"),
    ("seller_count", "예측 변수", "주문 관여 판매자 수"),
    ("total_price_brl", "예측 변수", "주문 총 상품가격"),
    ("total_freight_brl", "예측 변수", "주문 총 배송비 — 결제 시점에 확정, 배송완료 이전 정보"),
    ("total_weight_kg", "예측 변수", "주문 총 상품 무게"),
    ("total_volume_l", "예측 변수", "주문 총 상품 부피"),
    ("primary_category", "예측 변수", "주문 대표 상품 카테고리"),
    ("purchase_weekday", "예측 변수", "구매 요일"),
    ("purchase_hour", "예측 변수", "구매 시각"),
]


def main():
    df = pd.read_csv(RAW_PATH)
    role_df = pd.DataFrame(VARIABLE_ROLES, columns=["column", "role", "reason"])

    # 원본 열과 정의된 역할 목록이 일치하는지 확인 (누락/추가 열 점검)
    raw_cols = set(df.columns)
    defined_cols = set(role_df["column"])
    missing = raw_cols - defined_cols
    extra = defined_cols - raw_cols
    if missing:
        print(f"[경고] 역할이 정의되지 않은 열: {sorted(missing)}")
    if extra:
        print(f"[경고] 원본에 없는 열이 정의됨: {sorted(extra)}")

    dtype_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values})
    role_df = dtype_df.merge(role_df, on="column", how="right")[["column", "dtype", "role", "reason"]]

    print("=== 변수 역할 분류 ===")
    print(role_df.to_string(index=False))

    print()
    print("=== 역할별 개수 ===")
    print(role_df["role"].value_counts().to_string())

    role_df.to_csv(f"{OUT_DIR}/variable_roles.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
