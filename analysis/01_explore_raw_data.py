"""
원본 데이터(data/raw)의 구조를 확인하는 탐색 스크립트.
- 행 단위, 열 구성, 결측치, 자료형, order_id 중복 여부를 점검한다.
- 결과 표는 outputs/tables/ 에 저장한다.
- data/raw 원본은 읽기만 하고 수정하지 않는다.

실행: python analysis/01_explore_raw_data.py
필요 라이브러리: pandas
"""

import pandas as pd

RAW_PATH = "data/raw/olist_delivery_orders_sample.csv"
OUT_DIR = "outputs/tables"

COLUMN_DICT = [
    ("order_id", "str", "주문 고유 식별자"),
    ("order_purchase_timestamp", "str", "주문(구매) 발생 일시"),
    ("delivery_days", "float64", "구매~배송완료까지 소요일수"),
    ("review_score", "float64", "리뷰 평점(1~5)"),
    ("customer_state", "str", "고객 거주 주(state) 코드"),
    ("seller_state", "str", "판매자 소재 주(state) 코드"),
    ("distance_km", "float64", "판매자-고객 간 배송 거리(km)"),
    ("item_count", "int64", "주문에 포함된 상품 개수"),
    ("seller_count", "int64", "주문에 관여된 판매자 수"),
    ("total_price_brl", "float64", "주문 총 상품가격(BRL)"),
    ("total_freight_brl", "float64", "주문 총 배송비(BRL)"),
    ("total_weight_kg", "float64", "주문 총 상품 무게(kg)"),
    ("total_volume_l", "float64", "주문 총 상품 부피(L)"),
    ("primary_category", "str", "주문의 대표(주요) 상품 카테고리"),
    ("purchase_weekday", "str", "구매 요일"),
    ("purchase_hour", "int64", "구매 시각(0~23시)"),
]


def main():
    df = pd.read_csv(RAW_PATH)

    n_rows, n_cols = df.shape
    n_unique_order_id = df["order_id"].nunique()
    n_dup_order_id = n_rows - n_unique_order_id

    # 열별 요약(결측, 자료형)
    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_missing": df.isna().sum().values,
        "missing_pct": (df.isna().sum().values / n_rows * 100).round(2),
        "n_unique": [df[c].nunique() for c in df.columns],
    })

    col_dict_df = pd.DataFrame(COLUMN_DICT, columns=["column", "dtype", "description"])

    print(f"[행 단위] 1행 = 주문(order) 1건")
    print(f"[shape] rows={n_rows}, cols={n_cols}")
    print(f"[order_id] unique={n_unique_order_id}, duplicated_rows={n_dup_order_id}")
    print()
    print("=== 열 사전(추측) ===")
    print(col_dict_df.to_string(index=False))
    print()
    print("=== 변수 요약(결측/자료형/고유값 수) ===")
    print(summary.to_string(index=False))

    col_dict_df.to_csv(f"{OUT_DIR}/column_dictionary.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(f"{OUT_DIR}/raw_data_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
