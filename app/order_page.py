"""
배송 조건을 입력하면 예상 배송일(지연/단축 범위 포함)을 보여주는 주문 페이지.
- outputs/models/final_model.pkl (analysis/12_train_final_model.py 로 생성) 을 불러와 사용한다.
- 모델은 거리 로그 변환만 적용한 다중선형회귀(ablation 비교표 4번, 테스트 R^2 0.252)이다.
- 예상 배송일 범위는 테스트 데이터 잔차의 10%/90% 분위수를 예측값에 더해 표시한다.
- 배송 거리(distance_km)는 사용자가 입력하지 않고, 선택한 고객주-판매자주 조합의
  학습 데이터 평균 거리로 자동 계산한다 (원본 데이터에 위경도/주소가 없어 실거리 계산 불가).
  조합이 학습 데이터에 없으면 고객주 평균 -> 판매자주 평균 -> 전체 평균 순으로 대체한다.

실행: streamlit run app/order_page.py
필요 라이브러리: streamlit, pandas, joblib
"""

import pandas as pd
import joblib
import streamlit as st

MODEL_PATH = "outputs/models/final_model.pkl"

NUMERIC_LABELS = {
    "item_count": "상품 개수",
    "seller_count": "판매자 수",
    "total_price_brl": "총 상품가격 (BRL)",
    "total_freight_brl": "총 배송비 (BRL)",
    "total_weight_kg": "총 무게 (kg)",
    "total_volume_l": "총 부피 (L)",
    "purchase_hour": "구매 시각 (0~23시)",
}
CATEGORICAL_LABELS = {
    "primary_category": "대표 상품 카테고리",
    "purchase_weekday": "구매 요일",
}


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


def compute_auto_distance(customer_state, seller_state, distance_lookup):
    pair_key = f"{customer_state}|{seller_state}"
    if pair_key in distance_lookup["pair_mean"]:
        return distance_lookup["pair_mean"][pair_key], "고객주-판매자주 조합 평균"
    if customer_state in distance_lookup["customer_state_mean"]:
        return distance_lookup["customer_state_mean"][customer_state], "고객주 평균 (해당 조합 데이터 없음)"
    if seller_state in distance_lookup["seller_state_mean"]:
        return distance_lookup["seller_state_mean"][seller_state], "판매자주 평균 (해당 조합 데이터 없음)"
    return distance_lookup["overall_mean"], "전체 평균 (해당 지역 데이터 없음)"


def main():
    st.set_page_config(page_title="배송 예상일 조회", page_icon="📦")
    st.title("📦 배송 예상일 조회")
    st.caption("주문 조건을 입력하면 다중선형회귀 모델(거리 로그 변환)로 예상 배송일을 계산합니다.")

    artifact = load_artifact()
    model = artifact["model"]
    category_options = artifact["category_options"]
    numeric_ranges = artifact["numeric_ranges"]
    residual_p10 = artifact["residual_p10"]
    residual_p90 = artifact["residual_p90"]
    metrics = artifact["test_metrics"]
    distance_lookup = artifact["distance_lookup"]

    # 고객주/판매자주는 폼 밖에 둬서 선택할 때마다 자동 계산된 거리가 바로 갱신되도록 한다.
    st.subheader("지역 선택 (배송 거리 자동 계산)")
    col_a, col_b = st.columns(2)
    customer_state = col_a.selectbox("고객 거주 주", category_options["customer_state"])
    seller_state = col_b.selectbox("판매자 소재 주", category_options["seller_state"])

    auto_distance, distance_source = compute_auto_distance(customer_state, seller_state, distance_lookup)
    st.metric("자동 계산된 배송 거리", f"{auto_distance:.1f} km")
    st.caption(f"산출 기준: {distance_source} (학습 데이터에 위경도/주소 정보가 없어 지역 평균 거리로 추정)")

    with st.form("order_form"):
        st.subheader("나머지 배송 조건 입력")

        col1, col2 = st.columns(2)
        inputs = {}
        numeric_cols = list(NUMERIC_LABELS.keys())
        for i, col in enumerate(numeric_cols):
            lo, hi, default = numeric_ranges[col]
            target_col = col1 if i % 2 == 0 else col2
            inputs[col] = target_col.number_input(
                NUMERIC_LABELS[col],
                min_value=0.0,
                value=round(default, 2),
                step=1.0,
                help=f"학습 데이터 범위: {lo:.1f} ~ {hi:.1f}",
            )

        col3, col4 = st.columns(2)
        categorical_cols = list(CATEGORICAL_LABELS.keys())
        for i, col in enumerate(categorical_cols):
            options = category_options[col]
            target_col = col3 if i % 2 == 0 else col4
            inputs[col] = target_col.selectbox(CATEGORICAL_LABELS[col], options)

        submitted = st.form_submit_button("예상 배송일 계산")

    if submitted:
        inputs["distance_km"] = auto_distance
        inputs["customer_state"] = customer_state
        inputs["seller_state"] = seller_state
        X_input = pd.DataFrame([inputs])
        predicted = float(model.predict(X_input)[0])
        fast_bound = max(0.0, predicted + residual_p10)
        slow_bound = max(0.0, predicted + residual_p90)

        st.subheader("예상 배송 결과")
        st.metric("예상 배송일", f"{predicted:.1f}일")

        c1, c2 = st.columns(2)
        c1.info(f"🚀 더 빠르면 약 **{fast_bound:.1f}일**")
        c2.warning(f"🐢 지연되면 약 **{slow_bound:.1f}일**")

        st.caption(
            f"※ 범위는 테스트 데이터 오차 분포(하위 10%~상위 90%)를 기준으로 추정한 참고값입니다. "
            f"실제 배송일은 운송 상황 등에 따라 범위를 벗어날 수 있습니다."
        )

    with st.expander("모델 성능 정보 (테스트 데이터 기준)"):
        st.write(f"MAE: {metrics['MAE']:.3f}일, RMSE: {metrics['RMSE']:.3f}일, R²: {metrics['R2']:.3f}")


if __name__ == "__main__":
    main()
