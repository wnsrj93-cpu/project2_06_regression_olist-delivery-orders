"""
배송 조건을 입력하면 예상 배송일(지연/단축 범위 포함)을 보여주는 주문 페이지.
변수별 영향력을 살펴볼 수 있는 대시보드 탭도 함께 제공한다.
- outputs/models/final_model.pkl (analysis/12_train_final_model.py 로 생성) 을 불러와 사용한다.
- 모델은 거리 로그 변환만 적용한 다중선형회귀(ablation 비교표 4번, 테스트 R^2 0.252)이다.
- 예상 배송일 범위는 테스트 데이터 잔차의 10%/90% 분위수를 예측값에 더해 표시한다.
- 배송 거리(distance_km)는 사용자가 입력하지 않고, 선택한 고객주-판매자주 조합의
  학습 데이터 평균 거리로 자동 계산한다 (원본 데이터에 위경도/주소가 없어 실거리 계산 불가).
  조합이 학습 데이터에 없으면 고객주 평균 -> 판매자주 평균 -> 전체 평균 순으로 대체한다.
- 대시보드 탭의 회귀계수는 학습 시 저장된 값을 그대로 불러와 표시한다 (재학습 없음).

실행: streamlit run app/order_page.py
필요 라이브러리: streamlit, pandas, plotly, joblib
"""

import pandas as pd
import joblib
import plotly.express as px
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
DASHBOARD_VARIABLE_LABELS = {
    "distance_km": "배송 거리 (log 변환)",
    "customer_state": "고객 거주 주",
    "seller_state": "판매자 소재 주",
    **NUMERIC_LABELS,
    **CATEGORICAL_LABELS,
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


def render_order_tab(artifact):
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


def render_dashboard_tab(artifact):
    coef_df = artifact["coefficients"].copy()
    intercept = artifact["intercept"]
    coef_df["변수_라벨"] = coef_df["변수"].map(DASHBOARD_VARIABLE_LABELS).fillna(coef_df["변수"])
    coef_df["방향"] = coef_df["회귀계수"].apply(lambda v: "배송일 증가" if v > 0 else "배송일 감소")

    st.caption(
        f"절편(intercept) {intercept:.2f}일 기준, 각 변수가 예상 배송일을 얼마나 늘리거나(+) 줄이는지(-) 보여줍니다. "
        f"'배송 거리'는 로그 변환이 적용돼 있어 1km 단위가 아니라 '% 변화'로 해석합니다."
    )

    # --- 1) 수치형 변수 영향력 ---
    st.subheader("수치형 변수 영향력")
    num_df = coef_df[coef_df["유형"] == "수치형"].sort_values("회귀계수")
    fig_num = px.bar(
        num_df, x="회귀계수", y="변수_라벨", orientation="h", color="방향",
        color_discrete_map={"배송일 증가": "#C44E52", "배송일 감소": "#4C72B0"},
        labels={"회귀계수": "회귀계수 (1단위 변화당 delivery_days 변화, 거리는 로그 기준)", "변수_라벨": ""},
    )
    fig_num.update_layout(showlegend=True, height=350, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_num, use_container_width=True)

    # --- 2) 범주형 변수 - 전체 상위 영향 카테고리 ---
    st.subheader("범주형 변수 - 영향력 상위 15개 카테고리")
    cat_df = coef_df[coef_df["유형"] == "범주형"].copy()
    cat_df["abs_coef"] = cat_df["회귀계수"].abs()
    top15 = cat_df.sort_values("abs_coef", ascending=False).head(15).sort_values("회귀계수")
    top15["표시명"] = top15["변수_라벨"] + " = " + top15["범주(기준 대비)"].astype(str)
    fig_top = px.bar(
        top15, x="회귀계수", y="표시명", orientation="h", color="방향",
        color_discrete_map={"배송일 증가": "#C44E52", "배송일 감소": "#4C72B0"},
        labels={"회귀계수": "회귀계수 (기준 범주 대비 delivery_days 변화, 일)", "표시명": ""},
    )
    fig_top.update_layout(showlegend=True, height=450, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_top, use_container_width=True)
    st.caption("각 범주형 변수의 기준(드롭) 범주 대비 차이입니다. 기준 범주 자체는 계수가 0이라 표에 나타나지 않습니다.")

    # --- 3) 범주형 변수 - 변수별 상세 조회 ---
    st.subheader("범주형 변수 상세 조회")
    selected_var = st.selectbox(
        "변수 선택",
        options=cat_df["변수"].unique().tolist(),
        format_func=lambda v: DASHBOARD_VARIABLE_LABELS.get(v, v),
    )
    detail_df = cat_df[cat_df["변수"] == selected_var].sort_values("회귀계수")
    fig_detail = px.bar(
        detail_df, x="회귀계수", y="범주(기준 대비)", orientation="h", color="방향",
        color_discrete_map={"배송일 증가": "#C44E52", "배송일 감소": "#4C72B0"},
        labels={"회귀계수": "회귀계수 (기준 범주 대비 delivery_days 변화, 일)", "범주(기준 대비)": ""},
    )
    fig_detail.update_layout(
        showlegend=True,
        height=max(300, 20 * len(detail_df)),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_detail, use_container_width=True)


def main():
    st.set_page_config(page_title="배송 예상일 조회", page_icon="📦", layout="wide")
    st.title("📦 배송 예상일 조회")
    st.caption("주문 조건을 입력하면 다중선형회귀 모델(거리 로그 변환)로 예상 배송일을 계산합니다.")

    artifact = load_artifact()

    tab_order, tab_dashboard = st.tabs(["주문 예측", "📊 변수 영향 분석 대시보드"])
    with tab_order:
        render_order_tab(artifact)
    with tab_dashboard:
        render_dashboard_tab(artifact)


if __name__ == "__main__":
    main()
