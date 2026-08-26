"""
delivery_days 기술통계 및 히스토그램,
distance_km / total_weight_kg / total_freight_brl 각각과 delivery_days 의 산점도를 그린다.
- data/raw 원본은 읽기만 하고 수정하지 않는다.
- 결측행은 각 그래프별로 제외하며, 제외 기준과 건수를 출력한다.
- 그래프는 outputs/figures/ 에 저장한다.

실행: python analysis/02_delivery_days_and_relationships.py
필요 라이브러리: pandas, matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt

RAW_PATH = "data/raw/olist_delivery_orders_sample.csv"
OUT_DIR = "outputs/figures"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    df = pd.read_csv(RAW_PATH)
    n_rows = len(df)

    # --- delivery_days 기술통계 ---
    dd = df["delivery_days"]
    print("=== delivery_days 기술통계 ===")
    print(f"평균: {dd.mean():.3f}")
    print(f"최소값: {dd.min():.3f}")
    print(f"최대값: {dd.max():.3f}")
    print(f"결측: {dd.isna().sum()}건 (제외 없이 전체 {n_rows}건 사용)")
    print()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(dd.dropna(), bins=50, color="#4C72B0", edgecolor="white")
    ax.set_title("delivery_days 분포 (배송 소요일수)")
    ax.set_xlabel("delivery_days (일)")
    ax.set_ylabel("빈도")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/delivery_days_histogram.png", dpi=150)
    plt.close(fig)

    # --- delivery_days 와의 산점도 (x축: 각 변수, y축: delivery_days) ---
    scatter_specs = [
        ("distance_km", "distance_km (배송 거리, km)", "#55A868", "distance_vs_delivery_days_scatter.png"),
        ("total_weight_kg", "total_weight_kg (총 무게, kg)", "#C44E52", "weight_vs_delivery_days_scatter.png"),
        ("total_freight_brl", "total_freight_brl (총 배송비, BRL)", "#8172B2", "freight_vs_delivery_days_scatter.png"),
    ]

    corrs = {}
    for col, xlabel, color, filename in scatter_specs:
        pair = df[[col, "delivery_days"]].dropna()
        n_excluded = n_rows - len(pair)
        print(f"[{col} vs delivery_days] 결측 제외 {n_excluded}건, 사용 {len(pair)}건")

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(pair[col], pair["delivery_days"], s=8, alpha=0.3, color=color)
        ax.set_title(f"{col} vs delivery_days")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("delivery_days (배송 소요일수)")
        fig.tight_layout()
        fig.savefig(f"{OUT_DIR}/{filename}", dpi=150)
        plt.close(fig)

        corrs[col] = pair[col].corr(pair["delivery_days"])

    print()
    for col, corr in corrs.items():
        print(f"상관계수({col}, delivery_days): {corr:.3f}")


if __name__ == "__main__":
    main()
