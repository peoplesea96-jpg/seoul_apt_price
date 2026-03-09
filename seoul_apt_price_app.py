# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import requests
import xml.etree.ElementTree as ET

# ── 페이지 설정 ──────────────────────────────────────────────
st.set_page_config(page_title='🏠 서울 아파트 분석', layout='wide')

# ── 데이터 로드 함수 ─────────────────────────────────────────
@st.cache_data
def load_data():
    SERVICE_KEY = "513c3cba9debbae49db530327e9489b56034fcce0471525e1cfdc7a4f3e9d795"
    url = "https://apis.data.go.kr/1613000/RTMSDataSvcAptTrade/getRTMSDataSvcAptTrade"

    all_data = []
    for month in range(1, 13):
        params = {
            "serviceKey": SERVICE_KEY,
            "LAWD_CD":    "11680",
            "DEAL_YMD":   f"2024{month:02d}",
            "pageNo":     "1",
            "numOfRows":  "1000",
        }
        response = requests.get(url, params=params)
        root     = ET.fromstring(response.text)
        items    = root.findall('.//item')
        for item in items:
            row = {child.tag: child.text for child in item}
            all_data.append(row)

    df = pd.DataFrame(all_data)

    # 컬럼명 한글 매핑
    rename_map = {
        'aptNm'            : '아파트',
        'dealAmount'       : '거래금액',
        'excluUseAr'       : '전용면적',
        'buildYear'        : '건축년도',
        'floor'            : '층',
        'dealMonth'        : '월',
        'estateAgentSggNm' : '자치구',
        'umdNm'            : '법정동',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # 수치형 변환
    df['거래금액'] = pd.to_numeric(df['거래금액'].astype(str).str.replace(',', ''), errors='coerce')
    df['전용면적'] = pd.to_numeric(df['전용면적'], errors='coerce')
    df['건축년도'] = pd.to_numeric(df['건축년도'], errors='coerce')
    df['층']       = pd.to_numeric(df['층'],       errors='coerce')
    df['월']       = pd.to_numeric(df['월'],       errors='coerce')

    # 결측치 제거
    df = df.dropna(subset=['거래금액', '전용면적'])

    # 파생변수 생성
    df['건물나이'] = 2024 - df['건축년도']
    df['㎡당가격'] = (df['거래금액'] / df['전용면적']).round(1)
    df['평당가격'] = (df['거래금액'] / (df['전용면적'] / 3.3058)).round(1)

    return df


# ── 모델 학습 함수 ───────────────────────────────────────────
@st.cache_resource
def train_model(_df):
    df = _df.copy()

    le = LabelEncoder()
    df['자치구코드'] = le.fit_transform(df['자치구'].astype(str))

    features = ['전용면적', '건축년도', '층', '월', '건물나이', '자치구코드']
    df_ml    = df[features + ['거래금액']].dropna()

    X = df_ml[features]
    y = df_ml['거래금액']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=5, random_state=42
    )
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    r2      = round(r2_score(y_test, y_pred), 4)
    mae     = round(mean_absolute_error(y_test, y_pred), 1)

    return model, le, features, r2, mae


# ── 데이터 & 모델 로드 ───────────────────────────────────────
df                           = load_data()
model, le, features, r2, mae = train_model(df)

# ── 사이드바 ─────────────────────────────────────────────────
st.sidebar.title('🏠 서울 아파트 분석')
page = st.sidebar.radio(
    '페이지 선택',
    ['📊 대시보드', '🔮 가격 예측', '📋 데이터']
)
st.sidebar.markdown('---')
st.sidebar.markdown('**모델 성능**')
st.sidebar.markdown(f'- R²  : `{r2}`')
st.sidebar.markdown(f'- MAE : `{mae:,.0f}만원`')


# ════════════════════════════════════════════════════════════
# 📊 대시보드 페이지
# ════════════════════════════════════════════════════════════
if page == '📊 대시보드':
    st.title('📊 서울 아파트 거래 대시보드 (2024)')

    # ── 필터 ────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        months     = sorted(df['월'].dropna().unique().astype(int).tolist())
        sel_months = st.multiselect('거래 월', months, default=months)
    with col2:
        districts = sorted(df['자치구'].dropna().unique().tolist())
        sel_dist  = st.multiselect('자치구', districts, default=districts)
    with col3:
        price_min = int(df['거래금액'].min())
        price_max = int(df['거래금액'].max())
        sel_price = st.slider('거래금액 범위 (만원)', price_min, price_max, (price_min, price_max))

    # 필터 적용
    df_f = df[
        (df['월'].isin(sel_months)) &
        (df['자치구'].isin(sel_dist)) &
        (df['거래금액'].between(sel_price[0], sel_price[1]))
    ]

    # ── KPI 카드 ─────────────────────────────────────────────
    st.markdown('---')
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('거래 건수',    f"{len(df_f):,}건")
    k2.metric('평균 거래금액', f"{df_f['거래금액'].mean():,.0f}만원")
    k3.metric('중앙 거래금액', f"{df_f['거래금액'].median():,.0f}만원")
    k4.metric('평균 전용면적', f"{df_f['전용면적'].mean():.1f}㎡")
    st.markdown('---')

    # ── 차트 1, 2 ────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('자치구별 중앙 거래금액')
        dist_med = (
            df_f.groupby('자치구')['거래금액']
            .median().sort_values(ascending=True).reset_index()
        )
        fig1 = px.bar(
            dist_med, x='거래금액', y='자치구', orientation='h',
            color='거래금액', color_continuous_scale='YlOrRd',
            labels={'거래금액': '중앙 거래금액 (만원)'}
        )
        fig1.update_layout(showlegend=False, height=500)
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        st.subheader('월별 평균 거래금액 추이')
        monthly = df_f.groupby('월')['거래금액'].mean().reset_index()
        fig2    = px.line(
            monthly, x='월', y='거래금액', markers=True,
            labels={'거래금액': '평균 거래금액 (만원)', '월': '월'}
        )
        fig2.update_layout(height=500)
        st.plotly_chart(fig2, use_container_width=True)

    # ── 차트 3: 산점도 ───────────────────────────────────────
    st.subheader('전용면적 vs 거래금액')
    df_sample = df_f.sample(n=min(2000, len(df_f)), random_state=42)
    fig3 = px.scatter(
        df_sample, x='전용면적', y='거래금액',
        color='자치구', opacity=0.5,
        hover_data=['아파트', '층'],
        labels={'전용면적': '전용면적 (㎡)', '거래금액': '거래금액 (만원)'}
    )
    st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════
# 🔮 가격 예측 페이지
# ════════════════════════════════════════════════════════════
elif page == '🔮 가격 예측':
    st.title('🔮 아파트 가격 예측')

    col1, col2 = st.columns(2)
    with col1:
        sel_district = st.selectbox('자치구', sorted(df['자치구'].dropna().unique()))
        sel_area     = st.number_input('전용면적 (㎡)', min_value=10.0,  max_value=300.0, value=84.0,  step=0.1)
        sel_floor    = st.number_input('층',            min_value=1,     max_value=70,    value=10,    step=1)
    with col2:
        sel_year     = st.number_input('건축년도',      min_value=1970,  max_value=2024,  value=2015,  step=1)
        sel_month    = st.number_input('거래 월',       min_value=1,     max_value=12,    value=6,     step=1)

    if st.button('💰 가격 예측하기', use_container_width=True):
        age           = 2024 - sel_year
        district_code = le.transform([sel_district])[0] if sel_district in le.classes_ else 0

        input_data = pd.DataFrame([{
            '전용면적'  : sel_area,
            '건축년도'  : sel_year,
            '층'        : sel_floor,
            '월'        : sel_month,
            '건물나이'  : age,
            '자치구코드': district_code
        }])

        pred = model.predict(input_data)[0]

        st.markdown('---')
        st.subheader('📌 예측 결과')
        r1, r2_, r3, r4 = st.columns(4)
        r1.metric('예측 거래금액', f"{pred:,.0f}만원")
        r2_.metric('억원 환산',    f"{pred / 10000:.2f}억원")
        r3.metric('㎡당 가격',     f"{pred / sel_area:,.0f}만원")
        r4.metric('평당 가격',     f"{pred / (sel_area / 3.3058):,.0f}만원")


# ════════════════════════════════════════════════════════════
# 📋 데이터 페이지
# ════════════════════════════════════════════════════════════
elif page == '📋 데이터':
    st.title('📋 원본 데이터')

    st.subheader('상위 200행')
    st.dataframe(df.head(200), use_container_width=True)

    st.markdown('---')
    st.subheader('전체 통계')
    num_cols = df.select_dtypes(include='number').columns.tolist()
    st.dataframe(df[num_cols].describe().round(1), use_container_width=True)
