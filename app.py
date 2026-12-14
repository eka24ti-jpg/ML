import streamlit as st, pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier

A, B = 'Curricular units 1st sem ', 'Curricular units 2nd sem '
CAT = ['Marital status','Application mode','Course','Previous qualification','Nacionality',"Mother's qualification","Father's qualification","Mother's occupation","Father's occupation"]

def fitur(d):
    d = d.copy()
    d['Total units enrolled'] = d[A+'(enrolled)'] + d[B+'(enrolled)']
    d['Total units approved'] = d[A+'(approved)'] + d[B+'(approved)']
    d['Approval rate'] = (d['Total units approved'] / d['Total units enrolled'].replace(0, np.nan)).fillna(0)
    return d

@st.cache_resource
def latih():
    df = pd.read_csv('dataset.csv', sep=';')
    raw = df.drop(columns='Target')
    X = fitur(raw)
    prep = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), CAT)], remainder='passthrough')
    m = make_pipeline(prep, RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42))
    return m.fit(X, df.Target), raw

st.title('🎓 Prediksi Status Mahasiswa')
st.caption('Proyek akademik Eka Kurnia Zebua. Bukan dasar keputusan akademik. Kolom berkode mengikuti kode dataset UCI 697.')
model, raw = latih()
utama = [A+'(enrolled)', A+'(approved)', A+'(grade)', B+'(enrolled)', B+'(approved)', B+'(grade)',
         'Admission grade', 'Age at enrollment', 'Tuition fees up to date', 'Scholarship holder', 'Debtor', 'Course']

def isi(c):
    s = raw[c]
    if c in CAT or s.nunique() <= 2:
        opsi = sorted(s.unique())
        return st.selectbox(c, opsi, index=opsi.index(s.mode()[0]))
    tipe = float if s.dtype.kind == 'f' else int
    return st.number_input(c, tipe(s.min()), tipe(s.max()), tipe(s.median()))

with st.form('f'):
    data = {c: isi(c) for c in utama}
    with st.expander('Data lainnya (terisi nilai umum)'):
        data.update({c: isi(c) for c in raw.columns if c not in utama})
    kirim = st.form_submit_button('Prediksi')

if kirim:
    if any(data[s+'(approved)'] > data[s+'(enrolled)'] for s in (A, B)):
        st.error('Mata kuliah lulus tidak boleh melebihi yang diambil.')
    else:
        p = model.predict_proba(fitur(pd.DataFrame([data])[raw.columns]))[0]
        st.subheader(f'Prediksi: {model.classes_[p.argmax()]}')
        st.bar_chart(pd.Series(p, index=model.classes_))
