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

st.markdown("""<style>
.stApp{background:linear-gradient(135deg,#fff1f8,#eef4ff 50%,#ecfff6)}
header[data-testid="stHeader"]{background:transparent}
.hero{background:linear-gradient(120deg,#7c3aed,#ec4899 55%,#f59e0b);border-radius:24px;padding:32px;margin-bottom:12px}
.hero h1,.hero p{color:#fff;margin:0;padding:0}
.sec{color:#fff;font-weight:700;border-radius:12px;padding:8px 16px;margin:8px 0}
[data-testid="stForm"]{background:#fff;border:2px solid #e9d5ff;border-radius:20px;box-shadow:0 10px 30px #7c3aed22}
[data-testid="stWidgetLabel"] p,[data-testid="stExpander"] summary p,.bar{color:#312e81;font-weight:600}
[data-testid="stFormSubmitButton"] button{width:100%;border:0;border-radius:30px;background:linear-gradient(90deg,#7c3aed,#ec4899);color:#fff}
.hasil{color:#fff;border-radius:20px;padding:24px;text-align:center;font-size:30px;font-weight:800;margin:12px 0}
.track{background:#e5e7eb;border-radius:20px;height:14px;margin-bottom:12px}
.track div{height:14px;border-radius:20px}
</style>
<div class="hero"><h1>🎓 EduPredict ✨</h1><p>Prediksi status akhir mahasiswa: Dropout, Enrolled, atau Graduate</p></div>""", unsafe_allow_html=True)
st.info('Proyek akademik Eka Kurnia Zebua, bukan dasar keputusan akademik. Kolom berkode mengikuti dataset UCI 697.')
model, raw = latih()

def isi(c):
    s = raw[c]
    if c in CAT or s.nunique() <= 2:
        opsi = sorted(s.unique())
        ya = c != 'Gender' and c not in CAT and c != 'Daytime/evening attendance'
        tampil = (lambda v: ['❌ Tidak (0)', '✅ Ya (1)'][v]) if ya else str
        return st.selectbox(c, opsi, index=opsi.index(s.mode()[0]), format_func=tampil)
    tipe = float if s.dtype.kind == 'f' else int
    return st.number_input(c, tipe(s.min()), tipe(s.max()), tipe(s.median()))

def judul(teks, warna):
    st.markdown(f'<div class="sec" style="background:{warna}">{teks}</div>', unsafe_allow_html=True)

kelompok = [('📘 Semester 1', '#3b82f6', [A+'(enrolled)', A+'(approved)', A+'(grade)']),
            ('📗 Semester 2', '#10b981', [B+'(enrolled)', B+'(approved)', B+'(grade)']),
            ('🧑‍🎓 Data Pendaftaran', '#8b5cf6', ['Course', 'Admission grade', 'Age at enrollment']),
            ('💰 Keuangan', '#f59e0b', ['Tuition fees up to date', 'Scholarship holder', 'Debtor'])]
utama = [c for k in kelompok for c in k[2]]

with st.form('f'):
    data = {}
    for nama, warna, kolom in kelompok:
        judul(nama, warna)
        for tempat, c in zip(st.columns(3), kolom):
            with tempat:
                data[c] = isi(c)
    with st.expander('🗂️ Data lainnya (terisi nilai umum)'):
        data.update({c: isi(c) for c in raw.columns if c not in utama})
    kirim = st.form_submit_button('🔮 Prediksi Sekarang')

if kirim:
    if any(data[s+'(approved)'] > data[s+'(enrolled)'] for s in (A, B)):
        st.error('Mata kuliah lulus tidak boleh melebihi yang diambil.')
    else:
        p = model.predict_proba(fitur(pd.DataFrame([data])[raw.columns]))[0]
        gaya = {'Dropout': ('#ef4444', '⚠️'), 'Enrolled': ('#f59e0b', '📚'), 'Graduate': ('#10b981', '🎉')}
        hasil = model.classes_[p.argmax()]
        st.markdown(f'<div class="hasil" style="background:{gaya[hasil][0]}">{gaya[hasil][1]} Prediksi: {hasil}</div>', unsafe_allow_html=True)
        for k, v in zip(model.classes_, p):
            st.markdown(f'<div class="bar">{gaya[k][1]} {k}: {v:.1%}</div><div class="track"><div style="width:{v*100:.1f}%;background:{gaya[k][0]}"></div></div>', unsafe_allow_html=True)
