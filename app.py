import joblib
import pandas as pd
import streamlit as st
from pypdf import PdfReader

from preprocessing import preprocess

st.set_page_config(page_title="Klasifikasi Topik Berita", page_icon="📰")


@st.cache_resource
def muat_model():
    return joblib.load("model_berita.joblib")


model = muat_model()

st.title("📰 Klasifikasi Topik Berita")
st.write("Kategori: " + ", ".join(model.classes_))

cara = st.radio("Sumber teks", ["Ketik teks", "Unggah dokumen"], horizontal=True)

teks = ""
if cara == "Ketik teks":
    teks = st.text_area("Masukkan teks berita", height=220)
else:
    berkas = st.file_uploader("Unggah file TXT atau PDF", type=["txt", "pdf"])
    if berkas is not None:
        try:
            if berkas.name.lower().endswith(".pdf"):
                teks = "\n".join(h.extract_text() or "" for h in PdfReader(berkas).pages)
            else:
                teks = berkas.read().decode("utf-8", errors="ignore")
            st.text_area("Isi dokumen", teks, height=220, disabled=True)
        except Exception as e:
            st.error(f"File tidak bisa dibaca: {e}")

if st.button("Klasifikasikan", type="primary"):
    bersih = preprocess(teks)
    tfidf = model.named_steps["tfidf"]
    vektor = tfidf.transform([bersih])

    if not teks.strip():
        st.warning("Teks masih kosong. Kalau mengunggah PDF hasil scan, teksnya tidak bisa dibaca.")
    elif vektor.nnz == 0:
        st.warning("Tidak ada kata yang dikenali model, sehingga topiknya tidak bisa ditentukan.")
    else:
        if vektor.nnz < 5:
            st.info("Kata yang dikenali sangat sedikit, hasilnya kurang bisa diandalkan.")

        clf = model.named_steps["clf"]
        st.success(f"Kategori: **{model.predict([bersih])[0].upper()}**")

        # SVM menghasilkan skor keputusan (bukan persentase), Naive Bayes probabilitas
        if hasattr(clf, "decision_function"):
            skor, nama = model.decision_function([bersih])[0], "Skor SVM"
        else:
            skor, nama = model.predict_proba([bersih])[0], "Probabilitas"
        tabel = pd.DataFrame({"Kategori": clf.classes_, nama: skor}).sort_values(nama, ascending=False)
        st.subheader("Skor tiap kategori")
        st.dataframe(tabel, hide_index=True)

        with st.expander("Proses kueri"):
            st.write("**Teks setelah preprocessing:**", bersih)
            kata = tfidf.get_feature_names_out()
            bobot = pd.DataFrame({"Kata": kata[vektor.indices], "Bobot TF-IDF": vektor.data})
            st.dataframe(bobot.sort_values("Bobot TF-IDF", ascending=False).head(15), hide_index=True)
