import joblib, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud

model = joblib.load("model.joblib")
st.title("Analisis Sentimen Ulasan")

teks = st.text_area("Tulis satu ulasan")
if st.button("Analisis"):
    if not teks.strip():
        st.error("Teks masih kosong.")
    else:
        for label, p in zip(model.classes_, model.predict_proba([teks])[0]):
            st.progress(float(p), text=f"{label} {p:.1%}")

file = st.file_uploader("Unggah CSV atau Excel", type=["csv", "xlsx"])
if file:
    try:
        df = pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)
        df = df.dropna(subset=["review"])
        df = df[df.review.astype(str).str.strip() != ""].copy()
        assert len(df) > 0
    except Exception:
        st.error("File harus bisa dibaca dan punya kolom 'review' yang berisi teks.")
        st.stop()

    X = df.review.astype(str)
    df["sentimen"] = model.predict(X)
    proba = model.predict_proba(X)
    for i, label in enumerate(model.classes_):
        df[f"prob_{label}"] = proba[:, i].round(3)

    st.dataframe(df)
    st.download_button("Download Hasil (CSV)", df.to_csv(index=False),
                       "hasil_sentimen.csv", "text/csv")

    jumlah = df.sentimen.value_counts()
    fig, ax = plt.subplots()
    ax.pie(jumlah, labels=jumlah.index, autopct="%1.1f%%")
    st.pyplot(fig)

    import re
    STOP = set("""yang yg dan di ke dari ini itu saya aku sy kami kita untuk buat utk dengan dgn
    ada aja saja juga sudah udah sdh nya ya pada atau tapi karena jadi kalau kalo bisa lagi
    sangat banget dalam akan pun sih kok apa baru aplikasi aplikasinya apk pinjaman pinjam
    kta kilat""".split())

    def bersih(t):
        t = re.sub(r"[^a-z\s]", " ", str(t).lower())
        t = " ".join(t.split())
        t = re.sub(r"\bdi (tolak|acc|terima)\b", r"di\1", t)
        return re.sub(r"\b(tidak|tdk|gak|ga|belum|kurang) ", "tidak_", t)

    for label in ["Positif", "Negatif"]:
        st.subheader(f"WordCloud {label}")
        isi = " ".join(bersih(t) for t in df[df.sentimen == label].review)
        try:
            wc = WordCloud(width=900, height=450, background_color="white",
                           stopwords=STOP, collocations=False,
                           normalize_plurals=False, max_words=60).generate(isi)
            st.image(wc.to_array())
        except ValueError:
            st.write("Belum cukup kata.")
