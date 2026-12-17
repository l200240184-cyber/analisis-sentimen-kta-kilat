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

    for label in jumlah.index:
        st.subheader(f"WordCloud {label}")
        isi = " ".join(df[df.sentimen == label].review.astype(str)).lower()
        if isi.split():
            try:
                st.image(WordCloud(background_color="white").generate(isi).to_array())
            except ValueError:
                st.write("Belum cukup kata.")
