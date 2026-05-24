from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# ─── Load models ────────────────────────────────────────────────────────────
try:
    model_stunting  = joblib.load('model_knn_stunting.pkl')
    scaler_stunting = joblib.load('scaler_stunting.pkl')
    print("✅ Model stunting berhasil dimuat!")
except Exception as e:
    print(f"⚠️  Model stunting tidak ditemukan: {e}")
    model_stunting = scaler_stunting = None

try:
    scaler_personality = joblib.load('scaler_introvert_extrovert.pkl')
    # Jika kamu punya model personality terpisah, load di sini:
    # model_personality = joblib.load('model_introvert_extrovert.pkl')
    print("✅ Scaler personality berhasil dimuat!")
except Exception as e:
    print(f"⚠️  Scaler personality tidak ditemukan: {e}")
    scaler_personality = None


# ─── Routes ─────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html', active_tab='stunting')


@app.route('/stunting', methods=['POST'])
def predict_stunting():
    try:
        umur     = float(request.form['umur'])
        jk_input = request.form['jenis_kelamin']
        tinggi   = float(request.form['tinggi'])

        if umur > 36:
            return render_template('index.html', active_tab='stunting',
                stunting_result={
                    "label": "Data Tidak Valid", "pesan": "Usia balita maksimal 36 bulan. Coba cek lagi ya, Bunda! 🍼",
                    "klass": "s-error", "icon": "⚠️", "stars": ""})

        if tinggi < 45 or tinggi > 110:
            return render_template('index.html', active_tab='stunting',
                stunting_result={
                    "label": "Data Tidak Valid", "pesan": "Tinggi badan valid antara 45–110 cm. Periksa kembali ya! 📏",
                    "klass": "s-error", "icon": "⚠️", "stars": ""})

        if model_stunting is None:
            return render_template('index.html', active_tab='stunting',
                stunting_result={
                    "label": "Model Belum Tersedia", "pesan": "File model_knn_stunting.pkl belum ada di server.",
                    "klass": "s-error", "icon": "⚠️", "stars": ""})

        jk           = 1 if jk_input == 'laki-laki' else 0
        fitur_scaled = scaler_stunting.transform(np.array([[umur, jk, tinggi]]))
        hasil        = int(model_stunting.predict(fitur_scaled)[0])

        STATUS_MAP = {
            0: dict(label="Normal 🌱",     klass="s-normal",        icon="✅", stars="⭐⭐⭐⭐⭐",
                    pesan="Yeay! Adik bayi tumbuh sehat dan normal! 🎉 Pertahankan MPASI bergizi dan rutin ke posyandu ya, Bunda!"),
            1: dict(label="Sangat Pendek", klass="s-sangat-pendek", icon="🚨", stars="💙",
                    pesan="Adik bayi butuh perhatian lebih! 🤗 Segera konsultasi ke dokter atau bidan di Puskesmas terdekat."),
            2: dict(label="Pendek",        klass="s-pendek",        icon="💜", stars="⭐⭐",
                    pesan="Adik bayi butuh tambahan nutrisi & protein! 🥛🥚 Berikan makanan bergizi ekstra dan pantau rutin di posyandu!"),
            3: dict(label="Tinggi 🚀",     klass="s-tinggi",        icon="🌟", stars="⭐⭐⭐⭐⭐",
                    pesan="Wah, adik bayi tumbuh tinggi banget! 🎊 Pertumbuhan sangat baik! Tetap jaga pola makan sehat ya!"),
        }
        data = STATUS_MAP.get(hasil, dict(
            label="Sangat Tinggi 🚀", klass="s-tinggi", icon="🌟", stars="⭐⭐⭐⭐⭐",
            pesan="Adik bayi tumbuh sangat pesat! Pastikan gizi tetap seimbang ya!"))

        return render_template('index.html', active_tab='stunting', stunting_result=data)

    except Exception as e:
        return render_template('index.html', active_tab='stunting',
            stunting_result={"label": "Ada Kesalahan 😅", "pesan": f"Detail: {str(e)}", "klass": "s-error", "icon": "⚠️", "stars": ""})


@app.route('/personality', methods=['POST'])
def predict_personality():
    try:
        time_alone    = float(request.form['time_alone'])
        stage_fear    = 1 if request.form.get('stage_fear') == 'ya' else 0
        social_events = float(request.form['social_events'])
        going_outside = float(request.form['going_outside'])
        drained       = 1 if request.form.get('drained') == 'ya' else 0
        friends       = float(request.form['friends'])
        post_freq     = float(request.form['post_freq'])

        if scaler_personality is None:
            return render_template('index.html', active_tab='personality',
                personality_result={
                    "label": "Scaler Tidak Tersedia", "pesan": "File scaler_introvert_extrovert.pkl tidak ditemukan.",
                    "klass": "p-error", "icon": "⚠️"})

        fitur = np.array([[time_alone, stage_fear, social_events, going_outside, drained, friends, post_freq]])
        fitur_scaled = scaler_personality.transform(fitur)

        # Skor introvert sederhana: waktu sendiri + takut panggung + lelah sosial vs social features
        # Gunakan model jika sudah ada, ini fallback rule-based
        # Kalau kamu punya model: hasil = int(model_personality.predict(fitur_scaled)[0])
        skor_introvert = (fitur_scaled[0][0] + fitur_scaled[0][1] + fitur_scaled[0][4]) / 3
        skor_extrovert = (fitur_scaled[0][2] + fitur_scaled[0][3] + fitur_scaled[0][5] + fitur_scaled[0][6]) / 4

        if skor_introvert > skor_extrovert + 0.3:
            data = dict(label="Introvert 🌙", klass="p-introvert", icon="🌙",
                        pesan="Kamu cenderung introvert! Kamu menikmati waktu sendiri, lebih suka interaksi bermakna, dan perlu recharge setelah bersosialisasi. Itu kekuatan besar! 💪")
        elif skor_extrovert > skor_introvert + 0.3:
            data = dict(label="Extrovert ☀️", klass="p-extrovert", icon="☀️",
                        pesan="Kamu cenderung extrovert! Kamu mendapat energi dari bersosialisasi, senang jadi pusat perhatian, dan mudah berbaur. Seru banget! 🎉")
        else:
            data = dict(label="Ambivert 🌗", klass="p-ambivert", icon="🌗",
                        pesan="Kamu ambivert — perpaduan introvert dan extrovert! Kamu fleksibel dalam situasi sosial, bisa menikmati keramaian maupun kesendirian. Keistimewaan yang langka! ✨")

        return render_template('index.html', active_tab='personality', personality_result=data)

    except Exception as e:
        return render_template('index.html', active_tab='personality',
            personality_result={"label": "Ada Kesalahan 😅", "pesan": f"Detail: {str(e)}", "klass": "p-error", "icon": "⚠️"})


if __name__ == "__main__":
    app.run(debug=True)