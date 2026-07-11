import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import re

# ================= 1. PENGATURAN HALAMAN =================
st.set_page_config(
    page_title="MRI Brain Tumor Detection",
    page_icon="🧠",
    layout="wide"
)

st.title("Deteksi Tumor Otak & Evaluasi Model (YOLO26s)")
st.markdown("""
Website interaktif untuk mendemonstrasikan prediksi tumor otak dan membandingkannya secara langsung dengan **Anotasi Dokter (Ground Truth)**.
""")

# ================= 2. SIDEBAR & PENGATURAN MODEL =================
st.sidebar.header("⚙️ Pengaturan Model")

conf_threshold = st.sidebar.slider(
    "Confidence Threshold", 
    min_value=0.0, max_value=1.0, value=0.5, step=0.05,
    help="Batas minimal keyakinan model untuk menampilkan deteksi."
)

# NOTE: Argumen IOU Threshold dihapus karena model YOLO26 sudah menggunakan prediksi NMS-free sehingga argumen ini sudah tidak relevan. Jika ingin menambahkan kembali, pastikan model yang digunakan mendukung argumen tersebut.
# iou_threshold = st.sidebar.slider(
#     "IoU Threshold", 
#     min_value=0.0, max_value=1.0, value=0.5, step=0.05,
#     help="Batas Overlap (Non-Maximum Suppression). Menggabungkan kotak prediksi yang bertumpuk pada satu objek."
# )

model_dict = {
    "YOLO26s Unprocessed": "C:\\Users\\LOQ\\Documents\\Code\\Projects\\Data\\Skripsi\\Models\\YOLO26_Unprocessed.pt",
    "YOLO26s CLAHE 1.0": "C:\\Users\\LOQ\\Documents\\Code\\Projects\\Data\\Skripsi\\Models\\YOLO26_CLAHE_Clip1.0.pt",
    "YOLO26s CLAHE 1.5": "C:\\Users\\LOQ\\Documents\\Code\\Projects\\Data\\Skripsi\\Models\\YOLO26_CLAHE_Clip1.5.pt",
    "YOLO26s CLAHE 2.0": "C:\\Users\\LOQ\\Documents\\Code\\Projects\\Data\\Skripsi\\Models\\YOLO26_CLAHE_Clip2.0.pt",
    "YOLO26s CLAHE 2.5": "C:\\Users\\LOQ\\Documents\\Code\\Projects\\Data\\Skripsi\\Models\\YOLO26_CLAHE_Clip2.5.pt",
    "YOLO26s CLAHE 3.0": "C:\\Users\\LOQ\\Documents\\Code\\Projects\\Data\\Skripsi\\Models\\YOLO26_CLAHE_Clip3.0.pt"
}

# Dropdown pilihan model (Default index 0 = Unprocessed)
model_choice = st.sidebar.selectbox("Pilih Varian Model", list(model_dict.keys()), index=0)

clip_limit = 0.0
if "CLAHE" in model_choice:
    match = re.search(r'CLAHE (\d\.\d)', model_choice)
    if match:
        clip_limit = float(match.group(1))

apply_clahe = False
st.sidebar.markdown("---")
if clip_limit > 0.0:
    apply_clahe = st.sidebar.checkbox(f"Terapkan Filter CLAHE {clip_limit}", value=True)
else:
    st.sidebar.info("Model Unprocessed terpilih. Filter dinonaktifkan.")

@st.cache_resource
def load_model(model_filename):
    return YOLO(model_filename)

try:
    model = load_model(model_dict[model_choice])
    st.sidebar.success(f"Model berhasil dimuat.")
except Exception as e:
    st.sidebar.error("File model .pt tidak ditemukan!")

# Definisikan nama kelas secara manual (Sesuai dataset Anda)
KELAS_NAMA = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']

# ================= 3. FUNGSI PRA-PEMROSESAN & GAMBAR =================
def apply_clahe_filter(image_rgb, clip_val):
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_val, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

def gambar_kotak(img, x1, y1, x2, y2, label, warna):
    """Fungsi pembantu untuk menggambar kotak dan teks agar rapi"""
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, 3)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw, y1), warna, -1)
    cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255) if warna==(255,0,0) else (0,0,0), 2)
    return img

# ================= 4. AREA UNGGAH FILE =================
st.markdown("### 1. Masukkan Data Pengujian")
col_upload1, col_upload2 = st.columns(2)

with col_upload1:
    uploaded_img = st.file_uploader("📥 Unggah Citra MRI (.jpg/.png)", type=['jpg', 'jpeg', 'png'])

with col_upload2:
    uploaded_txt = st.file_uploader("📝 Unggah Label Ground Truth (.txt) [Opsional]", type=['txt'], 
                                    help="Unggah file .txt pasangannya jika ingin membandingkan akurasi model.")

if uploaded_img is not None:
    # Baca gambar
    image = Image.open(uploaded_img).convert('RGB')
    img_array = np.array(image)
    h_orig, w_orig = img_array.shape[:2]
    
    # Baca Ground Truth jika diunggah
    gt_boxes = []
    if uploaded_txt is not None:
        lines = uploaded_txt.getvalue().decode("utf-8").splitlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                c_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
                # Denormalisasi koordinat YOLO
                x1_gt = int((xc - w/2) * w_orig)
                y1_gt = int((yc - h/2) * h_orig)
                x2_gt = int((xc + w/2) * w_orig)
                y2_gt = int((yc + h/2) * h_orig)
                gt_boxes.append((c_id, x1_gt, y1_gt, x2_gt, y2_gt))

    # Eksekusi Pemrosesan Gambar (CLAHE)
    if apply_clahe and clip_limit > 0.0:
        img_array = apply_clahe_filter(img_array, clip_limit)
        st.info(f"Filter CLAHE {clip_limit} telah diaplikasikan pada citra.")

    st.markdown("---")
    st.markdown("### 2. Hasil Evaluasi")
    col1, col2 = st.columns(2)
    
    # Tampilkan Gambar Kiri (Input Asli + Ground Truth jika ada)
    img_kiri = img_array.copy()
    if len(gt_boxes) > 0:
        for gt in gt_boxes:
            img_kiri = gambar_kotak(img_kiri, gt[1], gt[2], gt[3], gt[4], f"Asli: {KELAS_NAMA[gt[0]]}", (255, 0, 0)) # Merah
            
    with col1:
        st.subheader("Citra Referensi (Input)")
        # if len(gt_boxes) > 0:
        st.image(img_kiri, channels="RGB", width='stretch')
        st.caption("Kotak Merah menunjukkan Anotasi Asli Dokter (Ground Truth)")
        
    # ================= 5. EKSEKUSI PREDIKSI =================
    if st.button("🔍 Eksekusi Prediksi & Bandingkan", type="primary", use_container_width=True):
        with st.spinner('Menganalisis jaringan...'):
            # --- PERBAIKAN FORMAT WARNA UNTUK YOLO ---
            # YOLO membutuhkan format BGR, jadi kita harus balik dari RGB ke BGR
            img_bgr_untuk_yolo = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Masukkan img_bgr_untuk_yolo ke dalam prediksi
            results = model.predict(img_bgr_untuk_yolo, conf=conf_threshold, verbose=False) # Hapus argumen iou=iou_threshold
            
            # Buat salinan gambar untuk panel kanan (Prediksi + Ground Truth overlay)
            img_kanan = img_array.copy()
            
            # 1. Gambar kotak Merah (Ground Truth) sebagai latar belakang (jika ada)
            for gt in gt_boxes:
                img_kanan = gambar_kotak(img_kanan, gt[1], gt[2], gt[3], gt[4], f"Asli: {KELAS_NAMA[gt[0]]}", (255, 0, 0))
                
            # 2. Gambar kotak Hijau (Prediksi Model) di atasnya
            if len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cls_id = int(box.cls[0].item())
                    conf = box.conf[0].item()
                    label_pred = f"Pred: {model.names[cls_id]} ({conf:.2f})"
                    img_kanan = gambar_kotak(img_kanan, x1, y1, x2, y2, label_pred, (0, 255, 0)) # Hijau
            
            with col2:
                st.subheader("Hasil Lokalisasi Model")
                st.image(img_kanan, channels="RGB", width='stretch')
                st.caption("Perbandingan Kotak Prediksi (Hijau) vs Kotak Asli (Merah)")
                
            # Kesimpulan Analisis
            st.markdown("### 📊 Detail Klasifikasi")
            if len(results[0].boxes) == 0:
                st.error("Tidak ada tumor yang terdeteksi.")
            else:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item())
                    nama_kelas = model.names[cls_id]
                    conf = box.conf[0].item() * 100
                    st.success(f"Ditemukan prediksi **{nama_kelas}** dengan keyakinan **{conf:.2f}%**")