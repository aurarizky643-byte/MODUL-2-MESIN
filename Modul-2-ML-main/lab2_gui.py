import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont
import io

st.set_page_config(page_title="Object Detection", page_icon="🤖", layout="wide")

st.markdown("<h1 style='text-align: center; color: #ff4b4b;'>🤖 Object Detection dengan Faster R-CNN</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Powered by FastAPI + PyTorch</p>", unsafe_allow_html=True)

# Layout: Sidebar untuk kontrol, Main untuk gambar
col1, col2 = st.columns([1, 3])

with col1:
    st.markdown("### ⚙️ Kontrol")
    threshold = st.slider("Confidence Threshold:", min_value=0.1, max_value=1.0, value=0.5, step=0.05)
    uploaded_file = st.file_uploader("📂 Pilih Gambar", type=["jpg", "jpeg", "png"])
    
    if st.button("🔍 Deteksi!", use_container_width=True, type="primary"):
        run_detection = True
    else:
        run_detection = False

with col2:
    tab1, tab2 = st.tabs(["📸 Original", "🎯 Hasil Deteksi"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        with tab1:
            st.image(image, use_column_width=True)
            
        if run_detection:
            # Kirim ke FastAPI
            with st.spinner('Menganalisis gambar...'):
                try:
                    # Mengirim file ke API lokal
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    response = requests.post("http://127.0.0.1:8000/detect", files=files)
                    
                    if response.status_code == 200:
                        data = response.json()
                        detections = data["detections"]
                        
                        # Filter berdasarkan threshold dari slider
                        filtered_det = [d for d in detections if d["score"] >= threshold]
                        
                        # Gambar Bounding Box
                        draw = ImageDraw.Draw(image)
                        for d in filtered_det:
                            box = d["box"]
                            label = f"{d['class_name']}: {d['score']}"
                            # Gambar kotak hijau
                            draw.rectangle(box, outline="#00ff00", width=3)
                            # Gambar teks
                            draw.text((box[0], box[1]-10), label, fill="#00ff00")
                            
                        with tab2:
                            st.image(image, use_column_width=True)
                            
                        with col1:
                            st.success(f"Selesai! {len(filtered_det)} objek terdeteksi")
                            st.markdown("#### 📊 Hasil Deteksi:")
                            st.write(f"Terdeteksi: {len(filtered_det)} objek")
                            for i, d in enumerate(filtered_det):
                                st.text(f"{i+1}. {d['class_name']}\n   Score: {d['score']}\n   Box: ({int(d['box'][0])}, {int(d['box'][1])}) -> ({int(d['box'][2])}, {int(d['box'][3])})")
                    else:
                        st.error("Gagal terhubung ke API. Pastikan FastAPI berjalan.")
                except Exception as e:
                    st.error(f"Error: Nyalakan server FastAPI terlebih dahulu! (uvicorn lab2_api:app --reload)")

# Cara Menjalankan: streamlit run lab2_gui.py