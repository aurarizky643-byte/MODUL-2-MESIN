import cv2
import numpy as np
import pickle
import os
from pathlib import Path
from insightface.app import FaceAnalysis

# ============================================================
# KONFIGURASI
# ============================================================
KNOWN_FACES_DIR = Path("face_recognition/known_faces")
TEST_IMAGES_DIR = Path("face_recognition/test_images")
DB_PATH = Path("face_recognition/face_db.pkl")

THRESHOLD = 0.45
MODEL_NAME = "buffalo_l"

# Format foto yang dibaca
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]

# ============================================================
# 1. INISIALISASI MODEL
# ============================================================
app = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(320, 320))


# ============================================================
# 2. AMBIL SEMUA FILE GAMBAR
# ============================================================
def get_image_files(folder: Path):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(folder.glob(f"*{ext}"))
        files.extend(folder.glob(f"*{ext.upper()}"))
    return sorted(files)


# ============================================================
# 3. MEMBANGUN DATABASE WAJAH
# ============================================================
def build_database():
    db = {}

    if not KNOWN_FACES_DIR.exists():
        print(f"[ERROR] Folder {KNOWN_FACES_DIR} tidak ditemukan.")
        return db

    print("Membangun database baru dari folder known_faces ...")

    for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        person_name = person_dir.name
        embeddings = []

        image_files = get_image_files(person_dir)

        if not image_files:
            print(f"[SKIP] Tidak ada foto di folder {person_name}")
            continue

        for img_path in image_files:
            img = cv2.imread(str(img_path))

            if img is None:
                print(f"[WARN] Tidak dapat membaca {img_path.name}, dilewati.")
                continue

            faces = app.get(img)

            if not faces:
                print(f"[WARN] Tidak ada wajah ditemukan di {img_path.name}")
                continue

            # Ambil wajah terbesar kalau ada lebih dari 1 wajah
            face = max(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
            )

            emb = face.embedding / np.linalg.norm(face.embedding)
            embeddings.append(emb)

        if embeddings:
            mean_emb = np.stack(embeddings).mean(axis=0)
            mean_emb = mean_emb / np.linalg.norm(mean_emb)

            db[person_name] = mean_emb
            print(f"Terdaftar: {person_name} ({len(embeddings)} foto)")
        else:
            print(f"[SKIP] Tidak ada wajah valid untuk {person_name}")

    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)

    print(f"\nDatabase disimpan ke {DB_PATH} ({len(db)} identitas)")
    return db


# ============================================================
# 4. CARI NAMA WAJAH
# ============================================================
def find_best_match(face_embedding, db: dict):
    query_emb = face_embedding / np.linalg.norm(face_embedding)

    best_name = "Unknown"
    best_sim = -1.0

    for name, ref_emb in db.items():
        sim = float(np.dot(query_emb, ref_emb))

        if sim > best_sim:
            best_sim = sim
            best_name = name

    if best_sim < THRESHOLD:
        return "Unknown", best_sim

    return best_name, best_sim


# ============================================================
# 5. MENGENALI SATU GAMBAR
# ============================================================
def recognize_image(img_path: str, db: dict):
    img = cv2.imread(img_path)

    if img is None:
        print(f"Tidak dapat membaca {img_path}")
        return None, []

    faces = app.get(img)
    results = []

    for face in faces:
        x1, y1, x2, y2 = [int(v) for v in face.bbox]

        name, sim = find_best_match(face.embedding, db)

        if name == "Unknown":
            label = f"Unknown ({sim:.2f})"
            color = (0, 0, 220)
        else:
            label = f"{name} ({sim:.2f})"
            color = (0, 200, 0)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            label,
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

        results.append((name, sim))

    return img, results


# ============================================================
# 6. PENGENALAN LIVE WEBCAM
# ============================================================
def live_recognition(db):
    # Pakai CAP_DSHOW agar kamera Windows lebih ringan
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("Webcam dimulai.")
    print("Tekan 'q' untuk keluar.")
    print("Tekan 'r' untuk rebuild database.")

    frame_count = 0

    # Semakin besar angka ini, kamera makin ringan tapi label agak lambat update
    process_every = 3

    last_detections = []

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Tidak dapat membuka webcam.")
            break

        frame_count += 1

        # Deteksi wajah hanya setiap beberapa frame agar tidak patah-patah
        if frame_count % process_every == 0:
            faces = app.get(frame)
            last_detections = []

            for face in faces:
                x1, y1, x2, y2 = [int(v) for v in face.bbox]

                name, sim = find_best_match(face.embedding, db)

                if name == "Unknown":
                    label = f"Unknown ({sim:.2f})"
                    color = (0, 0, 220)
                else:
                    label = f"{name} ({sim:.2f})"
                    color = (0, 200, 0)

                last_detections.append((x1, y1, x2, y2, label, color))

        # Gambar kotak dari hasil deteksi terakhir
        for x1, y1, x2, y2, label, color in last_detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        cv2.imshow("Face Recognition Webcam", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            print("\nMembangun ulang database...")
            db = build_database()
            last_detections = []
            print("Database selesai diperbarui.")

    cap.release()
    cv2.destroyAllWindows()


# ============================================================
# 7. MAIN PROGRAM
# ============================================================
if __name__ == "__main__":
    if DB_PATH.exists():
        print(f"Memuat database yang ada dari {DB_PATH}")

        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)

        print(f"Dimuat {len(db)} identitas: {list(db.keys())}")

    else:
        db = build_database()

    print("\nPilih mode:")
    print("1 - Uji file gambar")
    print("2 - Kamera langsung / webcam")

    mode = input("Masukkan 1 atau 2: ").strip()

    if mode == "1":
        print("\nDaftar file test:")

        test_files = get_image_files(TEST_IMAGES_DIR)

        for p in test_files:
            print("-", p.name)

        img_name = input("\nMasukkan nama file gambar test, contoh: lisa.jpg: ").strip()
        img_path = TEST_IMAGES_DIR / img_name

        result_img, results = recognize_image(str(img_path), db)

        if result_img is not None:
            print("Hasil:", results)
            cv2.imshow("Face Recognition Result", result_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    elif mode == "2":
        live_recognition(db)

    else:
        print("Pilihan tidak valid.")