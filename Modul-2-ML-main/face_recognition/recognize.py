import cv2
import numpy as np
import pickle
import os
from pathlib import Path
from collections import deque
from insightface.app import FaceAnalysis

# ============================================================
# KONFIGURASI
# ============================================================
KNOWN_FACES_DIR = Path("face_recognition/known_faces")
TEST_IMAGES_DIR = Path("face_recognition/test_images")
DB_PATH = Path("face_recognition/face_db.pkl")

THRESHOLD = 0.40
MODEL_NAME = "buffalo_l"

# Format foto yang dibaca
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]

# ============================================================
# KONFIGURASI LAB 4 - LIVENESS / ANTI-SPOOFING
# ============================================================
# Dibuat cukup longgar agar wajah asli tidak gampang dianggap spoof.
# Untuk tes foto HP, pegang HP diam beberapa detik dan jangan masukkan wajah asli ke kamera.
LIVENESS_FRAMES = 10
LIVENESS_MIN_MOVEMENT = 2.5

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
# 6. FUNGSI LAB 4 - MOTION CONSISTENCY
# ============================================================
def get_face_center(face):
    """
    Mengambil titik tengah wajah dari bounding box.
    Titik ini dipakai untuk mengecek apakah wajah bergerak atau diam.
    """
    x1, y1, x2, y2 = [int(v) for v in face.bbox]

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return center_x, center_y


def check_liveness_motion(motion_history):
    """
    Mengecek liveness berdasarkan gerakan wajah.
    Jika wajah memiliki sedikit gerakan alami, dianggap LIVE.
    Jika terlalu diam, dianggap SPOOF/PHOTO.
    """
    if len(motion_history) < LIVENESS_FRAMES:
        return False, "CHECKING"

    points = np.array(motion_history)

    movement_x = np.std(points[:, 0])
    movement_y = np.std(points[:, 1])
    total_movement = movement_x + movement_y

    print(f"Movement: {total_movement:.2f}")

    if total_movement < LIVENESS_MIN_MOVEMENT:
        return False, "SPOOF"

    return True, "LIVE"


def get_largest_face(faces):
    """
    Mengambil hanya wajah terbesar.
    Ini penting supaya sistem tidak bingung kalau ada wajah asli dan foto HP bersamaan.
    """
    return max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )


# ============================================================
# 7. PENGENALAN LIVE WEBCAM + LAB 4 LIVENESS
# ============================================================
def live_recognition(db):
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
    print("Lab 4 aktif: Motion Consistency Liveness Detection.")
    print("PENTING:")
    print("- Tes wajah asli: wajah asli saja di kamera, gerakkan sedikit pelan.")
    print("- Tes foto HP: jangan masukkan wajah asli ke kamera, pegang HP diam 3-5 detik.")

    frame_count = 0
    process_every = 3

    last_detections = []
    motion_history = deque(maxlen=LIVENESS_FRAMES)

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Tidak dapat membuka webcam.")
            break

        frame_count += 1

        if frame_count % process_every == 0:
            faces = app.get(frame)
            last_detections = []

            if len(faces) == 0:
                motion_history.clear()

            else:
                # HANYA proses 1 wajah terbesar
                face = get_largest_face(faces)

                x1, y1, x2, y2 = [int(v) for v in face.bbox]

                center = get_face_center(face)
                motion_history.append(center)

                is_live, live_status = check_liveness_motion(motion_history)

                name, sim = find_best_match(face.embedding, db)

                if live_status == "CHECKING":
                    label = "CHECKING LIVENESS..."
                    color = (0, 255, 255)

                elif not is_live:
                    label = "SPOOF/PHOTO?"
                    color = (0, 0, 220)

                else:
                    if name == "Unknown":
                        label = f"LIVE - Unknown ({sim:.2f})"
                        color = (0, 0, 220)
                    else:
                        label = f"LIVE - {name} ({sim:.2f})"
                        color = (0, 200, 0)

                last_detections.append((x1, y1, x2, y2, label, color))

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

        cv2.imshow("Face Recognition + Liveness Detection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            print("\nMembangun ulang database...")
            db = build_database()
            motion_history.clear()
            last_detections = []
            print("Database selesai diperbarui.")

    cap.release()
    cv2.destroyAllWindows()


# ============================================================
# 8. MAIN PROGRAM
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
    print("2 - Kamera langsung / webcam + liveness Lab 4")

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