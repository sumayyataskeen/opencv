# app.py
"""
Combined attractive Streamlit app that uses the user's uploaded scripts' logic.
- Sidebar dashboard menu
- Car detection on video (upload car cascade if you don't have one)
- Face & eye detection (camera snapshot or uploaded image)
- Face-only detection (uploaded image)
- Video frame viewer (slider to jump to frames)
Notes:
- This adapts the original scripts to Streamlit (no blocking OpenCV GUI windows).
- Uses cv2.data.haarcascades for face & eye cascades p
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
from datetime import datetime

st.set_page_config(page_title="CV Dashboard — Combined", layout="wide", initial_sidebar_state="expanded")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #f8fbff 0%, #ffffff 100%); }
    .title { font-size:30px; font-weight:600; color:#0f172a; }
    .subtitle { color:#334155; }
    .card { border-radius:12px; padding:12px; background:linear-gradient(180deg,#ffffff,#f1f5f9); box-shadow: 0 6px 18px rgba(16,24,40,0.06); }
    .small { font-size:12px; color:#64748b; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Utility helpers (adapted from uploaded files) ----------
def load_cascade_from_path(path: str):
    """Load a cascade from a given path (full path) and return CascadeClassifier or None."""
    clf = cv2.CascadeClassifier(str(path))
    if clf is None or clf.empty():
        return None
    return clf

def try_load_builtin_cascade(filename: str):
    """Try loading cascade from cv2.data.haarcascades"""
    try_path = cv2.data.haarcascades + filename
    return load_cascade_from_path(try_path)

def detect_faces_eyes_on_image_bgr(img_bgr, face_cascade, eye_cascade=None):
    """Return image with rectangles drawn (same detection logic as your files)."""
    out = img_bgr.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    for (x, y, w, h) in faces:
        cv2.rectangle(out, (x, y), (x + w, y + h), (127, 0, 255), 2)  # matches colors in your images
        if eye_cascade is not None:
            roi_gray = gray[y:y + h, x:x + w]
            roi_color = out[y:y + h, x:x + w]
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 2)
    return out, faces

def detect_cars_in_frame_bgr(frame_bgr, car_cascade):
    """Detect cars in a single BGR frame (matches your car_detection.py settings)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE)
    out = frame_bgr.copy()
    for (x, y, w, h) in cars:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)
    return out, cars

def write_video_from_frames(frames, out_path, fps=20.0):
    if not frames:
        raise ValueError("No frames to write.")
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for f in frames:
        if f.dtype != np.uint8:
            f = (255 * np.clip(f, 0, 1)).astype(np.uint8)
        if len(f.shape) == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        writer.write(f)
    writer.release()

# ---------- Load default OpenCV cascades (face & eyes) like your files ----------
face_cascade = try_load_builtin_cascade("haarcascade_frontalface_default.xml")
eye_cascade = try_load_builtin_cascade("haarcascade_eye.xml")

# If cascades failed to load, notify user
if face_cascade is None or face_cascade.empty():
    st.warning("Warning: could not load face cascade from OpenCV. Face detection will not work until cascade is provided.")
if eye_cascade is None or eye_cascade.empty():
    st.warning("Warning: could not load eye cascade from OpenCV. Eye detection may be limited.")

# ---------- Sidebar (Dashboard-style menu + cascade upload) ----------
st.sidebar.markdown("## 🔧 Tools & Settings")
st.sidebar.caption("Select a tool from the menu below")

menu = st.sidebar.radio(
    "Tools",
    ("Home", "Car detection (video)", "Face & Eye detection (camera or image)", "Face detection (image)", "Video frame viewer"),
    index=1,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Cascades (optional)")
st.sidebar.markdown("If you have a `haarcascade_car.xml`, upload it here to enable car detection.")
uploaded_car_cascade = st.sidebar.file_uploader("Upload car cascade (.xml)", type=["xml"])

car_cascade = None
if uploaded_car_cascade is not None:
    # save to temp file then load
    t = tempfile.NamedTemporaryFile(delete=False, suffix=".xml")
    t.write(uploaded_car_cascade.getvalue())
    t.flush()
    t.close()
    car_cascade = load_cascade_from_path(t.name)
    if car_cascade is None or car_cascade.empty():
        st.sidebar.error("Uploaded car cascade failed to load. Try a different file.")
    else:
        st.sidebar.success("Car cascade loaded.")

if car_cascade is None:
    # try common filename (like your original code attempted)
    car_cascade = load_cascade_from_path("haarcascade_car.xml")  # local file fallback (unlikely to exist)
    if car_cascade is None or car_cascade.empty():
        car_cascade = None  # ensure None

st.sidebar.markdown("---")

# ---------- Page Header ----------
if menu == "Home":
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("<div class='title'>📷 CV Dashboard — Combined</div>", unsafe_allow_html=True)
        st.markdown("<div class='subtitle'>Face & eye detection, car detection, and video utilities — all in one attractive dashboard.</div>", unsafe_allow_html=True)
        st.markdown(
            """
            - Uses **OpenCV Haar cascades**  
            - Car detection requires a car cascade XML (upload in sidebar).  
            - Face & eye detection uses the default OpenCV cascades.
            """
        )
        st.markdown("### Quick start")
        st.markdown("1. Choose a tool from the left menu.  2. Upload an image/video or take a camera snapshot.  3. Click **Process**.")
    with col2:
        st.image("https://upload.wikimedia.org/wikipedia/commons/6/63/OpenCV_Logo_with_text_svg_version.svg", width=160)

    st.markdown("---")
    st.markdown("<div class='card'><b>Recent actions</b></div>", unsafe_allow_html=True)
    st.info("Ready — select 'Car detection (video)' to process a video or 'Face & Eye detection' to try camera snapshot.")
    
# ---------- Car detection ----------
elif menu == "Car detection (video)":
    st.markdown("<div class='title'>🚗 Car detection (video)</div>", unsafe_allow_html=True)
    st.markdown("Upload a video (mp4, avi, mov). If you didn't upload a car cascade in the sidebar, upload it here. The app will process frames using the same cascade parameters as your script and produce a processed MP4.")

    uploaded_video = st.file_uploader("Upload video for car detection", type=["mp4", "avi", "mov"])
    if uploaded_video is None:
        st.info("No video uploaded yet — please upload a video to get started.")
    else:
        # save video to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix)
        tfile.write(uploaded_video.getvalue())
        tfile.flush()
        tfile.close()
        input_video_path = tfile.name

        # Ensure car cascade available
        if car_cascade is None:
            st.error("No car cascade found. Upload 'haarcascade_car.xml' in the sidebar or below to enable car detection.")
            extra = st.file_uploader("Upload car cascade here (alternative)", type=["xml"])
            if extra:
                tx = tempfile.NamedTemporaryFile(delete=False, suffix=".xml")
                tx.write(extra.getvalue())
                tx.flush()
                tx.close()
                car_cascade = load_cascade_from_path(tx.name)
                if car_cascade is None:
                    st.error("Uploaded cascade couldn't be loaded.")
        if car_cascade is None:
            st.stop()

        start = st.button("▶ Start car detection")
        if start:
            st.info("Processing video — this may take time depending on video length.")
            cap = cv2.VideoCapture(input_video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None

            frames_processed = []
            pbar = st.progress(0)
            i = 0
            last_print = datetime.now()
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                out_frame, cars = detect_cars_in_frame_bgr(frame, car_cascade)
                frames_processed.append(out_frame)
                i += 1
                if total:
                    pbar.progress(min(100, int(i / total * 100)))
            cap.release()
            pbar.progress(100)

            if not frames_processed:
                st.error("No frames read from the video — check the file.")
            else:
                out_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                out_temp.close()
                try:
                    write_video_from_frames(frames_processed, out_temp.name, fps=fps)
                    st.success("Processing complete — play/download below.")
                    st.video(out_temp.name)
                    with open(out_temp.name, "rb") as f:
                        st.download_button("Download processed video", data=f, file_name="car_detection_result.mp4", mime="video/mp4")
                except Exception as e:
                    st.error(f"Failed to write output video: {e}")

# ---------- Face & Eye detection (camera snapshot or uploaded image) ----------
elif menu == "Face & Eye detection (camera or image)":
    st.markdown("<div class='title'>🙂 Face & Eye detection</div>", unsafe_allow_html=True)
    st.markdown("Take a camera snapshot (one shot) or upload an image. Detection parameters are the same as in your original scripts.")

    c1, c2 = st.columns(2)
    with c1:
        cam_snapshot = st.camera_input("Take a snapshot (camera input)")
        if cam_snapshot is not None:
            # read into cv2 image
            bytes_data = cam_snapshot.getvalue()
            arr = np.asarray(bytearray(bytes_data), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                st.error("Couldn't read the camera snapshot.")
            elif face_cascade is None:
                st.error("Face cascade not loaded; cannot detect faces.")
            else:
                processed_img, faces = detect_faces_eyes_on_image_bgr(img, face_cascade, eye_cascade)
                st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), caption=f"Detected {len(faces)} face(s) (camera snapshot)", use_column_width=True)

    with c2:
        uploaded_img = st.file_uploader("Or upload an image", type=["png", "jpg", "jpeg"])
        if uploaded_img is not None:
            data = uploaded_img.read()
            arr = np.asarray(bytearray(data), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                st.error("Couldn't read uploaded image.")
            elif face_cascade is None:
                st.error("Face cascade not loaded; cannot detect faces.")
            else:
                processed_img, faces = detect_faces_eyes_on_image_bgr(img, face_cascade, eye_cascade)
                st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), caption=f"Detected {len(faces)} face(s) (uploaded image)", use_column_width=True)

    st.markdown("---")
    st.caption("Note: This uses a single snapshot from the camera. For live streaming detection, ask for a streamlit-webrtc variant.")

# ---------- Face detection (image) ----------
elif menu == "Face detection (image)":
    st.markdown("<div class='title'>🧑 Face detection (image)</div>", unsafe_allow_html=True)
    st.markdown("Upload an image and the app will detect faces (same behavior and boxes/colors as your face_detection script).")

    uploaded_img_fd = st.file_uploader("Upload image for face detection", type=["png", "jpg", "jpeg"])
    if uploaded_img_fd is None:
        st.info("Upload an image to detect faces.")
    else:
        arr = np.asarray(bytearray(uploaded_img_fd.read()), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            st.error("Couldn't load the image.")
        elif face_cascade is None:
            st.error("Face cascade unavailable. The app cannot detect faces.")
        else:
            processed, faces = detect_faces_eyes_on_image_bgr(img, face_cascade, eye_cascade=None)
            st.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), caption=f"Detected {len(faces)} face(s)", use_column_width=True)

# ---------- Video frame viewer ----------
elif menu == "Video frame viewer":
    st.markdown("<div class='title'>🎞️ Video frame viewer</div>", unsafe_allow_html=True)
    st.markdown("Upload a video and use the slider to jump to a particular frame. Useful for debugging and checking frames (similar to video_frame.py).")

    uploaded_v = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])
    if uploaded_v is None:
        st.info("Please upload a video to view frames.")
    else:
        tmp_video = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_v.name).suffix)
        tmp_video.write(uploaded_v.getvalue())
        tmp_video.flush()
        tmp_video.close()
        cap = cv2.VideoCapture(tmp_video.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        if total is None or total <= 0:
            st.error("Could not determine the number of frames for this video.")
        else:
            st.write(f"Total frames: {total} • FPS: {fps if not np.isnan(fps) else 'unknown'}")
            idx = st.slider("Choose frame index", min_value=0, max_value=max(0, total - 1), value=0, step=1)
            cap = cv2.VideoCapture(tmp_video.name)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                st.error("Couldn't read the frame. Try another index.")
            else:
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"Frame {idx}", use_column_width=True)



