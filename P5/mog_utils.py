# Utilidades compartidas para la Práctica 5 (Mog Index y Meme Challenge)
# Detección de landmarks con MediaPipe FaceLandmarker (mismo modelo que VC_P5_mediapipe.ipynb)

import math
import numpy as np
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Índices de la malla de 468 puntos de MediaPipe
R_EYE_OUT, R_EYE_IN = 33, 133      # ojo derecho del sujeto (izquierda en la imagen)
L_EYE_OUT, L_EYE_IN = 263, 362     # ojo izquierdo del sujeto
CHEEK_R, CHEEK_L = 234, 454        # anchura bicigomática
JAW_R, JAW_L = 172, 397            # ángulos mandibulares (aprox.)
BROW_R, BROW_L = 105, 334
FOREHEAD, CHIN = 10, 152
UPPER_LIP = 0
NOSE_BRIDGE = 168
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
             378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
             162, 21, 54, 103, 67, 109]
SYM_PAIRS = [(R_EYE_OUT, L_EYE_OUT), (R_EYE_IN, L_EYE_IN), (61, 291),
             (CHEEK_R, CHEEK_L), (JAW_R, JAW_L), (BROW_R, BROW_L)]


def create_landmarker(model_path="face_landmarker.task", mode="image", num_faces=1,
                      blendshapes=False, matrices=False, callback=None):
    """Crea un FaceLandmarker en modo 'image' o 'live'."""
    kwargs = dict(
        base_options=BaseOptions(model_asset_path=model_path),
        num_faces=num_faces,
        output_face_blendshapes=blendshapes,
        output_facial_transformation_matrixes=matrices,
    )
    if mode == "live":
        kwargs["running_mode"] = VisionRunningMode.LIVE_STREAM
        kwargs["result_callback"] = callback
    else:
        kwargs["running_mode"] = VisionRunningMode.IMAGE
    return FaceLandmarker.create_from_options(FaceLandmarkerOptions(**kwargs))


def to_mp_image(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def landmarks_to_px(face_landmarks, w, h):
    """Lista de NormalizedLandmark -> array (N,2) en píxeles."""
    return np.array([[lm.x * w, lm.y * h] for lm in face_landmarks], dtype=np.float32)


def eye_centers(pts):
    r = (pts[R_EYE_OUT] + pts[R_EYE_IN]) / 2
    l = (pts[L_EYE_OUT] + pts[L_EYE_IN]) / 2
    return r, l


def align_face(img, pts, size=160, margin=0.15):
    """Rota la imagen para dejar los ojos en horizontal y recorta la cara
    según el contorno facial (FACE_OVAL). Devuelve (recorte, landmarks alineados)."""
    r, l = eye_centers(pts)
    angle = math.degrees(math.atan2(l[1] - r[1], l[0] - r[0]))
    center = (float((r[0] + l[0]) / 2), float((r[1] + l[1]) / 2))
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    h, w = img.shape[:2]
    rot = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    pts_rot = (np.hstack([pts, np.ones((len(pts), 1), np.float32)]) @ M.T).astype(np.float32)

    oval = pts_rot[FACE_OVAL]
    x0, y0 = oval.min(axis=0)
    x1, y1 = oval.max(axis=0)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    # Relleno por si el recorte se sale de la imagen
    pad = max(0, -x0, -y0, x0 + s - w, y0 + s - h)
    if pad > 0:
        rot = cv2.copyMakeBorder(rot, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad
        y0 += pad
    crop = rot[y0:y0 + s, x0:x0 + s]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    pts_crop = (pts_rot + pad - np.array([x0, y0], np.float32)) * (size / s)
    return crop, pts_crop


def _dist(pts, a, b):
    return float(np.linalg.norm(pts[a] - pts[b]))


def geometric_features(pts_aligned):
    """Rasgos geométricos del 'looksmaxxing' calculados con landmarks alineados
    (ojos en horizontal). Devuelve un dict con valores adimensionales."""
    p = pts_aligned
    face_w = _dist(p, CHEEK_R, CHEEK_L)
    brow_mid = (p[BROW_R] + p[BROW_L]) / 2
    upper_h = float(np.linalg.norm(brow_mid - p[UPPER_LIP]))

    # Canthal tilt: ángulo de la línea canto interno -> externo (positivo = externo más alto)
    def tilt(inner, outer):
        dx = abs(p[outer][0] - p[inner][0])
        dy = p[inner][1] - p[outer][1]   # eje y hacia abajo
        return math.degrees(math.atan2(dy, dx))
    canthal = (tilt(R_EYE_IN, R_EYE_OUT) + tilt(L_EYE_IN, L_EYE_OUT)) / 2

    # Asimetría: diferencia de distancias a la línea media vertical
    mid_x = (p[NOSE_BRIDGE][0] + p[CHIN][0]) / 2
    asym = np.mean([abs((mid_x - p[a][0]) - (p[b][0] - mid_x)) for a, b in SYM_PAIRS]) / face_w

    return {
        "fwhr": face_w / max(upper_h, 1e-6),                      # facial width-to-height ratio
        "canthal_tilt": canthal,                                  # grados
        "jaw_ratio": _dist(p, JAW_R, JAW_L) / face_w,             # anchura mandíbula / pómulos
        "face_ratio": _dist(p, FOREHEAD, CHIN) / face_w,          # alto / ancho
        "eye_spacing": _dist(p, R_EYE_IN, L_EYE_IN) / face_w,     # distancia intercantal
        "asymmetry": float(asym),
    }


GEO_KEYS = ["fwhr", "canthal_tilt", "jaw_ratio", "face_ratio", "eye_spacing", "asymmetry"]


def geo_vector(pts_aligned):
    g = geometric_features(pts_aligned)
    return np.array([g[k] for k in GEO_KEYS], dtype=np.float32)


def hog_vector(crop):
    """HOG sobre la cara alineada en gris 128x128 (como en VC_P5_eigenfaces_handcrafted_kfold)."""
    from skimage.feature import hog
    gray = cv2.cvtColor(cv2.resize(crop, (128, 128)), cv2.COLOR_BGR2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), feature_vector=True).astype(np.float32)


def facenet_vector(crop):
    """Embedding FaceNet (128) con deepface. La cara ya viene recortada -> detector 'skip'."""
    from deepface import DeepFace
    objs = DeepFace.represent(img_path=crop, model_name="Facenet",
                              detector_backend="skip", enforce_detection=False)
    return np.array(objs[0]["embedding"], dtype=np.float32)


def build_features(kind, crop, pts_crop, cache=None):
    """Compone el vector de características según el tipo elegido en el entrenamiento.
    kind: 'facenet', 'hog', 'geo', 'facenet+geo'"""
    parts = []
    for k in kind.split("+"):
        if cache is not None and k in cache:
            parts.append(cache[k])
            continue
        if k == "facenet":
            v = facenet_vector(crop)
        elif k == "hog":
            v = hog_vector(crop)
        elif k == "geo":
            v = geo_vector(pts_crop)
        else:
            raise ValueError("Tipo de característica desconocido: " + k)
        parts.append(v)
    return np.concatenate(parts)


def score_to_index(score, sorted_labels):
    """Convierte la puntuación predicha (1-5) en Mog Index 0-100 como percentil
    respecto a las etiquetas del dataset de entrenamiento."""
    pos = np.searchsorted(sorted_labels, score, side="right")
    return float(np.clip(100.0 * pos / len(sorted_labels), 0, 100))
