## Práctica 5. Biometría: detección y caracterización de caras

**Autor:** Yousef Ahmed Kassem

En esta práctica se han desarrollado dos prototipos que reaccionan a la información extraída del rostro:

| | Prototipo | Idea | Modelo |
|---|---|---|---|
| **A** | **Mog Index** | Puntúa de 0 a 100 % el atractivo percibido de la cara ("cuánto *moggeas*") | **Entrenado por mí** (regresión sobre MEBeauty) |
| **B** | **Meme Imitation Challenge** | Hay que imitar la cara de un meme; el programa mide el parecido en % | Temática libre (blendshapes de MediaPipe) |

---

### Índice

1. [Contenido del repositorio](#contenido-del-repositorio)
2. [Instalación y ejecución](#instalación-y-ejecución)
3. [Prototipo A · Mog Index](#prototipo-a--mog-index)
4. [Prototipo B · Meme Imitation Challenge](#prototipo-b--meme-imitation-challenge)
5. [Extras realizados](#extras-realizados)
6. [Origen del código](#origen-del-código)

---

### Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `mog_utils.py` | Funciones compartidas: landmarks con MediaPipe, alineación de la cara, rasgos geométricos, HOG y FaceNet |
| `P5_A_entrenamiento_mog_index.ipynb` | Prototipo A: extracción de características, experimento k-fold, modelo final y comparación con `DeepFace.analyze` |
| `P5_A_demo_mog_index.ipynb` | Prototipo A: demo en directo con la webcam |
| `P5_B_meme_challenge.ipynb` | Prototipo B: juego de imitar memes con la webcam |
| `mog_model.joblib` | Modelo final entrenado (FaceNet + rasgos geométricos + SVR) |
| `memes/` | Las 5 imágenes de memes del prototipo B (recortadas, ampliadas y mejoradas) |
| `img/` | GIFs de demostración y gráficas del README |

No se incluyen el dataset MEBeauty (licencia solo para investigación, no redistribuible) ni el modelo `face_landmarker.task` de MediaPipe (se descarga del enlace de abajo).

---

### Instalación y ejecución

Partiendo del *environment* `VC_P5` de la práctica:

```
conda activate VC_P5
pip install numpy pandas matplotlib scipy joblib
pip install "opencv-python==4.12.0.88" mediapipe scikit-learn scikit-image
pip install tensorflow tf-keras deepface
```

1. Descargar [`face_landmarker.task`](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) y dejarlo junto a los cuadernos.
2. **Prototipo A:** ejecutar `P5_A_demo_mog_index.ipynb` (usa el `mog_model.joblib` incluido). Para reentrenar: descargar [MEBeauty](https://github.com/fbplab/MEBeauty-database), descomprimirlo como `MEBeauty-database-main/` y ejecutar `P5_A_entrenamiento_mog_index.ipynb`.
3. **Prototipo B:** ejecutar `P5_B_meme_challenge.ipynb`. Se pueden añadir más memes a la carpeta `memes/`.

---

## Prototipo A · Mog Index

![Demo Mog Index](img/demo_mog_index.gif)

### Idea y escenario de aplicación

En redes sociales, *moggear* a alguien significa "eclipsarle" por aspecto físico. El prototipo convierte esa idea en un filtro de cámara: detecta la cara, calcula un **Mog Index de 0 a 100 %** y reacciona con un nivel (**MOGGED → NORMIE → CHADLITE → GIGACHAD**), el contorno facial coloreado según el nivel y una barra con el porcentaje. Además muestra tres rasgos geométricos típicos del *looksmaxxing* (canthal tilt, fWHR y anchura de mandíbula).

**Escenario:** filtro lúdico para redes sociales o atracción en un evento (fotomatón). No pretende ser una medida objetiva de belleza (ver [limitaciones](#limitaciones)).

### Dataset

**Criterios de selección.** Como el prototipo se usa con webcam y con personas de cualquier origen, el dataset debía cumplir:

- **Diversidad de las caras:** personas de distintos orígenes étnicos, mujeres y hombres y distintas edades, para que el modelo no aprenda solo el ideal de belleza de un grupo.
- **Diversidad de los evaluadores:** la puntuación debe ser la media de muchas personas de distintos orígenes, no de un grupo pequeño y homogéneo.
- **Condiciones reales:** fotos *in-the-wild* (iluminación, pose y expresión variables), parecidas a las de una webcam, en lugar de fotos de estudio.
- **Etiquetas continuas** (puntuación media) para poder plantearlo como regresión.

Por eso se usa **[MEBeauty](https://github.com/fbplab/MEBeauty-database)** (Lebedeva et al., 2022), que cumple los cuatro criterios:

- Fotos *in-the-wild* de mujeres y hombres de **seis grupos**: asiático, negro, caucásico, hispano, indio y de Oriente Medio
- Puntuación media de **1 a 10** de unos **300 evaluadores** de distintos orígenes

Otros datasets habituales en *facial beauty prediction*, como [SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release), tienen más imágenes, pero no cumplen estos criterios: solo contienen caras asiáticas (73 %) y caucásicas, en condiciones de estudio, evaluadas por un grupo homogéneo de 60 personas.

**Adecuación.** Los ficheros de puntuaciones (`train/val/test_2022.txt`) apuntan a imágenes recortadas; se cruzan con las imágenes originales y se usan las tres particiones juntas para el k-fold. Las fotos se reducen a un lado máximo de 1024 px antes de detectar. Resultado: **2509 imágenes**, de las cuales MediaPipe no detecta cara en 4 → **2505 muestras**.

| | asiático | negro | caucásico | hispano | indio | Oriente Medio |
|---|---|---|---|---|---|---|
| Mujeres | 194 | 150 | 546 | 148 | 149 | 145 |
| Hombres | 151 | 146 | 436 | 147 | 149 | 148 |

Puntuación media 6,10 (desviación 1,34, rango 1,0–9,6). El grupo caucásico sigue siendo el mayor (39 %), pero los demás tienen unas 300 imágenes cada uno.

<img src="img/distribucion_etiquetas.png" width="420">

### Pipeline

```
Imagen ──► MediaPipe FaceLandmarker (478 landmarks)
       ──► Alineación: rotación para dejar los ojos en horizontal + recorte cuadrado 160×160 según el contorno facial
       ──► Características:
             · FaceNet (deepface)           128 valores
             · HOG (gris 128×128)          1764 valores
             · Rasgos geométricos             6 valores  (fWHR, canthal tilt, mandíbula, proporción alto/ancho,
                                                          distancia intercantal, asimetría)
       ──► Regresor ──► puntuación 1–10 ──► percentil respecto al dataset = Mog Index 0–100 %
```

- **Regresión y no clasificación:** las etiquetas son medias de muchas puntuaciones, es decir, valores continuos.
- **¿Por qué FaceNet si está entrenado para identidad?** *Transfer learning*: sus *embeddings* resumen la estructura de la cara y el regresor aprende a relacionarlos con la puntuación.
- **Mog Index como percentil:** las predicciones se concentran entre 4 y 8; expresarlas como "mejor que el X % del dataset" aprovecha toda la escala 0–100.
- **Mismo procesado en entrenamiento y en la demo** (funciones de `mog_utils.py`), para que el modelo vea en directo exactamente el mismo tipo de entrada.

### Experimento k-fold

5 folds estratificados por intervalos de puntuación (quintiles), `random_state=4`. Para los SVR se ajustan `C` y `gamma` con *grid search* (validación cruzada interna de 3 folds). Todas las características se normalizan con `StandardScaler`.

| Modelo | Tipo | MAE | RMSE | Pearson r | Entreno (s/fold) | Inferencia (ms/cara) |
|---|---|---|---|---|---|---|
| **FaceNet + Geo + SVR** | clásico | **0,729** | **0,929** | **0,718 ± 0,016** | 2,27 | 0,60 |
| FaceNet + SVR | clásico | 0,734 | 0,936 | 0,713 ± 0,016 | 1,89 | 0,61 |
| FaceNet + KNN (k=11) | clásico | 0,778 | 0,996 | 0,667 ± 0,011 | 0,01 | 0,29 |
| FaceNet + MLP (128-64) | red neuronal | 0,847 | 1,084 | 0,620 ± 0,030 | 2,86 | 0,008 |
| HOG + SVR | clásico | 0,855 | 1,081 | 0,588 ± 0,029 | 28,14 | 6,27 |
| Geo + Ridge | clásico | 1,038 | 1,282 | 0,279 ± 0,041 | 0,01 | 0,004 |

*MAE y RMSE en la escala 1–10. Los tiempos de inferencia son solo del regresor; la extracción de características (MediaPipe + FaceNet) tarda unos 0,7 s por imagen en el portátil sin GPU (2509 imágenes en 1739 s).*

![Resultados k-fold](img/resultados_kfold.png)

**Correlación de cada rasgo geométrico con la puntuación** (Pearson, todas las muestras):

| fWHR | canthal tilt | mandíbula | proporción alto/ancho | distancia intercantal | asimetría |
|---|---|---|---|---|---|
| −0,127 | **+0,219** | **−0,227** | +0,090 | −0,089 | +0,058 |

### Discusión de resultados

**Mejor modelo.** **FaceNet + rasgos geométricos + SVR** obtiene el mejor resultado (r = 0,718, MAE = 0,73 puntos sobre 10) y es el que usa la demo. Como referencia, los autores de MEBeauty publican r ≈ 0,75 y MAE ≈ 0,67 con una DenseNet entrenada de extremo a extremo; con un pipeline mucho más ligero (*embeddings* + SVR, entrenamiento de segundos en CPU) nos quedamos cerca, aunque las particiones no son idénticas y la comparación es solo orientativa.

**Características.**
- Los *embeddings* de FaceNet son claramente lo más informativo: con cualquier regresor superan a HOG.
- **HOG + SVR** (r = 0,59) funciona, pero es el más lento de entrenar (28 s/fold por sus 1764 dimensiones) y de inferir.
- Los **6 rasgos geométricos por sí solos** son débiles (r = 0,28): el atractivo no se reduce a unas pocas proporciones. Aun así, **añadidos a FaceNet mejoran ligeramente** todas las métricas (r 0,713 → 0,718), porque aportan información explícita de forma que el *embedding* no codifica directamente.
- El **canthal tilt** es el rasgo individual más relacionado con una puntuación alta (r = +0,22). La correlación negativa de la mandíbula ancha y del fWHR hay que interpretarla con cuidado: las mujeres reciben de media puntuaciones más altas (6,58 frente a 5,55) y tienen mandíbulas más estrechas, así que el sexo actúa como variable de confusión.

**Clásico vs. red neuronal (extra).**
- **Resultados:** el SVR supera al MLP (0,713 frente a 0,620) con las mismas características. Con solo ~2000 muestras de entrenamiento por fold, la red tiende a sobreajustar (aun con *early stopping* y regularización) y es menos estable entre folds (desviación 0,030 frente a 0,016).
- **Facilidad de uso:** el SVR solo necesita ajustar `C` y `gamma`; el MLP tiene muchos más hiperparámetros (capas, regularización, parada temprana) y su resultado varía más.
- **Velocidad:** el MLP es el más rápido en inferencia (0,008 ms/cara frente a 0,6 ms del SVR), pero en la demo esa diferencia es irrelevante, porque el cuello de botella es FaceNet (~0,5 s por cara en CPU). Por eso la demo calcula la predicción en un hilo en segundo plano y el vídeo sigue fluido.
- **KNN** es una alternativa interesante: casi sin entrenamiento (0,01 s) y r = 0,67.

**Errores y sesgo por grupo** (validación cruzada, mejor modelo):

| Grupo | n | MAE | Pearson r |
|---|---|---|---|
| Asiático | 345 | 0,833 | 0,670 |
| Negro | 296 | 0,736 | 0,590 |
| Caucásico | 979 | 0,693 | 0,690 |
| Hispano | 295 | 0,679 | 0,693 |
| Indio | 298 | 0,774 | 0,749 |
| Oriente Medio | 292 | 0,726 | 0,783 |
| Mujeres | 1331 | 0,730 | 0,681 |
| Hombres | 1174 | 0,728 | 0,627 |

- El error absoluto es parecido en todos los grupos (MAE 0,68–0,83) y la media predicha coincide con la real en cada grupo (diferencias ≤ 0,09), es decir, el modelo **no puntúa sistemáticamente más alto o más bajo a ningún grupo**.
- Donde sí hay diferencias es en la **capacidad de ordenar** dentro de cada grupo: es peor con hombres (r 0,63) y especialmente con **hombres negros (r = 0,32)** y **hombres asiáticos (r = 0,47)**, frente a r = 0,56–0,73 en los grupos de mujeres. El grupo asiático tiene además el MAE más alto (0,83).
- Posibles causas: menos ejemplos por subgrupo (~150 frente a ~500 caucásicos), mayor desacuerdo entre evaluadores en algunos grupos y que FaceNet se entrenó con datos dominados por caras caucásicas.
- El gráfico de dispersión muestra además **regresión a la media**: las caras con puntuaciones extremas (por debajo de 3 o por encima de 8,5) se predicen más cerca de 6. El percentil del Mog Index compensa en parte este efecto en la demo.

### Limitaciones

- El atractivo es **subjetivo**: las etiquetas reflejan la opinión media de un grupo concreto de evaluadores, no una verdad objetiva. Aunque MEBeauty es mucho más diverso que SCUT-FBP5500, el análisis por grupos muestra que el modelo no funciona igual de bien para todos.
- El modelo ha aprendido que las caras más jóvenes reciben mejores puntuaciones (ver [comparación con `DeepFace.analyze`](#comparación-con-deepfaceanalyze)), así que el índice favorece a las personas jóvenes.
- El Mog Index depende de la iluminación, la pose y la expresión (el GIF muestra cómo cambia al girar la cabeza). El índice se suaviza en el tiempo, pero no es estable ante cambios grandes.
- El prototipo tiene **fin lúdico** y no debe usarse para tomar decisiones sobre personas.

---

## Prototipo B · Meme Imitation Challenge

![Demo Meme Challenge](img/demo_meme_challenge.gif)

### Idea y escenario de aplicación

Aparece un meme en la esquina de la pantalla y hay **8 segundos para imitar su cara**. Una barra muestra en directo el porcentaje de parecido con un veredicto ("Eso era el meme?", "Meh...", "Muy cerca", "CLAVADO!"). Al final de cada ronda se muestra y se guarda en `capturas/` tu mejor momento al lado del meme.

**Escenario:** juego para fiestas o eventos, o reto para redes sociales ("¿quién imita mejor el meme?").

Teclas: `n` siguiente meme · `r` repetir · `ESC` salir.

### Memes

Cinco memes con expresiones claramente distintas. Las imágenes originales eran muy pequeñas (≈200 px), así que se prepararon para que MediaPipe detecte bien la cara: eliminación de ruido JPEG, ampliación ×4 con la red de superresolución **EDSR** (OpenCV `dnn_superres`), ligero aumento de contraste (CLAHE) y nitidez, y recorte cuadrado de 640×640 centrado en la cara.

| Archivo | Expresión |
|---|---|
| `asco_mueca.png` | mueca de asco, ceño fruncido |
| `lengua_fuera.png` | lengua fuera, ojos entrecerrados |
| `sorpresa_manos_cabeza.png` | ojos muy abiertos, boca abierta |
| `sonrisa_sobrada.png` | sonrisa ladeada de superioridad |
| `rock_ceja.png` | una ceja levantada |

### Cómo se calcula el parecido

1. Para cada meme se obtienen con MediaPipe los **52 blendshapes** (intensidad 0–1 de cada movimiento facial: `jawOpen`, `browInnerUp`, `mouthSmileLeft`, `eyeSquintRight`…) y la **pose de la cabeza** (pitch, yaw, roll) a partir de la matriz de transformación facial.
2. En directo se calculan los mismos valores para el usuario y se comparan:
   - **Expresión (80 %):** distancia L1 ponderada, teniendo en cuenta solo los blendshapes activos (> 0,1) en el meme o en el usuario, con más peso cuanto más intensos son.
   - **Pose (20 %):** similitud exponencial de los tres ángulos.
3. **Espejo:** el usuario se ve reflejado en la pantalla, así que también se prueba la versión con izquierda/derecha intercambiadas y se toma la mejor.
4. **Escala:** una cara neutra ya se parece bastante a cualquier meme (≈65 % en bruto), por eso la escala se estira linealmente (45 % bruto → 0 %, 90 % bruto → 100 %) para aprovechar toda la barra.
5. El valor se suaviza en el tiempo para que la barra no tiemble.

**Criterios de diseño de la puntuación:** que reaccione al instante, que sea estable (sin saltos bruscos) y que sea justa pero no demasiado exigente, para que el juego siga siendo divertido.

**Limitación conocida:** el blendshape `tongueOut` de MediaPipe apenas reacciona, así que en el meme de la lengua puntúan sobre todo la boca torcida y los ojos.

---

### Extras realizados

1. **Comparativa de modelos clásicos y redes neuronales:** SVR, KNN y Ridge frente a una red MLP, comparando resultados, facilidad de uso y velocidad de inferencia (ver [discusión](#discusión-de-resultados)).
2. **Comparación con `DeepFace.analyze`** (sección siguiente).

#### Comparación con `DeepFace.analyze`

`DeepFace.analyze` no estima el atractivo, así que no se puede comparar directamente con el Mog Index. Se compara en dos aspectos, sobre una **muestra aleatoria de 300 caras** de MEBeauty y con la misma cara alineada que usa el modelo propio (celdas finales de `P5_A_entrenamiento_mog_index.ipynb`):

1. **Sexo y origen:** `analyze` predice ambos y MEBeauty tiene las etiquetas reales, así se puede ver cómo de preciso es un modelo ya entrenado y si funciona igual para todos los grupos.
2. **Edad y emoción frente a la puntuación:** si la edad o la alegría estimadas por `analyze` se relacionan con la puntuación real y con la predicción del modelo propio.

**Acierto de `DeepFace.analyze` por grupo:**

| Origen | n | Acierto sexo | Acierto origen |
|---|---|---|---|
| Asiático | 35 | 0,91 | 0,86 |
| Negro | 35 | 0,83 | 0,74 |
| Caucásico | 126 | 0,97 | 0,89 |
| Hispano | 40 | 0,98 | **0,28** |
| Indio | 29 | 0,79 | 0,59 |
| Oriente Medio | 35 | 0,97 | **0,46** |
| **Total** | **300** | **0,93** | **0,71** |

<img src="img/deepface_analyze.png" width="620">

**Edad y emoción** (Pearson, n = 300):

| | vs. puntuación real | vs. predicción del modelo propio |
|---|---|---|
| Edad estimada | **−0,48** | **−0,52** |
| Probabilidad "happy" | −0,02 (no significativa) | −0,07 (no significativa) |
| *Modelo propio* | *+0,67* | – |

**Conclusiones:**

- **Sexo:** `analyze` acierta el 93 %, pero falla más con caras negras (83 %) e indias (79 %) que con el resto (≥ 91 %).
- **Origen:** solo acierta el 71 %, con grandes diferencias: muy bien con caras caucásicas y asiáticas (86–89 %), pero muy mal con caras **hispanas (28 %, el 40 % se clasifican como caucásicas)** y de **Oriente Medio (46 %)**. Parte del error se debe a que estas categorías se solapan visualmente, pero muestra que **un modelo preentrenado también tiene sesgos** según el grupo. Es justo el tipo de problema que se intenta reducir eligiendo un dataset diverso para el modelo propio.
- **Edad:** la edad estimada es el factor más relacionado con la puntuación (r = −0,48): **las caras más jóvenes reciben mejores puntuaciones**. El modelo propio ha aprendido esa misma relación (r = −0,52 con la edad estimada) sin recibir la edad como entrada: los *embeddings* de FaceNet la codifican. Esto explica una parte importante de sus predicciones y es otra limitación a tener en cuenta (el Mog Index favorece a las caras jóvenes).
- **Emoción:** sonreír no influye en la puntuación (r ≈ 0). Las caras neutras tienen la media más alta (6,29) y las de enfado la más baja (5,65).
- **Velocidad:** `analyze` tarda unos **1,0 s por cara** en CPU porque ejecuta cuatro redes (edad, sexo, origen y emoción). El pipeline propio necesita una sola red (FaceNet) más un regresor de 0,6 ms.
- Con ~30–40 caras por grupo, los aciertos por grupo tienen un margen de error de unos ±15 puntos: indican tendencias, no diferencias exactas.

---

### Origen del código

| Parte | Origen |
|---|---|
| Esquema de detección en directo con `FaceLandmarker` y *callback* (`LIVE_STREAM`) | **PLANTILLA** `VC_P5_mediapipe.ipynb` → **MODIFICADO**: modo imagen añadido, blendshapes y matriz de transformación activados |
| Estructura del experimento k-fold con *embeddings* de deepface | **PLANTILLA** `VC_P5_deepface_kfold.ipynb` → **MODIFICADO**: regresión (SVR, Ridge, KNN, MLP) en lugar de clasificación, métricas MAE/RMSE/Pearson, estratificación por intervalos de puntuación, `detector_backend="skip"` sobre la cara ya alineada |
| Parámetros de HOG | basados en **PLANTILLA** `VC_P5_eigenfaces_handcrafted_kfold.ipynb` |
| Carga y adecuación de MEBeauty, alineación y recorte, rasgos geométricos, Mog Index (percentil), análisis por grupos, comparación con `DeepFace.analyze`, demo A (niveles, hilo en segundo plano), juego B (similitud de blendshapes y pose, espejo, escala, rondas), preparación de los memes | **NUEVO** |

### Referencias

- Lebedeva, I., Guo, Y., Ying, F. (2022). *MEBeauty: a multi-ethnic facial beauty dataset in-the-wild.* [GitHub](https://github.com/fbplab/MEBeauty-database)
- Liang, L. et al. (2018). *SCUT-FBP5500: A Diverse Benchmark Dataset for Multi-Paradigm Facial Beauty Prediction.* ICPR.
- MediaPipe Face Landmarker: <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker>
- deepface: <https://github.com/serengil/deepface>
