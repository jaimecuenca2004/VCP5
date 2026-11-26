# Práctica 5: Biometría Facial y Reconocimiento de Emociones en Tiempo Real
###Jaime Cuenca Relinque y Daniel Hernández Sánchez

## Objetivos y Enfoque del Proyecto

Siguiendo el planteamiento de la práctica, el flujo de trabajo se ha estructurado en tres bloques principales:
1. **Entrenamiento de un modelo biométrico propio:** Adaptación del pipeline de clasificación visto en clase (`VC_P5_eigenfaces_handcrafted_kfold`) al reconocimiento de **7 expresiones faciales** (*angry, disgust, fear, happy, neutral, sad, surprise*).
2. **Prototipo interactivo en tiempo real:** Adaptación del modelo entrenado con **MediaPipe `FaceLandmarker`** para generar filtros visuales y sistemas de partículas reactivos según la emoción detectada en vivo.
3. **Estudio comparativo ampliado:** Comparativa de rendimiento, precisión y tiempos de inferencia entre el modelo clásico seleccionado (**HOG + SVM**), una **Red Neuronal Convolucional (CNN)** entrenada desde cero y el modelo preentrenado **`DeepFace.analyze`**.

## Arquitectura y Desarrollo del Código

El notebook principal está organizado en **6 celdas secuenciales**:

### 1. Librerías y Extractores de Características
Se reutiliza y adapta la base de descriptores locales de la práctica:
* **LBP (*Local Binary Patterns*):** Divide el rostro en una rejilla de celdas y extrae histogramas uniformes para capturar texturas y microarrugas faciales.
* **HOG (*Histogram of Oriented Gradients*):** Calcula la orientación de los gradientes en cada celda para capturar la geometría y contornos clave de la expresión ( de las cejas, ojos y boca).
* **Optimización y Normalización:** Las funciones `GetPredictions` y `GetPredictionsandProbs` escalan los datos al rango $[0, 1]$ mediante `MinMaxScaler` y ajustan automáticamente los hiperparámetros (`C` y `gamma`) de una **SVM con kernel RBF** mediante validación cruzada, activando `class_weight='balanced'` para compensar desequilibrios entre clases.

### 2. Carga y Exploración del Dataset
* Se utiliza un conjunto de imágenes de expresiones faciales organizado por carpetas (`datasetemocionesdistintos/train`), limitando la carga a un máximo de **500 muestras por clase** (`LoadDataset`) para mantener el equilibrio del conjunto (~7178 imágenes en total).
* Imitando el modelo que vimos en calse, cada imagen se convierte a escala de grises, se normaliza a **48×48 píxeles** y se aplana en un vector de **2.304 características**, generando además una cuadrícula visual con 3 muestras aleatorias por emoción, para vver que todo es correcto.

### 3. Validación Cruzada y Comparativa de Modelos Clásicos (Celda 3)
Se diseña un experimento con **5-Fold Cross-Validation estratificado (`StratifiedKFold`)** evaluando 6 esquemas distintos mediante *Precision* y *Recall* ponderados:
1. **Píxeles + KNN ($k=5$):** Clasificación base directamente sobre los 2.304 píxeles en bruto.
2. **PCA (95% varianza) + KNN:** Reducción de píxeles al quedarse con solo con los pixeles que explican el 95% de la cara antes de aplicar vecinos más cercanos.
3. **PCA (95% varianza) + SVM:** Reducción de píxeles al quedarse con solo con los pixeles que explican el 95% de la cara antes de aplicar Fronteras no lineales sobre las componentes principales.
4. **HOG + SVM (rejilla 6×6):** Descriptor de bordes y formas con celdas de $8\times8$ píxeles.
5. **LBP + SVM (rejilla 4×4):** Descriptor de textura con celdas de $16\times16$ píxeles .
6. **Ensemble / Stacking:** Clasificador de segundo nivel que combina mediante `np.hstack` las probabilidades predichas por `PCA+SVM`, `HOG+SVM` y `LBP+SVM`.

### 4. Entrenamiento Final y Exportación del Modelo (Celda 4)
* **Transición de validación a producción (80/20 $\rightarrow$ 100%):** Durante la fase experimental anterior (*5-Fold Cross-Validation*), el conjunto de datos se dividía en particiones del **80% para entrenamiento y 20% para validación** en cada iteración con el fin de evaluar objetivamente qué descriptor y clasificador generalizaban mejor sin sobreajuste. Una vez comprobado que **HOG + SVM** ofrece el mejor equilibrio entre precisión y velocidad de inferencia, se descartan las particiones de prueba y se entrena el modelo definitivo utilizando el **100% de las muestras disponibles** para maximizar su capacidad de aprendizaje antes de llevarlo a tiempo real.
* **Ajuste y serialización:** Se realiza una búsqueda exhaustiva de hiperparámetros (`GridSearchCV` sobre `C` y `gamma`) activando `probability=True` y `class_weight='balanced'`. Finalmente, el normalizador (`MinMaxScaler`), el clasificador entrenado (`SVC`), las etiquetas y las dimensiones de la rejilla ($6\times6$, $48\times48$) se empaquetan mediante `joblib` en el archivo **`modelo_emociones_hog.pkl`**.

### 5. Prototipo 1: Filtro Biométrico Reactivo en Tiempo Real (Celda 5)
Aplicación interactiva sobre webcam (`OpenCV`) que combina visión geométrica y aprendizaje automático:
* **Detección facial con MediaPipe:** Utiliza `FaceLandmarker` en modo `LIVE_STREAM` para localizar **478 landmarks faciales** (468 de la malla facial + 10 de los iris) y extraer los *blendshapes* musculares en tiempo real.
* **Inferencia híbrida:** Recorta el rostro aplicando un margen superior del 22% (para conservar la frente igual que en el dataset de entrenamiento), extrae el vector HOG de $48\times48$ y obtiene las probabilidades de nuestro modelo `.pkl`. Estas se estabilizan fusionándolas con los *blendshapes* geométricos de MediaPipe (sonrisa, ceño fruncido, apertura mandibular, etc.).
* **Respuesta visual dinámica:**
  * Proyecta **7 efectos y sistemas de partículas distintos** según la emoción ganadora (lluvia en *triste*, llamas en *enfado*, confeti en *feliz*, ondas expansivas en *sorpresa*, efecto linterna y rayos en *miedo*, burbujas en *asco* y escáner láser en *neutral*).
  * Colorea los landmarks del rostro según la emoción y superpone un **panel HUD** con las barras de probabilidad en directo de las 7 clases. Se cierra pulsando `Esc`.

### 6. Comparativa Ampliada: Clásico vs. CNN vs. DeepFace (Celda 6)
Sobre una partición común `80/20` (`train_test_split` estratificado), se comparan tres paradigmas distintos midiendo **Accuracy, Precision, Recall, Tiempo de entrenamiento (s) y Tiempo de inferencia (ms/imagen)**:
* **Clásico (`HOG + SVM`):** Muy ligero, rápido de entrenar y con inferencia prácticamente instantánea (< 1 ms/img), ideal para tiempo real en CPU.
* **Red Neuronal Convolucional (`CNN` propia en Keras/TensorFlow):** Arquitectura secuencial de 3 bloques convolucionales (`Conv2D` + `BatchNormalization` + `MaxPooling2D` + `Dropout`) entrenada durante 20 épocas sobre las imágenes normalizadas de $48\times48$.
* **Deep Learning Preentrenado (`DeepFace.analyze`):** Evaluado sobre un subconjunto de 150 imágenes de test (`enforce_detection=False`), permitiendo contrastar la precisión de modelos profundos preentrenados frente a su mayor coste computacional por fotograma.

---

## 🛠️ Requisitos e Instalación

Para reproducir el entorno de ejecución (`Python 3.11+`):

```bash
conda create --name VC_P5 python=3.11.5
conda activate VC_P5

pip install numpy pandas matplotlib opencv-python==4.12.0.88
pip install scikit-learn scikit-image joblib
pip install mediapipe tensorflow tf-keras deepface
