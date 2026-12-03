# Visão computacional do Naíkan
#
# A câmera do Raspberry Pi fornece os quadros ao Face Landmarker do MediaPipe.
# A calibração em sete etapas registra referências individuais de abertura dos
# olhos, piscadas, posição da cabeça e direção do olhar.
#
# Durante o monitoramento, a pontuação de atenção cai quando aumenta o tempo
# de olhar fora da área calibrada. A fadiga ocular combina piscadas lentas, fechamentos e PERCLOS
# (proporção do tempo com os olhos fechados). A confiança visual usa a presença
# do rosto e a qualidade da calibração.
#
# O modelo é carregado de modelos/face_landmarker.task. Na sessão integrada,
# visao_wrapper.py acompanha as etapas pelo texto desenhado e encaminha os
# dados do CSV ao Naíkan. Mantenha SAVE_CSV ativo ao usar essa integração.

from picamera2 import Picamera2

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import cv2
import numpy as np

import time
import math
import csv

from collections import deque
from datetime import datetime


# Configurações gerais

MODEL_PATH = "modelos/face_landmarker.task"

WIDTH = 640
HEIGHT = 480

# Limita o tempo atribuído a cada quadro para que uma pausa na captura
# não pese inteira nas janelas de análise.
MAX_DT = 0.20


# Interface

# Desative para processar os quadros sem abrir a janela de vídeo.
SHOW_WINDOW = True

# Mostra os pontos dos olhos na imagem para ajudar a conferir o rastreamento.
DRAW_EYE_LANDMARKS = True

WINDOW_NAME = "TCC - Visao V2.13"


# Janelas temporais

PERCLOS_WINDOW_SECONDS = 60.0
FATIGUE_WINDOW_SECONDS = 20.0
ATTENTION_WINDOW_SECONDS = 60.0
SLOW_BLINK_WINDOW_SECONDS = 60.0

# A janela mais curta faz as piscadas recentes pesarem na fadiga
# e limita por quanto tempo esse efeito permanece.
BLINK_DROWSINESS_WINDOW_SECONDS = 30.0


# Calibração

CAL_STABLE_SECONDS = 3.0

CAL_OPEN_RESET_SECONDS = 1.5

CAL_CLOSED_SECONDS = 2.0

CAL_HEAD_STABLE_YAW = 10.0
CAL_HEAD_STABLE_PITCH = 10.0

CAL_GAZE_DOWN_MIN_CHANGE = 0.05
CAL_HEAD_DOWN_MIN_CHANGE = 8.0


# Piscadas e fechamentos

MIN_BLINK_DURATION = 0.08

DEFAULT_SLOW_BLINK_THRESHOLD = 0.35

PROLONGED_CLOSURE_SECONDS = 0.80

SUSTAINED_CLOSURE_SECONDS = 3.0


# Confirmação temporal

# Tempo mínimo de evidência de fechamento antes de mudar para CLOSED.
CLOSE_CONFIRM_SECONDS = 0.10

# Tempo mínimo de evidência de reabertura antes de voltar a OPEN.
OPEN_CONFIRM_SECONDS = 0.08


# Classificação de fechamento

# Pesos do score de fechamento
CLOSURE_EAR_WEIGHT = 0.45
CLOSURE_BLINK_WEIGHT = 0.55


# Score mínimo para começar a considerar fechamento
CLOSE_SCORE_THRESHOLD = 0.58

# Score abaixo disso ajuda a confirmar reabertura
OPEN_SCORE_THRESHOLD = 0.35


# Evidências individuais fortes
STRONG_EAR_CLOSURE = 0.65
STRONG_BLINK_CLOSURE = 0.62


# O padrão fechado deve ser suficientemente plausível
# comparado aos padrões abertos calibrados.
CLOSED_DISTANCE_MARGIN = 1.00

# Margem mais folgada, usada apenas quando há
# evidência individual forte de fechamento.
STRONG_DISTANCE_MARGIN = 1.30

# Limiares de evidência forte de fechamento. A confirmação também
# considera o padrão aberto mais próximo e o movimento da pálpebra.
VERY_STRONG_CLOSE_SCORE = 0.82
VERY_STRONG_EAR_CLOSURE = 0.80
VERY_STRONG_BLINK_CLOSURE = 0.78


# Suavização

# A média exponencial suaviza o EAR e o blendshape de piscada.
# Valores menores dão mais peso aos quadros anteriores.
EMA_ALPHA = 0.5


# Movimento das pálpebras pelos pontos faciais
# O movimento é normalizado pela abertura estável recente do olho.
# Assim funciona tanto olhando para frente quanto olhando para baixo.
APERTURE_EMA_ALPHA = 0.55
APERTURE_BASELINE_ALPHA = 0.08

# Velocidade relativa (fração da abertura de referência por segundo).
# Valores negativos = fechando; positivos = abrindo.
EYELID_CLOSING_VELOCITY = -0.45
EYELID_OPENING_VELOCITY = 0.45

# Queda mínima relativa da abertura para considerar que houve
# movimento real de fechamento, evitando ruído dos landmarks.
EYELID_MIN_DROP_RATIO = 0.12

# Recuperação mínima da queda para reconhecer o retorno da pálpebra.
EYELID_MIN_RECOVERY_RATIO = 0.65

# Um ciclo muito longo provavelmente é mudança de postura
# (ex.: olhar para baixo) ou fechamento sustentado, não uma piscada.
EYELID_MOTION_MAX_CYCLE_SECONDS = 1.60

# Depois que a pálpebra desce e volta a subir, o movimento reforça
# por alguns instantes a evidência de olho aberto.
MOTION_OPEN_EVIDENCE_SECONDS = 0.55
MOTION_OPEN_DISTANCE_MARGIN = 1.35

# A v2.11 permite reabrir quando a medida atual está bem mais próxima
# de um padrão aberto da pessoa do que do padrão fechado.
CONTEXT_OPEN_DISTANCE_RATIO = 0.70

# Separação mínima para usar a referência com a cabeça baixa na v2.13.
HEADDOWN_MIN_SEPARATION = 0.22
HEADDOWN_OVERRIDE_CLOSE_SCORE = 0.82
HEADDOWN_OVERRIDE_DISTANCE_RATIO = 1.35

# Critérios introduzidos na v2.12 para distinguir olhar baixo de fechamento.
MOTION_CLOSE_MIN_DROP_RATIO = 0.20
MOTION_CLOSE_SCORE_MIN = 0.58
DOWN_CLOSED_STRONG_RATIO = 0.55
DOWN_OPEN_EAR_MARGIN = 0.04
DOWN_OPEN_BLINK_MARGIN = 0.08
DOWN_AMBIGUOUS_PATTERN_DISTANCE = 0.18


# Atenção e direção do olhar

GAZE_HORIZONTAL_THRESHOLD = 0.13

HEAD_YAW_EXTERNAL = 25.0

HEAD_YAW_WITH_GAZE = 13.0

EXTERNAL_PROLONGED_SECONDS = 2.0


# CSV

SAVE_CSV = True
CSV_INTERVAL = 0.5

# Casas decimais dos valores numéricos no CSV.
CSV_DECIMALS = 4


# Pontos faciais
LEFT_EYE_EAR = [
    33,
    160,
    158,
    133,
    153,
    144
]

RIGHT_EYE_EAR = [
    362,
    385,
    387,
    263,
    373,
    380
]


LEFT_IRIS = [
    468,
    469,
    470,
    471,
    472
]

RIGHT_IRIS = [
    473,
    474,
    475,
    476,
    477
]


LEFT_EYE_CORNERS = [
    33,
    133
]

RIGHT_EYE_CORNERS = [
    362,
    263
]


LEFT_EYE_VERTICAL = [
    159,
    145
]

RIGHT_EYE_VERTICAL = [
    386,
    374
]


# Conjunto único de índices desenhados na tela.

EYE_DRAW_INDEXES = sorted(
    set(
        LEFT_EYE_EAR
        +
        RIGHT_EYE_EAR
        +
        LEFT_IRIS
        +
        RIGHT_IRIS
        +
        LEFT_EYE_CORNERS
        +
        RIGHT_EYE_CORNERS
        +
        LEFT_EYE_VERTICAL
        +
        RIGHT_EYE_VERTICAL
    )
)


# Funções auxiliares
def clamp(
    value,
    minimum=0.0,
    maximum=1.0
):

    return max(
        minimum,
        min(
            maximum,
            value
        )
    )


def distance(
    a,
    b
):

    return math.sqrt(
        (a[0] - b[0]) ** 2
        +
        (a[1] - b[1]) ** 2
    )


def landmark_xy(
    landmark,
    width,
    height
):

    return np.array(
        [
            landmark.x * width,
            landmark.y * height
        ],
        dtype=np.float64
    )


def angle_delta(
    angle,
    reference
):

    return (
        (
            angle
            -
            reference
            +
            180.0
        )
        % 360.0
    ) - 180.0


# Razão de abertura dos olhos (EAR)

def calculate_ear(
    landmarks,
    indexes,
    width,
    height
):

    p1 = landmark_xy(
        landmarks[indexes[0]],
        width,
        height
    )

    p2 = landmark_xy(
        landmarks[indexes[1]],
        width,
        height
    )

    p3 = landmark_xy(
        landmarks[indexes[2]],
        width,
        height
    )

    p4 = landmark_xy(
        landmarks[indexes[3]],
        width,
        height
    )

    p5 = landmark_xy(
        landmarks[indexes[4]],
        width,
        height
    )

    p6 = landmark_xy(
        landmarks[indexes[5]],
        width,
        height
    )


    vertical_1 = distance(
        p2,
        p6
    )


    vertical_2 = distance(
        p3,
        p5
    )


    horizontal = distance(
        p1,
        p4
    )


    if horizontal <= 0:

        return 0.0


    return (
        vertical_1
        +
        vertical_2
    ) / (
        2.0
        *
        horizontal
    )


# Abertura das pálpebras pelos pontos faciais

def calculate_eye_aperture(
    landmarks,
    corner_indexes,
    vertical_indexes,
    width,
    height
):

    corner_1 = landmark_xy(
        landmarks[corner_indexes[0]],
        width,
        height
    )

    corner_2 = landmark_xy(
        landmarks[corner_indexes[1]],
        width,
        height
    )

    upper = landmark_xy(
        landmarks[vertical_indexes[0]],
        width,
        height
    )

    lower = landmark_xy(
        landmarks[vertical_indexes[1]],
        width,
        height
    )

    eye_width = distance(
        corner_1,
        corner_2
    )

    eye_height = distance(
        upper,
        lower
    )

    if eye_width <= 1e-6:
        return 0.0

    return eye_height / eye_width


# Direção do olhar

def iris_center(
    landmarks,
    indexes,
    width,
    height
):

    points = []

    for index in indexes:

        points.append(
            landmark_xy(
                landmarks[index],
                width,
                height
            )
        )

    return np.mean(
        points,
        axis=0
    )


def eye_gaze_ratio(
    landmarks,
    iris_indexes,
    corner_indexes,
    vertical_indexes,
    width,
    height
):

    iris = iris_center(
        landmarks,
        iris_indexes,
        width,
        height
    )


    corner_1 = landmark_xy(
        landmarks[
            corner_indexes[0]
        ],
        width,
        height
    )


    corner_2 = landmark_xy(
        landmarks[
            corner_indexes[1]
        ],
        width,
        height
    )


    upper = landmark_xy(
        landmarks[
            vertical_indexes[0]
        ],
        width,
        height
    )


    lower = landmark_xy(
        landmarks[
            vertical_indexes[1]
        ],
        width,
        height
    )


    min_x = min(
        corner_1[0],
        corner_2[0]
    )

    max_x = max(
        corner_1[0],
        corner_2[0]
    )


    min_y = min(
        upper[1],
        lower[1]
    )

    max_y = max(
        upper[1],
        lower[1]
    )


    eye_width = (
        max_x -
        min_x
    )


    eye_height = (
        max_y -
        min_y
    )


    if (
        eye_width <= 0
        or
        eye_height <= 0
    ):

        return (
            0.5,
            0.5
        )


    horizontal = (
        iris[0]
        -
        min_x
    ) / eye_width


    vertical = (
        iris[1]
        -
        min_y
    ) / eye_height


    return (
        horizontal,
        vertical
    )


def calculate_gaze(
    landmarks,
    width,
    height
):

    lh, lv = eye_gaze_ratio(
        landmarks,
        LEFT_IRIS,
        LEFT_EYE_CORNERS,
        LEFT_EYE_VERTICAL,
        width,
        height
    )


    rh, rv = eye_gaze_ratio(
        landmarks,
        RIGHT_IRIS,
        RIGHT_EYE_CORNERS,
        RIGHT_EYE_VERTICAL,
        width,
        height
    )


    return (
        (lh + rh) / 2.0,
        (lv + rv) / 2.0
    )


# Blendshapes de piscada

def blendshape_dictionary(
    result
):

    values = {}


    if not result.face_blendshapes:

        return values


    for category in (
        result.face_blendshapes[0]
    ):

        values[
            category.category_name
        ] = category.score


    return values


def blink_score_from_blendshapes(
    blendshapes
):

    left = blendshapes.get(
        "eyeBlinkLeft",
        0.0
    )


    right = blendshapes.get(
        "eyeBlinkRight",
        0.0
    )


    return (
        left
        +
        right
    ) / 2.0


# Orientação da cabeça

def get_head_pose(
    result
):

    if not (
        result
        .facial_transformation_matrixes
    ):

        return (
            0.0,
            0.0,
            0.0
        )


    matrix = np.array(
        result
        .facial_transformation_matrixes[0],
        dtype=np.float64
    )


    matrix = matrix.reshape(
        4,
        4
    )


    rotation = matrix[
        :3,
        :3
    ]


    sy = math.sqrt(
        rotation[0, 0] ** 2
        +
        rotation[1, 0] ** 2
    )


    singular = (
        sy < 1e-6
    )


    if not singular:

        pitch = math.atan2(
            rotation[2, 1],
            rotation[2, 2]
        )


        yaw = math.atan2(
            -rotation[2, 0],
            sy
        )


        roll = math.atan2(
            rotation[1, 0],
            rotation[0, 0]
        )


    else:

        pitch = math.atan2(
            -rotation[1, 2],
            rotation[1, 1]
        )


        yaw = math.atan2(
            -rotation[2, 0],
            sy
        )


        roll = 0.0


    return (
        math.degrees(
            pitch
        ),
        math.degrees(
            yaw
        ),
        math.degrees(
            roll
        )
    )


# Distância entre padrões

def eye_pattern_distance(
    ear,
    blink,
    target_ear,
    target_blink,
    ear_scale,
    blink_scale
):

    ear_scale = max(
        ear_scale,
        0.03
    )


    blink_scale = max(
        blink_scale,
        0.10
    )


    ear_distance = abs(
        ear
        -
        target_ear
    ) / ear_scale


    blink_distance = abs(
        blink
        -
        target_blink
    ) / blink_scale


    return (
        0.45
        *
        ear_distance

        +

        0.55
        *
        blink_distance
    )


# Escore de fechamento dos olhos

def calculate_closure_score(
    ear,
    blink,
    ear_open_ref,
    blink_open_ref,
    ear_closed_ref,
    blink_closed_ref
):

    ear_range = (
        ear_open_ref
        -
        ear_closed_ref
    )


    blink_range = (
        blink_closed_ref
        -
        blink_open_ref
    )


    if ear_range <= 0.02:

        ear_closure = 0.0

    else:

        ear_closure = clamp(
            (
                ear_open_ref
                -
                ear
            )
            /
            ear_range
        )


    if blink_range <= 0.05:

        blink_closure = 0.0

    else:

        blink_closure = clamp(
            (
                blink
                -
                blink_open_ref
            )
            /
            blink_range
        )


    closure_score = (

        CLOSURE_EAR_WEIGHT
        *
        ear_closure

        +

        CLOSURE_BLINK_WEIGHT
        *
        blink_closure
    )


    return (
        closure_score,
        ear_closure,
        blink_closure
    )


def blink_fatigue_evidence(
    duration,
    normal_ref
):


    if duration < MIN_BLINK_DURATION:
        return 0.0

    normal_ref = max(
        normal_ref,
        0.10
    )

    ratio = (
        duration
        /
        normal_ref
    )

    if ratio < 1.5:
        return 0.0

    if ratio < 2.0:
        return 0.25

    if ratio < 3.0:
        return 0.50

    if duration < PROLONGED_CLOSURE_SECONDS:
        return 0.70

    if duration < SUSTAINED_CLOSURE_SECONDS:
        return 0.85

    return 1.0


# Interface

def draw_landmarks(
    frame,
    landmarks
):

    if not DRAW_EYE_LANDMARKS:

        return


    height, width, _ = (
        frame.shape
    )


    for index in EYE_DRAW_INDEXES:

        lm = landmarks[index]


        x = int(
            lm.x * width
        )

        y = int(
            lm.y * height
        )


        cv2.circle(
            frame,
            (x, y),
            1,
            (0, 255, 0),
            -1
        )


def draw_text(
    frame,
    text,
    y,
    scale=0.62
):

    (
        text_width,
        text_height
    ), _ = cv2.getTextSize(

        text,

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        2
    )


    cv2.rectangle(
        frame,
        (
            5,
            y - text_height - 7
        ),
        (
            15 + text_width,
            y + 7
        ),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        frame,
        text,
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


def show_frame(
    frame
):



    if not SHOW_WINDOW:

        return True


    cv2.imshow(
        WINDOW_NAME,
        frame
    )


    if (
        cv2.waitKey(1)
        &
        0xFF
    ) == ord("q"):

        return False


    return True


# Detector facial do MediaPipe

base_options = (
    python.BaseOptions(
        model_asset_path=
        MODEL_PATH
    )
)


options = (
    vision.FaceLandmarkerOptions(

        base_options=
            base_options,

        running_mode=
            vision.RunningMode.VIDEO,

        num_faces=1,

        min_face_detection_confidence=
            0.5,

        min_face_presence_confidence=
            0.5,

        min_tracking_confidence=
            0.5,

        output_face_blendshapes=
            True,

        output_facial_transformation_matrixes=
            True
    )
)


detector = (
    vision.FaceLandmarker
    .create_from_options(
        options
    )
)


# Câmera

picam2 = Picamera2()


config = (
    picam2
    .create_preview_configuration(

        main={

            "format":
                "RGB888",

            "size":
                (
                    WIDTH,
                    HEIGHT
                )
        }
    )
)


picam2.configure(
    config
)


picam2.start()


time.sleep(2)


# CSV

timestamp_name = (
    datetime.now()
    .strftime(
        "%Y%m%d_%H%M%S"
    )
)


CSV_FILE = (
    f"metricas_visao_v213_"
    f"{timestamp_name}.csv"
)


CSV_COLUMNS = [

    "timestamp",

    "ear",

    "blink_blendshape",

    "aperture_left",

    "aperture_right",

    "aperture_avg",

    "aperture_velocity",

    "blink_phase",

    "blink_motion_detected",

    "motion_open_evidence",

    "motion_close_evidence",

    "down_open_shape_guard",

    "down_reference_ambiguous",

    "headdown_reference_separation",

    "headdown_reference_reliable",

    "headdown_closed_override",

    "context_open_candidate",

    "down_open_candidate",

    "headdown_open_candidate",

    "eye_state",

    "closure_score",

    "ear_closure",

    "blink_closure",

    "distance_open_front",

    "distance_open_down",

    "distance_open_headdown",

    "distance_closed",

    "open_pattern",

    "close_candidate",

    "very_strong_closed",

    "eyes_closed",

    "closure_duration",

    "last_blink_duration",

    "perclos_60s",

    "perclos_recent",

    "blink_count",

    "blink_rate",

    "normal_blink_duration_ref",

    "slow_blink_threshold",

    "slow_blink_count",

    "blink_drowsiness_score",

    "prolonged_closure_count",

    "gaze_horizontal",

    "gaze_vertical",

    "gaze_h_raw",

    "gaze_v_raw",

    "pitch",

    "yaw",

    "roll",

    "zone",

    "external_duration",

    "attention_score",

    "fatigue_score",

    "visual_confidence",

    "slow_blink_event",

    "prolonged_closure_event",

    "sustained_closure"
]




csv_handle = None

csv_writer = None


if SAVE_CSV:

    csv_handle = open(
        CSV_FILE,
        "w",
        newline=""
    )


    csv_writer = csv.writer(
        csv_handle
    )


    csv_writer.writerow(
        CSV_COLUMNS
    )


    csv_handle.flush()


def format_csv_value(
    value
):

    if isinstance(
        value,
        float
    ):

        return round(
            value,
            CSV_DECIMALS
        )


    return value


def save_csv(
    row
):

    if (
        not SAVE_CSV
        or
        csv_writer is None
    ):

        return


    csv_writer.writerow(
        [
            format_csv_value(
                row[column]
            )
            for column
            in CSV_COLUMNS
        ]
    )


    # Descarrega o buffer do Python a cada linha gravada.
    csv_handle.flush()


# Estados da calibração

CAL_NEUTRAL_1 = 0

CAL_BLINKS = 1

CAL_EYES_DOWN = 2

CAL_OPEN_RESET = 3

CAL_EYES_CLOSED = 4

CAL_HEAD_DOWN = 5

CAL_NEUTRAL_2 = 6

CAL_DONE = 7


calibration_state = (
    CAL_NEUTRAL_1
)


stable_time = 0.0


# Amostras da calibração

neutral_ear = []

neutral_blink = []

neutral_gaze_h = []

neutral_gaze_v = []

neutral_pitch = []

neutral_yaw = []

neutral_roll = []


eyes_down_gaze_v = []

eyes_down_ear = []

eyes_down_blink = []


closed_ear_samples = []

closed_blink_samples = []


head_down_pitch = []

head_down_ear = []

head_down_blink = []


calibration_blink_durations = []


# Referências individuais

ear_open_ref = 0.30

blink_open_ref = 0.05


ear_down_open_ref = 0.15

blink_down_open_ref = 0.30


# Padrão aberto com a CABEÇA baixa
# (lendo o caderno). Coletado na etapa 6/7.
ear_headdown_open_ref = 0.12

blink_headdown_open_ref = 0.35


ear_closed_ref = 0.06

blink_closed_ref = 0.70


# Direção do olhar

gaze_center_h = 0.50

gaze_center_v = 0.50


gaze_down_ref = 0.65

gaze_down_sign = 1

gaze_down_threshold = 0.08


# Referência da posição da cabeça

pitch_ref = 0.0

yaw_ref = 0.0

roll_ref = 0.0


pitch_down_sign = 1

pitch_down_threshold = 10.0


# Piscadas

normal_blink_duration_ref = 0.20

slow_blink_threshold = (
    DEFAULT_SLOW_BLINK_THRESHOLD
)


calibration_blink_count = 0

calibration_blink_active = False

calibration_blink_start = None


# Calibração com olhos fechados

closed_calibration_armed = False


# Qualidade da calibração
calibration_quality = 1.0

headdown_reference_separation = 0.0
headdown_reference_reliable = False

# True quando ABERTO PARA BAIXO ficou muito próximo do FECHADO.
down_reference_ambiguous = False


# Estado dos filtros

ear_smooth = None

blink_smooth = None

# Movimento temporal dos landmarks das pálpebras.
aperture_smooth = None
previous_aperture = None
aperture_baseline = None

blink_phase = "STABLE"
blink_motion_start_time = None
blink_motion_start_aperture = None
blink_motion_min_aperture = None
blink_motion_detected = False
motion_open_until = 0.0


# Estado dos olhos

eye_state = "OPEN"

eyes_closed = False


# Temporizadores internos.
# NÃO são estados exibidos.
close_candidate_start = None

open_candidate_start = None


# Ciclo da piscada

blink_cycle_start = None

closure_start = None

last_blink_duration = 0.0


slow_blink_event = False

prolonged_closure_event = False


# Janelas temporais

perclos_window = deque()

fatigue_eye_window = deque()

zone_window = deque()

face_window = deque()

blink_times = deque()

slow_blink_times = deque()

# Guarda (timestamp, evidencia) para que piscadas lentas
# influenciem a fadiga de forma progressiva e temporária.
blink_fatigue_window = deque()

prolonged_closure_times = deque()


# Atenção
external_start = None


# Tempo
last_frame_time = (
    time.monotonic()
)

last_csv_time = 0.0


# Marca o instante em que a calibração
# terminou e o monitoramento começou.
# Usado para não subestimar o blink_rate
# no primeiro minuto.
monitoring_start = None


# Captura e processamento dos quadros

try:

    while True:

        now = (
            time.monotonic()
        )


        dt = (
            now
            -
            last_frame_time
        )


        last_frame_time = now


        # Limita o tempo deste quadro antes de atualizar as janelas.

        dt = min(
            dt,
            MAX_DT
        )


        # Captura do quadro
        frame = (
            picam2.capture_array()
        )


        timestamp_ms = int(
            now * 1000
        )


        mp_image = mp.Image(

            image_format=
                mp.ImageFormat.SRGB,

            data=
                frame
        )


        result = (
            detector.detect_for_video(
                mp_image,
                timestamp_ms
            )
        )


        face_detected = bool(
            result.face_landmarks
        )


        # Presença do rosto

        face_window.append(
            (
                now,
                dt,
                face_detected
            )
        )


        while (
            face_window
            and
            now - face_window[0][0]
            >
            ATTENTION_WINDOW_SECONDS
        ):

            face_window.popleft()


        if not face_detected:

            stable_time = 0.0


            close_candidate_start = None

            open_candidate_start = None



            eye_state = "OPEN"

            eyes_closed = False

            closure_start = None

            blink_cycle_start = None

            ear_smooth = None

            blink_smooth = None

            aperture_smooth = None
            previous_aperture = None
            aperture_baseline = None
            blink_phase = "STABLE"
            blink_motion_start_time = None
            blink_motion_start_aperture = None
            blink_motion_min_aperture = None
            blink_motion_detected = False
            motion_open_until = 0.0


            draw_text(
                frame,
                "ROSTO NAO DETECTADO",
                35
            )


            draw_text(
                frame,
                "Volte para a camera",
                75
            )


            if not show_frame(
                frame
            ):

                break


            continue


        # Pontos faciais
        landmarks = (
            result.face_landmarks[0]
        )


        draw_landmarks(
            frame,
            landmarks
        )


        height, width, _ = (
            frame.shape
        )


        # Razão de abertura dos olhos (EAR)
        ear_left = calculate_ear(
            landmarks,
            LEFT_EYE_EAR,
            width,
            height
        )


        ear_right = calculate_ear(
            landmarks,
            RIGHT_EYE_EAR,
            width,
            height
        )


        ear = (
            ear_left
            +
            ear_right
        ) / 2.0


        # Suavização exponencial do EAR.
        if ear_smooth is None:

            ear_smooth = ear

        else:

            ear_smooth = (
                EMA_ALPHA
                *
                ear

                +

                (
                    1.0
                    -
                    EMA_ALPHA
                )
                *
                ear_smooth
            )


        ear = ear_smooth


        # Abertura das pálpebras pelos pontos faciais

        aperture_left_raw = calculate_eye_aperture(
            landmarks,
            LEFT_EYE_CORNERS,
            LEFT_EYE_VERTICAL,
            width,
            height
        )

        aperture_right_raw = calculate_eye_aperture(
            landmarks,
            RIGHT_EYE_CORNERS,
            RIGHT_EYE_VERTICAL,
            width,
            height
        )

        aperture_raw = (
            aperture_left_raw
            +
            aperture_right_raw
        ) / 2.0

        if aperture_smooth is None:
            aperture_smooth = aperture_raw
        else:
            aperture_smooth = (
                APERTURE_EMA_ALPHA
                *
                aperture_raw
                +
                (1.0 - APERTURE_EMA_ALPHA)
                *
                aperture_smooth
            )

        aperture_avg = aperture_smooth

        if aperture_baseline is None:
            aperture_baseline = max(aperture_avg, 1e-4)

        if previous_aperture is None or dt <= 1e-6:
            aperture_velocity = 0.0
        else:
            aperture_velocity = (
                (aperture_avg - previous_aperture)
                /
                dt
                /
                max(aperture_baseline, 1e-4)
            )

        previous_aperture = aperture_avg


        # Blendshape de piscada

        blendshapes = (
            blendshape_dictionary(
                result
            )
        )


        blink_blendshape = (
            blink_score_from_blendshapes(
                blendshapes
            )
        )


        # Suavização exponencial do blendshape.
        if blink_smooth is None:

            blink_smooth = blink_blendshape

        else:

            blink_smooth = (
                EMA_ALPHA
                *
                blink_blendshape

                +

                (
                    1.0
                    -
                    EMA_ALPHA
                )
                *
                blink_smooth
            )


        blink_blendshape = blink_smooth


        # Direção do olhar antes da calibração

        gaze_h_raw, gaze_v_raw = (
            calculate_gaze(
                landmarks,
                width,
                height
            )
        )


        # Referência da posição da cabeça
        pitch, yaw, roll = (
            get_head_pose(
                result
            )
        )


        # Calibração

        if (
            calibration_state
            !=
            CAL_DONE
        ):

            # 1/7 – Olhar para a tela

            if (
                calibration_state
                ==
                CAL_NEUTRAL_1
            ):

                draw_text(
                    frame,
                    "1/7 - OLHE PARA A TELA",
                    35
                )


                eyes_open = (
                    blink_blendshape
                    <
                    0.25
                )


                if eyes_open:

                    stable_time += dt


                    neutral_ear.append(
                        ear
                    )

                    neutral_blink.append(
                        blink_blendshape
                    )


                    neutral_gaze_h.append(
                        gaze_h_raw
                    )

                    neutral_gaze_v.append(
                        gaze_v_raw
                    )


                    neutral_pitch.append(
                        pitch
                    )

                    neutral_yaw.append(
                        yaw
                    )

                    neutral_roll.append(
                        roll
                    )


                    draw_text(
                        frame,
                        (
                            f"Correto - "
                            f"{stable_time:.1f}/"
                            f"{CAL_STABLE_SECONDS:.0f}s"
                        ),
                        80
                    )


                else:

                    stable_time = 0.0


                    draw_text(
                        frame,
                        "Mantenha os olhos abertos",
                        80
                    )


                if (
                    stable_time
                    >=
                    CAL_STABLE_SECONDS
                ):

                    ear_open_ref = float(
                        np.median(
                            neutral_ear
                        )
                    )


                    blink_open_ref = float(
                        np.median(
                            neutral_blink
                        )
                    )


                    gaze_center_h = float(
                        np.median(
                            neutral_gaze_h
                        )
                    )


                    gaze_center_v = float(
                        np.median(
                            neutral_gaze_v
                        )
                    )


                    pitch_ref = float(
                        np.median(
                            neutral_pitch
                        )
                    )


                    yaw_ref = float(
                        np.median(
                            neutral_yaw
                        )
                    )


                    roll_ref = float(
                        np.median(
                            neutral_roll
                        )
                    )


                    calibration_state = (
                        CAL_BLINKS
                    )


                    stable_time = 0.0


            # 2/7 – Piscar três vezes

            elif (
                calibration_state
                ==
                CAL_BLINKS
            ):

                draw_text(
                    frame,
                    "2/7 - PISQUE 3 VEZES",
                    35
                )


                draw_text(
                    frame,
                    (
                        f"Piscadas: "
                        f"{calibration_blink_count}/3"
                    ),
                    80
                )


                provisional_threshold = max(

                    0.30,

                    blink_open_ref
                    +
                    0.20
                )


                currently_closed = (
                    blink_blendshape
                    >
                    provisional_threshold
                )


                if (
                    currently_closed
                    and
                    not calibration_blink_active
                ):

                    calibration_blink_active = True

                    calibration_blink_start = now


                elif (
                    not currently_closed
                    and
                    calibration_blink_active
                ):

                    duration = (
                        now
                        -
                        calibration_blink_start
                    )


                    calibration_blink_active = False


                    if (
                        duration
                        >=
                        MIN_BLINK_DURATION
                    ):

                        calibration_blink_count += 1


                        calibration_blink_durations.append(
                            duration
                        )


                if (
                    calibration_blink_count
                    >=
                    3
                ):

                    normal_blink_duration_ref = float(
                        np.median(
                            calibration_blink_durations
                        )
                    )


                    slow_blink_threshold = max(

                        DEFAULT_SLOW_BLINK_THRESHOLD,

                        normal_blink_duration_ref
                        *
                        1.8
                    )


                    calibration_state = (
                        CAL_EYES_DOWN
                    )


                    stable_time = 0.0


            # 3/7 – Olhar para baixo

            elif (
                calibration_state
                ==
                CAL_EYES_DOWN
            ):

                draw_text(
                    frame,
                    "3/7 - OLHE PARA BAIXO",
                    35
                )


                draw_text(
                    frame,
                    "So mova os olhos",
                    75
                )


                pitch_diff = angle_delta(
                    pitch,
                    pitch_ref
                )


                yaw_diff = angle_delta(
                    yaw,
                    yaw_ref
                )


                head_stable = (
                    abs(pitch_diff)
                    <
                    CAL_HEAD_STABLE_PITCH

                    and

                    abs(yaw_diff)
                    <
                    CAL_HEAD_STABLE_YAW
                )


                gaze_vertical_change = (
                    gaze_v_raw
                    -
                    gaze_center_v
                )


                gaze_changed = (
                    abs(
                        gaze_vertical_change
                    )
                    >
                    CAL_GAZE_DOWN_MIN_CHANGE
                )


                valid = (
                    head_stable
                    and
                    gaze_changed
                )


                if valid:

                    stable_time += dt


                    eyes_down_gaze_v.append(
                        gaze_v_raw
                    )


                    eyes_down_ear.append(
                        ear
                    )


                    eyes_down_blink.append(
                        blink_blendshape
                    )


                    draw_text(
                        frame,
                        (
                            f"Correto - "
                            f"{stable_time:.1f}/"
                            f"{CAL_STABLE_SECONDS:.0f}s"
                        ),
                        120
                    )


                else:

                    stable_time = 0.0


                    if not head_stable:

                        draw_text(
                            frame,
                            "Mantenha a cabeca parada",
                            120
                        )

                    else:

                        draw_text(
                            frame,
                            "Olhe mais para baixo",
                            120
                        )


                if (
                    stable_time
                    >=
                    CAL_STABLE_SECONDS
                ):

                    gaze_down_ref = float(
                        np.median(
                            eyes_down_gaze_v
                        )
                    )


                    gaze_difference = (
                        gaze_down_ref
                        -
                        gaze_center_v
                    )


                    gaze_down_sign = (
                        1
                        if gaze_difference >= 0
                        else -1
                    )


                    gaze_down_threshold = max(

                        0.03,

                        abs(
                            gaze_difference
                        )
                        *
                        0.45
                    )


                    ear_down_open_ref = float(
                        np.median(
                            eyes_down_ear
                        )
                    )


                    blink_down_open_ref = float(
                        np.median(
                            eyes_down_blink
                        )
                    )


                    calibration_state = (
                        CAL_OPEN_RESET
                    )


                    stable_time = 0.0

                    closed_calibration_armed = False


            # 4/7 – Voltar a olhar para a tela

            elif (
                calibration_state
                ==
                CAL_OPEN_RESET
            ):

                draw_text(
                    frame,
                    "4/7 - VOLTE A OLHAR PARA A TELA",
                    35
                )


                draw_text(
                    frame,
                    "Mantenha os olhos bem abertos",
                    75
                )


                pitch_diff = angle_delta(
                    pitch,
                    pitch_ref
                )


                yaw_diff = angle_delta(
                    yaw,
                    yaw_ref
                )


                head_neutral = (
                    abs(pitch_diff)
                    <
                    CAL_HEAD_STABLE_PITCH

                    and

                    abs(yaw_diff)
                    <
                    CAL_HEAD_STABLE_YAW
                )


                gaze_h_diff = (
                    gaze_h_raw
                    -
                    gaze_center_h
                )


                gaze_v_diff = (
                    gaze_v_raw
                    -
                    gaze_center_v
                )


                gaze_neutral = (
                    abs(gaze_h_diff)
                    <
                    0.12

                    and

                    abs(gaze_v_diff)
                    <
                    0.12
                )


                ear_open_again = (
                    ear
                    >=
                    ear_open_ref
                    *
                    0.70
                )


                blink_open_again = (
                    blink_blendshape
                    <=
                    max(
                        0.30,
                        blink_open_ref
                        +
                        0.15
                    )
                )


                valid_reset = (

                    head_neutral
                    and
                    gaze_neutral
                    and
                    ear_open_again
                    and
                    blink_open_again
                )


                if valid_reset:

                    stable_time += dt


                    draw_text(
                        frame,
                        (
                            f"Olhos abertos - "
                            f"{stable_time:.1f}/"
                            f"{CAL_OPEN_RESET_SECONDS:.1f}s"
                        ),
                        120
                    )


                else:

                    stable_time = 0.0


                    draw_text(
                        frame,
                        "Abra os olhos e olhe para a tela",
                        120
                    )


                if (
                    stable_time
                    >=
                    CAL_OPEN_RESET_SECONDS
                ):

                    closed_calibration_armed = True


                    calibration_state = (
                        CAL_EYES_CLOSED
                    )


                    stable_time = 0.0


                    closed_ear_samples.clear()

                    closed_blink_samples.clear()


            # 5/7 – Fechar os olhos

            elif (
                calibration_state
                ==
                CAL_EYES_CLOSED
            ):

                draw_text(
                    frame,
                    "5/7 - AGORA FECHE OS OLHOS",
                    35
                )


                draw_text(
                    frame,
                    "Mantenha completamente fechados",
                    75
                )


                if not closed_calibration_armed:

                    stable_time = 0.0


                    draw_text(
                        frame,
                        "Abra os olhos primeiro",
                        120
                    )


                else:

                    # Só coleta a referência de olho fechado quando há uma mudança
                    # clara em relação ao padrão frontal aberto.

                    ear_drop = (
                        ear
                        <
                        ear_open_ref
                        *
                        0.60
                    )


                    blink_rise = (
                        blink_blendshape
                        >
                        max(
                            0.40,
                            blink_open_ref
                            +
                            0.25
                        )
                    )


                    valid_closed = (
                        ear_drop
                        and
                        blink_rise
                    )


                    if valid_closed:

                        stable_time += dt


                        closed_ear_samples.append(
                            ear
                        )


                        closed_blink_samples.append(
                            blink_blendshape
                        )


                        draw_text(
                            frame,
                            (
                                f"Fechados - "
                                f"{stable_time:.1f}/"
                                f"{CAL_CLOSED_SECONDS:.0f}s"
                            ),
                            120
                        )


                    else:

                        stable_time = 0.0


                        draw_text(
                            frame,
                            "Feche completamente",
                            120
                        )


                    if (
                        stable_time
                        >=
                        CAL_CLOSED_SECONDS
                    ):

                        ear_closed_ref = float(
                            np.median(
                                closed_ear_samples
                            )
                        )


                        blink_closed_ref = float(
                            np.median(
                                closed_blink_samples
                            )
                        )


                        cal_ear_scale = max(
                            abs(ear_open_ref - ear_closed_ref),
                            0.03
                        )
                        cal_blink_scale = max(
                            abs(blink_closed_ref - blink_open_ref),
                            0.10
                        )

                        down_closed_distance = eye_pattern_distance(
                            ear_down_open_ref,
                            blink_down_open_ref,
                            ear_closed_ref,
                            blink_closed_ref,
                            cal_ear_scale,
                            cal_blink_scale
                        )

                        down_reference_ambiguous = (
                            down_closed_distance
                            <
                            DOWN_AMBIGUOUS_PATTERN_DISTANCE
                        )

                        if down_reference_ambiguous:
                            print(
                                "\nAVISO V2.13: referencia OLHOS_BAIXOS "
                                "muito proxima de FECHADO."
                            )
                            print(
                                "A decisao nessa postura usara mais "
                                "movimento dos landmarks e gaze.\n"
                            )

                        closed_calibration_armed = False


                        calibration_state = (
                            CAL_HEAD_DOWN
                        )


                        stable_time = 0.0


            # 6/7 – Olhar para o caderno

            elif (
                calibration_state
                ==
                CAL_HEAD_DOWN
            ):

                draw_text(
                    frame,
                    "6/7 - OLHE PARA O CADERNO",
                    35
                )


                draw_text(
                    frame,
                    "Abaixe a cabeca normalmente",
                    75
                )


                pitch_diff = angle_delta(
                    pitch,
                    pitch_ref
                )


                head_changed = (
                    abs(pitch_diff)
                    >
                    CAL_HEAD_DOWN_MIN_CHANGE
                )


                # Usa a referência fechada da etapa 5 para excluir amostras
                # de olhos fechados da calibração com a cabeça baixa.

                (
                    cal_head_closure,
                    cal_head_ear_closure,
                    cal_head_blink_closure
                ) = calculate_closure_score(

                    ear,
                    blink_blendshape,

                    ear_open_ref,
                    blink_open_ref,

                    ear_closed_ref,
                    blink_closed_ref
                )


                eyes_not_strongly_closed = not (
                    cal_head_closure >= VERY_STRONG_CLOSE_SCORE
                    and
                    cal_head_ear_closure >= VERY_STRONG_EAR_CLOSURE
                    and
                    cal_head_blink_closure >= VERY_STRONG_BLINK_CLOSURE
                )


                valid_head_down = (
                    head_changed
                    and
                    eyes_not_strongly_closed
                )


                if valid_head_down:

                    stable_time += dt


                    head_down_pitch.append(
                        pitch
                    )


                    head_down_ear.append(
                        ear
                    )


                    head_down_blink.append(
                        blink_blendshape
                    )


                    draw_text(
                        frame,
                        (
                            f"Correto - "
                            f"{stable_time:.1f}/"
                            f"{CAL_STABLE_SECONDS:.0f}s"
                        ),
                        120
                    )


                else:

                    stable_time = 0.0

                    # A coleta exige uma sequência contínua de amostras válidas.
                    head_down_pitch.clear()
                    head_down_ear.clear()
                    head_down_blink.clear()


                    if not eyes_not_strongly_closed:

                        draw_text(
                            frame,
                            "Mantenha os olhos abertos",
                            120
                        )

                    else:

                        draw_text(
                            frame,
                            "Abaixe um pouco mais",
                            120
                        )


                if (
                    stable_time
                    >=
                    CAL_STABLE_SECONDS
                ):

                    pitch_deltas = [

                        angle_delta(
                            value,
                            pitch_ref
                        )

                        for value
                        in head_down_pitch
                    ]


                    median_pitch_down = float(
                        np.median(
                            pitch_deltas
                        )
                    )


                    pitch_down_sign = (
                        1
                        if median_pitch_down >= 0
                        else -1
                    )


                    pitch_down_threshold = max(

                        5.0,

                        abs(
                            median_pitch_down
                        )
                        *
                        0.45
                    )


                    ear_headdown_open_ref = float(
                        np.median(
                            head_down_ear
                        )
                    )


                    blink_headdown_open_ref = float(
                        np.median(
                            head_down_blink
                        )
                    )


                    calibration_state = (
                        CAL_NEUTRAL_2
                    )


                    stable_time = 0.0


            # 7/7 – Voltar a olhar para a tela
            elif (
                calibration_state
                ==
                CAL_NEUTRAL_2
            ):

                draw_text(
                    frame,
                    "7/7 - VOLTE PARA A TELA",
                    35
                )


                pitch_diff = angle_delta(
                    pitch,
                    pitch_ref
                )


                yaw_diff = angle_delta(
                    yaw,
                    yaw_ref
                )


                head_neutral = (
                    abs(pitch_diff)
                    <
                    CAL_HEAD_STABLE_PITCH

                    and

                    abs(yaw_diff)
                    <
                    CAL_HEAD_STABLE_YAW
                )


                gaze_h_diff = (
                    gaze_h_raw
                    -
                    gaze_center_h
                )


                gaze_v_diff = (
                    gaze_v_raw
                    -
                    gaze_center_v
                )


                gaze_neutral = (
                    abs(gaze_h_diff)
                    <
                    0.10

                    and

                    abs(gaze_v_diff)
                    <
                    0.10
                )


                eyes_open_final = (
                    ear
                    >=
                    ear_open_ref
                    *
                    0.70

                    and

                    blink_blendshape
                    <
                    0.30
                )


                valid = (
                    head_neutral
                    and
                    gaze_neutral
                    and
                    eyes_open_final
                )


                if valid:

                    stable_time += dt


                    draw_text(
                        frame,
                        (
                            f"Correto - "
                            f"{stable_time:.1f}/"
                            f"{CAL_STABLE_SECONDS:.0f}s"
                        ),
                        80
                    )


                else:

                    stable_time = 0.0


                    draw_text(
                        frame,
                        "Volte a posicao inicial",
                        80
                    )


                if (
                    stable_time
                    >=
                    CAL_STABLE_SECONDS
                ):

                    ear_difference = (
                        ear_open_ref
                        -
                        ear_closed_ref
                    )


                    blink_difference = (
                        blink_closed_ref
                        -
                        blink_open_ref
                    )


                    ear_quality = clamp(
                        ear_difference
                        /
                        0.15
                    )


                    blink_quality = clamp(
                        blink_difference
                        /
                        0.50
                    )


                    calibration_quality = (

                        0.45
                        *
                        ear_quality

                        +

                        0.55
                        *
                        blink_quality
                    )


                    calibration_state = (
                        CAL_DONE
                    )

                    
                    cal_ear_scale = max(
                        abs(ear_open_ref - ear_closed_ref),
                        0.03,
                    )
                    cal_blink_scale = max(
                        abs(blink_closed_ref - blink_open_ref),
                        0.10,
                    )

                    headdown_reference_separation = (
                        eye_pattern_distance(
                            ear_headdown_open_ref,
                            blink_headdown_open_ref,
                            ear_closed_ref,
                            blink_closed_ref,
                            cal_ear_scale,
                            cal_blink_scale,
                        )
                    )

                    headdown_reference_reliable = (
                        headdown_reference_separation
                        >=
                        HEADDOWN_MIN_SEPARATION
                    )



                    # Guarda o horário de início do monitoramento.
                    monitoring_start = now

                    # Reinicia a referência de movimento para evitar uma falsa
                    # piscada na transição da calibração para o monitoramento.
                    aperture_baseline = max(aperture_avg, 1e-4)
                    previous_aperture = aperture_avg
                    blink_phase = "STABLE"
                    blink_motion_start_time = None
                    blink_motion_start_aperture = None
                    blink_motion_min_aperture = None
                    motion_open_until = 0.0


                    print(
                        "\n"
                        "=================================="
                    )

                    print(
                        "CALIBRACAO FINALIZADA - V2.13"
                    )

                    print(
                        "=================================="
                    )


                    print(
                        "\nABERTO FRONTAL"
                    )

                    print(
                        f"EAR: "
                        f"{ear_open_ref:.3f}"
                    )

                    print(
                        f"Blink: "
                        f"{blink_open_ref:.3f}"
                    )


                    print(
                        "\nABERTO PARA BAIXO"
                    )

                    print(
                        f"EAR: "
                        f"{ear_down_open_ref:.3f}"
                    )

                    print(
                        f"Blink: "
                        f"{blink_down_open_ref:.3f}"
                    )


                    print(
                        "\nABERTO CABECA BAIXA"
                    )

                    print(
                        f"EAR: "
                        f"{ear_headdown_open_ref:.3f}"
                    )

                    print(
                        f"Blink: "
                        f"{blink_headdown_open_ref:.3f}"
                    )


                    print(
                        "\nFECHADO"
                    )

                    print(
                        f"EAR: "
                        f"{ear_closed_ref:.3f}"
                    )

                    print(
                        f"Blink: "
                        f"{blink_closed_ref:.3f}"
                    )


                    print(
                        "\nPISCADAS"
                    )

                    print(
                        f"Normal: "
                        f"{normal_blink_duration_ref:.3f}s"
                    )

                    print(
                        f"Lenta >= "
                        f"{slow_blink_threshold:.3f}s"
                    )


                    print(
                        "\nQualidade:",
                        round(
                            calibration_quality,
                            2
                        )
                    )


                    headdown_separation = (
                        blink_closed_ref
                        -
                        blink_headdown_open_ref
                    )


                    if headdown_separation < 0.15:

                        print(
                            "\nAVISO: padrao CABECA BAIXA"
                            " muito proximo do FECHADO."
                        )

                        print(
                            "Refaca a etapa 6/7 lendo o"
                            " caderno com os olhos abertos."
                        )


                    print(
                        "\nCSV:",
                        CSV_FILE
                    )


                    print(
                        "==================================\n"
                    )


            if not show_frame(
                frame
            ):

                break


            continue


        # Posição da cabeça em relação à calibração

        pitch_rel = angle_delta(
            pitch,
            pitch_ref
        )


        yaw_rel = angle_delta(
            yaw,
            yaw_ref
        )


        roll_rel = angle_delta(
            roll,
            roll_ref
        )


        pitch_down_amount = (
            pitch_rel
            *
            pitch_down_sign
        )


        # Distâncias aos padrões calibrados

        ear_scale = max(
            abs(
                ear_open_ref
                -
                ear_closed_ref
            ),
            0.03
        )


        blink_scale = max(
            abs(
                blink_closed_ref
                -
                blink_open_ref
            ),
            0.10
        )


        distance_open_front = (
            eye_pattern_distance(

                ear,
                blink_blendshape,

                ear_open_ref,
                blink_open_ref,

                ear_scale,
                blink_scale
            )
        )


        distance_open_down = (
            eye_pattern_distance(

                ear,
                blink_blendshape,

                ear_down_open_ref,
                blink_down_open_ref,

                ear_scale,
                blink_scale
            )
        )


        distance_open_headdown = (
            eye_pattern_distance(

                ear,
                blink_blendshape,

                ear_headdown_open_ref,
                blink_headdown_open_ref,

                ear_scale,
                blink_scale
            )
        )


        distance_closed = (
            eye_pattern_distance(

                ear,
                blink_blendshape,

                ear_closed_ref,
                blink_closed_ref,

                ear_scale,
                blink_scale
            )
        )


 

        open_patterns = [

            (
                "FRONTAL",
                distance_open_front,
                ear_open_ref,
                blink_open_ref
            ),

            (
                "OLHOS_BAIXOS",
                distance_open_down,
                ear_down_open_ref,
                blink_down_open_ref
            ),

            (
                "CABECA_BAIXA",
                distance_open_headdown,
                ear_headdown_open_ref,
                blink_headdown_open_ref
            )
        ]


        (
            open_pattern,
            distance_open,
            ear_open_ctx,
            blink_open_ctx
        ) = min(
            open_patterns,
            key=lambda pattern: pattern[1]
        )




        if (
            (
                blink_closed_ref
                -
                blink_open_ctx
            )
            <=
            0.10

            and

            (
                ear_open_ctx
                -
                ear_closed_ref
            )
            <=
            0.03
        ):

            ear_open_ctx = ear_open_ref

            blink_open_ctx = blink_open_ref


        # Estado dos olhos
        # O escore usa as referências de olhos abertos de frente e de olhos
        # fechados. Os padrões de olhar baixo ajudam nos casos ambíguos.

        (
            closure_score,
            ear_closure,
            blink_closure
        ) = calculate_closure_score(

            ear,

            blink_blendshape,

            ear_open_ref,

            blink_open_ref,

            ear_closed_ref,

            blink_closed_ref
        )




        closed_pattern_better = (

            distance_closed

            <=

            distance_open
            *
            CLOSED_DISTANCE_MARGIN
        )


        # Evidência forte de fechamento

        strong_closed_evidence = (

            ear_closure
            >=
            STRONG_EAR_CLOSURE

            and

            blink_closure
            >=
            STRONG_BLINK_CLOSURE
        )


        very_strong_closed = (

            closure_score
            >=
            VERY_STRONG_CLOSE_SCORE

            and

            ear_closure
            >=
            VERY_STRONG_EAR_CLOSURE

            and

            blink_closure
            >=
            VERY_STRONG_BLINK_CLOSURE
        )


        # Movimento das pálpebras entre quadros
        blink_motion_detected = False

        # A referência de abertura acompanha mudanças lentas, como baixar o olhar.
        if (
            blink_phase == "STABLE"
            and
            not very_strong_closed
            and
            abs(aperture_velocity) < 0.30
        ):
            aperture_baseline = (
                APERTURE_BASELINE_ALPHA
                *
                aperture_avg
                +
                (1.0 - APERTURE_BASELINE_ALPHA)
                *
                aperture_baseline
            )

        relative_drop = clamp(
            (aperture_baseline - aperture_avg)
            /
            max(aperture_baseline, 1e-4),
            0.0,
            1.5
        )

        # Início do fechamento
        if blink_phase == "STABLE":
            if (
                aperture_velocity <= EYELID_CLOSING_VELOCITY
                and
                relative_drop >= EYELID_MIN_DROP_RATIO
            ):
                blink_phase = "CLOSING"
                blink_motion_start_time = now
                blink_motion_start_aperture = aperture_baseline
                blink_motion_min_aperture = aperture_avg

        # Descida da pálpebra e ponto de menor abertura
        elif blink_phase in ("CLOSING", "CLOSED_PEAK"):
            blink_motion_min_aperture = min(
                blink_motion_min_aperture,
                aperture_avg
            )

            cycle_elapsed = (
                now - blink_motion_start_time
                if blink_motion_start_time is not None
                else 0.0
            )

            if aperture_velocity >= EYELID_OPENING_VELOCITY:
                blink_phase = "OPENING"

            elif (
                blink_phase == "CLOSING"
                and
                abs(aperture_velocity) < 0.25
            ):
                blink_phase = "CLOSED_PEAK"

            # Se ficou muito tempo sem retornar, provavelmente não era
            # uma piscada: pode ser mudança de postura/olhar para baixo.
            if cycle_elapsed > EYELID_MOTION_MAX_CYCLE_SECONDS:
                blink_phase = "STABLE"
                blink_motion_start_time = None
                blink_motion_start_aperture = None
                blink_motion_min_aperture = None

                if not very_strong_closed:
                    aperture_baseline = aperture_avg

        # Reabertura e fim do ciclo
        elif blink_phase == "OPENING":
            cycle_elapsed = (
                now - blink_motion_start_time
                if blink_motion_start_time is not None
                else 0.0
            )

            total_drop = max(
                (blink_motion_start_aperture or aperture_baseline)
                -
                (blink_motion_min_aperture or aperture_avg),
                1e-6
            )

            recovery = (
                aperture_avg
                -
                (blink_motion_min_aperture or aperture_avg)
            ) / total_drop

            if (
                recovery >= EYELID_MIN_RECOVERY_RATIO
                and
                cycle_elapsed <= EYELID_MOTION_MAX_CYCLE_SECONDS
            ):
                blink_motion_detected = True
                motion_open_until = now + MOTION_OPEN_EVIDENCE_SECONDS
                blink_phase = "STABLE"
                aperture_baseline = (
                    0.70 * (blink_motion_start_aperture or aperture_avg)
                    +
                    0.30 * aperture_avg
                )
                blink_motion_start_time = None
                blink_motion_start_aperture = None
                blink_motion_min_aperture = None

            elif cycle_elapsed > EYELID_MOTION_MAX_CYCLE_SECONDS:
                blink_phase = "STABLE"
                blink_motion_start_time = None
                blink_motion_start_aperture = None
                blink_motion_min_aperture = None

        motion_open_evidence = (
            now < motion_open_until
            and
            not very_strong_closed
            and
            distance_open
            <=
            distance_closed * MOTION_OPEN_DISTANCE_MARGIN
        )


        # Critérios para iniciar o fechamento

        # Combina o escore de fechamento, o movimento da pálpebra e a
        # distância aos padrões calibrados para avaliar casos ambíguos.

        strong_pattern_plausible = (
            distance_closed
            <=
            distance_open
            *
            STRONG_DISTANCE_MARGIN
        )

        # Usa a queda na abertura para confirmar o movimento da pálpebra.
        motion_close_evidence = (
            blink_phase
            in
            (
                "CLOSING",
                "CLOSED_PEAK",
            )
            and
            relative_drop
            >=
            MOTION_CLOSE_MIN_DROP_RATIO
            and
            closure_score
            >=
            MOTION_CLOSE_SCORE_MIN
        )

        # Usa o olhar bruto para avaliar a hipótese de olhos abertos para baixo.
        gaze_down_amount_internal = (
            (gaze_v_raw - gaze_center_v)
            *
            gaze_down_sign
        )

        gaze_down_internal = (
            gaze_down_amount_internal
            >
            gaze_down_threshold * 0.70
        )

        ear_clearly_above_closed = (
            ear
            >=
            ear_closed_ref
            +
            max(
                DOWN_OPEN_EAR_MARGIN,
                0.15 * abs(ear_open_ref - ear_closed_ref)
            )
        )

        blink_clearly_below_closed = (
            blink_blendshape
            <=
            blink_closed_ref
            -
            max(
                DOWN_OPEN_BLINK_MARGIN,
                0.12 * abs(blink_closed_ref - blink_open_ref)
            )
        )

        down_open_shape_guard = (
            gaze_down_internal
            and
            open_pattern == "OLHOS_BAIXOS"
            and
            (
                ear_clearly_above_closed
                or
                blink_clearly_below_closed
            )
        )

        # Para OLHOS_BAIXOS, o escore forte precisa de apoio do movimento
        # da pálpebra ou da proximidade com o padrão fechado.
        if open_pattern == "OLHOS_BAIXOS":
            very_strong_supported = (
                very_strong_closed
                and
                (
                    motion_close_evidence
                    or
                    (
                        distance_closed
                        <=
                        distance_open_down
                        *
                        DOWN_CLOSED_STRONG_RATIO
                        and
                        not down_open_shape_guard
                    )
                )
            )

            ambiguous_closed = (
                closure_score
                >=
                CLOSE_SCORE_THRESHOLD
                and
                closed_pattern_better
                and
                motion_close_evidence
                and
                not down_open_shape_guard
            )

        else:
            very_strong_supported = (
                very_strong_closed
                and
                (
                    closed_pattern_better
                    or
                    motion_close_evidence
                    or
                    open_pattern == "FRONTAL"
                )
            )

            ambiguous_closed = (
                closure_score
                >=
                CLOSE_SCORE_THRESHOLD
                and
                (
                    closed_pattern_better
                    or
                    (
                        strong_closed_evidence
                        and
                        strong_pattern_plausible
                        and
                        motion_close_evidence
                    )
                )
            )

        close_candidate = (
            (
                very_strong_supported
                or
                ambiguous_closed
            )
            and
            not motion_open_evidence
            and
            not down_open_shape_guard
        )



        # Fechamento com a cabeça baixa na v2.13
        # Este critério só vale quando a calibração distinguiu a postura
        # com olhos abertos do padrão com olhos fechados.

        headdown_closed_override = (
            open_pattern
            ==
            "CABECA_BAIXA"

            and

            headdown_reference_reliable

            and

            motion_close_evidence

            and

            closure_score
            >=
            HEADDOWN_OVERRIDE_CLOSE_SCORE

            and

            distance_closed
            <=
            distance_open_headdown
            *
            HEADDOWN_OVERRIDE_DISTANCE_RATIO

            and

            not motion_open_evidence
        )

        close_candidate = (
            close_candidate
            or
            headdown_closed_override
        )


        # Evidência de abertura

        static_open_candidate = (

            (
                closure_score
                <=
                OPEN_SCORE_THRESHOLD
            )

            and

            (
                distance_open
                <
                distance_closed
            )
        )

        # Reabertura pelo padrão calibrado na v2.11

        context_open_candidate = (
            distance_open
            <=
            distance_closed
            *
            CONTEXT_OPEN_DISTANCE_RATIO
        )

        down_open_candidate = (
            open_pattern
            ==
            "OLHOS_BAIXOS"
            and
            distance_open_down
            <=
            distance_closed
            *
            CONTEXT_OPEN_DISTANCE_RATIO
        )

        headdown_open_candidate = (
            open_pattern
            ==
            "CABECA_BAIXA"
            and
            distance_open_headdown
            <=
            distance_closed
            *
            CONTEXT_OPEN_DISTANCE_RATIO
        )

        open_candidate = (
            static_open_candidate
            or
            motion_open_evidence
            or
            context_open_candidate
            or
            down_open_candidate
            or
            headdown_open_candidate
            or
            down_open_shape_guard
        )


        # Confirmação temporal do estado dos olhos

        previous_eye_state = (
            eye_state
        )


        # Olhos abertos no quadro anterior

        if (
            eye_state
            ==
            "OPEN"
        ):

            open_candidate_start = None


            if close_candidate:

                if close_candidate_start is None:

                    close_candidate_start = now


                    # Marca o início da piscada durante a descida da pálpebra.
                    if blink_cycle_start is None:

                        blink_cycle_start = now


                close_candidate_duration = (
                    now
                    -
                    close_candidate_start
                )


                if (
                    close_candidate_duration
                    >=
                    CLOSE_CONFIRM_SECONDS
                ):

                    eye_state = "CLOSED"

                    eyes_closed = True

                    closure_start = now


            else:

                # Um movimento rápido pode completar uma piscada antes de confirmar CLOSED.

                if (
                    blink_cycle_start is not None
                ):

                    temporary_duration = (
                        now
                        -
                        blink_cycle_start
                    )


                    if (
                        temporary_duration
                        >=
                        MIN_BLINK_DURATION
                    ):

                        last_blink_duration = (
                            temporary_duration
                        )


                        blink_times.append(
                            now
                        )


                        fatigue_evidence = blink_fatigue_evidence(
                            temporary_duration,
                            normal_blink_duration_ref
                        )


                        if fatigue_evidence > 0.0:

                            blink_fatigue_window.append(
                                (now, fatigue_evidence)
                            )


                        if (
                            temporary_duration
                            >=
                            slow_blink_threshold

                            and

                            temporary_duration
                            <
                            PROLONGED_CLOSURE_SECONDS
                        ):

                            slow_blink_times.append(
                                now
                            )

                            slow_blink_event = True


                    blink_cycle_start = None


                close_candidate_start = None


        # Olhos fechados no quadro anterior

        else:

            close_candidate_start = None


            if open_candidate:

                if open_candidate_start is None:

                    open_candidate_start = now


                open_candidate_duration = (
                    now
                    -
                    open_candidate_start
                )


                if (
                    open_candidate_duration
                    >=
                    OPEN_CONFIRM_SECONDS
                ):

                    eye_state = "OPEN"

                    eyes_closed = False


                    # Finaliza ciclo da piscada / fechamento

                    if blink_cycle_start is not None:

                        blink_duration = (
                            now
                            -
                            blink_cycle_start
                        )


                        last_blink_duration = (
                            blink_duration
                        )


                        if (
                            blink_duration
                            >=
                            MIN_BLINK_DURATION
                        ):

                            blink_times.append(
                                now
                            )


                            fatigue_evidence = blink_fatigue_evidence(
                                blink_duration,
                                normal_blink_duration_ref
                            )


                            if fatigue_evidence > 0.0:

                                blink_fatigue_window.append(
                                    (now, fatigue_evidence)
                                )


                            # Piscada lenta

                            if (

                                blink_duration
                                >=
                                slow_blink_threshold

                                and

                                blink_duration
                                <
                                PROLONGED_CLOSURE_SECONDS
                            ):

                                slow_blink_times.append(
                                    now
                                )


                                slow_blink_event = True


                            # Fechamento prolongado

                            elif (
                                blink_duration
                                >=
                                PROLONGED_CLOSURE_SECONDS
                            ):

                                prolonged_closure_times.append(
                                    now
                                )


                                prolonged_closure_event = True


                        blink_cycle_start = None


                    closure_start = None


            else:

                open_candidate_start = None


        eyes_closed = (
            eye_state
            ==
            "CLOSED"
        )


        # Duração do fechamento

        if (
            eyes_closed
            and
            closure_start is not None
        ):

            closure_duration = (
                now
                -
                closure_start
            )


        else:

            closure_duration = 0.0


        # Estima a direção do olhar nos quadros com olhos abertos.

        if (
            eye_state
            ==
            "OPEN"
        ):

            gaze_h_delta = (
                gaze_h_raw
                -
                gaze_center_h
            )


            gaze_v_delta = (
                gaze_v_raw
                -
                gaze_center_v
            )


            # Direção horizontal

            if (
                abs(
                    gaze_h_delta
                )
                <
                GAZE_HORIZONTAL_THRESHOLD
            ):

                gaze_horizontal = (
                    "CENTRO"
                )


            elif gaze_h_delta < 0:

                gaze_horizontal = (
                    "LATERAL_A"
                )


            else:

                gaze_horizontal = (
                    "LATERAL_B"
                )


            # Direção vertical

            gaze_down_amount = (
                gaze_v_delta
                *
                gaze_down_sign
            )


            if (
                gaze_down_amount
                >
                gaze_down_threshold
            ):

                gaze_vertical = (
                    "BAIXO"
                )


            elif (
                gaze_down_amount
                <
                -gaze_down_threshold
            ):

                gaze_vertical = (
                    "CIMA"
                )


            else:

                gaze_vertical = (
                    "CENTRO"
                )


        else:

            # Olhos fechados

            gaze_horizontal = (
                "INDEFINIDO"
            )


            gaze_vertical = (
                "INDEFINIDO"
            )


        # Reinício dos eventos visuais

        # O evento só dura um frame após ser registrado.
        current_slow_blink_event = (
            slow_blink_event
        )


        current_prolonged_event = (
            prolonged_closure_event
        )


        slow_blink_event = False

        prolonged_closure_event = False


        # Remoção de amostras antigas
        while (
            blink_times
            and
            now - blink_times[0]
            >
            PERCLOS_WINDOW_SECONDS
        ):

            blink_times.popleft()


        while (
            slow_blink_times
            and
            now - slow_blink_times[0]
            >
            SLOW_BLINK_WINDOW_SECONDS
        ):

            slow_blink_times.popleft()


        while (
            blink_fatigue_window
            and
            now - blink_fatigue_window[0][0]
            >
            BLINK_DROWSINESS_WINDOW_SECONDS
        ):

            blink_fatigue_window.popleft()


        while (
            prolonged_closure_times
            and
            now - prolonged_closure_times[0]
            >
            FATIGUE_WINDOW_SECONDS
        ):

            prolonged_closure_times.popleft()


        # Taxa de piscadas

   
        if monitoring_start is not None:

            elapsed_monitoring = (
                now
                -
                monitoring_start
            )


        else:

            elapsed_monitoring = (
                PERCLOS_WINDOW_SECONDS
            )


        blink_rate_window = clamp(

            elapsed_monitoring,

            1.0,

            PERCLOS_WINDOW_SECONDS
        )


        blink_rate = (
            len(
                blink_times
            )
            *
            60.0
            /
            blink_rate_window
        )


        # PERCLOS dos últimos 60 s

        perclos_window.append(
            (
                now,
                dt,
                eyes_closed
            )
        )


        while (
            perclos_window
            and
            now - perclos_window[0][0]
            >
            PERCLOS_WINDOW_SECONDS
        ):

            perclos_window.popleft()


        total_eye_time = sum(
            sample[1]
            for sample
            in perclos_window
        )


        closed_eye_time = sum(
            sample[1]
            for sample
            in perclos_window
            if sample[2]
        )


        if total_eye_time > 0:

            perclos_60s = (
                closed_eye_time
                /
                total_eye_time
            )


        else:

            perclos_60s = 0.0


        # PERCLOS recente

        fatigue_eye_window.append(
            (
                now,
                dt,
                eyes_closed
            )
        )


        while (
            fatigue_eye_window
            and
            now - fatigue_eye_window[0][0]
            >
            FATIGUE_WINDOW_SECONDS
        ):

            fatigue_eye_window.popleft()


        fatigue_total_time = sum(
            sample[1]
            for sample
            in fatigue_eye_window
        )


        fatigue_closed_time = sum(
            sample[1]
            for sample
            in fatigue_eye_window
            if sample[2]
        )


        if fatigue_total_time > 0:

            perclos_recent = (
                fatigue_closed_time
                /
                fatigue_total_time
            )


        else:

            perclos_recent = 0.0


        # Classifica a zona pelo olhar e pela posição da cabeça.
        head_down = (
            pitch_down_amount
            >
            pitch_down_threshold
        )


        head_external = (
            abs(
                yaw_rel
            )
            >
            HEAD_YAW_EXTERNAL
        )


        # cabeça muito de lado

        if head_external:

            zone = "EXTERNA"


        # olhos abertos:
        # gaze pode complementar yaw

        elif (
            eye_state
            ==
            "OPEN"

            and

            abs(
                yaw_rel
            )
            >
            HEAD_YAW_WITH_GAZE

            and

            gaze_horizontal
            !=
            "CENTRO"
        ):

            zone = "EXTERNA"


        # cabeça para baixo
        elif head_down:

            zone = "INFERIOR"


        # somente olhos para baixo

        elif (
            eye_state
            ==
            "OPEN"

            and

            gaze_vertical
            ==
            "BAIXO"
        ):

            zone = "INFERIOR"


        else:

            zone = "FRONTAL"


        # Tempo de olhar para fora da área calibrada

        if (
            zone
            ==
            "EXTERNA"
        ):

            if external_start is None:

                external_start = now


            external_duration = (
                now
                -
                external_start
            )


        else:

            external_start = None

            external_duration = 0.0


        external_prolonged = (
            external_duration
            >=
            EXTERNAL_PROLONGED_SECONDS
        )


        # Atenção

        zone_window.append(
            (
                now,
                dt,
                zone
            )
        )


        while (
            zone_window
            and
            now - zone_window[0][0]
            >
            ATTENTION_WINDOW_SECONDS
        ):

            zone_window.popleft()


        total_zone_time = sum(
            value[1]
            for value
            in zone_window
        )


        external_time = sum(
            value[1]
            for value
            in zone_window
            if value[2]
            ==
            "EXTERNA"
        )


        if total_zone_time > 0:

            external_ratio = (
                external_time
                /
                total_zone_time
            )


        else:

            external_ratio = 0.0


        attention_penalty = (
            external_ratio
        )


        if external_prolonged:

            attention_penalty += (
                0.20
            )


        attention_score = (
            1.0
            -
            clamp(
                attention_penalty
            )
        )


        # Fadiga ocular

        sustained_closure = (
            eyes_closed

            and

            closure_duration
            >=
            SUSTAINED_CLOSURE_SECONDS
        )


        recent_perclos_component = clamp(
            perclos_recent
            /
            0.30
        )


        # Piscadas mais longas contribuem mais para o indicador de fadiga ocular.
        blink_drowsiness_component = clamp(
            sum(
                evidence
                for _, evidence
                in blink_fatigue_window
            )
            /
            3.0
        )


        prolonged_component = clamp(
            len(
                prolonged_closure_times
            )
            /
            2.0
        )


        sustained_component = (
            1.0
            if sustained_closure
            else 0.0
        )


        fatigue_score = clamp(

            0.30
            *
            recent_perclos_component

            +

            0.30
            *
            blink_drowsiness_component

            +

            0.15
            *
            prolonged_component

            +

            0.25
            *
            sustained_component
        )


        # Confiança visual
        face_total = sum(
            value[1]
            for value
            in face_window
        )


        face_present = sum(
            value[1]
            for value
            in face_window
            if value[2]
        )


        if face_total > 0:

            face_presence = (
                face_present
                /
                face_total
            )


        else:

            face_presence = 0.0


        visual_confidence = clamp(

            0.75
            *
            face_presence

            +

            0.25
            *
            calibration_quality
        )


        # Indicadores deste quadro

        visual_result = {

            "timestamp":
                time.time(),

            "ear":
                ear,

            "blink_blendshape":
                blink_blendshape,

            "aperture_left":
                aperture_left_raw,

            "aperture_right":
                aperture_right_raw,

            "aperture_avg":
                aperture_avg,

            "aperture_velocity":
                aperture_velocity,

            "blink_phase":
                blink_phase,

            "blink_motion_detected":
                int(blink_motion_detected),

            "motion_open_evidence":
                int(motion_open_evidence),

            "motion_close_evidence":
                int(motion_close_evidence),

            "down_open_shape_guard":
                int(down_open_shape_guard),

            "down_reference_ambiguous":
                int(down_reference_ambiguous),

            "headdown_reference_separation":
                headdown_reference_separation,

            "headdown_reference_reliable":
                int(headdown_reference_reliable),

            "headdown_closed_override":
                int(headdown_closed_override),

            "context_open_candidate":
                int(context_open_candidate),

            "down_open_candidate":
                int(down_open_candidate),

            "headdown_open_candidate":
                int(headdown_open_candidate),

            "eye_state":
                eye_state,

            "closure_score":
                closure_score,

            "ear_closure":
                ear_closure,

            "blink_closure":
                blink_closure,

            "distance_open_front":
                distance_open_front,

            "distance_open_down":
                distance_open_down,

            "distance_open_headdown":
                distance_open_headdown,

            "distance_closed":
                distance_closed,

            "open_pattern":
                open_pattern,

            "close_candidate":
                int(
                    close_candidate
                ),

            "very_strong_closed":
                int(
                    very_strong_closed
                ),

            "eyes_closed":
                int(
                    eyes_closed
                ),

            "closure_duration":
                closure_duration,

            "last_blink_duration":
                last_blink_duration,

            "perclos_60s":
                perclos_60s,

            "perclos_recent":
                perclos_recent,

            "blink_count":
                len(
                    blink_times
                ),

            "blink_rate":
                blink_rate,

            "normal_blink_duration_ref":
                normal_blink_duration_ref,

            "slow_blink_threshold":
                slow_blink_threshold,

            "slow_blink_count":
                len(
                    slow_blink_times
                ),

            "blink_drowsiness_score":
                blink_drowsiness_component,

            "prolonged_closure_count":
                len(
                    prolonged_closure_times
                ),

            "gaze_horizontal":
                gaze_horizontal,

            "gaze_vertical":
                gaze_vertical,

            "gaze_h_raw":
                gaze_h_raw,

            "gaze_v_raw":
                gaze_v_raw,

            "pitch":
                pitch_rel,

            "yaw":
                yaw_rel,

            "roll":
                roll_rel,

            "zone":
                zone,

            "external_duration":
                external_duration,

            "attention_score":
                attention_score,

            "fatigue_score":
                fatigue_score,

            "visual_confidence":
                visual_confidence,

            "slow_blink_event":
                int(
                    current_slow_blink_event
                ),

            "prolonged_closure_event":
                int(
                    current_prolonged_event
                ),

            "sustained_closure":
                int(
                    sustained_closure
                )
        }


        # Interface

        if SHOW_WINDOW:

            if (
                eye_state
                ==
                "OPEN"
            ):

                eye_label = (
                    "ABERTOS"
                )

            else:

                eye_label = (
                    "FECHADOS"
                )


            draw_text(
                frame,
                (
                    f"Olhos: "
                    f"{eye_label}"
                ),
                30
            )


            draw_text(
                frame,
                (
                    f"Zona: "
                    f"{zone}"
                ),
                70
            )


            draw_text(
                frame,
                (
                    f"Atencao: "
                    f"{attention_score:.2f}"
                ),
                110
            )


            draw_text(
                frame,
                (
                    f"Fadiga: "
                    f"{fatigue_score:.2f}"
                ),
                150
            )


            draw_text(
                frame,
                (
                    f"Gaze: "
                    f"{gaze_horizontal}"
                    f" / "
                    f"{gaze_vertical}"
                ),
                190
            )


            draw_text(
                frame,
                (
                    f"Fechamento: "
                    f"{closure_score:.2f}"
                ),
                230,
                0.52
            )

            draw_text(
                frame,
                (
                    f"Palpebra: {blink_phase} "
                    f"v={aperture_velocity:+.2f}"
                ),
                265,
                0.46
            )


            next_y = 300


            if current_slow_blink_event:

                draw_text(
                    frame,
                    (
                        f"PISCADA LENTA "
                        f"{last_blink_duration:.2f}s"
                    ),
                    next_y,
                    0.52
                )


                next_y += 40


            if current_prolonged_event:

                draw_text(
                    frame,
                    (
                        f"FECHAMENTO LONGO "
                        f"{last_blink_duration:.2f}s"
                    ),
                    next_y,
                    0.52
                )


                next_y += 40


            if sustained_closure:

                draw_text(
                    frame,
                    (
                        f"OLHOS FECHADOS "
                        f"{closure_duration:.1f}s"
                    ),
                    next_y,
                    0.52
                )


                next_y += 40


            if external_prolonged:

                draw_text(
                    frame,
                    "DESVIO PROLONGADO",
                    next_y,
                    0.52
                )


        # CSV

        if (
            now
            -
            last_csv_time
            >=
            CSV_INTERVAL
        ):

            save_csv(
                visual_result
            )


            last_csv_time = now


        # Exibição do quadro

        if not show_frame(
            frame
        ):

            break


except KeyboardInterrupt:


    pass


finally:

    picam2.stop()

    detector.close()


    if csv_handle is not None:

        csv_handle.close()


    if SHOW_WINDOW:

        cv2.destroyAllWindows()


    print(
        "\nVisao encerrada."
    )


    print(
        "CSV salvo em:",
        CSV_FILE
    )
