"""
Reúne os caminhos e os parâmetros da sessão, dos sensores e do biofeedback.

Os limiares fuzzy foram definidos para o projeto. Registre os valores
usados ao descrever uma sessão ou comparar versões do modelo.
"""

from pathlib import Path

# Caminhos

PASTA_BASE = Path.home() / "naikan"
PASTA_SESSOES = PASTA_BASE / "sessoes"
PASTA_AUDIOS = PASTA_BASE / "audios"

# Script de visão padrão. A opção --script-visao pode indicar outro caminho.
SCRIPT_VISAO = PASTA_BASE / "visao" / "visao_v213.py"

# Rede (pulseira)

TCP_HOST = "0.0.0.0"
TCP_PORTA = 5000

# O histórico em memória deve cobrir a linha de base.
HISTORICO_S = 260

# Fechamos a conexão após esse tempo sem dados para o ESP32 poder reconectar.
SILENCIO_MAX_S = 5.0

# Checagem da pulseira
PULSEIRA_TOLERANCIA_S = 3.0      # tempo sem GSR antes do aviso de perda de sinal
PULSEIRA_CHECAGEM_S = 10.0       # janela usada para checar a taxa de GSR
PULSEIRA_TAXA_MIN_HZ = 18.0      # mínimo para iniciar a sessão, com GSR nominal de 20 Hz
PULSEIRA_AVISO_REPETIR_S = 30.0  # repete o aviso de voz enquanto estiver sem sinal

# Áudio e LEDs (mesmos do teste com a Francisca)

APLAY_DISPOSITIVO = "plughw:2,0"

NUM_LEDS = 12
BRILHO_LED = 0.10          # limite aprovado para o anel WS2812B
LED_FPS = 30
LED_TRANSICAO_S = 1.5      # transição gradual entre estados

# Duração das etapas, em segundos

BASELINE_S = 120
BASELINE_DESCARTE_S = 20   # trecho inicial descartado da linha de base

# Cada bloco tem nome, duração e chave do áudio de anúncio.
BLOCOS_PADRAO = [
    ("atencao",      180, "bloco_atencao"),
    ("pausa",        120, "bloco_pausa"),
    ("distracao",    180, "bloco_distracao"),
    ("estressor",    120, "bloco_estressor"),
    ("recuperacao",  90, "bloco_recuperacao"),
]

# O sorteio usa as variantes ainda inéditas para a pessoa.
# Ao reiniciar a lista, a variante da última sessão fica fora do sorteio.
ESTRESSOR_VARIANTES = [
    "estressor_v1", "estressor_v2", "estressor_v3",
    "estressor_v4", "estressor_v5", "estressor_v6",
]

# Bloco opcional de teste, ativado com --com-fadiga-simulada.
BLOCO_FADIGA_SIMULADA = ("fadiga_simulada", 60, "bloco_fadiga_simulada")

# Decisão

INTERVALO_DECISAO_S = 5.0
LIMIAR_DECISAO = 0.65       # grau mínimo de ativação da regra fuzzy
PERSISTENCIA_N = 2          # decisões consecutivas para confirmar a troca de estado

# GSR

# O divisor de 10 kΩ / 10 kΩ reduz à metade a tensão que chega ao ADC.
FATOR_DIVISOR = 2.0

# Use +1 quando a tensão aumenta com a ativação e -1 quando diminui.

GSR_SINAL = +1

GSR_MV_MIN = 30.0           # abaixo desse valor, o sinal é inválido (mV no pino)
GSR_MV_MAX = 2450.0         # limite superior para evitar saturação do ADC
GSR_JANELA_TONICA_S = 10.0
GSR_JANELA_FASICA_S = 60.0
GSR_SCR_MIN_MV = 4.0        # amplitude mínima de uma resposta fásica (mV no pino)
GSR_SCR_REFRATARIO_S = 2.0
GSR_ESCALA_MIN_MV = 5.0     # valor mínimo para o desvio da linha de base

# Movimento

MOV_JANELA_S = 10.0
MOV_STD_ACC_MIN = 0.005     # g
MOV_GIRO_MIN = 2.0          # graus/s

# PPG e frequência cardíaca

USAR_FC = True
PPG_FS = 100.0
PPG_JANELA_S = 15.0
PPG_IR_MIN_CONTATO = 50000  # média inferior ao limite indica falta de contato
FC_MIN, FC_MAX = 40.0, 180.0
FC_ESCALA_MIN = 3.0         # bpm

# A v2 calcula a VFC (RMSSD) em uma janela móvel com intervalos válidos.
USAR_VFC = True
VFC_JANELA_S = 60.0
VFC_MIN_PARES = 20          # pares de intervalos consecutivos válidos
VFC_QUALIDADE_MIN = 0.6     # fração de intervalos válidos na janela
VFC_ESCALA_MIN_MS = 5.0     # valor mínimo para o desvio da linha de base (ms)
VFC_ESCALA_REL = 0.15       # ou 15% da RMSSD de repouso, o que for maior

# Os pesos são renormalizados entre os indicadores disponíveis.
# Na v1, o GSR tônico tinha peso 0,50. O GSR fásico e a FC usavam 0,25 cada.
PESO_GSR_TONICO = 0.40
PESO_GSR_FASICO = 0.20
PESO_FC = 0.20
PESO_VFC = 0.20             # VFC abaixo do repouso contribui para a ativação

MODELO_VERSAO = "v2"

# Visão

VISAO_JANELA_S = 5.0
VISAO_SEM_LINHAS_ROSTO_AUSENTE_S = 3.0
VISAO_CONFIANCA_MIN = 0.40

# Funções de pertinência. Cada rampa tem um início e um fim.
# A é o índice de ativação em unidades de desvio da linha de base.
# AT é o attention_score do script de visão (0 a 1).
# F é o fatigue_score do script de visão (0 a 1).
# M é a razão entre o movimento atual e o da linha de base.

PERT = {
    "A_baixa":  ("desce", -0.8, 0.2),
    "A_alta":   ("sobe",   1.0, 2.0),
    "AT_baixa": ("desce",  0.45, 0.70),
    "AT_alta":  ("sobe",   0.60, 0.85),
    "F_baixa":  ("desce",  0.25, 0.45),
    "F_alta":   ("sobe",   0.35, 0.60),
    "M_baixa":  ("desce",  2.0, 4.0),
    "M_alta":   ("sobe",   2.0, 4.0),
}

# Biofeedback no modo B

VOZ_INTERVALO_MIN_S = 90       # intervalo entre orientações por voz
VOZ_MESMO_ESTADO_MIN_S = 180   # intervalo para repetir a mesma orientação
VOZ_PERSISTENCIA_NEGATIVO_S = 15   # distraído, estressado ou fatigado
VOZ_PERSISTENCIA_POSITIVO_S = 60   # focado ou relaxado
VOZ_POSITIVO_INTERVALO_S = 300

# Estes limiares definem quando citar o estado predominante na fala final.
FALA_FINAL_MIN_PCT = 30.0      # mínimo para citar o estado
FALA_FINAL_MARGEM_PCT = 10.0   # vantagem mínima em pontos percentuais

# Calibração guiada
CAL_REPETIR_INSTRUCAO_S = 12
CAL_AVISO_ROSTO_S = 10
