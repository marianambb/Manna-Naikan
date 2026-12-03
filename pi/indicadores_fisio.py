"""
Extrai indicadores da pulseira e os compara com a linha de base da pessoa.

O GSR fornece o nível tônico em 10 s e a taxa de respostas fásicas em 60 s.
A janela de movimento é de 10 s. O PPG fornece a frequência cardíaca (FC)
em 15 s e a variabilidade da frequência cardíaca (VFC, por RMSSD) em 60 s.

Um indicador fica como None quando faltam dados ou a qualidade é insuficiente.
"""

import time

import numpy as np

import config_naikan as cfg


# Processamento dos sinais

def media_movel(x, n):
    if n <= 1 or len(x) < n:
        return np.asarray(x, dtype=float)
    k = np.ones(n) / n
    return np.convolve(x, k, mode="valid")


def derivada_1s_gsr(mv):
    """Calcula a variação do GSR suavizado em 1 s e aplica a polaridade configurada."""
    s = media_movel(mv, 20)
    if len(s) <= 20:
        return np.array([])
    return (s[20:] - s[:-20]) * cfg.GSR_SINAL


def contar_scr(deriv, limiar):
    """Conta subidas no GSR respeitando o intervalo mínimo entre respostas."""
    refr = int(cfg.GSR_SCR_REFRATARIO_S * 20)
    n, i = 0, 0
    while i < len(deriv):
        if deriv[i] >= limiar:
            n += 1
            i += refr
        else:
            i += 1
    return n


def detectar_picos(seq, ir):
    """
    Identifica os picos do pulso no sinal infravermelho.

    Retorna os tempos, o sinal filtrado e os índices dos picos. Uma janela
    com pouco sinal ou contato insuficiente retorna None.
    """
    if len(ir) < cfg.PPG_FS * 10:
        return None

    seq = np.asarray(seq, dtype=float)
    x = np.asarray(ir, dtype=float)

    # Descarta o trecho se o infravermelho indicar falta de contato.
    if np.mean(x) < cfg.PPG_IR_MIN_CONTATO:
        return None

    # O número de sequência indica quantas amostras deveriam ter chegado.
    esperado = seq[-1] - seq[0] + 1
    if esperado <= 0 or len(seq) / esperado < 0.9:
        return None

    t = (seq - seq[0]) / cfg.PPG_FS

    # O pulso reduz a luz refletida: invertemos para picos positivos.
    x = -x
    base = media_movel(x, int(cfg.PPG_FS))           # tendência de 1 s
    off = (len(x) - len(base)) // 2
    x = x[off:off + len(base)] - base
    t = t[off:off + len(base)]
    x = media_movel(x, 5)
    t = t[2:2 + len(x)]
    if len(x) < cfg.PPG_FS * 5:
        return None

    limiar = 0.5 * np.std(x)
    viz = 15                      # 0,15 s para cada lado
    dist_min = int(cfg.PPG_FS * 60.0 / cfg.FC_MAX)

    picos = []
    for i in range(viz, len(x) - viz):
        if x[i] > limiar and x[i] == np.max(x[i - viz:i + viz + 1]):
            if not picos or i - picos[-1] >= dist_min:
                picos.append(i)
    return t, x, picos


def frequencia_cardiaca(seq, ir):
    """Estima a FC em bpm e informa a qualidade da janela usada no cálculo."""
    d = detectar_picos(seq, ir)
    if d is None:
        return None, 0.0
    t, _, picos = d

    if len(picos) < 6:
        return None, 0.0

    ibi = np.diff(t[picos])
    ibi = ibi[(ibi >= 60.0 / cfg.FC_MAX) & (ibi <= 60.0 / cfg.FC_MIN)]
    if len(ibi) < 5:
        return None, 0.0

    med = np.median(ibi)
    qualidade = float(np.mean(np.abs(ibi - med) <= 0.20 * med))
    if qualidade < 0.7:
        return None, qualidade
    return 60.0 / med, qualidade


def vfc_rmssd(seq, ir):
    """
    Estima a VFC em milissegundos pelo RMSSD dos intervalos entre batimentos.

    Refina o tempo de cada pico por interpolação parabólica para reduzir
    o efeito do passo de 10 ms da amostragem. Usa pares de intervalos
    consecutivos dentro da faixa de FC, com desvio de até 20% da mediana
    e diferença de até 20% entre vizinhos.

    Retorna (rmssd_ms, qualidade, n_pares). Se a janela for insuficiente,
    rmssd_ms fica como None.
    """
    d = detectar_picos(seq, ir)
    if d is None:
        return None, 0.0, 0
    t, x, picos = d
    if len(picos) < cfg.VFC_MIN_PARES + 2:
        return None, 0.0, 0

    dt = 1.0 / cfg.PPG_FS
    tp = []
    for i in picos:
        y0, y1, y2 = x[i - 1], x[i], x[i + 1]
        den = y0 - 2 * y1 + y2
        delta = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        tp.append(t[i] + float(np.clip(delta, -0.5, 0.5)) * dt)

    ibi = np.diff(np.asarray(tp))
    faixa = (ibi >= 60.0 / cfg.FC_MAX) & (ibi <= 60.0 / cfg.FC_MIN)
    if faixa.sum() < 5:
        return None, 0.0, 0
    med = np.median(ibi[faixa])
    valido = faixa & (np.abs(ibi - med) <= 0.20 * med)
    qualidade = float(np.mean(valido))

    dif = np.diff(ibi)
    par_ok = valido[1:] & valido[:-1] & (np.abs(dif) <= 0.20 * ibi[:-1])
    n_pares = int(par_ok.sum())
    if qualidade < cfg.VFC_QUALIDADE_MIN or n_pares < cfg.VFC_MIN_PARES:
        return None, qualidade, n_pares
    rmssd = float(np.sqrt(np.mean(dif[par_ok] ** 2)) * 1000.0)
    return rmssd, qualidade, n_pares


def intensidade_movimento(mov):
    """Retorna o desvio do módulo da aceleração (g) e a média do módulo do giro (graus/s)."""
    a = np.asarray(mov, dtype=float)
    acc = np.sqrt(a[:, 1] ** 2 + a[:, 2] ** 2 + a[:, 3] ** 2)
    giro = np.sqrt(a[:, 4] ** 2 + a[:, 5] ** 2 + a[:, 6] ** 2)
    return float(np.std(acc)), float(np.mean(giro))


# Extração dos indicadores

class ExtratorFisio:

    def __init__(self, aquisicao):
        self.aq = aquisicao
        self.base = None
        self._fc_baseline = []
        self._vfc_baseline = []

    # Linha de base

    def amostrar_fc_baseline(self):
        """Acumula estimativas de FC de várias janelas durante a linha de base."""
        if not cfg.USAR_FC:
            return
        agora = time.time()
        fc, _ = self._fc_atual(agora)
        if fc is not None:
            self._fc_baseline.append(fc)
        if cfg.USAR_VFC:
            v, _, _ = self._vfc_atual(agora)
            if v is not None:
                self._vfc_baseline.append(v)

    def finalizar_baseline(self, t_ini, t_fim):
        """Calcula e resume os valores de referência da pessoa."""
        base = {}

        g = np.array(self.aq.obter("G", t_ini, t_fim), dtype=float)
        if len(g) >= 20 * 30:
            mv = g[:, 1]
            validos = (mv > cfg.GSR_MV_MIN) & (mv < cfg.GSR_MV_MAX)
            if np.mean(validos) > 0.9:
                # medianas de 1 s
                n = len(mv) // 20
                med1 = np.median(mv[:n * 20].reshape(n, 20), axis=1)
                base["gsr_media"] = float(np.mean(med1))
                base["gsr_escala"] = float(max(np.std(med1),
                                               0.02 * abs(np.mean(med1)),
                                               cfg.GSR_ESCALA_MIN_MV))
                d = derivada_1s_gsr(mv)
                mad = np.median(np.abs(d - np.median(d))) * 1.4826
                base["scr_limiar"] = float(max(cfg.GSR_SCR_MIN_MV, 4.0 * mad))
                dur_min = (t_fim - t_ini) / 60.0
                base["scr_taxa"] = contar_scr(d, base["scr_limiar"]) / max(dur_min, 0.5)

        m = self.aq.obter("M", t_ini, t_fim)
        if len(m) >= 50 * 30:
            std_acc, giro = intensidade_movimento(m)
            base["mov_std_acc"] = max(std_acc, cfg.MOV_STD_ACC_MIN)
            base["mov_giro"] = max(giro, cfg.MOV_GIRO_MIN)

        if len(self._fc_baseline) >= 3:
            fc = np.array(self._fc_baseline)
            base["fc_media"] = float(np.mean(fc))
            base["fc_escala"] = float(max(np.std(fc), cfg.FC_ESCALA_MIN))

        if len(self._vfc_baseline) >= 3:
            v = np.array(self._vfc_baseline)
            base["vfc_media"] = float(np.median(v))
            base["vfc_escala"] = float(max(np.std(v),
                                           cfg.VFC_ESCALA_REL * base["vfc_media"],
                                           cfg.VFC_ESCALA_MIN_MS))
        base["vfc_amostras"] = len(self._vfc_baseline)

        self.base = base
        return base

    # Indicadores da janela atual

    def _fc_atual(self, agora):
        p = self.aq.obter("P", agora - cfg.PPG_JANELA_S)
        if len(p) < cfg.PPG_FS * 10:
            return None, 0.0
        arr = np.array(p, dtype=float)
        return frequencia_cardiaca(arr[:, 1], arr[:, 2])

    def _vfc_atual(self, agora):
        p = self.aq.obter("P", agora - cfg.VFC_JANELA_S)
        if len(p) < cfg.PPG_FS * cfg.VFC_JANELA_S * 0.8:
            return None, 0.0, 0
        arr = np.array(p, dtype=float)
        return vfc_rmssd(arr[:, 1], arr[:, 2])

    def calcular(self, agora=None):
        """Calcula os indicadores da janela atual e usa None para dados ausentes."""
        agora = agora or time.time()
        b = self.base or {}
        r = {
            "gsr_valido": False, "gsr_mv_pino": None, "gsr_tonico_z": None,
            "scr_taxa": None, "scr_termo": None,
            "mov_rel": None, "fc_bpm": None, "fc_qualidade": 0.0, "fc_z": None,
            "vfc_rmssd": None, "vfc_qualidade": 0.0, "vfc_z": None,
            "ativacao": None,
        }

        # GSR
        g = self.aq.obter("G", agora - cfg.GSR_JANELA_FASICA_S)
        if len(g) >= 20 * 3:
            arr = np.array(g, dtype=float)
            recente = arr[arr[:, 0] >= agora - cfg.GSR_JANELA_TONICA_S, 1]
            ultimos3 = arr[arr[:, 0] >= agora - 3.0, 1]
            if (len(ultimos3) >= 30 and
                    np.all((ultimos3 > cfg.GSR_MV_MIN) & (ultimos3 < cfg.GSR_MV_MAX))):
                r["gsr_valido"] = True
                tonico = float(np.median(recente))
                r["gsr_mv_pino"] = tonico
                if "gsr_media" in b:
                    r["gsr_tonico_z"] = cfg.GSR_SINAL * (tonico - b["gsr_media"]) / b["gsr_escala"]
                    d = derivada_1s_gsr(arr[:, 1])
                    dur_min = max((arr[-1, 0] - arr[0, 0]) / 60.0, 0.25)
                    taxa = contar_scr(d, b["scr_limiar"]) / dur_min
                    r["scr_taxa"] = taxa
                    r["scr_termo"] = float(np.clip(
                        (taxa - b["scr_taxa"]) / max(2.0, b["scr_taxa"]), -2.0, 3.0))

        # Movimento
        m = self.aq.obter("M", agora - cfg.MOV_JANELA_S)
        if len(m) >= 50 * 3 and "mov_std_acc" in b:
            std_acc, giro = intensidade_movimento(m)
            r["mov_rel"] = max(std_acc / b["mov_std_acc"], giro / b["mov_giro"])

        # FC
        if cfg.USAR_FC:
            fc, q = self._fc_atual(agora)
            r["fc_bpm"], r["fc_qualidade"] = fc, q
            if fc is not None and "fc_media" in b:
                r["fc_z"] = (fc - b["fc_media"]) / b["fc_escala"]

        # VFC
        # Invertemos o escore z para que RMSSD abaixo do repouso contribua para a ativação.
        if cfg.USAR_VFC:
            v, qv, _ = self._vfc_atual(agora)
            r["vfc_rmssd"], r["vfc_qualidade"] = v, qv
            if v is not None and "vfc_media" in b:
                r["vfc_z"] = float(np.clip(-(v - b["vfc_media"]) / b["vfc_escala"], -3.0, 3.0))

        # Índice de ativação
        termos = []
        if r["gsr_tonico_z"] is not None:
            termos.append((cfg.PESO_GSR_TONICO, r["gsr_tonico_z"]))
        if r["scr_termo"] is not None:
            termos.append((cfg.PESO_GSR_FASICO, r["scr_termo"]))
        if r["fc_z"] is not None:
            termos.append((cfg.PESO_FC, r["fc_z"]))
        if r["vfc_z"] is not None:
            termos.append((cfg.PESO_VFC, r["vfc_z"]))
        if termos:
            soma_p = sum(p for p, _ in termos)
            r["ativacao"] = float(sum(p * v for p, v in termos) / soma_p)

        return r
