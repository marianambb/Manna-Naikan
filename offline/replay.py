"""
Recalcula as decisões de uma sessão e compara com o registro original.

Passe a pasta do modelo e os CSV de decisões, eventos, GSR, PPG e movimento,
nessa ordem. O último argumento, opcional, é o valor de GSR_SINAL.

O script imprime um JSON com a distribuição dos estados por bloco, a
concordância com o registro e um resumo da VFC.
"""
import csv
import json
import sys
import types
from collections import Counter, defaultdict

pasta_modelo, f_dec, f_ev, f_gsr, f_ppg, f_mov = sys.argv[1:7]
gsr_sinal = float(sys.argv[7]) if len(sys.argv) > 7 else None
sys.path.insert(0, pasta_modelo)

import numpy as np  
import config_naikan as cfg 
if gsr_sinal is not None:
    cfg.GSR_SINAL = gsr_sinal
import indicadores_fisio as ind  
import fuzzy_naikan as fz  


def ler(path, cols):
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                out.append(tuple(float(r[c]) for c in cols))
            except (ValueError, KeyError):
                pass
    return out


class AqFalsa:
    def __init__(self):
        self.agora = 0.0
        self.d = {
            "G": ler(f_gsr, ["t_pi", "mv_pino"]),
            "P": ler(f_ppg, ["t_pi", "seq", "ir", "red"]),
            "M": ler(f_mov, ["t_pi", "ax", "ay", "az", "gx", "gy", "gz"]),
        }
        self.t = {k: np.array([a[0] for a in v]) for k, v in self.d.items()}

    def obter(self, tipo, desde, ate=None):
        ate = self.agora if ate is None else min(ate, self.agora)
        t = self.t[tipo]
        if len(t) == 0:
            return []
        i0, i1 = np.searchsorted(t, desde), np.searchsorted(t, ate, side="right")
        return self.d[tipo][i0:i1]


aq = AqFalsa()
ex = ind.ExtratorFisio(aq)

ev = list(csv.DictReader(open(f_ev)))
t_bi = float(next(e["t"] for e in ev if e["tipo"] == "baseline_inicio"))
t_bf = float(next(e["t"] for e in ev if e["tipo"] == "baseline_fim"))

relogio = types.SimpleNamespace(t=0.0)
ind.time.time = lambda: relogio.t
t = t_bi + cfg.BASELINE_DESCARTE_S
while t <= t_bf:
    relogio.t = aq.agora = t
    ex.amostrar_fc_baseline()
    t += cfg.INTERVALO_DECISAO_S
aq.agora = t_bf
base = ex.finalizar_baseline(t_bi + cfg.BASELINE_DESCARTE_S, t_bf)

v2 = hasattr(cfg, "MODELO_VERSAO")
estab = fz.Estabilizador()
por_bloco = defaultdict(Counter)
iguais = total = 0
vfc_vals = defaultdict(list)
mudancas = []
for r in csv.DictReader(open(f_dec)):
    ag = float(r["t"])
    relogio.t = aq.agora = ag
    fis = ex.calcular(ag)
    st = r["visao_status"]
    at = float(r["AT"]) if r["AT"] not in ("",) else None
    fa = float(r["F"]) if r["F"] not in ("",) else None
    if st == "rosto_ausente":
        at, fa = (None, None) if v2 else (0.0, None)
    ent = {"A": fis["ativacao"], "AT": at, "F": fa, "M": fis["mov_rel"]}
    dec, ativ, _ = fz.inferir(ent)
    est, _ = estab.atualizar(dec)
    por_bloco[r["bloco"]][est] += 1
    total += 1
    log_est = "ESTRESSADO" if r["estado_estavel"] == "ESTRESSE" else r["estado_estavel"]   # rótulo usado nos registros antigos
    iguais += (est == log_est)
    if est != log_est:
        mudancas.append((r["bloco"], r["t_no_bloco"], log_est, est))
    if fis.get("vfc_rmssd") is not None:
        vfc_vals[r["bloco"]].append(fis["vfc_rmssd"])
    vfc_vals["_janelas_" + r["bloco"]].append(1)

res = {
    "baseline": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in base.items()},
    "blocos": {b: {k: round(100 * v / sum(c.values()), 1) for k, v in c.most_common()}
               for b, c in por_bloco.items()},
    "igual_ao_log_%": round(100 * iguais / total, 1),
    "vfc_por_bloco": {b: {"n": len(v), "disp_%": round(100 * len(v) / len(vfc_vals["_janelas_" + b]), 1),
                          "mediana_ms": round(float(np.median(v)), 1)}
                      for b, v in vfc_vals.items() if not b.startswith("_") and v},
    "diferencas_exemplo": mudancas[:8],
}
print(json.dumps(res, ensure_ascii=False, indent=1))
