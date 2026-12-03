"""
Compara os modelos v1, v2 e v3 nas sessões gravadas.

A linha de base vai de 20 a 120 s após seu início. A comparação usa os
primeiros 90 s da recuperação e exclui das métricas as decisões tomadas
até 20 s depois de uma tosse. Na linha de base, esses intervalos também
são desconsiderados nas amostras de GSR e nas coletas de FC.

O GSR usa GSR_SINAL = +1. O script calcula a mediana de cada segundo com
amostras e compara as medianas vizinhas. Um salto acima de 200 mV invalida
o sinal por 60 s. Com três ou mais saltos, o GSR é descartado na sessão
inteira. A referência de FC é descartada se diferir em mais de 20 bpm da
mediana da sessão.

A v1 usa os pesos 0,50/0,25/0,25, trata rosto ausente como AT = 0 e não
usa fisiologia na regra de Distraído. A v2 é o modelo adotado nas sessões
ao vivo a partir das 19h39. A v3 é exploratória. Ela usa ativação baixa
e VFC alta para Fatigado e inclui VFC não alta na regra de Focado.
"""
import csv, json, sys, types
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import numpy as np

sys.path.insert(0, "../pi")
import config_naikan as cfg
import indicadores_fisio as ind
import fuzzy_naikan as fz

A = "dados/"   # A lista S aponta para os nomes dos arquivos exportados.
D = "saida/"
TZ = timezone(timedelta(hours=-3))
cfg.GSR_SINAL = +1

S = {  # id: (participante, modo, rotulo, dec, ev, gsr, ppg, mov, resumo, tosse, status)
 "GA1":    ("Giovanna","A","Giovanna A1 (v1)","71288ca7-decisoes.csv","6ddc271a-eventos.csv","4cd751ab-bruto_gsr.csv","a3a96e37-bruto_ppg.csv","0ccd1bc3-bruto_mov.csv","1fc2bb2b-resumo.json",None,"analisar"),
 "MB1":    ("Mariana","B","Mariana B ~13h40 (v1)","315ce243-decisoes.csv","4547fbb6-eventos.csv","cd5dfa4b-bruto_gsr.csv","73f3e722-bruto_ppg.csv","48ce678d-bruto_mov.csv","b8bb1569-resumo.json",None,"analisar"),
 "GB2":    ("Giovanna","B","Giovanna B2 ~14h30 (v1)","c8b3fb6a-decisoes.csv","88a0a89f-eventos.csv","7c23d8b0-bruto_gsr.csv","290ee922-bruto_ppg.csv","b1c9adbc-bruto_mov.csv","2147f926-resumo.json",("epoch","4ebabfa3-tosse_giovanna_B2.txt"),"analisar"),
 "MA1615": ("Mariana","A","Mariana A 16h15 (v1)","e43e1768-decisoes.csv","50a37d11-eventos.csv","4f5d49f7-bruto_gsr.csv","af404279-bruto_ppg.csv","c76d3713-bruto_mov.csv","a15b7c81-resumo.json",None,"falha_hw"),
 "MA1822": ("Mariana","A","Mariana A 18h22 (v1)","55c9ed58-decisoes.csv","0e7cb8a8-eventos.csv","90e2f70a-bruto_gsr.csv","edd28dbd-bruto_ppg.csv","f98bc589-bruto_mov.csv","59409e38-resumo.json",None,"desvio_visao"),
 "MB1850": ("Mariana","B","Mariana B 18h50 (v1)","20a98db5-decisoes.csv","cb62d5c7-eventos.csv","fff39a55-bruto_gsr.csv","e2e5d81a-bruto_ppg.csv","9f870ad8-bruto_mov.csv","b7eb570c-resumo.json",None,"analisar"),
 "MB1949": ("Mariana","B","Mariana B 19h49 (v2)","09f632ea-decisoes.csv","907dc49c-eventos.csv","a846e01e-bruto_gsr.csv","73ae7657-bruto_ppg.csv","84245739-bruto_mov.csv","bea72181-resumo.json",None,"falha_gsr"),
 "MA2019": ("Mariana","A","Mariana A 20h19 (v2)","48fd8966-decisoes.csv","16309986-eventos.csv","bd3844dd-bruto_gsr.csv","f27a7ea0-bruto_ppg.csv","3f193220-bruto_mov.csv","45a8b6da-resumo.json",None,"analisar"),
 "MB2052": ("Mariana","B","Mariana B 20h52 (v2)","16192f3d-decisoes.csv","1e253f6f-eventos.csv","cf79e181-bruto_gsr.csv","73057d04-bruto_ppg.csv","0523ce73-bruto_mov.csv","00ba639a-resumo.json",None,"analisar"),
 "MB2119": ("Mariana","B","Mariana B 21h19 (v2)","cf30ffca-decisoes.csv","860c15b0-eventos.csv","dbdb9b39-bruto_gsr.csv","b5fafb1e-bruto_ppg.csv","5d6ac228-bruto_mov.csv","bcfdec47-resumo.json",None,"analisar"),
 "GB2219": ("Giovanna","B","Giovanna B 22h19 (v2)","6c7eb159-decisoes.csv","fb0e1eff-eventos.csv","fb522571-bruto_gsr.csv","783d9002-bruto_ppg.csv","40a50d4c-bruto_mov.csv","cfac919c-resumo.json",("hora",D+"tosses_GB2219.txt"),"analisar"),
 "GA2244": ("Giovanna","A","Giovanna A 22h44 (v2)","f557a691-decisoes.csv","e2f4bc10-eventos.csv","25637b16-bruto_gsr.csv","4f2a0086-bruto_ppg.csv","183647e7-bruto_mov.csv","178eb2fc-resumo.json",("hora_linhas","871008e2-tosses_giovanna_20261031_2244.txt"),"analisar"),
}
ESPERADO = {"atencao": "FOCADO", "pausa": "RELAXADO", "distracao": "DISTRAIDO",
            "estressor": "ESTRESSADO", "recuperacao": "RELAXADO"}


def fz_nome(e):
    """Converte o rótulo ESTRESSE usado nas gravações antigas."""
    return "ESTRESSADO" if e == "ESTRESSE" else e


BLOCOS = ["atencao", "pausa", "distracao", "estressor", "recuperacao"]


def ler(path, cols):
    out = []
    try:
        with open(path) as f:
            for r in csv.DictReader(f):
                try:
                    out.append(tuple(float(r[c]) for c in cols))
                except (ValueError, KeyError):
                    pass
    except FileNotFoundError:
        pass
    return out


def tosses(spec):
    if not spec:
        return []
    kind, f = spec
    p = f if f.startswith("/") else A + f
    txt = open(p).read().split()
    if kind == "epoch":
        return [float(x) for x in txt if x.replace(".", "").isdigit()]
    hh = [x for x in txt if x.count(":") == 2]
    return [datetime.strptime("2026-10-31 " + x, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=TZ).timestamp() for x in hh]


# Regras por versão do modelo
REGRAS_V1 = dict(fz.REGRAS)
REGRAS_V1["DISTRAIDO"] = [("AT_baixa", False, True), ("F_baixa", False, False)]
REGRAS_V2 = dict(fz.REGRAS)
REGRAS_V3 = dict(fz.REGRAS)
REGRAS_V3["FOCADO"] = fz.REGRAS["FOCADO"] + [("V_alta", True, False)]
FAT_FISIO = [("A_baixa", False, True), ("V_alta", False, True)]


def inferir(ent, regras, extra_fat=False):
    p = fz.pertinencias(ent)
    v = ent.get("V")
    p["V_alta"] = None if v is None else fz._rampa(v, "sobe", 1.0, 2.0)   # VFC acima do repouso (z)
    ativ = {}
    for e, ants in regras.items():
        g, ok = [], True
        for t, neg, ob in ants:
            x = p[t]
            if x is None:
                if ob:
                    ok = False
                    break
                continue
            g.append(1 - x if neg else x)
        ativ[e] = min(g) if (ok and g) else 0.0
    if extra_fat:
        g, ok = [], True
        for t, neg, ob in FAT_FISIO:
            if p[t] is None:
                ok = False
                break
            g.append(p[t])
        if ok:
            ativ["FATIGADO"] = max(ativ["FATIGADO"], min(g))
    m = max(ativ, key=ativ.get)
    return (m if ativ[m] >= cfg.LIMIAR_DECISAO else "INDETERMINADO"), ativ


class Aq:
    def __init__(self, s, mask):
        self.agora = 0
        self.d = {"G": ler(A + s[5], ["t_pi", "mv_pino"]),
                  "P": ler(A + s[6], ["t_pi", "seq", "ir", "red"]),
                  "M": ler(A + s[7], ["t_pi", "ax", "ay", "az", "gx", "gy", "gz"])}
        self.t = {k: np.array([a[0] for a in v]) for k, v in self.d.items()}
        self.mask = mask   # identifica os horários de GSR a excluir da linha de base
        self.base_mode = False

    def obter(self, tipo, desde, ate=None):
        ate = self.agora if ate is None else min(ate, self.agora)
        t = self.t[tipo]
        if len(t) == 0:
            return []
        i0, i1 = np.searchsorted(t, desde), np.searchsorted(t, ate, side="right")
        out = self.d[tipo][i0:i1]
        if self.base_mode and tipo == "G":
            out = [a for a in out if not self.mask(a[0])]
        return out


def saltos_gsr(g):
    if not g:
        return []
    t = np.array([a[0] for a in g]); v = np.array([a[1] for a in g])
    sec = np.floor(t).astype(int)
    u, idx = np.unique(sec, return_inverse=True)
    med = np.array([np.median(v[idx == i]) for i in range(len(u))])
    d = np.diff(med)
    return [float(u[i + 1]) for i in np.where(np.abs(d) > 200)[0]]


def processar(sid):
    s = S[sid]
    tt = tosses(s[9])
    tos_mask = lambda t: any(0 <= t - c <= 20 for c in tt)
    aq = Aq(s, tos_mask)
    ex = ind.ExtratorFisio(aq)
    ev = list(csv.DictReader(open(A + s[4])))
    bi = float(next(e["t"] for e in ev if e["tipo"] == "baseline_inicio"))
    bf = min(float(next(e["t"] for e in ev if e["tipo"] == "baseline_fim")), bi + 120)
    rel = types.SimpleNamespace(t=0)
    ind.time.time = lambda: rel.t
    t = bi + cfg.BASELINE_DESCARTE_S
    aq.base_mode = True
    while t <= bf:
        rel.t = aq.agora = t
        if not tos_mask(t):
            ex.amostrar_fc_baseline()
        t += 5
    aq.agora = bf
    base = ex.finalizar_baseline(bi + cfg.BASELINE_DESCARTE_S, bf)
    aq.base_mode = False

    saltos = saltos_gsr(aq.d["G"])
    gsr_sessao_ok = len(saltos) < 3
    dec = list(csv.DictReader(open(A + s[3])))
    # Compara a FC de referência com a mediana da sessão.
    fcs = []
    rows = []
    for r in dec:
        if r["bloco"] == "recuperacao" and float(r["t_no_bloco"]) > 90.5:
            continue
        ag = float(r["t"]); rel.t = aq.agora = ag
        fis = ex.calcular(ag)
        rows.append((r, fis))
        if fis["fc_bpm"]:
            fcs.append(fis["fc_bpm"])
    fc_ok = "fc_media" in base and fcs and abs(base["fc_media"] - np.median(fcs)) <= 20

    est = {k: fz.Estabilizador() for k in ("v1", "v2", "v3")}
    out = []
    for r, fis in rows:
        ag = float(r["t"])
        gsr_ok = gsr_sessao_ok and not any(0 <= ag - j <= 60 for j in saltos) and fis["gsr_valido"]
        termos = []
        if gsr_ok and fis["gsr_tonico_z"] is not None:
            termos.append((0.40, fis["gsr_tonico_z"]))
        if gsr_ok and fis["scr_termo"] is not None:
            termos.append((0.20, fis["scr_termo"]))
        if fc_ok and fis["fc_z"] is not None:
            termos.append((0.20, fis["fc_z"]))
        if fis.get("vfc_z") is not None:
            termos.append((0.20, fis["vfc_z"]))
        A2 = sum(p * v for p, v in termos) / sum(p for p, _ in termos) if termos else None
        t1 = [(0.5, x) for x in [fis["gsr_tonico_z"] if gsr_ok else None] if x is not None] + \
             [(0.25, x) for x in [fis["scr_termo"] if gsr_ok else None] if x is not None] + \
             [(0.25, x) for x in [fis["fc_z"] if fc_ok else None] if x is not None]
        A1 = sum(p * v for p, v in t1) / sum(p for p, _ in t1) if t1 else None
        st = r["visao_status"]
        at = float(r["AT"]) if r["AT"] else None
        fa = float(r["F"]) if r["F"] else None
        if st == "rosto_ausente":
            at, fa = None, None
        at1 = 0.0 if st == "rosto_ausente" else at
        V = -fis["vfc_z"] if fis.get("vfc_z") is not None else None   # inverte o escore para que VFC acima do repouso seja positiva
        M = fis["mov_rel"]
        d1, _ = inferir({"A": A1, "AT": at1, "F": fa, "M": M}, REGRAS_V1)
        d2, _ = inferir({"A": A2, "AT": at, "F": fa, "M": M}, REGRAS_V2)
        d3, _ = inferir({"A": A2, "AT": at, "F": fa, "M": M, "V": V}, REGRAS_V3, extra_fat=True)
        e1, _ = est["v1"].atualizar(d1); e2, _ = est["v2"].atualizar(d2); e3, _ = est["v3"].atualizar(d3)
        out.append(dict(bloco=r["bloco"], t=ag, tosse=tos_mask(ag), gsr_ok=gsr_ok,
                        fc=fis["fc_bpm"] is not None and fc_ok, vfc=fis.get("vfc_rmssd"),
                        visao=at is not None, e1=e1, e2=e2, e3=e3, A=A2, ao_vivo=fz_nome(r["estado_estavel"])))
    res = json.load(open(A + s[8]))
    return dict(sid=sid, s=s, base=base, saltos=saltos, gsr_sessao_ok=gsr_sessao_ok, fc_ok=bool(fc_ok),
                n_tosses=len(tt), tos_base=sum(bi <= c <= bf for c in tt), rows=out, resumo=res)


def resumir(P):
    rows = [r for r in P["rows"] if not r["tosse"]]
    n_all = len(P["rows"])
    valid = [r for r in rows if r["gsr_ok"]]
    blk = {}
    for b in BLOCOS:
        rb = [r for r in rows if r["bloco"] == b]
        if not rb:
            continue
        def pct(k):
            c = Counter(r[k] for r in rb)
            return {e: round(100 * v / len(rb), 1) for e, v in c.most_common()}
        vf = [r["vfc"] for r in rb if r["vfc"]]
        blk[b] = dict(n=len(rb), n_total=len([r for r in P["rows"] if r["bloco"] == b]),
                      v1=pct("e1"), v2=pct("e2"), v3=pct("e3"), ao_vivo=pct("ao_vivo"),
                      conc_v1=pct("e1").get(ESPERADO[b], 0), conc_v2=pct("e2").get(ESPERADO[b], 0),
                      conc_v3=pct("e3").get(ESPERADO[b], 0),
                      ativ_alta=sum(1 for r in rb if r["A"] is not None and r["A"] >= 1.0),
                      A_med=float(np.median([r["A"] for r in rb if r["A"] is not None])) if any(r["A"] is not None for r in rb) else None,
                      vfc_med=float(np.median(vf)) if vf else None, vfc_n=len(vf),
                      gsr_ok=sum(r["gsr_ok"] for r in rb), visao=sum(r["visao"] for r in rb))
    return dict(validas_pct=round(100 * len(rows) / n_all, 1) if n_all else 0,
                gsr_ok_pct=round(100 * len(valid) / max(len(rows), 1), 1), blocos=blk)


if __name__ == "__main__":
    out = {}
    for sid in S:
        P = processar(sid)
        R = resumir(P)
        r = P["resumo"]
        out[sid] = dict(rotulo=P["s"][2], participante=P["s"][0], modo=P["s"][1], status=P["s"][10],
                        saltos=len(P["saltos"]), gsr_sessao_ok=P["gsr_sessao_ok"], fc_ok=P["fc_ok"],
                        n_tosses=P["n_tosses"], tos_base=P["tos_base"],
                        vfc_base=P["base"].get("vfc_media"), fc_base=P["base"].get("fc_media"),
                        gsr_escala=P["base"].get("gsr_escala"),
                        perdas=r.get("pulseira_perdas"), lacunas=(r.get("aquisicao") or {}).get("lacunas_seq"),
                        conexoes_mudas=(r.get("aquisicao") or {}).get("conexoes_mudas"),
                        lat=r.get("latencia_ms_mediana"), **R)
        print(sid, out[sid]["validas_pct"], out[sid]["gsr_ok_pct"], "saltos", out[sid]["saltos"], "fc_ok", P["fc_ok"], flush=True)
    json.dump(out, open(D + "resultados_offline.json", "w"), indent=1, ensure_ascii=False)
