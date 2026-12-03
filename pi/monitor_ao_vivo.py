"""
Mostra os sinais, os indicadores e as decisões a partir dos CSV da sessão.

Em outro terminal do Raspberry Pi, execute python3 monitor_ao_vivo.py para
acompanhar a sessão mais recente. Use --pasta CAMINHO para escolher uma
sessão ou --replay CAMINHO --velocidade 10 para ensaiar com uma gravação.
"""
import argparse
import csv
import io
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Patch

PASTA_SESSOES = Path.home() / "naikan" / "sessoes"
LIMIAR = 0.65

CORES = {"FOCADO": "#2b6cb0", "RELAXADO": "#2f855a", "DISTRAIDO": "#d69e2e",
         "ESTRESSADO": "#c53030", "FATIGADO": "#6b46c1", "INDETERMINADO": "#a0aec0"}
ROT = {"FOCADO": "Focado", "RELAXADO": "Relaxado", "DISTRAIDO": "Distraído",
       "ESTRESSADO": "Estressado", "FATIGADO": "Fatigado", "INDETERMINADO": "Indeterminado"}
BLOCOS = {"atencao": "Atenção", "pausa": "Pausa", "distracao": "Distração",
          "estressor": "Estressor", "recuperacao": "Recuperação", "_baseline": "Linha de base"}
REGRAS = ("Focado = AT alta E F baixa (E NÃO A alta)\n"
          "Relaxado = A baixa (E F baixa, M baixa, NÃO AT alta)\n"
          "Distraído = AT baixa (E F baixa, NÃO A alta)\n"
          "Estressado = A alta (E M baixa, NÃO F alta)\n"
          "Fatigado = F alta (E NÃO A alta)\n"
          f"Decisão: maior grau ≥ {LIMIAR:.2f}; troca após 2 iguais")


# Leitura dos CSV
class Cauda:
    """Lê um CSV em crescimento, devolvendo só as linhas novas e completas."""

    def __init__(self, caminho):
        self.caminho = Path(caminho)
        self.f = None
        self.cab = None
        self.resto = ""

    def novas(self):
        if self.f is None:
            if not self.caminho.exists():
                return []
            self.f = open(self.caminho, newline="")
        bloco = self.resto + self.f.read()
        if not bloco:
            return []
        linhas = bloco.split("\n")
        self.resto = linhas.pop()          # Guarda a última linha até ela estar completa.
        if not linhas:
            return []
        rows = list(csv.reader(io.StringIO("\n".join(linhas))))
        if self.cab is None and rows:
            self.cab = rows.pop(0)
        return [dict(zip(self.cab, r)) for r in rows if len(r) == len(self.cab)]


def nome_estado(e):
    """Converte o rótulo ESTRESSE usado nas gravações antigas."""
    return "ESTRESSADO" if e == "ESTRESSE" else e


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


class Dados:
    def __init__(self, pasta):
        self.pasta = Path(pasta)
        self.c = {k: Cauda(self.pasta / f) for k, f in
                  {"ev": "eventos.csv", "dec": "decisoes.csv",
                   "gsr": "bruto_gsr.csv", "ppg": "bruto_ppg.csv"}.items()}
        self.ev, self.dec = [], []
        self.gsr_t, self.gsr_v, self.ppg_t, self.ppg_v, self.ppg_seq = [], [], [], [], []
        self.t0 = None

    def atualizar(self):
        for r in self.c["ev"].novas():
            self.ev.append((num(r["t"]), r["tipo"], r["detalhe"]))
            if self.t0 is None:
                self.t0 = num(r["t"])
        self.dec += self.c["dec"].novas()
        for r in self.c["gsr"].novas():
            self.gsr_t.append(num(r["t_pi"]))
            self.gsr_v.append(num(r["mv_pino"]))
        for r in self.c["ppg"].novas():
            self.ppg_t.append(num(r["t_pi"]))
            self.ppg_v.append(num(r["ir"]))
            self.ppg_seq.append(num(r["seq"]))


def sessao_mais_recente():
    pastas = [p for p in PASTA_SESSOES.glob("2*") if (p / "eventos.csv").exists()]
    if not pastas:
        raise SystemExit(f"Nenhuma sessão encontrada em {PASTA_SESSOES}")
    return max(pastas, key=lambda p: (p / "eventos.csv").stat().st_mtime)


# Painel
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", help="pasta da sessão (padrão: a mais recente)")
    ap.add_argument("--replay", help="pasta de uma sessão gravada, para ensaio")
    ap.add_argument("--velocidade", type=float, default=1.0, help="no replay: 1 = tempo real")
    ap.add_argument("--foto", type=float, help="salva uma imagem do monitor no minuto N da sessão e sai")
    ap.add_argument("--janela-min", type=float, default=0, help="mostrar só os últimos N min (0 = sessão toda)")
    a = ap.parse_args()

    pasta = Path(a.replay or a.pasta) if (a.replay or a.pasta) else sessao_mais_recente()
    d = Dados(pasta)
    replay = a.replay is not None
    inicio_real = time.time()
    print(f"Monitor lendo: {pasta}{'  (replay x%g)' % a.velocidade if replay else ''}")

    def agora():
        if a.foto is not None:
            return (d.t0 or 0) + a.foto * 60
        if replay:
            return (d.t0 or 0) + (time.time() - inicio_real) * a.velocidade
        return time.time()

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(16, 9))
    try:
        fig.canvas.manager.set_window_title("NAÍKAN — monitor ao vivo")
    except Exception:
        pass
    gs = fig.add_gridspec(7, 3, width_ratios=[2.2, 0.05, 1], height_ratios=[1, 1, 1, 1, 1, 1, 0.45],
                          left=0.06, right=0.98, top=0.92, bottom=0.10, hspace=0.25, wspace=0.08)
    nomes = ["GSR (mV)", "FC (bpm)", "VFC RMSSD (ms)", "Visão", "Ativação A (z)", "Movimento M", "Estado"]
    ax = [fig.add_subplot(gs[0, 0])]
    for i in range(1, 7):
        ax.append(fig.add_subplot(gs[i, 0], sharex=ax[0]))
    for axi, n in zip(ax, nomes):
        axi.set_ylabel(n, fontsize=8.5)
    ax[6].set_yticks([])
    for axi in ax[:6]:
        axi.tick_params(labelbottom=False)
    ax[6].set_xlabel("Tempo desde o início da sessão (min)")
    ax[3].set_ylim(-0.05, 1.05)

    l_gsr, = ax[0].plot([], [], lw=0.7, color="#333")
    l_fc, = ax[1].plot([], [], ".-", ms=3, lw=0.8, color="#c53030")
    l_vfc, = ax[2].plot([], [], ".-", ms=3, lw=0.8, color="#6b46c1")
    l_at, = ax[3].plot([], [], lw=1, color="#2b6cb0", label="Atenção (AT)")
    l_f, = ax[3].plot([], [], lw=1, color="#d69e2e", label="Fadiga (F)")
    ax[3].legend(fontsize=7.5, loc="lower left", ncol=2, frameon=False)
    l_a, = ax[4].plot([], [], lw=1, color="#222")
    ax[4].axhspan(1.0, 1e3, color="#c53030", alpha=0.08)    # A alta
    ax[4].axhspan(-1e3, 0.2, color="#2f855a", alpha=0.08)   # A baixa
    ax[4].axhline(0, lw=0.5, ls=":", color="#888")
    l_m, = ax[5].plot([], [], lw=0.8, color="#718096")
    ax[5].axhspan(4, 1e3, color="#718096", alpha=0.08)

    # coluna da direita
    dir_ = gs[:, 2].subgridspec(4, 1, height_ratios=[1.5, 1.15, 1.0, 0.9], hspace=0.45)
    ax_txt = fig.add_subplot(dir_[0]); ax_txt.axis("off")
    ax_bar = fig.add_subplot(dir_[1])
    ax_pul = fig.add_subplot(dir_[2])
    ax_reg = fig.add_subplot(dir_[3]); ax_reg.axis("off")
    ax_reg.text(0, 0.95, "Regras fuzzy (obrigatório; opcionais entre parênteses)\n" + REGRAS,
                fontsize=7.6, va="top", transform=ax_reg.transAxes, linespacing=1.45)

    estados = ["RELAXADO", "FOCADO", "DISTRAIDO", "ESTRESSADO", "FATIGADO"]
    barras = ax_bar.barh(range(5), [0] * 5, color=[CORES[e] for e in estados])
    ax_bar.set_yticks(range(5), [ROT[e] for e in estados])
    ax_bar.set_xlim(0, 1)
    ax_bar.axvline(LIMIAR, color="black", lw=1, ls="--")
    ax_bar.text(LIMIAR + 0.01, 4.35, f"limiar {LIMIAR:.2f}", fontsize=7.5, va="center")
    ax_bar.set_title("Grau de cada regra fuzzy (janela atual)", fontsize=9)
    ax_bar.invert_yaxis()

    l_pul, = ax_pul.plot([], [], lw=1.2, color="#c53030")
    ax_pul.set_title("Pulso (PPG infravermelho, últimos 8 s)", fontsize=9)
    ax_pul.set_yticks([])
    ax_pul.set_xlabel("segundos", fontsize=8)

    t_titulo = fig.suptitle("", fontsize=13, fontweight="bold")
    t_fase = ax_txt.text(0.0, 1.0, "", fontsize=14, transform=ax_txt.transAxes, va="top")
    t_estado = ax_txt.text(0.0, 0.62, "", fontsize=24, fontweight="bold", transform=ax_txt.transAxes,
                           va="top", color="white",
                           bbox=dict(boxstyle="round,pad=0.4", fc=CORES["INDETERMINADO"], ec="none"))
    t_info = ax_txt.text(0.0, 0.2, "", fontsize=8.5, transform=ax_txt.transAxes, va="top", color="#444")
    fig.legend(handles=[Patch(color=CORES[e], label=ROT[e]) for e in CORES], loc="lower left",
               ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.05, 0.0))

    dinamicos = []   # faixas de bloco/estado redesenhadas a cada quadro

    def quadro(_):
        d.atualizar()
        if d.t0 is None:
            t_titulo.set_text("Aguardando a sessão começar…")
            return
        now = agora()
        mn = lambda t: (np.asarray(t, float) - d.t0) / 60
        xmax = max(mn([now])[0], 0.5)
        xmin = max(0, xmax - a.janela_min) if a.janela_min else 0

        # fases / blocos a partir dos eventos
        for art in dinamicos:
            art.remove()
        dinamicos.clear()
        fases, fase_atual, participante = [], "Preparação", ""
        for t, tipo, det in d.ev:
            if t > now:
                break
            if tipo == "sessao_inicio":
                participante = det.replace("participante=", "").replace(" modo=", " · modo ")
            elif tipo.startswith("cal_"):
                fase_atual = "Calibração da câmera"
            elif tipo == "baseline_inicio":
                fases.append(["_baseline", t, None]); fase_atual = BLOCOS["_baseline"]
            elif tipo == "bloco_inicio":
                fases.append([det, t, None]); fase_atual = BLOCOS.get(det, det)
            elif tipo in ("baseline_fim", "bloco_fim") and fases:
                fases[-1][2] = t
            elif tipo == "sessao_fim":
                fase_atual = "Sessão encerrada"
        for i, (b, ini, fim) in enumerate(fases):
            x0, x1 = mn([ini])[0], mn([fim if fim else now])[0]
            for axi in ax[:6]:
                dinamicos.append(axi.axvspan(x0, x1, color="#edf2f7" if i % 2 else "#f7fafc", zorder=0, lw=0))
            dinamicos.append(ax[0].text((x0 + x1) / 2, 1.02, BLOCOS.get(b, b), ha="center", va="bottom",
                                        fontsize=8.5, transform=ax[0].get_xaxis_transform()))

        # ---- sinais brutos
        gt = np.asarray(d.gsr_t); k = gt <= now
        if k.any():
            l_gsr.set_data(mn(gt[k])[::2], np.asarray(d.gsr_v)[k][::2])
        pt = np.asarray(d.ppg_t)
        n_ok = int(np.searchsorted(pt, now, side="right"))
        if n_ok > 1000:
            v = np.asarray(d.ppg_v[n_ok - 1000:n_ok])          # ~10 s a 100 Hz
            sq = np.asarray(d.ppg_seq[n_ok - 1000:n_ok])
            ts = (sq - sq[-1]) / 100.0                           # tempo de amostragem calculado pela sequência
            v = np.convolve(v, np.ones(7) / 7, mode="same")      # passa-baixa simples (ruído)
            v = -(v - np.convolve(v, np.ones(75) / 75, mode="same"))  # remove a tendência e inverte o pulso
            k2 = (ts >= -8) & (np.arange(len(ts)) < len(ts) - 60)   # descarta a borda do filtro
            if k2.sum() > 50:
                l_pul.set_data(ts[k2], v[k2])
                ax_pul.set_xlim(-8, 0)
                m = np.nanpercentile(np.abs(v[k2]), 98) or 1
                ax_pul.set_ylim(-1.4 * m, 1.4 * m)

        # ---- decisões (a cada 5 s)
        dec = [r for r in d.dec if num(r["t"]) <= now]
        if dec:
            x = mn([num(r["t"]) for r in dec])
            col = lambda c: np.array([num(r.get(c)) for r in dec])
            l_fc.set_data(x, col("fc_bpm")); l_vfc.set_data(x, col("vfc_rmssd"))
            l_at.set_data(x, col("AT")); l_f.set_data(x, col("F"))
            l_a.set_data(x, col("A")); l_m.set_data(x, col("M"))
            for i, r in enumerate(dec):
                e = nome_estado(r["estado_estavel"])
                dinamicos.append(ax[6].axvspan(x[i] - 5 / 60, x[i], color=CORES.get(e, "#a0aec0"), lw=0))
            u = dec[-1]
            for b, e in zip(barras, estados):
                v = u.get("ativ_" + e.lower())
                if v is None and e == "ESTRESSADO":
                    v = u.get("ativ_estresse")          # coluna usada nos registros antigos
                v = num(v)
                b.set_width(0 if np.isnan(v) else v)
            est = nome_estado(u["estado_estavel"])
            t_estado.set_text(f" {ROT.get(est, est)} ")
            t_estado.get_bbox_patch().set_facecolor(CORES.get(est, "#a0aec0"))
            visao = "rosto não detectado" if u.get("visao_status") == "rosto_ausente" else u.get("visao_status", "")
            t_info.set_text(f"Decisão desta janela: {ROT.get(nome_estado(u['decisao']), u['decisao'])}\n"
                            f"FC {u.get('fc_bpm') or '–'} bpm · VFC {u.get('vfc_rmssd') or '–'} ms · "
                            f"GSR {u.get('gsr_mv_pino') or '–'} mV\nVisão: {visao}")
            def lim(axi, y, piso_min, piso_max, folga=0.1):
                y = y[np.isfinite(y)]
                if len(y):
                    lo, hi = min(y.min(), piso_min), max(y.max(), piso_max)
                    axi.set_ylim(lo - folga * (hi - lo), hi + folga * (hi - lo))
            lim(ax[1], col("fc_bpm"), 65, 90)
            lim(ax[2], col("vfc_rmssd"), 40, 100)
            lim(ax[4], col("A"), -1.5, 2.5)
            lim(ax[5], col("M"), 0, 5)
        ax[3].set_ylim(-0.05, 1.05)
        gv = np.asarray(d.gsr_v)[np.asarray(d.gsr_t) <= now] if d.gsr_t else np.array([])
        if len(gv):
            ax[0].set_ylim(gv.min() - 20, gv.max() + 20)
        ax[0].set_xlim(xmin, xmax + 0.1)

        # ---- textos
        base = next((det for t, tp, det in d.ev if tp == "baseline_fim" and t <= now), None)
        if base and not dec:
            try:
                b = json.loads(base)
                t_info.set_text(f"Linha de base: GSR {b['gsr_media']:.0f} mV, FC {b['fc_media']:.0f} bpm, "
                                f"VFC {b.get('vfc_media') or 0:.0f} ms")
            except Exception:
                pass
        t_titulo.set_text(f"NAÍKAN — monitor ao vivo   ({participante})" + ("   [ENSAIO]" if replay else ""))
        t_fase.set_text(f"Fase: {fase_atual}\nTempo: {int((now - d.t0) // 60):02d}:{int((now - d.t0) % 60):02d}")

    if a.foto is not None:
        d.atualizar(); quadro(0)
        saida = f"monitor_min{a.foto:g}.png"
        fig.savefig(saida, dpi=110)
        print("imagem salva:", saida)
        return
    anim = FuncAnimation(fig, quadro, interval=1000, cache_frame_data=False)  # noqa: F841
    plt.show()


if __name__ == "__main__":
    main()
