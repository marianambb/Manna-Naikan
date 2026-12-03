"""
Coordena a sessão guiada do Naíkan.

A sessão começa pela checagem da pulseira e pela calibração da câmera.
Em seguida, coleta a linha de base fisiológica, executa os blocos do
protocolo e grava o resumo. As decisões durante os blocos saem a cada 5 s.

No modo A, o sistema registra as decisões para observação. No modo B,
o anel acompanha o estado estabilizado e a voz pode orientar a pessoa.

Execute python3 naikan_integrado.py --participante P1 --modo A para iniciar
uma sessão de observação. Use --teste-biofeedback para testar o anel e a voz.
"""

import argparse
import csv
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime

import config_naikan as cfg
from aquisicao_tcp import AquisicaoTCP
from biofeedback import Biofeedback
from fuzzy_naikan import ESTADOS, INDETERMINADO, Estabilizador, inferir
from indicadores_fisio import ExtratorFisio
from visao_ponte import PonteVisao

NEGATIVOS = {"DISTRAIDO", "ESTRESSADO", "FATIGADO"}
POSITIVOS = {"FOCADO", "RELAXADO"}


# Orientações por voz no modo B

class PoliticaVoz:
    """Controla quando falar e limita a orientação a uma vez por episódio estável."""

    def __init__(self):
        self.estado = None
        self.t_desde = 0.0
        self.falou = False
        self.t_ultima = -1e9
        self.t_ultimo_positivo = -1e9
        self.t_por_estado = {}

    def avaliar(self, estado, agora):
        if estado != self.estado:
            self.estado, self.t_desde, self.falou = estado, agora, False
        if self.falou or estado == INDETERMINADO:
            return None
        if agora - self.t_ultima < cfg.VOZ_INTERVALO_MIN_S:
            return None

        dur = agora - self.t_desde
        if estado in NEGATIVOS:
            if dur < cfg.VOZ_PERSISTENCIA_NEGATIVO_S:
                return None
            if agora - self.t_por_estado.get(estado, -1e9) < cfg.VOZ_MESMO_ESTADO_MIN_S:
                return None
        else:
            if dur < cfg.VOZ_PERSISTENCIA_POSITIVO_S:
                return None
            if agora - self.t_ultimo_positivo < cfg.VOZ_POSITIVO_INTERVALO_S:
                return None
            self.t_ultimo_positivo = agora

        self.falou = True
        self.t_ultima = agora
        self.t_por_estado[estado] = agora
        return f"estado_{estado.lower()}"

# Sessão

class Sessao:

    def __init__(self, args):
        self.args = args
        nome = f"{datetime.now():%Y%m%d_%H%M%S}_{args.participante}_{args.modo}"
        self.pasta = cfg.PASTA_SESSOES / nome
        self.pasta.mkdir(parents=True, exist_ok=True)

        self._ev_f = open(self.pasta / "eventos.csv", "w", newline="")
        self._ev = csv.writer(self._ev_f)
        self._ev.writerow(["t", "tipo", "detalhe"])

        self.bf = Biofeedback(self.pasta, simulado=args.simular_hardware)
        self.aq = None
        self.extr = None
        self.visao = None

        self.blocos = list(cfg.BLOCOS_PADRAO)
        if args.sem_estressor:
            self.blocos = [b for b in self.blocos if b[0] != "estressor"]
        if args.com_fadiga_simulada:
            self.blocos.insert(len(self.blocos) - 1, cfg.BLOCO_FADIGA_SIMULADA)

        self.t_cal_etapa = 0.0
        self.t_aviso_rosto = 0.0
        self.base = {}
        self.decisoes = []

        # Acompanhamento da conexão com a pulseira
        self.pulseira_ok = None
        self.t_aviso_pulseira = 0.0
        self.pulseira_perdas = 0


    def evento(self, tipo, detalhe=""):
        self._ev.writerow([f"{time.time():.3f}", tipo, detalhe])
        self._ev_f.flush()
        print(f"[{tipo}] {detalhe}", flush=True)

    def _ao_evento_visao(self, tipo, dado):
        agora = time.time()
        if tipo == "cal_etapa":
            self.t_cal_etapa = agora
            self.evento("cal_etapa", dado)
            self.bf.falar(f"cal_{dado}", grupo="cal")
        elif tipo == "rosto" and dado is False and not self.visao.calibrada:
            if agora - self.t_aviso_rosto >= cfg.CAL_AVISO_ROSTO_S:
                self.t_aviso_rosto = agora
                self.bf.falar("cal_rosto", grupo="cal")
        elif tipo == "cal_concluida":
            self.evento("cal_concluida")
        elif tipo == "processo_terminou":
            self.evento("visao_terminou")

    def checar_pulseira(self):
        """
        Verifica se chegaram amostras recentes de GSR e avisa quando o sinal cai ou volta.
        Com --sem-pulseira, a checagem retorna True.
        """
        if self.args.sem_pulseira or self.aq is None:
            return True

        ok = self.aq.recebendo("G", cfg.PULSEIRA_TOLERANCIA_S)
        agora = time.time()

        if ok and self.pulseira_ok is False:
            self.evento("pulseira_voltou")
            self.bf.falar("pulseira_voltou")
        elif not ok:
            if self.pulseira_ok is not False:
                self.pulseira_perdas += 1
                self.evento("pulseira_perdida")
                self.bf.falar("pulseira_perdida")
                self.t_aviso_pulseira = agora
            elif agora - self.t_aviso_pulseira >= cfg.PULSEIRA_AVISO_REPETIR_S:
                self.bf.falar("pulseira_perdida")
                self.t_aviso_pulseira = agora

        self.pulseira_ok = ok
        return ok

    # Etapas

    def etapa_pulseira(self):
        self.aq = AquisicaoTCP(self.pasta)
        self.aq.start()
        self.extr = ExtratorFisio(self.aq)

        if self.args.sem_pulseira:
            self.evento("pulseira", "ignorada (--sem-pulseira)")
            return

        # Aguarda a taxa mínima de GSR na janela de checagem antes de iniciar.
        t_aviso = time.time()
        t_print = 0.0
        while True:
            agora = time.time()
            if not self.aq.recebendo("G"):
                if agora - t_aviso >= 20:
                    self.bf.falar("pulseira_aguardando")
                    t_aviso = agora
                time.sleep(0.5)
                continue
            g = self.aq.obter("G", agora - cfg.PULSEIRA_CHECAGEM_S)
            taxa = len(g) / cfg.PULSEIRA_CHECAGEM_S
            if taxa >= cfg.PULSEIRA_TAXA_MIN_HZ:
                break
            if agora - t_print >= 2:
                print(f"[pulseira] verificando transmissao: {taxa:4.1f} Hz "
                      f"(precisa de {cfg.PULSEIRA_TAXA_MIN_HZ:.0f} Hz por "
                      f"{cfg.PULSEIRA_CHECAGEM_S:.0f} s)", flush=True)
                t_print = agora
            time.sleep(0.5)

        self.pulseira_ok = True
        self.evento("pulseira", f"transmissao estavel ({taxa:.1f} Hz)")
        self.bf.falar("pulseira_ok")

    def etapa_calibracao(self):
        if self.args.sem_visao:
            self.evento("visao", "desativada (--sem-visao)")
            return

        self.bf.falar("cal_intro")
        self.bf.aguardar_fala()

        self.visao = PonteVisao(self.args.script_visao or cfg.SCRIPT_VISAO,
                                headless=self.args.headless,
                                ao_evento=self._ao_evento_visao)
        self.visao.iniciar()
        self.evento("visao", "processo iniciado")

        while not self.visao.calibrada:
            if not self.visao.ativa():
                raise RuntimeError("O processo de visao terminou antes da calibracao.")
            self.checar_pulseira()
            agora = time.time()
            etapa = self.visao.etapa
            if (etapa and self.visao.rosto is not False and not self.bf.ocupado()
                    and agora - self.t_cal_etapa >= cfg.CAL_REPETIR_INSTRUCAO_S):
                self.t_cal_etapa = agora
                self.bf.falar(f"cal_{etapa}", grupo="cal")
            time.sleep(0.3)

        self.bf.falar("cal_fim")

    def etapa_baseline(self):
        self.bf.falar("baseline_inicio")
        self.bf.aguardar_fala()

        # Pausa a contagem quando o sinal da pulseira cai e retoma quando ele volta.
        t_ini = time.time()
        self.evento("baseline_inicio")
        valido = 0.0
        t_ant = t_ini
        t_fc = t_ini
        while valido < cfg.BASELINE_S:
            time.sleep(1.0)
            agora = time.time()
            if self.checar_pulseira():
                valido += agora - t_ant
            t_ant = agora
            if (agora - t_ini >= cfg.BASELINE_DESCARTE_S
                    and agora - t_fc >= cfg.INTERVALO_DECISAO_S):
                self.extr.amostrar_fc_baseline()
                t_fc = agora
        t_fim = time.time()

        self.base = self.extr.finalizar_baseline(t_ini + cfg.BASELINE_DESCARTE_S, t_fim)
        self.base["duracao_total_s"] = round(t_fim - t_ini, 1)
        self.base["duracao_valida_s"] = round(valido, 1)
        (self.pasta / "baseline.json").write_text(json.dumps(self.base, indent=2))
        self.evento("baseline_fim", json.dumps(self.base))
        if "gsr_media" not in self.base:
            self.evento("aviso", "linha de base do GSR invalida: eixo de ativacao indisponivel")
        self.bf.falar("baseline_fim")

    def etapa_blocos(self):
        estab = Estabilizador()
        voz = PoliticaVoz()
        modo_b = self.args.modo == "B"

        f = open(self.pasta / "decisoes.csv", "w", newline="")
        w = csv.writer(f)
        cab = ["t", "bloco", "t_no_bloco",
               "A", "AT", "F", "M",
               "gsr_mv_pino", "gsr_tonico_z", "scr_taxa", "scr_termo",
               "fc_bpm", "fc_qualidade", "fc_z",
               "visao_status", "visao_confianca", "zona_externa_frac", "perclos_recent",
               *[f"ativ_{e.lower()}" for e in ESTADOS],
               "decisao", "estado_estavel", "mudou", "modalidades", "voz", "pulseira_ok",
               "vfc_rmssd", "vfc_qualidade", "vfc_z", "modelo"]
        w.writerow(cab)

        try:
            for nome, dur, audio in self.blocos:
                if nome == "estressor":
                    audio = self.sortear_estressor()
                self.bf.falar(audio)
                self.bf.aguardar_fala()
                t_bloco = time.time()
                self.evento("bloco_inicio", nome)

                proximo = t_bloco + cfg.INTERVALO_DECISAO_S
                while time.time() - t_bloco < dur:
                    time.sleep(max(0.0, proximo - time.time()))
                    proximo += cfg.INTERVALO_DECISAO_S
                    agora = time.time()

                    pulseira_ok = self.checar_pulseira()
                    fis = self.extr.calcular(agora)
                    vis = (self.visao.indicadores(agora) if self.visao
                           else {"status": "indisponivel"})

                    at = fa = None
                    if vis["status"] == "ok" and (vis.get("confianca") or 0) >= cfg.VISAO_CONFIANCA_MIN:
                        at, fa = vis["atencao"], vis["fadiga"]
                    # Sem evidência visual suficiente, atenção e fadiga ficam como None.
                    # A regra de DISTRAIDO precisa de evidência de atenção baixa.
                    entradas = {"A": fis["ativacao"], "AT": at, "F": fa, "M": fis["mov_rel"]}

                    decisao, ativ, _ = inferir(entradas)
                    estado, mudou = estab.atualizar(decisao)

                    chave_voz = None
                    if modo_b:
                        self.bf.led(estado, t_decisao=agora)
                        chave_voz = voz.avaliar(estado, agora)
                        if chave_voz:
                            self.bf.falar(chave_voz, t_decisao=agora)

                    mods = []
                    if fis["gsr_valido"]:
                        mods.append("gsr")
                    if fis["fc_bpm"] is not None:
                        mods.append("fc")
                    if fis["mov_rel"] is not None:
                        mods.append("mov")
                    if fis.get("vfc_rmssd") is not None:
                        mods.append("vfc")
                    if at is not None:
                        mods.append("visao")
                    elif vis["status"] == "rosto_ausente":
                        mods.append("visao_rosto_ausente")

                    def r(x, n=3):
                        return "" if x is None else round(x, n)

                    w.writerow([f"{agora:.3f}", nome, round(agora - t_bloco, 1),
                                r(entradas["A"]), r(at), r(fa), r(entradas["M"]),
                                r(fis["gsr_mv_pino"], 1), r(fis["gsr_tonico_z"]),
                                r(fis["scr_taxa"], 2), r(fis["scr_termo"]),
                                r(fis["fc_bpm"], 1), r(fis["fc_qualidade"], 2), r(fis["fc_z"]),
                                vis["status"], r(vis.get("confianca")),
                                r(vis.get("zona_externa_frac")), r(vis.get("perclos_recent")),
                                *[round(ativ[e], 3) for e in ESTADOS],
                                decisao, estado, int(mudou), "+".join(mods), chave_voz or "",
                                int(pulseira_ok),
                                r(fis.get("vfc_rmssd"), 1), r(fis.get("vfc_qualidade"), 2),
                                r(fis.get("vfc_z")), cfg.MODELO_VERSAO])
                    f.flush()

                    self.decisoes.append({"bloco": nome, "decisao": decisao,
                                          "estado": estado, "mods": mods})
                    print(f"  {nome:12s} {agora - t_bloco:5.0f}s  "
                          f"A={r(entradas['A'], 2)!s:>6} AT={r(at, 2)!s:>5} "
                          f"F={r(fa, 2)!s:>5} M={r(entradas['M'], 1)!s:>5}  "
                          f"-> {decisao:13s} [{estado}]", flush=True)

                self.evento("bloco_fim", nome)
        finally:
            f.close()


    def sortear_estressor(self):
        """Sorteia a variante do estressor usando o histórico da pessoa."""
        hist_arq = cfg.PASTA_SESSOES / f"estressores_{self.args.participante}.txt"
        try:
            usados = [l.strip() for l in hist_arq.read_text().splitlines() if l.strip()]
        except FileNotFoundError:
            usados = []
        opcoes = [v for v in cfg.ESTRESSOR_VARIANTES if v not in usados]
        if not opcoes:   # Reinicia a lista e deixa a última variante fora do sorteio.
            opcoes = [v for v in cfg.ESTRESSOR_VARIANTES if not usados or v != usados[-1]]
            usados = []
        escolha = random.choice(opcoes)
        hist_arq.write_text("\n".join(usados + [escolha]) + "\n")
        self.estressor_variante = escolha
        self.evento("estressor_variante", escolha)
        return escolha

    def escolher_fala_final(self):
        """
        Escolhe a fala final a partir do estado determinado mais frequente.

        A porcentagem usa todas as janelas dos blocos. A fala é neutra quando
        o estado mais frequente fica abaixo da porcentagem ou da margem mínima.
        """
        n = len(self.decisoes)
        if n == 0:
            return "final_neutro", "sem decisoes"
        cont = Counter(d["estado"] for d in self.decisoes if d["estado"] != INDETERMINADO)
        if not cont:
            return "final_neutro", "so indeterminado"
        ordem = cont.most_common()
        p1 = 100.0 * ordem[0][1] / n
        p2 = 100.0 * ordem[1][1] / n if len(ordem) > 1 else 0.0
        detalhe = f"{ordem[0][0]} {p1:.1f}% (2o: {p2:.1f}%)"
        if p1 >= cfg.FALA_FINAL_MIN_PCT and p1 - p2 >= cfg.FALA_FINAL_MARGEM_PCT:
            return f"final_{ordem[0][0].lower()}", detalhe
        return "final_neutro", detalhe

    def resumo(self):
        por_bloco = defaultdict(lambda: {"n": 0, "estado_estavel": Counter(),
                                         "decisao": Counter(), "modalidades": Counter()})
        for d in self.decisoes:
            b = por_bloco[d["bloco"]]
            b["n"] += 1
            b["estado_estavel"][d["estado"]] += 1
            b["decisao"][d["decisao"]] += 1
            for m in d["mods"]:
                b["modalidades"][m] += 1

        blocos = {}
        for nome, b in por_bloco.items():
            blocos[nome] = {
                "janelas": b["n"],
                "estado_estavel_%": {k: round(100 * v / b["n"], 1)
                                     for k, v in b["estado_estavel"].most_common()},
                "decisao_%": {k: round(100 * v / b["n"], 1)
                              for k, v in b["decisao"].most_common()},
                "modalidades_disponiveis_%": {k: round(100 * v / b["n"], 1)
                                              for k, v in b["modalidades"].items()},
            }

        latencias = defaultdict(list)
        try:
            with open(self.pasta / "feedback.csv") as fb:
                for linha in csv.DictReader(fb):
                    if not linha["obs"]:
                        latencias[linha["tipo"]].append(float(linha["latencia_ms"]))
        except FileNotFoundError:
            pass

        out = {
            "participante": self.args.participante,
            "modo": self.args.modo,
            "modelo": cfg.MODELO_VERSAO,
            "baseline": self.base,
            "blocos": blocos,
            "aquisicao": self.aq.stats if self.aq else None,
            "pulseira_perdas": self.pulseira_perdas,
            "fala_final": getattr(self, "fala_final", None),
            "estressor_variante": getattr(self, "estressor_variante", None),
            "latencia_ms_mediana": {k: round(statistics.median(v), 1)
                                    for k, v in latencias.items() if v},
        }
        (self.pasta / "resumo.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
        return out


    def executar(self):
        self.bf.led("INDETERMINADO")
        self.evento("sessao_inicio", f"participante={self.args.participante} modo={self.args.modo}")
        try:
            self.bf.falar("inicio")
            self.etapa_pulseira()
            self.etapa_calibracao()
            self.etapa_baseline()
            self.etapa_blocos()
            self.bf.led("INDETERMINADO")
            chave, detalhe = self.escolher_fala_final()
            self.fala_final = {"chave": chave, "base": detalhe}
            self.evento("fala_final", f"{chave} | {detalhe}")
            self.bf.falar(chave)
            self.evento("sessao_fim")
        except KeyboardInterrupt:
            self.evento("sessao_interrompida")
        finally:
            if self.visao:
                self.visao.encerrar()
            if self.aq:
                self.aq.parar()
            self.bf.encerrar()
            resumo = self.resumo()
            self._ev_f.close()
            print(f"\nSessao salva em: {self.pasta}")
            print(json.dumps(resumo["blocos"], indent=2, ensure_ascii=False))


# Teste do anel e da voz

def teste_biofeedback(args):
    pasta = cfg.PASTA_SESSOES / f"{datetime.now():%Y%m%d_%H%M%S}_teste_biofeedback"
    pasta.mkdir(parents=True, exist_ok=True)
    bf = Biofeedback(pasta, simulado=args.simular_hardware)
    try:
        bf.led("INDETERMINADO")
        bf.falar("teste_inicio")
        bf.aguardar_fala()
        for estado in ESTADOS:
            t = time.time()
            print(f"-> {estado}", flush=True)
            bf.led(estado, t_decisao=t)
            bf.falar(f"estado_{estado.lower()}", t_decisao=t)
            bf.aguardar_fala()
            time.sleep(4)
        bf.led("INDETERMINADO")
        time.sleep(2)
    finally:
        bf.encerrar()
    print(f"Latencias em {pasta / 'feedback.csv'}")



def main():
    p = argparse.ArgumentParser(description="NAIKAN - sessao integrada")
    p.add_argument("--participante", default="P0")
    p.add_argument("--modo", choices=["A", "B"], default="A")
    p.add_argument("--script-visao", help="caminho do script V2.13 (padrao: config)")
    p.add_argument("--headless", action="store_true", help="visao sem janela de video")
    p.add_argument("--sem-visao", action="store_true")
    p.add_argument("--sem-pulseira", action="store_true")
    p.add_argument("--sem-estressor", action="store_true")
    p.add_argument("--com-fadiga-simulada", action="store_true")
    p.add_argument("--teste-biofeedback", action="store_true")
    p.add_argument("--simular-hardware", action="store_true",
                   help="nao usa LEDs (imprime no terminal)")
    args = p.parse_args()

    try:
        if args.teste_biofeedback:
            teste_biofeedback(args)
        else:
            Sessao(args).executar()
    except RuntimeError as e:
        print(f"\nERRO: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
