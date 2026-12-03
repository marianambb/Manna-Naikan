"""
Acompanha o processo de visão durante a sessão.

Inicia visao_wrapper.py, acompanha a calibração e reúne os indicadores de
atenção e fadiga na janela usada para cada decisão.
"""

import json
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import config_naikan as cfg

PREFIXO = "@@NK "


class PonteVisao:

    def __init__(self, script, headless=False, ao_evento=None):
        self.script = Path(script)
        self.headless = headless
        self.ao_evento = ao_evento or (lambda tipo, dado: None)

        self.proc = None
        self.linhas = deque(maxlen=2000)       # (t_pi, dict)
        self.etapa = None
        self.rosto = None
        self.calibrada = False
        self.t_ultima_linha = 0.0
        self._lock = threading.Lock()


    def iniciar(self):
        if not self.script.exists():
            raise FileNotFoundError(f"Script de visao nao encontrado: {self.script}")
        cmd = [sys.executable, "-u", str(Path(__file__).with_name("visao_wrapper.py")),
               str(self.script)]
        if self.headless:
            cmd.append("--headless")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._ler, daemon=True, name="visao_leitura").start()

    def ativa(self):
        return self.proc is not None and self.proc.poll() is None

    def encerrar(self):
        if self.ativa():
            # O SIGINT permite que o script feche a câmera e o CSV no finally.
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


    def _ler(self):
        for linha in self.proc.stdout:
            if not linha.startswith(PREFIXO):
                print(f"[visao] {linha.rstrip()}", flush=True)
                continue
            try:
                msg = json.loads(linha[len(PREFIXO):])
            except json.JSONDecodeError:
                continue

            tipo, dado = msg.get("tipo"), msg.get("dado")
            agora = time.time()

            if tipo == "linha":
                with self._lock:
                    self.linhas.append((agora, dado))
                    self.t_ultima_linha = agora
                    self.rosto = True
                if not self.calibrada:
                    self.calibrada = True
                    self.ao_evento("cal_concluida", None)
            elif tipo == "cal_etapa":
                self.etapa = dado
                self.ao_evento("cal_etapa", dado)
            elif tipo == "rosto":
                self.rosto = bool(dado)
                self.ao_evento("rosto", self.rosto)
            elif tipo in ("iniciado", "encerrado"):
                self.ao_evento(tipo, None)

        self.ao_evento("processo_terminou", None)


    def indicadores(self, agora=None):
        """
        Resume os indicadores da janela atual e informa o estado da visão.

        'ok' indica que há dados recentes. 'rosto_ausente' indica que,
        após a calibração, o script ficou sem enviar dados pelo intervalo
        configurado. 'indisponivel' indica que ainda não há dados para uso.
        """
        agora = agora or time.time()
        r = {"status": "indisponivel", "atencao": None, "fadiga": None,
             "confianca": None, "zona_externa_frac": None,
             "perclos_recent": None, "sustained_closure": None}

        if not self.ativa() or not self.calibrada:
            return r

        with self._lock:
            janela = [d for t, d in self.linhas if t >= agora - cfg.VISAO_JANELA_S]
            sem_linhas = agora - self.t_ultima_linha

        if not janela:
            if sem_linhas >= cfg.VISAO_SEM_LINHAS_ROSTO_AUSENTE_S:
                r["status"] = "rosto_ausente"
            return r

        def media(chave):
            v = [float(d[chave]) for d in janela if d.get(chave) not in (None, "")]
            return sum(v) / len(v) if v else None

        r["status"] = "ok"
        r["atencao"] = media("attention_score")
        r["fadiga"] = media("fatigue_score")
        r["confianca"] = media("visual_confidence")
        r["perclos_recent"] = media("perclos_recent")
        r["zona_externa_frac"] = sum(1 for d in janela if d.get("zone") == "EXTERNA") / len(janela)
        r["sustained_closure"] = any(int(d.get("sustained_closure", 0)) for d in janela)
        return r
