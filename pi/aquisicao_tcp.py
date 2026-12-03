"""
Recebe por TCP os dados que a pulseira envia.

A aquisição roda em uma thread. Ela converte os horários do ESP32 para a
referência do Raspberry Pi, guarda amostras recentes para o cálculo dos
indicadores e grava os dados brutos em CSV.
"""

import csv
import socket
import threading
import time
from collections import deque

import config_naikan as cfg

class AquisicaoTCP(threading.Thread):

    def __init__(self, pasta_sessao):
        super().__init__(daemon=True, name="aquisicao_tcp")
        self.pasta = pasta_sessao
        self._parar = threading.Event()
        self._lock = threading.Lock()

        n = cfg.HISTORICO_S
        # (t_pi, seq, ir, red)
        self.ppg = deque(maxlen=int(n * 100 * 1.1))
        # (t_pi, ax, ay, az, gx, gy, gz)
        self.mov = deque(maxlen=int(n * 50 * 1.1))
        # (t_pi, mv_pino)
        self.gsr = deque(maxlen=int(n * 20 * 1.1))

        self.conectado = False
        self.ultimo_recebido = {"P": 0.0, "M": 0.0, "G": 0.0}
        self.stats = {
            "linhas": {"P": 0, "M": 0, "G": 0},
            "lacunas_seq": {"P": 0, "M": 0, "G": 0},
            "invalidas": 0,
            "conexoes": 0,
            "conexoes_mudas": 0,
            "status_esp": None,   # Último pacote de diagnóstico da pulseira
        }

        self._offset = None
        self._ultimo_seq = {}


    def obter(self, tipo, desde, ate=None):
        """Retorna uma cópia das amostras no intervalo inclusivo."""
        buf = {"P": self.ppg, "M": self.mov, "G": self.gsr}[tipo]
        with self._lock:
            dados = list(buf)
        if ate is None:
            return [a for a in dados if a[0] >= desde]
        return [a for a in dados if desde <= a[0] <= ate]

    def recebendo(self, tipo="G", tolerancia_s=3.0):
        return time.time() - self.ultimo_recebido[tipo] <= tolerancia_s

    def parar(self):
        self._parar.set()

    def run(self):
        arquivos = {
            "P": open(self.pasta / "bruto_ppg.csv", "w", newline=""),
            "M": open(self.pasta / "bruto_mov.csv", "w", newline=""),
            "G": open(self.pasta / "bruto_gsr.csv", "w", newline=""),
            "S": open(self.pasta / "bruto_status_esp.csv", "w", newline=""),
        }
        esc = {k: csv.writer(f) for k, f in arquivos.items()}
        esc["P"].writerow(["t_pi", "seq", "t_ms", "ir", "red"])
        esc["M"].writerow(["t_pi", "seq", "t_ms", "ax", "ay", "az", "gx", "gy", "gz"])
        esc["G"].writerow(["t_pi", "seq", "t_ms", "mv_pino", "mv_modulo"])
        esc["S"].writerow(["t_pi", "t_ms", "fila_cheia", "ppg_sobrescritas", "sem_conexao"])

        ultimo_flush = time.monotonic()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((cfg.TCP_HOST, cfg.TCP_PORTA))
            srv.listen(1)
            srv.settimeout(1.0)

            while not self._parar.is_set():
                try:
                    con, end = srv.accept()
                except socket.timeout:
                    continue

                self.conectado = True
                self.stats["conexoes"] += 1
                self._offset = None          # Recalcula a referência de tempo a cada conexão.
                self._ultimo_seq = {}
                print(f"[pulseira] conectada: {end[0]}", flush=True)

                with con:
                    con.settimeout(1.0)
                    self._ativar_keepalive(con)
                    buffer = b""
                    ultimo_dado = time.monotonic()
                    while not self._parar.is_set():
                        try:
                            dados = con.recv(8192)
                        except socket.timeout:
                            # Uma queda de rede pode deixar o socket aberto e sem dados.
                            # Encerramos esse socket para aceitar uma nova conexão da pulseira.
                            if time.monotonic() - ultimo_dado >= cfg.SILENCIO_MAX_S:
                                self.stats["conexoes_mudas"] += 1
                                print(f"[pulseira] {cfg.SILENCIO_MAX_S:.0f} s sem dados; "
                                      "fechando a conexao para o ESP32 reconectar", flush=True)
                                break
                            continue
                        except OSError as e:
                            print(f"[pulseira] conexao interrompida: {e}", flush=True)
                            break
                        if not dados:
                            break
                        ultimo_dado = time.monotonic()

                        buffer += dados
                        *linhas, buffer = buffer.split(b"\n")
                        agora = time.time()
                        for linha in linhas:
                            self._processar(linha, agora, esc)

                        if time.monotonic() - ultimo_flush >= 2.0:
                            for f in arquivos.values():
                                f.flush()
                            ultimo_flush = time.monotonic()

                self.conectado = False
                print("[pulseira] desconectada; aguardando...", flush=True)

        for f in arquivos.values():
            f.close()

    @staticmethod
    def _ativar_keepalive(con):
        # O keepalive ajuda a detectar uma desconexão silenciosa.
        try:
            con.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            con.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 3)
            con.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 1)
            con.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
        except (AttributeError, OSError):
            pass

    def _tempo_pi(self, t_ms, agora):
        # A menor diferença observada entre chegada e envio serve de referência.
        # Assim, atrasos maiores de rede influenciam menos o horário estimado.
        off = agora - t_ms / 1000.0
        if self._offset is None or off < self._offset:
            self._offset = off
        return self._offset + t_ms / 1000.0

    def _checar_seq(self, tipo, seq):
        ant = self._ultimo_seq.get(tipo)
        if ant is not None and seq > ant + 1:
            self.stats["lacunas_seq"][tipo] += seq - ant - 1
        self._ultimo_seq[tipo] = seq

    def _processar(self, linha, agora, esc):
        try:
            p = linha.decode("ascii").strip().split(",")
            tipo = p[0]

            if tipo == "P" and len(p) == 5:
                seq, t_ms = int(p[1]), int(p[2])
                ir, red = int(p[3]), int(p[4])
                t = self._tempo_pi(t_ms, agora)
                self._checar_seq("P", seq)
                with self._lock:
                    self.ppg.append((t, seq, ir, red))
                esc["P"].writerow([f"{t:.3f}", seq, t_ms, ir, red])

            elif tipo == "M" and len(p) == 9:
                seq, t_ms = int(p[1]), int(p[2])
                v = [float(x) for x in p[3:9]]
                t = self._tempo_pi(t_ms, agora)
                self._checar_seq("M", seq)
                with self._lock:
                    self.mov.append((t, *v))
                esc["M"].writerow([f"{t:.3f}", seq, t_ms, *p[3:9]])

            elif tipo == "G" and len(p) == 4:
                seq, t_ms = int(p[1]), int(p[2])
                mv = float(p[3])
                t = self._tempo_pi(t_ms, agora)
                self._checar_seq("G", seq)
                with self._lock:
                    self.gsr.append((t, mv))
                esc["G"].writerow([f"{t:.3f}", seq, t_ms, mv,
                                   round(mv * cfg.FATOR_DIVISOR, 1)])

            elif tipo == "S" and len(p) == 5:
                self.stats["status_esp"] = [int(x) for x in p[2:5]]
                esc["S"].writerow([f"{agora:.3f}", *p[1:5]])
                return

            else:
                self.stats["invalidas"] += 1
                return

            self.stats["linhas"][tipo] += 1
            self.ultimo_recebido[tipo] = agora

        except (ValueError, UnicodeDecodeError, IndexError):
            self.stats["invalidas"] += 1
