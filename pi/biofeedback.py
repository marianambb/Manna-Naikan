"""
Controla o anel de LEDs e reproduz os áudios da sessão.

Com --simular-hardware, o estado do anel é exibido no terminal. A reprodução
de áudio continua usando os arquivos WAV disponíveis.
"""

import csv
import math
import queue
import subprocess
import threading
import time

import config_naikan as cfg

# Cores base do anel. O limite de brilho é BRILHO_LED.

CORES = {
    "INDETERMINADO": (200, 200, 200),   # branco suave
    "RELAXADO":      (0, 200, 150),     # verde-água
    "FOCADO":        (0, 70, 255),      # azul
    "DISTRAIDO":     (255, 140, 0),     # âmbar
    "ESTRESSADO":      (255, 95, 75),     # coral suave
    "FATIGADO":      (140, 60, 255),    # violeta
    "APAGADO":       (0, 0, 0),
}


def intensidade(estado, t):
    """Retorna o fator de brilho da animação, entre 0 e 1."""
    if estado == "RELAXADO":       # brilho sobe e desce a cada 6 s
        return 0.55 + 0.45 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 6.0))
    if estado == "FOCADO":         # brilho constante
        return 1.0
    if estado == "DISTRAIDO":      # pulso curto a cada 2,5 s
        fase = (t % 2.5) / 2.5
        return 1.0 if fase < 0.12 else 0.45
    if estado == "ESTRESSADO":       # brilho varia suavemente a cada 5 s
        return 0.5 + 0.5 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 5.0))
    if estado == "FATIGADO":       # ciclo de 8 s com brilho reduzido
        return 0.30 + 0.30 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 8.0))
    if estado == "INDETERMINADO":
        return 0.5
    return 0.0


class Biofeedback:

    def __init__(self, pasta_sessao, simulado=False):
        self._parar = threading.Event()
        self._lock = threading.Lock()

        self.pixels = None
        if not simulado:
            try:
                import board
                import neopixel_spi
                self.pixels = neopixel_spi.NeoPixel_SPI(
                    board.SPI(), cfg.NUM_LEDS, brightness=cfg.BRILHO_LED,
                    auto_write=False, pixel_order="GRB")
                self.pixels.fill((0, 0, 0))   # Testa a escrita no SPI antes de iniciar a sessão.
                self.pixels.show()
            except Exception as e:
                raise RuntimeError(
                    f"O anel de LEDs nao inicializou: {e}\n"
                    "A sessao foi interrompida. Para rodar sem o anel, "
                    "use --simular-hardware.") from e
        self.simulado = simulado

        # LED
        self._alvo = "INDETERMINADO"
        self._cor_atual = (0.0, 0.0, 0.0)
        self._cor_inicio = (0.0, 0.0, 0.0)
        self._t_troca = time.monotonic()
        self._pendente_log = None     

        # Áudio
        self._fila_audio = queue.Queue()
        self._tocando = threading.Event()

        # Registro de latência
        self._log_f = open(pasta_sessao / "feedback.csv", "w", newline="")
        self._log = csv.writer(self._log_f)
        self._log.writerow(["tipo", "chave", "t_decisao", "t_executado", "latencia_ms", "obs"])

        threading.Thread(target=self._laco_led, daemon=True, name="leds").start()
        threading.Thread(target=self._laco_audio, daemon=True, name="audio").start()


    def led(self, estado, t_decisao=None):
        with self._lock:
            if estado == self._alvo:
                return
            self._cor_inicio = self._cor_atual
            self._alvo = estado
            self._t_troca = time.monotonic()
            self._pendente_log = (t_decisao or time.time(), estado)

    def falar(self, chave, grupo="geral", t_decisao=None):
        if grupo == "cal":
            restantes = []
            while True:
                try:
                    item = self._fila_audio.get_nowait()
                except queue.Empty:
                    break
                if item[1] != "cal":
                    restantes.append(item)
            for item in restantes:
                self._fila_audio.put(item)
        self._fila_audio.put((chave, grupo, t_decisao or time.time()))

    def ocupado(self):
        return self._tocando.is_set() or not self._fila_audio.empty()

    def aguardar_fala(self, timeout=30):
        fim = time.monotonic() + timeout
        time.sleep(0.05)
        while self.ocupado() and time.monotonic() < fim:
            time.sleep(0.05)

    def encerrar(self):
        self.aguardar_fala(timeout=15)
        self._parar.set()
        time.sleep(0.2)
        if self.pixels is not None:
            self.pixels.fill((0, 0, 0))
            self.pixels.show()
        self._log_f.close()


    # LEDs
    def _laco_led(self):
        periodo = 1.0 / cfg.LED_FPS
        t0 = time.monotonic()
        while not self._parar.is_set():
            agora = time.monotonic()
            with self._lock:
                alvo = self._alvo
                frac = min(1.0, (agora - self._t_troca) / cfg.LED_TRANSICAO_S)
                ini = self._cor_inicio
                pendente = self._pendente_log
                self._pendente_log = None

            k = intensidade(alvo, agora - t0)
            cor_alvo = tuple(c * k for c in CORES[alvo])
            cor = tuple(i + (a - i) * frac for i, a in zip(ini, cor_alvo))
            with self._lock:
                self._cor_atual = cor

            if self.pixels is not None:
                self.pixels.fill(tuple(int(round(c)) for c in cor))
                self.pixels.show()

            if pendente:
                t_dec, estado = pendente
                t_exec = time.time()
                self._registrar("led", estado, t_dec, t_exec)
                if self.simulado:
                    print(f"[LED] {estado}", flush=True)

            time.sleep(max(0.0, periodo - (time.monotonic() - agora)))

    # Áudio
    def _laco_audio(self):
        while not self._parar.is_set():
            try:
                chave, grupo, t_dec = self._fila_audio.get(timeout=0.2)
            except queue.Empty:
                continue

            arquivo = cfg.PASTA_AUDIOS / f"{chave}.wav"
            self._tocando.set()
            try:
                if not arquivo.exists():
                    print(f"[voz] audio ausente: {arquivo.name}", flush=True)
                    self._registrar("voz", chave, t_dec, time.time(), "arquivo ausente")
                    continue
                if self.simulado:
                    print(f"[voz] {chave}", flush=True)
                t_exec = time.time()
                proc = subprocess.Popen(
                    ["aplay", "-q", "-D", cfg.APLAY_DISPOSITIVO, str(arquivo)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                self._registrar("voz", chave, t_dec, t_exec)
                _, err = proc.communicate()
                if proc.returncode != 0:
                    print(f"[voz] erro no aplay: {err.decode(errors='replace').strip()}",
                          flush=True)
            except FileNotFoundError:
                print("[voz] aplay nao encontrado", flush=True)
            finally:
                self._tocando.clear()
                
    def _registrar(self, tipo, chave, t_dec, t_exec, obs=""):
        self._log.writerow([tipo, chave, f"{t_dec:.3f}", f"{t_exec:.3f}",
                            round((t_exec - t_dec) * 1000, 1), obs])
        self._log_f.flush()
