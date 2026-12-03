"""
Executa o script de visão V2.13 com runpy.

O wrapper observa as chamadas a cv2.putText para acompanhar a calibração
e encaminha ao coordenador as linhas gravadas por csv.writer. As mensagens
do wrapper saem pelo stdout com o prefixo "@@NK ".

Use --headless para rodar sem a janela de vídeo.
"""

import csv
import json
import os
import re
import runpy
import sys

PREFIXO = "@@NK "


def enviar(tipo, dado=None):
    msg = {"tipo": tipo}
    if dado is not None:
        msg["dado"] = dado
    sys.stdout.write(PREFIXO + json.dumps(msg) + "\n")
    sys.stdout.flush()


def instalar_ganchos(headless):
    import cv2

    padrao_etapa = re.compile(r"^(\d)/7 - ")
    estado = {"etapa": None, "rosto": None}

    original_puttext = cv2.putText

    def puttext(img, text, *args, **kwargs):
        try:
            m = padrao_etapa.match(text)
            if m:
                etapa = int(m.group(1))
                if etapa != estado["etapa"]:
                    estado["etapa"] = etapa
                    enviar("cal_etapa", etapa)
                if estado["rosto"] is not True:
                    estado["rosto"] = True
                    enviar("rosto", 1)
            elif text.startswith("ROSTO NAO DETECTADO"):
                if estado["rosto"] is not False:
                    estado["rosto"] = False
                    enviar("rosto", 0)
            elif text.startswith("Olhos:"):
                if estado["rosto"] is not True:
                    estado["rosto"] = True
                    enviar("rosto", 1)
        except Exception:
            pass
        return original_puttext(img, text, *args, **kwargs)

    cv2.putText = puttext

    if headless:
        cv2.imshow = lambda *a, **k: None
        cv2.waitKey = lambda *a, **k: -1
        cv2.destroyAllWindows = lambda *a, **k: None

    original_writer = csv.writer

    class EscritorEspelho:
        def __init__(self, w):
            self._w = w
            self._colunas = None

        def writerow(self, row):
            resultado = self._w.writerow(row)
            try:
                if self._colunas is None:
                    self._colunas = list(row)
                    enviar("colunas", self._colunas)
                else:
                    enviar("linha", dict(zip(self._colunas, row)))
            except Exception:
                pass
            return resultado

        def __getattr__(self, nome):
            return getattr(self._w, nome)

    def writer(f, *args, **kwargs):
        return EscritorEspelho(original_writer(f, *args, **kwargs))

    csv.writer = writer


def main():
    if len(sys.argv) < 2:
        print("uso: visao_wrapper.py SCRIPT [--headless]")
        sys.exit(2)

    script = os.path.abspath(sys.argv[1])
    headless = "--headless" in sys.argv[2:]

    # Mantém a pasta do script como referência para carregar o modelo da câmera.
    os.chdir(os.path.dirname(script))
    sys.path.insert(0, os.path.dirname(script))
    sys.argv = [script]

    instalar_ganchos(headless)
    enviar("iniciado")
    runpy.run_path(script, run_name="__main__")
    enviar("encerrado")


if __name__ == "__main__":
    main()
