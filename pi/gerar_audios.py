"""
Gera os arquivos WAV da sessão com a voz pt-BR-FranciscaNeural.

A geração usa edge-tts, acesso à internet e ffmpeg. Os arquivos ficam em
~/naikan/audios e podem ser reproduzidos localmente.

Execute python3 gerar_audios.py para gerar os áudios que faltam.
Acrescente --todos para gerar todos novamente.
"""

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

import config_naikan as cfg
from frases import FRASES

VOZ = "pt-BR-FranciscaNeural"


async def sintetizar(texto, mp3):
    import edge_tts
    await edge_tts.Communicate(texto, VOZ, rate="-5%").save(str(mp3))


def para_wav(mp3, wav):
    # Usa WAV mono de 16 bits a 22.050 Hz para reprodução pelo aplay.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3),
                    "-ac", "1", "-ar", "22050", "-sample_fmt", "s16", str(wav)],
                   check=True)


async def main():
    todos = "--todos" in sys.argv
    cfg.PASTA_AUDIOS.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        for chave, texto in FRASES.items():
            wav = cfg.PASTA_AUDIOS / f"{chave}.wav"
            if wav.exists() and not todos:
                continue
            mp3 = Path(tmp) / f"{chave}.mp3"
            print(f"gerando {chave}...", flush=True)
            await sintetizar(texto, mp3)
            para_wav(mp3, wav)

    print(f"Audios em {cfg.PASTA_AUDIOS}")


if __name__ == "__main__":
    asyncio.run(main())
