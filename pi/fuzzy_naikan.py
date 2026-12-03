"""
Combina os indicadores fisiológicos e visuais para estimar o estado.

A é a ativação fisiológica em relação à linha de base. AT e F representam
a atenção e a fadiga ocular. M ajuda a distinguir a ativação associada ao
movimento.

Nas regras, o operador E usa o menor grau e o operador NÃO usa 1 - grau.
Sem um antecedente obrigatório, a regra recebe grau zero. Se faltar um
antecedente opcional, o cálculo segue com os demais.

O maior grau de ativação precisa atingir LIMIAR_DECISAO. Abaixo desse
limiar, a saída é INDETERMINADO.
"""

import config_naikan as cfg

ESTADOS = ["RELAXADO", "FOCADO", "DISTRAIDO", "ESTRESSADO", "FATIGADO"]
INDETERMINADO = "INDETERMINADO"

# Cada antecedente indica o termo e se ele é negado ou obrigatório.
REGRAS = {
    "RELAXADO": [("A_baixa", False, True),
                 ("F_baixa", False, False),
                 ("M_baixa", False, False),
                 ("AT_alta", True, False)],   # atenção sustentada favorece FOCADO
    "FOCADO": [("AT_alta", False, True),
               ("F_baixa", False, True),
               ("A_alta", True, False)],
    # Na v2, a ativação alta reduz o grau de DISTRAIDO mesmo quando a pessoa olha para fora.
    "DISTRAIDO": [("AT_baixa", False, True),
                  ("F_baixa", False, False),
                  ("A_alta", True, False)],
    "ESTRESSADO": [("A_alta", False, True),
                 ("M_baixa", False, False),   # favorece ESTRESSADO quando há pouco movimento
                 ("F_alta", True, False)],
    "FATIGADO": [("F_alta", False, True),
                 ("A_alta", True, False)],
}

def _rampa(x, tipo, a, b):
    if tipo == "sobe":
        if x <= a:
            return 0.0
        if x >= b:
            return 1.0
        return (x - a) / (b - a)
    return 1.0 - _rampa(x, "sobe", a, b)


def pertinencias(entradas):
    """Calcula o grau de cada termo a partir de A, AT, F e M. None indica dado ausente."""
    p = {}
    for termo, (tipo, a, b) in cfg.PERT.items():
        var = termo.split("_")[0]
        x = entradas.get(var)
        p[termo] = None if x is None else _rampa(x, tipo, a, b)
    return p


def inferir(entradas):
    """Retorna a decisão, os graus de ativação e as pertinências."""
    p = pertinencias(entradas)
    ativ = {}
    for estado, antecedentes in REGRAS.items():
        graus = []
        valida = True
        for termo, negado, obrig in antecedentes:
            g = p[termo]
            if g is None:
                if obrig:
                    valida = False
                    break
                continue
            graus.append(1.0 - g if negado else g)
        ativ[estado] = min(graus) if (valida and graus) else 0.0

    melhor = max(ativ, key=ativ.get)
    decisao = melhor if ativ[melhor] >= cfg.LIMIAR_DECISAO else INDETERMINADO
    return decisao, ativ, p


class Estabilizador:
    """Confirma a troca de estado após PERSISTENCIA_N decisões iguais em sequência."""

    def __init__(self, n=None):
        self.n = n or cfg.PERSISTENCIA_N
        self.estado = INDETERMINADO
        self._candidato = None
        self._contagem = 0

    def atualizar(self, decisao):
        if decisao == self._candidato:
            self._contagem += 1
        else:
            self._candidato = decisao
            self._contagem = 1
        mudou = False
        if self._contagem >= self.n and decisao != self.estado:
            self.estado = decisao
            mudou = True
        return self.estado, mudou
