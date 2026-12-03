"""
Textos usados para gerar os áudios da sessão guiada.
"""

FRASES = {
    # Abertura
    # O acento em "Naíkan" ajuda a voz sintética a pronunciar o nome.
    "inicio": "Olá, eu sou o Naíkan. Vamos começar a sessão.",
    "pulseira_ok": "Pulseira conectada.",
    "pulseira_aguardando": "Ainda não estou recebendo os dados da pulseira. Verifique se ela está ligada.",
    "pulseira_perdida": "Perdi o sinal da pulseira. Verifique a conexão.",
    "pulseira_voltou": "Sinal da pulseira recuperado.",

    # Calibração da visão
    "cal_intro": "Primeiro, vamos calibrar a câmera. Siga as minhas instruções.",
    "cal_1": "Olhe para a tela e mantenha os olhos abertos.",
    "cal_2": "Agora pisque três vezes, com calma.",
    "cal_3": "Olhe para baixo movendo só os olhos, sem mexer a cabeça.",
    "cal_4": "Volte a olhar para a tela, com os olhos bem abertos.",
    "cal_5": "Agora feche os olhos e mantenha fechados até eu avisar.",
    "cal_6": "Pode abrir os olhos. Agora abaixe a cabeça e olhe para o caderno, como se estivesse lendo.",
    "cal_7": "Volte a olhar para a tela.",
    "cal_rosto": "Não estou vendo seu rosto. Volte para a frente da câmera.",
    "cal_fim": "Calibração da câmera concluída.",

    # Linha de base
    "baseline_inicio": ("Agora vou registrar sua linha de base. Fique em repouso, "
                        "respirando normalmente, sem falar, por dois minutos."),
    "baseline_fim": "Linha de base registrada.",

    # Blocos
    "bloco_atencao": "Inicie agora a tarefa de leitura e mantenha a atenção nela.",
    "bloco_pausa": "Pausa. Descanse, sem fazer nenhuma tarefa.",
    "bloco_distracao": "Retome a tarefa. Neste bloco haverá interrupções.",
    "bloco_estressor": ("Agora conte de trás para frente a partir de mil, subtraindo sete "
                        "de cada vez, em voz alta, o mais rápido que conseguir."),

    # A sessão sorteia uma variante ainda não usada no ciclo atual da pessoa.

    "estressor_v1": ("Agora imagine que você está diante da banca do seu TCC. "
                     "Durante dois minutos, apresente o seu trabalho em voz alta, sem pausas, "
                     "como se estivesse sendo avaliada neste momento."),
    "estressor_v2": ("Agora conte em voz alta de um até cem, o mais rápido que conseguir. "
                     "Mas, sempre que o número tiver o dígito sete ou for múltiplo de sete, "
                     "diga bip no lugar dele. Se errar, recomece do um."),
    "estressor_v3": ("Agora diga o alfabeto em voz alta, de trás para frente, pulando uma letra: "
                     "Z, X, V, e assim por diante. Quando chegar ao fim, recomece, agora pulando duas letras. "
                     "Se errar, volte para o Z."),
    "estressor_v4": ("Agora invente e conte em voz alta uma história, por dois minutos, "
                     "sem usar nenhuma palavra que tenha a letra A. "
                     "Se usar, comece uma frase nova. Tente não fazer pausas."),
    "estressor_v5": ("Agora lembre de uma situação recente em que você esteve sob muita pressão, "
                     "como um prazo apertado ou uma prova difícil. "
                     "Descreva em voz alta, com detalhes, o que aconteceu e como você se sentiu, "
                     "até eu avisar."),
    "estressor_v6": ("Agora diga em voz alta o nome de um país para cada letra do alfabeto, "
                     "em ordem, de A a Z. Você tem dois minutos. "
                     "Se travar, pule a letra e siga em frente, o mais rápido que conseguir."),
    "bloco_fadiga_simulada": ("Neste bloco, feche os olhos devagar de tempos em tempos, "
                              "e mantenha fechados por alguns segundos."),
    "bloco_recuperacao": "Encerramos as tarefas. Fique em repouso até o fim da sessão.",

    # Biofeedback (modo B)
    "estado_relaxado": "Você está em um momento de tranquilidade. Mantenha seu ritmo.",
    "estado_focado": "Você está mantendo a atenção. Continue no seu ritmo.",
    "estado_distraido": "Que tal retomar sua atenção, uma etapa de cada vez?",
    "estado_estressado": "Percebi sinais de maior ativação. Se puder, faça uma pausa breve.",
    "estado_fatigado": "Há indícios de cansaço. Considere descansar um pouco.",

    # Encerramento
    "fim": "Sessão encerrada. Obrigado por participar.",

    # Fala final pelo estado predominante da sessão
    "final_relaxado": ("Sessão encerrada. Na maior parte do tempo, percebi sinais de calma. "
                       "Esse pode ser um bom estado para retomar quando precisar."),
    "final_focado": ("Sessão encerrada. Na maior parte do tempo, você manteve a atenção na tarefa. "
                     "Pausas curtas ajudam a sustentar esse ritmo."),
    "final_distraido": ("Sessão encerrada. Percebi a atenção se afastando da tarefa com frequência. "
                        "Dividir a atividade em etapas menores pode ajudar."),
    "final_estressado": ("Sessão encerrada. Percebi sinais de tensão em boa parte da sessão. "
                       "Uma pausa com respiração calma pode ajudar agora."),
    "final_fatigado": ("Sessão encerrada. Percebi sinais de sonolência ao longo da sessão. "
                       "Talvez seja um bom momento para uma pausa maior."),
    "final_neutro": ("Sessão encerrada. Desta vez não identifiquei um estado predominante. "
                     "Obrigado por participar."),

    # Teste funcional
    "teste_inicio": "Teste do biofeedback. Vou mostrar cada estado.",
}
