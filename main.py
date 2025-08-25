import cv2
import face_recognition
import os

# ==========================
# 1. Captura de imagem com nome
# ==========================

# Cria a pasta se não existir
caminho = 'imagens_conhecidas'
os.makedirs(caminho, exist_ok=True)

# Pede o nome da pessoa ANTES de abrir a câmera
nome_pessoa = input("Digite o NOME da pessoa para CADASTRAR (depois posicione o rosto no quadrado e pressione ESC para capturar a imagem): ").strip()

# Verifica se o nome foi fornecido (evita criar arquivos vazios)
if not nome_pessoa:
    print("[AVISO] Nome da pessoa não fornecido. Cadastro cancelado.")
    exit() # Sai se o nome não for fornecido

nome_arquivo = os.path.join(caminho, f"{nome_pessoa}.png")

# Captura a imagem da webcam
webcam = cv2.VideoCapture(0)

# Verifica se a câmera foi aberta
if not webcam.isOpened():
    print("[ERRO] Não foi possível abrir a câmera para captura de imagem. Verifique se ela está conectada.")
    exit() # Sai se a câmera não abrir

print(f"[INFO] Câmera para '{nome_pessoa}' aberta. Posicione o rosto e pressione 'ESC' para CAPTURAR a imagem.")

while True:
    validacao, frame = webcam.read()
    if not validacao: # Se o frame não foi lido corretamente
        print("[ERRO] Não foi possível ler o frame da câmera. Encerrando captura.")
        break

    # --- Detecção de rosto para o retângulo verde ---
    pequeno_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_pequeno = pequeno_frame[:, :, ::-1]

    faces_loc = face_recognition.face_locations(rgb_pequeno)

    # Desenha um retângulo verde em cada rosto detectado
    for (top, right, bottom, left) in faces_loc:
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    cv2.imshow("Captura de Imagem", frame)
    key = cv2.waitKey(1)
    if key == 27:  # ESC
        cv2.imwrite(nome_arquivo, frame)
        print(f"[SUCESSO] Imagem de '{nome_pessoa}' salva como {nome_arquivo}")
        break

webcam.release()
cv2.destroyAllWindows()


# 2. Carregando imagens conhecidas

imagens = []
nomes = []

for arquivo in os.listdir(caminho):
    imagem = face_recognition.load_image_file(os.path.join(caminho, arquivo))
    # Encontra as localizações dos rostos na imagem conhecida
    face_locations_conhecidas = face_recognition.face_locations(imagem)

    # Se houver rostos na imagem, então codifique-os
    # Certifique-se de que estamos passando a imagem E a lista de localizações de rostos
    codificacao = face_recognition.face_encodings(imagem, face_locations_conhecidas)

    if codificacao:
        imagens.append(codificacao[0])
        nome = os.path.splitext(arquivo)[0]
        nomes.append(nome)

# ====================================
# 3. Reconhecimento facial em tempo real
# ====================================
video = cv2.VideoCapture(0)
print("[INFO] Iniciando reconhecimento facial... Pressione 'q' para sair.")

while True:
    ret, frame = video.read()
    if not ret:
        break

    pequeno_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_pequeno = pequeno_frame[:, :, ::-1]

    faces_loc = face_recognition.face_locations(rgb_pequeno)

    # Passar a lista de localizações diretamente para face_encodings
    codificacoes = face_recognition.face_encodings(rgb_pequeno, faces_loc)

    for codificacao_face, local in zip(codificacoes, faces_loc):
        correspondencias = face_recognition.compare_faces(imagens, codificacao_face)
        nome = "Desconhecido"

        if True in correspondencias:
            indice = correspondencias.index(True)
            nome = nomes[indice]

        top, right, bottom, left = [v * 4 for v in local]
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, nome, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Reconhecimento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
