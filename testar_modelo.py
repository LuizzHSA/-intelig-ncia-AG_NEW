# --- 1. Importação das Bibliotecas ---
# re: Para trabalhar com expressões regulares, usado na limpeza do texto.
import re
# joblib: Para carregar o modelo de machine learning previamente salvo.
import joblib

# --- 2. Carregamento do Modelo ---
# Carrega o pipeline de classificação que foi treinado e salvo no arquivo 'modelo_ag_news.pkl'.
# Este objeto 'pipeline' contém tanto o vetorizador TF-IDF quanto o classificador Naive Bayes.
pipeline = joblib.load('modelo_ag_news.pkl')

# --- 3. Pré-processamento ---
# Define a mesma função de pré-processamento de texto usada durante o treinamento do modelo.
# É crucial que os novos dados passem exatamente pela mesma transformação dos dados de treino.
def preprocess_text(text):
    # Converte o texto para minúsculas.
    text = text.lower()
    # Remove pontuações e outros símbolos, mantendo apenas palavras e espaços.
    text = re.sub(r'[^\w\s]', '', text)
    return text

# --- 4. Função de Classificação ---
# Encapsula o processo de classificação de uma nova notícia.
def classificar_noticia(texto):
    # Aplica a limpeza no texto de entrada.
    texto_clean = preprocess_text(texto)
    # Usa o pipeline carregado para prever a categoria do texto limpo.
    # O [0] é para extrair o resultado da lista retornada por .predict().
    pred = pipeline.predict([texto_clean])[0]
    return pred

# --- 5. Execução e Teste ---
# Define um texto de exemplo para ser classificado.
noticia = "papai virei gay e agora sou feliz"
# Chama a função de classificação e imprime o resultado na tela.
print("Categoria prevista:", classificar_noticia(noticia))
