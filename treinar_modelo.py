# --- 1. Importação das Bibliotecas ---
# re: Para trabalhar com expressões regulares, útil na limpeza do texto.
import re
# pandas: Para manipulação e análise de dados, especialmente usando DataFrames.
import pandas as pd
# datasets: Da biblioteca HuggingFace, para carregar datasets de NLP facilmente.
from datasets import load_dataset
# TfidfVectorizer: Para converter texto em uma matriz de features TF-IDF.
from sklearn.feature_extraction.text import TfidfVectorizer
# MultinomialNB: Implementa o algoritmo Naive Bayes para dados multinomialmente distribuídos.
from sklearn.naive_bayes import MultinomialNB
# Pipeline: Para encadear múltiplos passos de processamento e modelagem.
from sklearn.pipeline import Pipeline
# classification_report e confusion_matrix: Para avaliar a performance do modelo.
from sklearn.metrics import classification_report, confusion_matrix
# joblib: Para salvar e carregar o modelo treinado de forma eficiente.
import joblib

# --- 2. Pré-processamento dos Dados ---
# Função para limpar o texto, que será aplicada em cada notícia.
def preprocess_text(text):
    # Converte todo o texto para letras minúsculas para padronizar as palavras.
    text = text.lower()
    # Remove todos os caracteres que não são letras, números ou espaços em branco.
    # Isso elimina pontuações e símbolos especiais.
    text = re.sub(r'[^\w\s]', '', text)
    return text

# Função para classificar uma nova notícia usando o pipeline treinado.
# É definida aqui para testes, mas sua principal utilização é no script de teste.
def classificar_noticia(texto):
    # Aplica a mesma limpeza do texto usada no treinamento.
    texto_clean = preprocess_text(texto)
    # Usa o pipeline para prever a categoria do texto. O texto é colocado em uma lista.
    pred = pipeline.predict([texto_clean])[0]
    return pred

# --- 3. Carregamento e Preparação do Dataset ---
print("Carregando o dataset AG News...")
# Carrega o dataset 'ag_news' que contém notícias e suas categorias.
dataset = load_dataset("ag_news")

# Converte os dados de treino e teste para DataFrames do pandas para facilitar a manipulação.
train_data = pd.DataFrame(dataset['train'])
test_data = pd.DataFrame(dataset['test'])

# O dataset original usa labels numéricos (0, 1, 2, 3). Mapeamos para os nomes das categorias.
categories = ["World", "Sports", "Business", "Sci/Tech"]
train_data['category'] = train_data['label'].apply(lambda x: categories[x])
test_data['category'] = test_data['label'].apply(lambda x: categories[x])

# Aplica a função de pré-processamento na coluna 'text' e cria uma nova coluna 'text_clean'.
train_data['text_clean'] = train_data['text'].apply(preprocess_text)
test_data['text_clean'] = test_data['text'].apply(preprocess_text)

# Separa os dados em features (X, o texto limpo) e labels (y, a categoria).
X_train = train_data['text_clean']
y_train = train_data['category']
X_test = test_data['text_clean']
y_test = test_data['category']

# --- 4. Criação e Treinamento do Modelo ---
# Cria um pipeline que automatiza o fluxo de trabalho.
pipeline = Pipeline([
    # Etapa 1: 'tfidf' - Transforma o texto em vetores numéricos usando TF-IDF.
    # 'stop_words='english'' remove palavras comuns do inglês que não agregam significado.
    ('tfidf', TfidfVectorizer(stop_words='english')),
    # Etapa 2: 'nb' - Classificador Naive Bayes que fará a predição da categoria.
    ('nb', MultinomialNB())
])

# Treinar o modelo
print("Treinando o modelo...")
pipeline.fit(X_train, y_train)  
# Avaliar o modelo
y_pred = pipeline.predict(X_test)

# --- 5. Avaliação do Modelo ---
# Imprime um relatório completo com as principais métricas de classificação (precisão, recall, f1-score).
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred))
# Imprime a matriz de confusão, que mostra os erros e acertos para cada categoria.
print("\nMatriz de Confusão:")
print(confusion_matrix(y_test, y_pred))

# --- 6. Teste com um Exemplo ---
# Demonstra como usar o modelo treinado para classificar uma nova notícia.
exemplo = "NASA announces new Mars mission in 2025"
print("\nClassificação da notícia de exemplo:", classificar_noticia(exemplo))

# --- 7. Salvando o Modelo ---
# Salva o pipeline treinado em um arquivo para que possa ser usado posteriormente sem retreinar.
joblib.dump(pipeline, 'modelo_ag_news.pkl')
