# 📚 PDF-ChatBot: Assistente de Pesquisa Acadêmica

Este projeto implementa um chatbot interativo capaz de responder perguntas com base no conteúdo de documentos PDF, utilizando técnicas de IA generativa, embeddings e busca vetorizada.

![Banner do Projeto](https://i.imgur.com/YourBannerImage.png)

## 🎯 Objetivo

Este chatbot foi desenvolvido para auxiliar estudantes e pesquisadores na tarefa de extrair e correlacionar informações de múltiplos PDFs acadêmicos, tornando o processo de pesquisa mais eficiente e produtivo.

## ✨ Principais Funcionalidades

- **Carregamento de PDFs**: Processa documentos individuais ou pasta com múltiplos arquivos
- **Segmentação Inteligente**: Divide o texto em chunks com sobreposição para preservar contexto
- **Indexação Vetorial**: Utiliza embeddings e FAISS para busca semântica eficiente
- **Geração de Respostas**: Utiliza modelo de linguagem para criar respostas contextualizadas
- **Interface Interativa**: Chat via linha de comando com referências às fontes

## 🛠️ Tecnologias Utilizadas

- **PyMuPDF (fitz)**: Para extração de texto de PDFs
- **Sentence Transformers**: Para geração de embeddings semânticos
- **FAISS**: Para indexação e busca vetorial eficiente
- **OpenAI API**: Para geração de respostas naturais e contextualizadas

## 📋 Requisitos

```
pip install pymupdf sentence-transformers faiss-cpu openai python-dotenv tqdm termcolor numpy
```

Você também precisará de uma chave de API da OpenAI. Crie um arquivo `.env` na raiz do projeto com:

```
OPENAI_API_KEY=sua_chave_api_aqui
```

## 🚀 Como Usar

1. Clone o repositório:
```bash
git clone https://github.com/seu-usuario/pdf-chatbot.git
cd pdf-chatbot
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

3. Execute o script:
```bash
# Para carregar um único PDF
python chatbot_pdf.py --pdf caminho/para/seu/arquivo.pdf

# Para carregar uma pasta com vários PDFs
python chatbot_pdf.py --pasta caminho/para/sua/pasta
```

4. Interaja com o chatbot fazendo perguntas sobre o conteúdo dos PDFs!

## 📸 Screenshots

### Carregamento de PDFs
![Carregamento de PDFs](https://i.imgur.com/YourScreenshot1.png)

### Chat Interativo
![Chat Interativo](https://i.imgur.com/YourScreenshot2.png)

## 💡 Insights e Aprendizados

Durante o desenvolvimento deste projeto, obtive vários insights importantes:

1. **Qualidade da Segmentação**: A forma como dividimos o texto em chunks tem um impacto significativo na qualidade das respostas. Chunks muito pequenos perdem contexto, enquanto chunks muito grandes diluem a relevância.

2. **Embeddings e Similaridade Semântica**: Os modelos de embeddings conseguem capturar similaridades semânticas mesmo quando não há correspondência exata de palavras-chave.

3. **Engenharia de Prompt**: A estruturação do prompt enviado ao LLM é crucial para obter respostas precisas. Instruções claras e contexto bem formatado melhoram significativamente os resultados.

4. **Memória e Performance**: A indexação de grandes volumes de texto pode exigir otimizações para uso eficiente de memória, especialmente com documentos extensos.

## 🔄 Possíveis Melhorias

- [ ] Interface gráfica com Streamlit ou Gradio
- [ ] Suporte para outros formatos de documento (DOCX, HTML, etc.)
- [ ] Opção para usar modelos LLM locais (LLaMA, Falcon, etc.)
- [ ] Melhorar a extração de texto de PDFs com tabelas e imagens
- [ ] Implementar histórico de conversas e contexto
- [ ] Adicionar citações específicas de páginas nas fontes

## 📄 Licença

Este projeto está licenciado sob a [Licença MIT](LICENSE).

## 🙏 Agradecimentos

- DIO pelo desafio e conhecimentos compartilhados
- Comunidade de IA e NLP pelas bibliotecas e recursos

---

Desenvolvido com ❤️ como parte do desafio da DIO - Bootcamp de IA Generativa
