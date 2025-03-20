import fitz  # PyMuPDF
import os
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI
import time
import textwrap
import argparse
from termcolor import colored
from tqdm import tqdm
from typing import List, Dict, Tuple

# Carrega variáveis de ambiente
load_dotenv()

class PDFChatbot:
    def __init__(self, model_name="all-MiniLM-L6-v2", chunk_size=500, chunk_overlap=50):
        """
        Inicializa o chatbot para responder perguntas baseadas em PDFs.
        
        Args:
            model_name: Nome do modelo de embeddings do SentenceTransformer
            chunk_size: Tamanho aproximado dos chunks de texto
            chunk_overlap: Sobreposição entre chunks consecutivos
        """
        self.model = SentenceTransformer(model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks = []
        self.chunks_metadata = []
        self.index = None
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        # Verifica se a chave da API OpenAI está configurada
        if not os.getenv('OPENAI_API_KEY'):
            print("⚠️ Alerta: Chave da API OpenAI não encontrada. Configure a variável OPENAI_API_KEY.")
            print("Para usar um modelo LLM local, modifique a classe para utilizar alternativas como LlamaCpp.")
    
    def carregar_pdf(self, caminho_pdf: str) -> None:
        """
        Carrega e processa um arquivo PDF.
        
        Args:
            caminho_pdf: Caminho para o arquivo PDF
        """
        if not os.path.exists(caminho_pdf):
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho_pdf}")
            
        print(f"📄 Carregando PDF: {os.path.basename(caminho_pdf)}")
        
        # Extrai texto do PDF
        texto = self._extrair_texto_pdf(caminho_pdf)
        
        # Divide o texto em chunks com sobreposição
        chunks_documento = self._dividir_em_chunks(texto)
        
        # Adiciona metadados (fonte) para cada chunk
        nome_arquivo = os.path.basename(caminho_pdf)
        for chunk in chunks_documento:
            self.chunks.append(chunk)
            self.chunks_metadata.append({"fonte": nome_arquivo})
            
        print(f"✅ PDF processado! {len(chunks_documento)} chunks extraídos.")
    
    def carregar_pasta_pdfs(self, pasta: str) -> None:
        """
        Carrega todos os PDFs de uma pasta.
        
        Args:
            pasta: Caminho para a pasta contendo PDFs
        """
        if not os.path.isdir(pasta):
            raise NotADirectoryError(f"Pasta não encontrada: {pasta}")
            
        arquivos_pdf = [f for f in os.listdir(pasta) if f.lower().endswith('.pdf')]
        
        if not arquivos_pdf:
            print("⚠️ Nenhum arquivo PDF encontrado na pasta.")
            return
            
        print(f"🔍 Encontrados {len(arquivos_pdf)} arquivos PDF na pasta.")
        
        for arquivo in arquivos_pdf:
            caminho_completo = os.path.join(pasta, arquivo)
            self.carregar_pdf(caminho_completo)
    
    def construir_indice(self) -> None:
        """
        Cria embeddings para os chunks e constrói o índice FAISS.
        """
        if not self.chunks:
            print("⚠️ Nenhum documento carregado. Carregue PDFs antes de construir o índice.")
            return
            
        print(f"🔢 Criando embeddings para {len(self.chunks)} chunks...")
        
        # Cria embeddings dos chunks
        embeddings = self.model.encode(self.chunks, show_progress_bar=True)
        
        # Cria índice FAISS
        d = embeddings.shape[1]  # Dimensão do embedding
        self.index = faiss.IndexFlatL2(d)
        self.index.add(np.array(embeddings))
        
        print("✅ Índice FAISS construído com sucesso!")
    
    def responder_pergunta(self, pergunta: str, top_k: int = 5, temperatura: float = 0.3) -> Tuple[str, List[Dict]]:
        """
        Busca os chunks mais relevantes e gera uma resposta baseada nos documentos.
        
        Args:
            pergunta: Pergunta do usuário
            top_k: Número de chunks a serem recuperados
            temperatura: Temperatura do modelo LLM
            
        Returns:
            Resposta gerada e informações dos chunks usados
        """
        if not self.index or not self.chunks:
            return "Nenhum documento foi carregado ou indexado. Carregue PDFs e construa o índice primeiro.", []
        
        # Busca os chunks mais relevantes
        chunks_relevantes, indices = self._buscar_chunks_relevantes(pergunta, top_k)
        
        # Prepara contexto para enviar ao LLM
        contexto = self._preparar_contexto(pergunta, chunks_relevantes)
        
        # Gera a resposta usando o LLM
        resposta = self._gerar_resposta_llm(contexto, temperatura)
        
        # Prepara metadados dos chunks usados
        chunks_info = []
        for i, idx in enumerate(indices):
            chunks_info.append({
                "trecho": textwrap.shorten(self.chunks[idx], width=150),
                "fonte": self.chunks_metadata[idx]["fonte"],
                "relevancia": f"Chunk #{i+1}"
            })
        
        return resposta, chunks_info
    
    def chat_interativo(self) -> None:
        """
        Inicia um chat interativo no terminal.
        """
        print("\n" + "="*50)
        print("🤖 Chatbot de PDFs Interativo")
        print("Digite 'sair' para encerrar a conversa")
        print("="*50)
        
        if not self.chunks:
            print("❌ Nenhum documento carregado. Carregue PDFs antes de iniciar o chat.")
            return
        
        if not self.index:
            print("🔄 Construindo índice para os documentos carregados...")
            self.construir_indice()
        
        while True:
            pergunta = input("\n" + colored("Você: ", "green"))
            
            if pergunta.lower() in ['sair', 'quit', 'exit']:
                print(colored("\nAté logo! 👋", "yellow"))
                break
                
            if not pergunta.strip():
                continue
            
            print(colored("\nBuscando informações relevantes...", "blue"))
            resposta, chunks_info = self.responder_pergunta(pergunta)
            
            print(colored("\nChatbot: ", "cyan") + resposta)
            
            # Exibe fontes das informações
            print("\n" + colored("Fontes utilizadas:", "yellow"))
            for info in chunks_info:
                print(f"📄 {info['fonte']} ({info['relevancia']})")
    
    def _extrair_texto_pdf(self, caminho_pdf: str) -> str:
        """
        Extrai texto de um arquivo PDF.
        
        Args:
            caminho_pdf: Caminho para o arquivo PDF
            
        Returns:
            Texto extraído do PDF
        """
        texto = ""
        try:
            with fitz.open(caminho_pdf) as doc:
                for pagina in tqdm(range(len(doc)), desc="Extraindo páginas"):
                    texto += doc[pagina].get_text()
                    
            # Limpa o texto (remove quebras de linha excessivas, etc.)
            texto = re.sub(r'\n+', '\n', texto)
            texto = re.sub(r'\s+', ' ', texto)
            
            return texto
        except Exception as e:
            print(f"❌ Erro ao extrair texto do PDF: {str(e)}")
            return ""
    
    def _dividir_em_chunks(self, texto: str) -> List[str]:
        """
        Divide o texto em chunks com sobreposição.
        
        Args:
            texto: Texto a ser dividido
            
        Returns:
            Lista de chunks de texto
        """
        chunks = []
        
        # Divide o texto em parágrafos
        paragrafos = [p for p in re.split(r'\n+', texto) if p.strip()]
        
        chunk_atual = ""
        for paragrafo in paragrafos:
            # Se adicionar o parágrafo não ultrapassar o tamanho máximo, adiciona ao chunk atual
            if len(chunk_atual) + len(paragrafo) < self.chunk_size:
                chunk_atual += paragrafo + " "
            else:
                # Finaliza o chunk atual e inicia um novo
                if chunk_atual:
                    chunks.append(chunk_atual.strip())
                
                # Garante que parágrafos longos sejam divididos
                if len(paragrafo) > self.chunk_size:
                    # Divide em sentenças
                    sentencas = [s.strip() + "." for s in re.split(r'[.!?]+', paragrafo) if s.strip()]
                    
                    chunk_atual = ""
                    for sentenca in sentencas:
                        if len(chunk_atual) + len(sentenca) < self.chunk_size:
                            chunk_atual += sentenca + " "
                        else:
                            if chunk_atual:
                                chunks.append(chunk_atual.strip())
                            chunk_atual = sentenca + " "
                else:
                    chunk_atual = paragrafo + " "
        
        # Adiciona o último chunk
        if chunk_atual:
            chunks.append(chunk_atual.strip())
        
        # Implementa sobreposição de chunks (para lidar com contexto nas fronteiras)
        if self.chunk_overlap > 0 and len(chunks) > 1:
            chunks_com_sobreposicao = []
            for i in range(len(chunks)):
                if i == 0:
                    chunks_com_sobreposicao.append(chunks[i])
                else:
                    # Pega o final do chunk anterior e adiciona ao início do chunk atual
                    palavras_anteriores = chunks[i-1].split()[-self.chunk_overlap:]
                    sobreposicao = " ".join(palavras_anteriores)
                    chunks_com_sobreposicao.append(sobreposicao + " " + chunks[i])
            
            return chunks_com_sobreposicao
        
        return chunks
    
    def _buscar_chunks_relevantes(self, pergunta: str, top_k: int = 5) -> Tuple[List[str], List[int]]:
        """
        Busca os chunks mais relevantes para a pergunta.
        
        Args:
            pergunta: Pergunta do usuário
            top_k: Número de chunks a serem recuperados
            
        Returns:
            Lista de chunks relevantes e seus índices
        """
        top_k = min(top_k, len(self.chunks))
        
        # Codifica a pergunta
        pergunta_embedding = self.model.encode([pergunta])
        
        # Busca os chunks mais similares
        d, i = self.index.search(np.array(pergunta_embedding), top_k)
        
        # Retorna os chunks e seus índices
        return [self.chunks[idx] for idx in i[0]], i[0].tolist()
    
    def _preparar_contexto(self, pergunta: str, chunks_relevantes: List[str]) -> str:
        """
        Prepara o contexto para enviar ao LLM.
        
        Args:
            pergunta: Pergunta do usuário
            chunks_relevantes: Lista de chunks relevantes
            
        Returns:
            Prompt para o LLM
        """
        contexto = "\n\n".join(chunks_relevantes)
        
        prompt = f"""
        Você é um assistente acadêmico especializado em responder perguntas com base em documentos fornecidos.
        
        CONTEXTO:
        {contexto}
        
        INSTRUÇÕES:
        - Responda à pergunta abaixo usando APENAS as informações fornecidas no CONTEXTO acima.
        - Se o contexto não contiver informações suficientes, responda "Não encontrei informações suficientes nos documentos para responder essa pergunta."
        - Não use conhecimento externo ou faça suposições além do que está no contexto.
        - Mantenha sua resposta concisa, relevante e bem estruturada.
        - Não mencione o contexto na sua resposta, apenas responda diretamente.
        - Prefira citar trechos exatos quando relevante, usando aspas.
        
        PERGUNTA: {pergunta}
        
        RESPOSTA:
        """
        
        return prompt
    
    def _gerar_resposta_llm(self, prompt: str, temperatura: float = 0.3) -> str:
        """
        Gera uma resposta usando um modelo de linguagem.
        
        Args:
            prompt: Prompt para o LLM
            temperatura: Temperatura para geração
            
        Returns:
            Resposta gerada
        """
        try:
            resposta = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "Você é um assistente acadêmico que responde perguntas baseadas em documentos."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperatura,
                max_tokens=700
            )
            return resposta.choices[0].message.content.strip()
        except Exception as e:
            print(f"❌ Erro ao gerar resposta: {str(e)}")
            return "Ocorreu um erro ao gerar a resposta. Por favor, tente novamente."


def main():
    parser = argparse.ArgumentParser(description="Chatbot para responder perguntas baseadas em PDFs")
    parser.add_argument("--pdf", type=str, help="Caminho para um arquivo PDF específico")
    parser.add_argument("--pasta", type=str, help="Pasta contendo múltiplos PDFs")
    args = parser.parse_args()
    
    chatbot = PDFChatbot()
    
    # Carrega PDFs
    if args.pdf:
        chatbot.carregar_pdf(args.pdf)
    elif args.pasta:
        chatbot.carregar_pasta_pdfs(args.pasta)
    else:
        print("Por favor, especifique um PDF ou uma pasta:")
        opcao = input("1. Carregar um PDF\n2. Carregar uma pasta de PDFs\nEscolha: ")
        
        if opcao == "1":
            caminho = input("Digite o caminho para o PDF: ")
            chatbot.carregar_pdf(caminho)
        elif opcao == "2":
            caminho = input("Digite o caminho para a pasta: ")
            chatbot.carregar_pasta_pdfs(caminho)
        else:
            print("Opção inválida")
            return
    
    # Constrói o índice
    chatbot.construir_indice()
    
    # Inicia o chat interativo
    chatbot.chat_interativo()


if __name__ == "__main__":
    main()
