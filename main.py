from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.globals import set_debug
from pydantic import Field, BaseModel
from google import genai
from dotenv import load_dotenv
import os

set_debug(True)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class Destino(BaseModel):
    cidade:str = Field(description="Cidade recomendada para visitar")
    motivo:str = Field(description="Motivo pelo qual é interessante visitar essa Cidade")
    
class Restaurantes(BaseModel):
    cidade:str = Field(description="Cidade recomendada para visitar")
    motivo:str = Field(description="Restaurantes recomendados na cidade")

parseador_destino = JsonOutputParser(pydantic_object=Destino)
parseador_restaurantes = JsonOutputParser(pydantic_object=Restaurantes)

prompt_cidade = PromptTemplate(
    template = """
    Sugira uma cidade dado o meu interesse por {interesse},
    {formato_de_saida}   
    """,
    input_variables = ["interesse"],
    partial_variables={"formato_de_saida": parseador_destino.get_format_instructions()}
)

prompt_restaurantes = PromptTemplate(
    template = """
    Sugira restaurantes populares entre locais em {cidade},
    {formato_de_saida}   
    """,
    partial_variables={"formato_de_saida": parseador_restaurantes.get_format_instructions()}
)

prompt_cultural = PromptTemplate(
    template="Sugira atividades e locais culturais em {cidade}"
)

modelo = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0.5,
    api_key=api_key
)

cadeia_1 = prompt_cidade | modelo | parseador_destino
cadeia_2 = prompt_restaurantes | modelo | parseador_restaurantes
cadeia_3 = prompt_cultural | modelo | StrOutputParser()

cadeia = (cadeia_1 | cadeia_2 | cadeia_3)

resposta = cadeia.invoke(
    {
        "interesse": "praias"
    }
)
print(resposta)
