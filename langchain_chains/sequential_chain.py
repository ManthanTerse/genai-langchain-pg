from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

model1 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

model2 = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash"
)

prompt1 = PromptTemplate(
    template = 'Generate short notes from the following : {context} about {topic}',
    input_variables = ['context', 'topic']
)

prompt2 = PromptTemplate(
    template = 'Generate 5 short and simple questions and answers from the following : {context} about {topic}',
    input_variables = ['context', 'topic']
)


parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

context = input("Enter some context: ")
topic = input("Enter a topic to generate facts about: ")
result = chain.stream({'context': context, 'topic': topic})
for chunk in result:
    print(chunk)

chain.get_graph().print_ascii()