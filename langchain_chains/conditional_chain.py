from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal, Optional
from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="The sentiment of the feedback, either 'positive' or 'negative'."
    )

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template = 'Classify the sentiment of the following feedback as positive, negative: {feedback} \n {format_instructions}',
    input_variables = ['feedback'],
    partial_variables = {'format_instructions': parser2.get_format_instructions()}
)


classifier_chain = prompt1 | model | parser2

prompt2 = PromptTemplate(
    template = 'Write an appropriate feedback to this positive feedback: {feedback}',
    input_variables = ['feedback']
)

prompt3 = PromptTemplate(
    template = 'Write an appropriate feedback to this negative feedback: {feedback}',
    input_variables = ['feedback']
)

# result = classifier_chain.invoke({'feedback': 'The product is amazing! I love it.'}).sentiment  # Output: positive

# print(result)

branch_chain = RunnableBranch(
    (lambda x: x['sentiment'] == "positive", prompt2 | model | parser),
    (lambda x: x['sentiment'] == "negative", prompt3 | model | parser),
    RunnableLambda(lambda x: "Invalid sentiment") 
)

chain = classifier_chain | branch_chain

chain.get_graph().print_ascii()

chain.invoke({'feedback': 'The product is terrible, I hate it.'})  # Output: Appropriate feedback for negative sentiment



