from langchain_prompts import PromptTemplate , load_prompt
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_prompts.prompt_temp import paper_input, style_input, length_input

# template = PromptTemplate(
#     template = """

#     {paper_input}

# """,
# input_variables = ['paper_input'],
# validation_template = True
# )

prompt = template.invoke(
    {
        'paper_input' : paper_input,
    }
)

model = ChatGoogleGenerativeAI
result = model.invoke(prompt)
print(result.content)

