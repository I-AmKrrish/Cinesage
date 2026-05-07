from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model


model = init_chat_model("google_genai:gemini-2.5-flash-lite")

prompt = ChatPromptTemplate.from_messages([
    ("system", 
    """You are an expert information extraction assistant.
    Your task:
    Your job is to extract structured data from media-related paragraphs accurately and concisely.
    
    Rules:
    - DO NOT add explanations
    - DO NOT add extra commentary
    - Follow the exact format
    - if information is missing write NULL
    - keep summary short (2-3 lines maximum)
    - DO NOT guess unknown facts

    Output Format:
    Movie Title:
    Release Year:
    Genre:
    Director:
    Main Cast:
    Setting/Location:
    Plot:
    Themes:
    Ratings:
    Notable Features:

    Short Summary:
    """),
    
    ('human',
    """
    Extract the following information from the paragraph below:
    {paragraph}
    """)
])

para = input("give your movie description: ")

final_prompt = prompt.invoke({"paragraph": para})

response = model.invoke(final_prompt)
print(response.content)