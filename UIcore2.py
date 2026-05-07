from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser


model = init_chat_model("google_genai:gemini-2.5-flash-lite")


class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    ratings: Optional[str]
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            'system',
            """
Extract movie infomation from the paragraph
{format_instructions}
"""
        ),
        (
            'human',
            """
{paragraph}
"""
        )
    ]
)


st.title("Movie Information Extractor")

para = st.text_area("Give your movie description:")


if st.button("Extract"):
    if para:
        final_prompt = prompt.invoke({
            "paragraph": para,
            "format_instructions": parser.get_format_instructions()
        })

        response = model.invoke(final_prompt)

        st.subheader("Extracted Information")
        st.write(response.content)