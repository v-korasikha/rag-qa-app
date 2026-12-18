import streamlit as st
from openai import OpenAIError

from rag_app.answer_generator import generate_answer
from rag_app.retriever import retrieve_chunks


def render_search_panel() -> None:
    st.subheader("Search indexed PDFs")
    st.caption(
        "Your question and retrieved passages are sent to OpenAI to generate "
        "an answer."
    )
    question = st.text_input("Question or search phrase")

    if st.button("Search and answer"):
        try:
            matches = retrieve_chunks(question)
        except ValueError as error:
            st.error(str(error))
        except OpenAIError as error:
            st.error(f"OpenAI could not embed the search text: {error}")
        except RuntimeError as error:
            st.error(f"Could not retrieve indexed chunks: {error}")
        else:
            if not matches:
                st.info("No chunks are indexed yet. Index a PDF first.")
                return

            try:
                with st.spinner("Generating an answer from the retrieved chunks..."):
                    answer = generate_answer(question, matches)
            except ValueError as error:
                st.error(str(error))
            except OpenAIError as error:
                st.error(f"OpenAI could not generate an answer: {error}")
            except RuntimeError as error:
                st.error(str(error))
            else:
                st.subheader("Answer")
                st.write(answer)

            st.subheader("Retrieved passages")
            for rank, match in enumerate(matches, start=1):
                with st.expander(
                    f"{rank}. {match.source} - page {match.page_number}"
                ):
                    st.write(match.text)
                    st.caption(
                        f"Cosine distance: {match.cosine_distance:.4f} "
                        "(lower is more similar)"
                    )
