import json
import logging
import os
from typing import Any, Dict, List, Optional, Generator

from openai import OpenAI, APIConnectionError, APITimeoutError, OpenAIError

import traceback
import streamlit as st
from llm.prompt_builder import RAGPromptBuilder

logger = logging.getLogger(__name__)


class NvidiaClient:
    """Client for NVIDIA-hosted OpenAI-compatible API (meta/llama-3.3-70b-instruct)."""

    def __init__(self):
        """Initialize OpenAI client with NVIDIA endpoint and API key."""
        nvidia_api_key = st.secrets["NVIDIA_API_KEY"]
        nvidia_base_url = st.secrets["NVIDIA_BASE_URL"]

        self.client = OpenAI(
            api_key=nvidia_api_key,
            base_url=nvidia_base_url
        )
        self.prompt_builder = RAGPromptBuilder()
        self.timeout = 300.0
        self.default_model = "meta/llama-3.3-70b-instruct"

    def generate(
        self,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
        stream: bool = False,
        **kwargs,
    ) -> Optional[Dict[str, Any]]:
        """Generate text using the specified model."""
        try:
            model = model or self.default_model
            logger.info(f"Sending request to LLM: model={model}, stream={stream}")

            completion = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", 0.7),
                top_p=kwargs.get("top_p", 0.9),
                max_tokens=kwargs.get("max_tokens", 2048),
            )

            return {"response": completion.choices[0].message.content}

        except APIConnectionError as e:
            raise RuntimeError(f"Cannot connect to LLM: {e}")
        except APITimeoutError as e:
            raise TimeoutError(f"LLM request timeout: {e}")
        except OpenAIError as e:
            raise RuntimeError(f"LLM API error: {e}")
        except Exception as e:
            raise RuntimeError(f"Generation failed: {e}")

    def generate_rag_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: Optional[str] = None,
        use_structured_output: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate a RAG answer using retrieved chunks, with schema-based structured output.
        """
        try:
            model = model or self.default_model


            prompt = self.prompt_builder.create_rag_prompt(query, chunks)
            response = self.generate(
                model=model,
                prompt=prompt,
                temperature=0.7,
                top_p=0.9,
            )

            if response and "response" in response:
                parsed_response = response["response"]
                if isinstance(parsed_response, str):
                    parsed_response = {
                        "answer": parsed_response,
                        "sources": [],
                        "citations": [],
                    }
                logger.debug(f"Raw LLM response: {response["response"][:400]}")

                # Ensure sources exist
                if not parsed_response.get("sources"):
                    seen, sources = set(), []
                    for chunk in chunks:
                        doc_name = chunk.get("doc_name")
                        if doc_name:
                            if doc_name not in seen:
                                sources.append(doc_name)
                                seen.add(doc_name)
                    parsed_response["sources"] = sources

                # Add citations if missing
                if not parsed_response.get("citations"):
                    citations = list(
                        set(chunk.get("doc_name")
                            for chunk in chunks if chunk.get("doc_name"))
                    )
                    parsed_response["citations"] = citations[:5]

                return parsed_response

            raise RuntimeError("No structured response generated from LLM")

        except Exception as e:
            logger.error(f"Error generating RAG answer: {e}")
            raise RuntimeError(f"Failed to generate RAG answer: {e}")
