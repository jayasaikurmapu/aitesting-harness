import json
import os
from datetime import datetime
from dotenv import load_dotenv
import google.generativeai as genai
from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import AnswerRelevancyMetric, HallucinationMetric
from deepeval.test_case import LLMTestCase

# Load environment variables from .env file
load_dotenv()

def fake_llm(question):
    # Replace later with OpenAI / your RAG
    return "Redis is a caching system."

def evaluate(answer, expected):
    return expected.lower() in answer.lower()

# with open("data.json") as f:
#     data = json.load(f)

# for test in data:
#     output = fake_llm(test["question"])
#     score = evaluate(output, test["expected_answer"])
#
#     print("Q:", test["question"])
#     print("AI:", output)
#     print("Expected:", test["expected_answer"])
#     print("Pass:", score)
#     print("------")


def ask_llm(question):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is not set")
    
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")  # fast + cheap

    response = model.generate_content(question)

    return response.text
class GeminiModel(DeepEvalBaseLLM):
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is not set")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.5-flash")

    def load_model(self):
        # No need to load anything explicitly here since the model is initialized in __init__
        pass

    def generate(self, prompt: str) -> str:
        response = self.model.generate_content(prompt)
        try:
            return response.text
        except:
            return response.candidates[0].content.parts[0].text

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return "gemini-2.5-flash"
gemini_model = GeminiModel()

relevancy_metric = AnswerRelevancyMetric(
    threshold=0.5,
    model=gemini_model
)

hallucination_metric = HallucinationMetric(
    threshold=0.5,
    model=gemini_model
)
def evaluate_all(question, output, expected, context):
    test_case = LLMTestCase(
        input=question,
        actual_output=output,
        expected_output=expected,
        context=[context] # Change from retrieval_context to context
    )

    # Relevancy
    relevancy_score = relevancy_metric.measure(test_case)
    relevancy_pass = relevancy_metric.is_successful()

    # Hallucination
    hallucination_score = hallucination_metric.measure(test_case)
    hallucination_pass = hallucination_metric.is_successful()

    return {
        "relevancy_score": relevancy_score,
        "relevancy_pass": relevancy_pass,
        "hallucination_score": hallucination_score,
        "hallucination_pass": hallucination_pass
    }
def run_evaluation(data):
    results = []

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    for test in data:
        question = test["question"]
        expected = test["expected_answer"]
        context = test.get("context", "")  # optional (for future RAG use)

        output = ask_llm(question)

        eval_result = evaluate_all(question, output, expected, context) # Pass context to evaluate_all

        result = {
            "run_id": run_id,
            "question": question,
            "expected": expected,
            "output": output,
            "context": context,
            **eval_result
        }

        results.append(result)

        print("Q:", question)
        print("Output:", output)
        print("Eval:", eval_result)
        print("------")

    return results

if __name__ == "__main__":
    # Load data from JSON file
    with open("data.json") as f:
        data = json.load(f)
    
    results = run_evaluation(data)