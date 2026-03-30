from fastapi import FastAPI
import uuid

from evaluator import ask_llm, evaluate_all, data  # import your code

app = FastAPI()

@app.get("/")
def home():
    return {"message": "AI Evaluation API is running"}

@app.post("/run-tests")
def run_tests():
    run_id = str(uuid.uuid4())
    results = []

    for test in data:
        output = ask_llm(test["question"], test["context"])
        eval_result = evaluate_all(
            test["question"],
            output,
            test["expected_answer"]
        )

        result = {
            "runId": run_id,
            "question": test["question"],
            "expected": test["expected_answer"],
            "output": output,
            "relevancyScore": eval_result["relevancy_score"],
            "relevancyPass": eval_result["relevancy_pass"],
            "hallucinationScore": eval_result["hallucination_score"],
            "hallucinationPass": eval_result["hallucination_pass"]
        }

        results.append(result)

    return results